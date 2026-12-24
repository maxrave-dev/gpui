use crate::{DevicePixels, Pixels, Result, SharedString, Size, size};
use smallvec::SmallVec;

use image::{Delay, Frame, RgbaImage};
use parking_lot::Mutex;
use std::{
    borrow::Cow,
    fmt,
    hash::Hash,
    ops::Deref,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
};

/// A source of assets for this app to use.
pub trait AssetSource: 'static + Send + Sync {
    /// Load the given asset from the source path.
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>>;

    /// List the assets at the given path.
    fn list(&self, path: &str) -> Result<Vec<SharedString>>;
}

impl AssetSource for () {
    fn load(&self, _path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        Ok(None)
    }

    fn list(&self, _path: &str) -> Result<Vec<SharedString>> {
        Ok(vec![])
    }
}

/// A unique identifier for the image cache
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ImageId(pub usize);

#[derive(PartialEq, Eq, Hash, Clone, Copy)]
#[expect(missing_docs)]
pub struct RenderImageParams {
    pub image_id: ImageId,
    pub frame_index: usize,
}

/// A cached and processed image, in BGRA format
pub struct RenderImage {
    /// The ID associated with this image
    pub id: ImageId,
    /// The scale factor of this image on render.
    pub(crate) scale_factor: f32,
    data: SmallVec<[Frame; 1]>,
    remade: Option<Remade>,
}

/// The one frame of an image that keeps its pixels only until a window has them in its atlas.
struct Remade {
    size: (u32, u32),
    pixels: Mutex<Option<Arc<RgbaImage>>>,
    again: Box<dyn Fn() -> Option<RgbaImage> + Send + Sync>,
}

/// The pixels of a frame of a [`RenderImage`], in BGRA.
pub enum ImagePixels<'a> {
    /// Those the image holds.
    Held(&'a [u8]),
    /// Those of an image that may let go of them meanwhile.
    Shared(Arc<RgbaImage>),
}

impl Deref for ImagePixels<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Held(bytes) => bytes,
            Self::Shared(pixels) => pixels.as_raw(),
        }
    }
}

impl PartialEq for RenderImage {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for RenderImage {}

impl RenderImage {
    /// Create a new image from the given data.
    pub fn new(data: impl Into<SmallVec<[Frame; 1]>>) -> Self {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

        Self {
            id: ImageId(NEXT_ID.fetch_add(1, SeqCst)),
            scale_factor: 1.0,
            data: data.into(),
            remade: None,
        }
    }

    /// An image of one frame whose `pixels`, in BGRA, go once a window has copied them into its
    /// atlas. `again` makes the same ones for whoever asks after that, on the thread that asks.
    pub fn remade(
        pixels: RgbaImage,
        again: impl Fn() -> Option<RgbaImage> + Send + Sync + 'static,
    ) -> Self {
        Self {
            remade: Some(Remade {
                size: pixels.dimensions(),
                pixels: Mutex::new(Some(Arc::new(pixels))),
                again: Box::new(again),
            }),
            ..Self::new(SmallVec::new())
        }
    }

    /// The pixels of a frame, made again if they went. None if there is no such frame, or if they
    /// cannot be made any more.
    pub fn pixels(&self, frame_index: usize) -> Option<ImagePixels<'_>> {
        let Some(remade) = &self.remade else {
            return self.as_bytes(frame_index).map(ImagePixels::Held);
        };
        if frame_index != 0 {
            return None;
        }
        if let Some(pixels) = &*remade.pixels.lock() {
            return Some(ImagePixels::Shared(pixels.clone()));
        }
        (remade.again)()
            .filter(|pixels| pixels.dimensions() == remade.size)
            .map(|pixels| ImagePixels::Shared(Arc::new(pixels)))
    }

    /// The pixels of a frame for an atlas that keeps a copy, after which the image lets go of those that can be made
    /// again.
    pub(crate) fn upload(&self, frame_index: usize) -> Option<Cow<'_, [u8]>> {
        let Some(remade) = &self.remade else {
            return self.as_bytes(frame_index).map(Cow::Borrowed);
        };
        if frame_index != 0 {
            return None;
        }
        let held = remade.pixels.lock().take();
        let pixels = match held {
            Some(pixels) => Arc::try_unwrap(pixels).unwrap_or_else(|pixels| (*pixels).clone()),
            None => (remade.again)().filter(|pixels| pixels.dimensions() == remade.size)?,
        };
        Some(Cow::Owned(pixels.into_raw()))
    }

    /// The bytes of a frame, None for an image that is [`remade`](Self::remade).
    pub fn as_bytes(&self, frame_index: usize) -> Option<&[u8]> {
        self.data
            .get(frame_index)
            .map(|frame| frame.buffer().as_raw().as_slice())
    }

    /// Get the size of this image, in pixels.
    pub fn size(&self, frame_index: usize) -> Size<DevicePixels> {
        if let Some(remade) = &self.remade
            && frame_index == 0
        {
            let (width, height) = remade.size;
            return size(width.into(), height.into());
        }
        self.data
            .get(frame_index)
            .map(|frame| {
                let (width, height) = frame.buffer().dimensions();
                size(width.into(), height.into())
            })
            .unwrap_or_default()
    }

    /// Get the size of this image, in pixels for display, adjusted for the scale factor.
    pub(crate) fn render_size(&self, frame_index: usize) -> Size<Pixels> {
        self.size(frame_index)
            .map(|v| (v.0 as f32 / self.scale_factor).into())
    }

    /// Get the delay of this frame from the previous
    pub fn delay(&self, frame_index: usize) -> Delay {
        self.data
            .get(frame_index)
            .map(|frame| frame.delay())
            .unwrap_or(Delay::from_numer_denom_ms(100, 1))
    }

    /// Get the number of frames for this image.
    pub fn frame_count(&self) -> usize {
        self.data.len() + usize::from(self.remade.is_some())
    }
}

impl fmt::Debug for RenderImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageData")
            .field("id", &self.id)
            .field("size", &self.data.first().map(|f| f.buffer().dimensions()))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smallvec::SmallVec;

    #[test]
    fn empty_render_image_does_not_panic() {
        let image = RenderImage::new(SmallVec::new());
        assert_eq!(image.frame_count(), 0);
        assert_eq!(image.size(0), Size::default());
        assert_eq!(image.as_bytes(0), None);
        assert_eq!(image.render_size(0), Size::default());
        assert_eq!(image.delay(0), Delay::from_numer_denom_ms(100, 1));
        let _ = format!("{image:?}");
    }

    #[test]
    fn a_remade_image_drops_its_pixels_once_they_are_uploaded() {
        let pixels = |side: u32| RgbaImage::from_pixel(side, 2, image::Rgba([1, 2, 3, 4]));
        let made = Arc::new(AtomicUsize::new(0));
        let count = made.clone();
        let image = RenderImage::remade(pixels(3), move || {
            // The file it is made from has another picture in it the third time.
            Some(pixels(if count.fetch_add(1, SeqCst) < 2 { 3 } else { 4 }))
        });
        assert_eq!(image.size(0), size(DevicePixels(3), DevicePixels(2)));
        assert_eq!(image.frame_count(), 1);
        assert_eq!(image.pixels(0).unwrap().len(), 3 * 2 * 4);
        assert_eq!(made.load(SeqCst), 0);
        assert_eq!(image.upload(0).unwrap().len(), 3 * 2 * 4);
        assert_eq!(made.load(SeqCst), 0);
        for times in 1..=2 {
            assert_eq!(image.pixels(0).unwrap()[..4], [1, 2, 3, 4]);
            assert_eq!(made.load(SeqCst), times);
        }
        assert!(image.pixels(0).is_none());
        assert!(image.pixels(1).is_none());
    }
}
