//! Lays small pictures over the last frame Metal drew, for as long as only small things move in the window.
//!
//! The driver keeps about a hundred megabytes for a process that draws with Metal, however little it draws, and gives
//! them back two or three seconds after it stops. A line of text that scrolls or a time that ticks would hold them for
//! as long as it does. So what moves is painted by the CPU, over a picture of what lies under it, and Core Animation
//! puts that on the screen.

use crate::{
    metal_atlas::MetalAtlas,
    paint::{Canvas, paints_layer, paints_picture, paints_quad},
    still::{Item, Kind, Rect, changes, items},
};
use gpui::{DevicePixels, GAUSSIAN_REACH, Scene, Size};
use gpui_util::collections::FxHasher;
use objc2::rc::Retained;
use objc2_core_foundation::{CFData, CFRetained, CGPoint, CGRect, CGSize};
use objc2_core_graphics::{
    CGBitmapInfo, CGColorRenderingIntent, CGColorSpace, CGDataProvider, CGImage, CGImageAlphaInfo,
    CGImageByteOrderInfo,
};
use objc2_quartz_core::{CALayer, CAMetalLayer, CATransaction, kCAFilterNearest};
use std::{
    hash::{Hash as _, Hasher as _},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

/// The window has to have moved this little for this long before Metal rests.
const CALM: Duration = Duration::from_millis(500);
/// How long it draws on after it was asked for too many pictures of what lies under the things that move.
const UNREST: Duration = Duration::from_secs(2);
/// How many of those it takes within `UNREST`. A page that has just come up starts one text after the other.
const PICTURES: usize = 24;
/// Without a frame of Metal's for this long, what only such frames need is given back.
const IDLE: Duration = Duration::from_secs(2);
/// A frame of Metal's is on the screen after this long, whether the system said so or not.
const ARRIVAL: Duration = Duration::from_millis(100);
/// The most pixels all the patches have together, and how many there are.
const AREA: i64 = 1_600_000;
const PATCHES: usize = 48;
/// Things that move this near to each other share a patch, and a patch starts and ends on such a step, so that one
/// around a text does not grow with every other text.
const STEP: i32 = 32;

/// A part of the window and what is on it.
struct Region {
    rect: Rect,
    /// Where it differs from the last frame of Metal's.
    moved: Vec<Rect>,
    /// What touches it, in order: first what only Metal can draw and what lies under that, then what rests, then what
    /// moves.
    items: Vec<usize>,
    floor: usize,
    rest: usize,
    /// Everything the look of the floor depends on.
    reads: Vec<usize>,
    floor_hash: u64,
    rest_hash: u64,
    top_hash: u64,
}

#[derive(Default)]
struct Contents {
    items: Vec<Item>,
    /// The panes of glass among them, each as large as what it reads.
    glass: Vec<Item>,
}

impl Contents {
    fn new(scene: &Scene, atlas: &MetalAtlas) -> Self {
        let items = atlas.with_stamps(|stamp| items(scene, stamp));
        let glass = items
            .iter()
            .filter(|item| item.kind == Kind::Backdrop)
            .map(|item| Item {
                rect: reach(scene, item),
                ..*item
            })
            .collect();
        Self { items, glass }
    }

    /// Whether a pane of glass drawn after `item` shows it, blurred.
    fn is_under_glass(&self, item: &Item) -> bool {
        self.glass
            .iter()
            .any(|glass| item.comes_before(glass) && item.rect.meets(glass.rect))
    }
}

struct Patch {
    rect: Rect,
    floor_hash: u64,
    /// What Metal drew of the floor.
    floor: Option<Canvas>,
    rest_hash: u64,
    /// The floor with what rests on it.
    rest: Canvas,
    top_hash: u64,
    layer: Retained<CALayer>,
}

#[derive(Default)]
pub(crate) struct Patches {
    /// What the last frame Metal drew holds.
    then: Contents,
    size: Size<DevicePixels>,
    /// What the scene being drawn holds, for when Metal has to draw it after all.
    now: Contents,
    /// Since when the window has moved only a little.
    calm: Option<Instant>,
    /// No patches before this.
    unrest: Option<Instant>,
    /// Whether nothing shows through the window.
    pub(crate) opaque: bool,
    /// Whether the next frame has to be one of Metal's if nothing changed.
    pub(crate) insisted: bool,
    /// When Metal was asked for pictures.
    pictures: Vec<Instant>,
    /// When Metal last drew anything.
    pub(crate) drew: Option<Instant>,
    shown: Vec<Patch>,
    /// Since when a frame of Metal's is on its way to the screen that has what the patches show, and whether it got
    /// there.
    leaving: Option<(Instant, Arc<AtomicBool>)>,
    colors: Option<Retained<CGColorSpace>>,
}

/// Draws a scene with Metal where nobody sees it, and gives back these parts of the frame.
pub(crate) trait Camera {
    fn picture(&mut self, scene: &Scene, parts: &[Rect]) -> Option<Vec<Canvas>>;
}

fn hash<'a>(items: impl Iterator<Item = &'a Item>) -> u64 {
    let mut hasher = FxHasher::default();
    for item in items {
        item.hash.hash(&mut hasher);
    }
    // Never the same as that of nothing at all.
    hasher.finish() | 1
}

/// How far around itself the picture a backdrop blurs reaches.
fn reach(scene: &Scene, item: &Item) -> Rect {
    let backdrop = &scene.backdrops[item.index as usize];
    let by = (backdrop.blur * GAUSSIAN_REACH + backdrop.lens_amount).ceil() as i32 + 1;
    item.rect.grown(by)
}

fn paints(scene: &Scene, item: &Item) -> bool {
    let index = item.index as usize;
    let itself = match item.kind {
        Kind::Quad => paints_quad(&scene.quads[index]),
        Kind::Underline => !scene.underlines[index].wavy.as_bool(),
        Kind::Mono => true,
        Kind::Poly => paints_picture(&scene.polychrome_sprites[index]),
        _ => false,
    };
    let mut layer = item.layer.map(|layer| layer as usize);
    while let Some(index) = layer {
        if !paints_layer(&scene.effects[index]) {
            return false;
        }
        layer = scene.effects[index].parent;
    }
    itself
}

/// The layer an item is in that no other layer holds.
fn outermost(scene: &Scene, item: &Item) -> Option<usize> {
    let mut layer = item.layer? as usize;
    while let Some(parent) = scene.effects[layer].parent {
        layer = parent;
    }
    Some(layer)
}

/// Joins what lies near each other, until nothing does.
fn joined(rects: impl Iterator<Item = Rect>, frame: Rect) -> Option<Vec<Rect>> {
    let mut all: Vec<Rect> = Vec::new();
    for rect in rects {
        let mut rect = rect.stepped(STEP).cut(frame);
        if rect.is_empty() {
            continue;
        }
        while let Some(near) = all.iter().position(|other| other.meets(rect)) {
            rect = rect.join(all.swap_remove(near));
        }
        all.push(rect);
        if all.len() > PATCHES {
            return None;
        }
    }
    (all.iter().map(|rect| rect.area()).sum::<i64>() <= AREA).then_some(all)
}

/// The parts of the window that differ from `then`, or are patched already, and what is on each. None if the CPU
/// cannot paint what moves there.
fn plan(
    scene: &Scene,
    contents: &Contents,
    then: &Contents,
    shown: &[Patch],
    frame: Rect,
) -> Option<Vec<Region>> {
    let now = &contents.items;
    let (new, gone) = changes(&then.items, now, |item| match item.kind {
        Kind::Backdrop => reach(scene, item),
        _ => item.rect,
    });
    let left = gone.iter().map(|item| item.rect);
    let moved: Vec<Rect> = new
        .iter()
        .map(|index| now[*index].rect)
        .chain(left)
        .collect();
    let patched = shown.iter().map(|patch| patch.rect);
    let rects = joined(moved.iter().copied().chain(patched), frame)?;
    if new
        .iter()
        .any(|index| contents.is_under_glass(&now[*index]))
        || gone.iter().any(|item| then.is_under_glass(item))
    {
        return None;
    }
    let new: gpui_util::collections::FxHashSet<usize> = new.into_iter().collect();
    rects
        .into_iter()
        .map(|rect| {
            let moved = moved.iter().filter(|moved| moved.meets(rect));
            region(scene, now, &new, rect, moved.copied().collect())
        })
        .collect()
}

fn region(
    scene: &Scene,
    now: &[Item],
    new: &gpui_util::collections::FxHashSet<usize>,
    rect: Rect,
    moved: Vec<Rect>,
) -> Option<Region> {
    let items: Vec<usize> = (0..now.len())
        .filter(|index| now[*index].rect.meets(rect))
        .collect();
    let floor = items
        .iter()
        .rposition(|index| !paints(scene, &now[*index]))
        .map_or(0, |last| {
            // A layer is drawn whole, by one of the two.
            let end = outermost(scene, &now[items[last]]).map(|layer| scene.effects[layer].end);
            let after = items[last + 1..]
                .iter()
                .position(|index| end.is_none_or(|end| now[*index].order >= end));
            after.map_or(items.len(), |after| last + 1 + after)
        });
    let first = items.iter().position(|index| new.contains(index));
    let rest = match first {
        Some(first) if first < floor => return None,
        Some(first) => {
            let layer = outermost(scene, &now[items[first]]);
            let start = layer.and_then(|layer| {
                let start = scene.effects[layer].start;
                items[floor..first]
                    .iter()
                    .position(|index| now[*index].order >= start)
            });
            start.map_or(first, |start| floor + start)
        }
        None => items.len(),
    };
    let reads = reads(scene, now, &items[..floor], rect);
    Some(Region {
        rect,
        moved,
        floor_hash: if floor == 0 {
            0
        } else {
            hash(reads.iter().map(|index| &now[*index]))
        },
        rest_hash: hash(items[floor..rest].iter().map(|index| &now[*index])),
        top_hash: hash(items[rest..].iter().map(|index| &now[*index])),
        items,
        floor,
        rest,
        reads,
    })
}

/// `floor` and whatever the glass in it shows from around the region.
fn reads(scene: &Scene, now: &[Item], floor: &[usize], rect: Rect) -> Vec<usize> {
    let Some(last) = floor.last() else {
        return Vec::new();
    };
    let mut areas = vec![rect];
    let mut reads = Vec::new();
    for index in (0..=*last).rev() {
        let item = &now[index];
        if !areas.iter().any(|area| area.meets(item.rect)) {
            continue;
        }
        reads.push(index);
        if item.kind == Kind::Backdrop {
            areas.push(reach(scene, item));
        }
    }
    reads.reverse();
    reads
}

/// The scene with only these of its things.
fn only(scene: &Scene, now: &[Item], keep: impl Iterator<Item = usize>) -> Scene {
    let mut part = Scene::default();
    part.effects.clone_from(&scene.effects);
    part.overscan = scene.overscan;
    part.coarse_backdrops = scene.coarse_backdrops;
    for item in keep.map(|index| &now[index]) {
        let index = item.index as usize;
        match item.kind {
            Kind::Shadow => part.shadows.push(scene.shadows[index]),
            Kind::Backdrop => part.backdrops.push(scene.backdrops[index]),
            Kind::Quad => part.quads.push(scene.quads[index]),
            Kind::Shader => part.shaders.push(scene.shaders[index]),
            Kind::Path => part.paths.push(scene.paths[index].clone()),
            Kind::Underline => part.underlines.push(scene.underlines[index]),
            Kind::Mono => part
                .monochrome_sprites
                .push(scene.monochrome_sprites[index]),
            Kind::Subpixel => part.subpixel_sprites.push(scene.subpixel_sprites[index]),
            Kind::Poly => part
                .polychrome_sprites
                .push(scene.polychrome_sprites[index]),
            Kind::Surface => part.surfaces.push(scene.surfaces[index].clone()),
            Kind::Native => {}
        }
    }
    part
}

/// Pictures of the floors of `regions`, in as few frames as they can be drawn in: one, unless something in the floor
/// of one lies over another.
fn floors(
    scene: &Scene,
    now: &[Item],
    regions: &[&Region],
    camera: &mut impl Camera,
) -> Option<Vec<Canvas>> {
    let mut all: Vec<Option<Canvas>> = regions.iter().map(|_| None).collect();
    while let Some(first) = all.iter().position(Option::is_none) {
        let mut keep: std::collections::BTreeSet<usize> =
            regions[first].reads.iter().copied().collect();
        let mut together = vec![first];
        for other in first + 1..regions.len() {
            if all[other].is_some() {
                continue;
            }
            let spoils = |keep: &std::collections::BTreeSet<usize>, region: &Region| {
                region.items[region.floor..]
                    .iter()
                    .any(|index| keep.contains(index))
            };
            let theirs: std::collections::BTreeSet<usize> =
                regions[other].reads.iter().copied().collect();
            if spoils(&keep, regions[other])
                || together.iter().any(|one| spoils(&theirs, regions[*one]))
            {
                continue;
            }
            keep.extend(theirs);
            together.push(other);
        }
        let parts: Vec<Rect> = together.iter().map(|index| regions[*index].rect).collect();
        let pictures = camera.picture(&only(scene, now, keep.into_iter()), &parts)?;
        for (index, picture) in together.into_iter().zip(pictures) {
            all[index] = Some(picture);
        }
    }
    all.into_iter().collect()
}

impl Patches {
    /// The colors the layer's numbers stand for, which are the screen's own.
    pub(crate) fn set_colors(&mut self, colors: Option<Retained<CGColorSpace>>) {
        if self.colors != colors {
            self.colors = colors;
            self.forget();
        }
    }

    /// Has Metal draw the next frame whatever is in it.
    pub(crate) fn forget(&mut self) {
        self.then = Contents::default();
        self.now = Contents::default();
        self.calm = None;
    }

    /// Shows the scene without Metal, if what moves in it is small and the CPU can paint it. False if Metal has to draw
    /// it.
    pub(crate) fn draw(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        layer: &CAMetalLayer,
        atlas: &MetalAtlas,
        camera: &mut impl Camera,
    ) -> bool {
        let insisted = std::mem::take(&mut self.insisted);
        self.now = Contents::new(scene, atlas);
        if let Some((since, there)) = &self.leaving {
            if !there.load(Ordering::Acquire) && since.elapsed() < ARRIVAL {
                return false;
            }
            self.remove();
        }
        if size != self.size || self.then.items.is_empty() || !scene.native_views.is_empty() {
            self.calm = None;
            return false;
        }
        let frame = Rect {
            x0: 0,
            y0: 0,
            x1: size.width.0,
            y1: size.height.0,
        };
        let started = Instant::now();
        let Some(regions) = plan(scene, &self.now, &self.then, &self.shown, frame) else {
            self.calm = None;
            return false;
        };
        if regions.is_empty() {
            return !insisted;
        }
        if self.shown.is_empty() {
            let since = *self.calm.get_or_insert(started);
            let restless = self.unrest.is_some_and(|until| started < until);
            if restless || started.duration_since(since) < CALM {
                return false;
            }
        }
        match self.patch(scene, &regions, layer, atlas, camera, started) {
            Some(()) => true,
            None => {
                self.calm = None;
                false
            }
        }
    }

    fn patch(
        &mut self,
        scene: &Scene,
        regions: &[Region],
        layer: &CAMetalLayer,
        atlas: &MetalAtlas,
        camera: &mut impl Camera,
        started: Instant,
    ) -> Option<()> {
        let mut old: Vec<Option<Patch>> = self.shown.drain(..).map(Some).collect();
        let result = self.paint(scene, regions, layer, atlas, camera, started, &mut old);
        let left = old.into_iter().flatten();
        match result {
            Some(patches) => {
                self.shown = patches;
                at_once(|| left.for_each(|patch| patch.layer.removeFromSuperlayer()));
                Some(())
            }
            None => {
                // They go with the frame that takes their place.
                self.shown.extend(left);
                None
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one step of `draw`, which holds them all"
    )]
    fn paint(
        &mut self,
        scene: &Scene,
        regions: &[Region],
        layer: &CAMetalLayer,
        atlas: &MetalAtlas,
        camera: &mut impl Camera,
        started: Instant,
        old: &mut [Option<Patch>],
    ) -> Option<Vec<Patch>> {
        let now = &self.now.items;
        let known: Vec<Option<usize>> = regions
            .iter()
            .map(|region| {
                old.iter().position(|patch| {
                    patch
                        .as_ref()
                        .is_some_and(|patch| patch.rect == region.rect)
                })
            })
            .collect();
        let of = |old: &[Option<Patch>], at: Option<usize>| {
            at.and_then(|at| old[at].as_ref().map(|patch| patch.floor_hash))
        };
        let missing: Vec<usize> = (0..regions.len())
            .filter(|index| {
                regions[*index].floor > 0
                    && of(old, known[*index]) != Some(regions[*index].floor_hash)
            })
            .collect();
        let mut pictures = Vec::new();
        if !missing.is_empty() {
            self.pictures
                .retain(|at| started.duration_since(*at) < UNREST);
            if self.pictures.len() >= PICTURES {
                self.unrest = Some(started + UNREST);
                return None;
            }
            self.pictures.push(started);
            self.drew = Some(started);
            let wanted: Vec<&Region> = missing.iter().map(|index| &regions[*index]).collect();
            pictures = floors(scene, now, &wanted, camera)?;
        }
        let mut pictures = missing.into_iter().zip(pictures).peekable();
        // Everything is painted before anything is shown: a texture that is gone leaves it to Metal.
        let mut painted: Vec<(
            Option<usize>,
            Option<Canvas>,
            Option<Canvas>,
            Option<Canvas>,
        )> = Vec::new();
        for (index, region) in regions.iter().enumerate() {
            let patch = known[index].and_then(|at| old[at].as_ref());
            let floor = pictures
                .next_if(|(missing, _)| *missing == index)
                .map(|(_, picture)| picture);
            let fresh = floor.is_some()
                || patch.is_none_or(|patch| {
                    patch.floor_hash != region.floor_hash || patch.rest_hash != region.rest_hash
                });
            let items = |range: std::ops::Range<usize>| {
                region.items[range].iter().map(|index| &now[*index])
            };
            let rest = match fresh {
                true => {
                    let under = floor.as_ref().or_else(|| {
                        patch
                            .and_then(|patch| patch.floor.as_ref())
                            .filter(|_| region.floor > 0)
                    });
                    // As the frame is cleared.
                    let clear = [0, 0, 0, if self.opaque { 255 } else { 0 }];
                    let mut rest = under
                        .cloned()
                        .unwrap_or_else(|| Canvas::new(region.rect, clear));
                    rest.items(items(region.floor..region.rest), scene, atlas)?;
                    Some(rest)
                }
                false => None,
            };
            let top = match fresh || patch.is_none_or(|patch| patch.top_hash != region.top_hash) {
                true => {
                    let mut top = rest
                        .clone()
                        .or_else(|| patch.map(|patch| patch.rest.clone()))?;
                    top.items(items(region.rest..region.items.len()), scene, atlas)?;
                    if !self.opaque {
                        show_through(&mut top, &region.moved)?;
                    }
                    Some(top)
                }
                false => None,
            };
            painted.push((known[index], floor, rest, top));
        }
        let scale = layer.contentsScale();
        let height = layer.bounds().size.height;
        let flipped = layer.contentsAreFlipped();
        let mut patches = Vec::with_capacity(regions.len());
        at_once(|| {
            for (region, (at, floor, rest, top)) in regions.iter().zip(painted) {
                let kept = at.and_then(|at| old[at].take());
                let is_new = kept.is_none();
                let Some(mut patch) = kept.or_else(|| {
                    Some(Patch {
                        rect: region.rect,
                        floor_hash: 0,
                        floor: None,
                        rest_hash: 0,
                        rest: rest.clone()?,
                        top_hash: 0,
                        layer: CALayer::new(),
                    })
                }) else {
                    continue;
                };
                if let Some(top) = &top
                    && let Some(image) = image(top, self.opaque, self.colors.as_deref())
                {
                    // SAFETY: a CGImage is one of the things a layer takes for its contents.
                    unsafe { patch.layer.setContents(Some(image.as_ref())) };
                }
                if is_new {
                    let Rect { x0, y0, .. } = region.rect;
                    let at = |pixels: i32| f64::from(pixels) / scale;
                    let (wide, high) = (at(region.rect.width()), at(region.rect.height()));
                    let y = if flipped {
                        at(y0)
                    } else {
                        height - at(y0) - high
                    };
                    patch.layer.setFrame(CGRect::new(
                        CGPoint::new(at(x0), y),
                        CGSize::new(wide, high),
                    ));
                    patch.layer.setContentsScale(scale);
                    patch.layer.setOpaque(self.opaque);
                    // SAFETY: a constant of the system's.
                    patch
                        .layer
                        .setMagnificationFilter(unsafe { kCAFilterNearest });
                    layer.insertSublayer_atIndex(&patch.layer, 0);
                }
                if floor.is_some() || region.floor == 0 {
                    patch.floor = floor;
                }
                if let Some(rest) = rest {
                    patch.rest = rest;
                }
                patch.floor_hash = region.floor_hash;
                patch.rest_hash = region.rest_hash;
                patch.top_hash = region.top_hash;
                patches.push(patch);
            }
        });
        Some(patches)
    }

    /// Whether what only Metal's frames need can go.
    pub(crate) fn is_idle(&self) -> bool {
        self.drew.is_none_or(|at| at.elapsed() >= IDLE)
    }

    /// Metal drew the scene `draw` was last given, for a frame of this size. Gives back which parts of it have patches
    /// on them, which now have to [`leave`](Self::leave).
    pub(crate) fn drawn(&mut self, size: Size<DevicePixels>) -> Vec<Rect> {
        self.drew = Some(Instant::now());
        if size != self.size {
            self.remove();
        }
        self.size = size;
        std::mem::swap(&mut self.then, &mut self.now);
        self.shown.iter().map(|patch| patch.rect).collect()
    }

    /// Shows these pictures of the new frame until one of Metal's is on the screen: the first after the patches, for
    /// which this gives back what to set once it is. Those drawn meanwhile only bring other pictures.
    pub(crate) fn leave(&mut self, pictures: Option<Vec<Canvas>>) -> Option<Arc<AtomicBool>> {
        let Some(pictures) = pictures else {
            self.remove();
            return None;
        };
        at_once(|| {
            for (patch, mut picture) in self.shown.iter().zip(pictures) {
                if !self.opaque {
                    let soft = |pixel: &&mut [u8; 4]| pixel[3] != 255;
                    let pixels = picture.pixels.as_chunks_mut::<4>().0;
                    pixels
                        .iter_mut()
                        .filter(soft)
                        .for_each(|pixel| pixel.fill(0));
                }
                if let Some(image) = image(&picture, self.opaque, self.colors.as_deref()) {
                    // SAFETY: a CGImage is one of the things a layer takes for its contents.
                    unsafe { patch.layer.setContents(Some(image.as_ref())) };
                }
            }
        });
        if self.leaving.is_some() {
            return None;
        }
        let there = Arc::<AtomicBool>::default();
        self.leaving = Some((Instant::now(), there.clone()));
        Some(there)
    }

    fn remove(&mut self) {
        self.leaving = None;
        let shown = &mut self.shown;
        at_once(|| {
            shown
                .drain(..)
                .for_each(|patch| patch.layer.removeFromSuperlayer());
        });
    }
}

/// `change` without the quarter of a second Core Animation would take over it.
fn at_once(change: impl FnOnce()) {
    CATransaction::begin();
    CATransaction::setDisableActions(true);
    change();
    CATransaction::commit();
}

/// A patch lies over the last frame of Metal's. Where the window itself is see-through it has to leave that frame alone,
/// which is right wherever nothing moved. Where something did, at more than the few pixels of a rounded corner, it
/// cannot be done, and the answer is None.
fn show_through(canvas: &mut Canvas, moved: &[Rect]) -> Option<()> {
    const CORNER: usize = 64;
    let rect = canvas.rect;
    let mut soft = 0;
    for (index, pixel) in canvas.pixels.chunks_exact_mut(4).enumerate() {
        if pixel[3] == 255 {
            continue;
        }
        let (x, y) = (index as i32 % rect.width(), index as i32 / rect.width());
        let (x, y) = (x + rect.x0, y + rect.y0);
        let at = Rect {
            x0: x,
            y0: y,
            x1: x + 1,
            y1: y + 1,
        };
        if moved.iter().any(|moved| moved.meets(at)) {
            soft += 1;
        } else {
            pixel.fill(0);
        }
    }
    (soft <= CORNER).then_some(())
}

fn image(
    canvas: &Canvas,
    opaque: bool,
    colors: Option<&CGColorSpace>,
) -> Option<CFRetained<CGImage>> {
    let (width, height) = (canvas.rect.width() as usize, canvas.rect.height() as usize);
    let own;
    let colors = match colors {
        Some(colors) => colors,
        None => {
            own = CGColorSpace::new_device_rgb()?;
            &own
        }
    };
    let data = CFData::from_bytes(&canvas.pixels);
    let source = CGDataProvider::with_cf_data(Some(&data))?;
    let layout = CGBitmapInfo(
        CGImageByteOrderInfo::Order32Little.0
            | if opaque {
                CGImageAlphaInfo::NoneSkipFirst.0
            } else {
                CGImageAlphaInfo::PremultipliedFirst.0
            },
    );
    // SAFETY: the source holds `height` rows of `width` pixels of four bytes, and no decode array is given.
    unsafe {
        CGImage::new(
            width,
            height,
            8,
            32,
            width * 4,
            Some(colors),
            layout,
            Some(&source),
            std::ptr::null(),
            false,
            CGColorRenderingIntent::RenderingIntentDefault,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal_renderer::MetalRenderer;
    use gpui::{
        AtlasKey, AtlasTile, Backdrop, Background, BorderStyle, Bounds, ContentMask, Corners,
        Edges, Filter, Hsla, ImageId, MonochromeSprite, PlatformAtlas, Point, PolychromeSprite,
        Quad, RenderImageParams, RenderSvgParams, ScaledPixels, TransformationMatrix, Underline,
        hsla, linear_color_stop, linear_gradient, point, size,
    };
    use objc2::Message as _;
    use std::borrow::Cow;

    const FRAME: (i32, i32) = (192, 160);

    fn at(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(width), ScaledPixels(height)),
        }
    }

    fn frame() -> Bounds<ScaledPixels> {
        at(0., 0., FRAME.0 as f32, FRAME.1 as f32)
    }

    fn whole() -> Rect {
        Rect::around(frame())
    }

    fn quad(bounds: Bounds<ScaledPixels>, background: impl Into<Background>) -> Quad {
        Quad {
            bounds,
            content_mask: ContentMask { bounds: frame() },
            background: background.into(),
            ..Default::default()
        }
    }

    fn round(radius: f32) -> Corners<ScaledPixels> {
        Corners::all(ScaledPixels(radius))
    }

    /// A shape of 12 by 16 pixels with soft edges.
    fn shape(atlas: &MetalAtlas) -> AtlasTile {
        let (width, height) = (12, 16);
        let bytes: Vec<u8> = (0..width * height)
            .map(|index| ((index % width) * 21 + (index / width) * 3) as u8)
            .collect();
        let key = AtlasKey::Svg(RenderSvgParams {
            path: "shape".into(),
            size: size(DevicePixels(width), DevicePixels(height)),
        });
        let size = size(DevicePixels(width), DevicePixels(height));
        atlas
            .get_or_insert_with(key, &mut || Ok(Some((size, Cow::Borrowed(&bytes)))))
            .unwrap()
            .unwrap()
    }

    /// A picture of 20 by 20 pixels, partly see-through.
    fn picture(atlas: &MetalAtlas) -> AtlasTile {
        let side = 20;
        let bytes: Vec<u8> = (0..side * side)
            .flat_map(|index| {
                let (x, y) = (index % side, index / side);
                [x * 12, y * 12, 255 - x * 6 - y * 6, 120 + x * 6].map(|part| part as u8)
            })
            .collect();
        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(usize::MAX),
            frame_index: 0,
        });
        let size = size(DevicePixels(side), DevicePixels(side));
        atlas
            .get_or_insert_with(key, &mut || Ok(Some((size, Cow::Borrowed(&bytes)))))
            .unwrap()
            .unwrap()
    }

    fn glyph(tile: AtlasTile, x: f32, y: f32, color: Hsla) -> MonochromeSprite {
        MonochromeSprite {
            order: 0,
            animation: Default::default(),
            tile,
            bounds: at(x, y, 12., 16.),
            content_mask: ContentMask { bounds: frame() },
            color,
            transformation: TransformationMatrix::unit(),
        }
    }

    fn renderer() -> (MetalRenderer, Size<DevicePixels>) {
        let mut renderer = MetalRenderer::new(Default::default(), false, false).unwrap();
        let size = size(DevicePixels(FRAME.0), DevicePixels(FRAME.1));
        renderer.update_drawable_size(size);
        (renderer, size)
    }

    fn metal(renderer: &mut MetalRenderer, scene: &Scene, size: Size<DevicePixels>) -> Canvas {
        let mut camera = crate::metal_renderer::Photographer(renderer, size);
        camera.picture(scene, &[whole()]).unwrap().remove(0)
    }

    /// The most any channel of any pixel differs by, and where.
    fn worst(one: &Canvas, other: &Canvas) -> (u8, usize, usize) {
        let differences = one.pixels.iter().zip(&other.pixels).enumerate();
        let (most, index) = differences
            .map(|(index, (one, other))| (one.abs_diff(*other), index))
            .max_by_key(|(difference, _)| *difference)
            .unwrap();
        let pixel = index / 4;
        (most, pixel % FRAME.0 as usize, pixel / FRAME.0 as usize)
    }

    fn filter(opacity: f32) -> Filter {
        Filter {
            opacity,
            ..Default::default()
        }
    }

    #[test]
    fn the_cpu_paints_what_metal_draws() {
        let (mut renderer, size) = renderer();
        let atlas = renderer.sprite_atlas().clone();
        let (shape, picture) = (shape(&atlas), picture(&atlas));
        let ink = hsla(0.6, 0.8, 0.6, 0.9);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(frame(), hsla(0.1, 0.3, 0.2, 1.)));
        let gradient = linear_gradient(
            115.,
            linear_color_stop(hsla(0.9, 0.7, 0.5, 1.), 0.1),
            linear_color_stop(hsla(0.4, 0.6, 0.4, 0.2), 0.8),
        );
        scene.insert_primitive(quad(at(4., 4., 60., 30.), gradient));
        scene.insert_primitive(quad(at(70.5, 5.25, 20.5, 9.5), hsla(0., 1., 0.5, 0.7)));
        scene.insert_primitive(Quad {
            corner_radii: round(9.),
            border_widths: Edges::all(ScaledPixels(2.)),
            border_color: hsla(0.2, 0.9, 0.7, 0.6),
            ..quad(at(98., 4., 40., 26.), ink)
        });
        scene.insert_primitive(Quad {
            corner_radii: Corners {
                top_left: ScaledPixels(12.),
                bottom_right: ScaledPixels(5.),
                ..round(0.)
            },
            border_widths: Edges {
                top: ScaledPixels(4.),
                left: ScaledPixels(1.),
                ..Default::default()
            },
            border_color: hsla(0.5, 0.9, 0.7, 1.),
            ..quad(at(144., 4., 40., 26.), ink)
        });
        // Thinner than its radius, as a line that has only begun.
        scene.insert_primitive(Quad {
            corner_radii: round(1.5),
            ..quad(at(4., 38., 3., 4.), ink)
        });
        scene.insert_primitive(Underline {
            order: 0,
            pad: 0,
            bounds: at(10., 40., 60., 2.),
            content_mask: ContentMask {
                bounds: at(0., 0., 50.5, 160.),
            },
            color: ink,
            thickness: ScaledPixels(2.),
            wavy: false.into(),
        });
        scene.insert_primitive(glyph(shape, 8., 48., ink));
        scene.insert_primitive(MonochromeSprite {
            content_mask: ContentMask {
                bounds: at(0., 0., 30., 60.),
            },
            ..glyph(shape, 24., 48., ink)
        });
        let middle = point(ScaledPixels(56.), ScaledPixels(60.));
        scene.insert_primitive(MonochromeSprite {
            transformation: TransformationMatrix::unit()
                .translate(middle)
                .rotate(gpui::radians(0.6))
                .scale(gpui::size(1.4, 1.4))
                .translate(point(-middle.x, -middle.y)),
            ..glyph(shape, 50., 52., ink)
        });
        scene.insert_primitive(PolychromeSprite {
            order: 0,
            pad: 0,
            tile: picture,
            grayscale: false.into(),
            opacity: 0.8,
            bounds: at(80., 40., 46., 46.),
            content_mask: ContentMask { bounds: frame() },
            corner_radii: round(10.),
        });
        scene.insert_primitive(PolychromeSprite {
            order: 0,
            pad: 0,
            tile: picture,
            grayscale: false.into(),
            opacity: 1.,
            bounds: at(140., 50., 20., 20.),
            content_mask: ContentMask { bounds: frame() },
            corner_radii: round(4.),
        });
        // Two that overlap fade as one.
        scene.push_filter(
            at(0., 90., 90., 40.),
            Point::default(),
            frame(),
            filter(0.5),
        );
        scene.insert_primitive(quad(at(6., 94., 30., 20.), ink));
        scene.insert_primitive(glyph(shape, 30., 96., hsla(0., 0., 1., 1.)));
        scene.pop_filter();
        let edges = Filter {
            fade_left: 14.,
            fade_bottom: 10.,
            clip: at(100., 92., 80., 50.),
            corners: round(12.),
            ..filter(0.9)
        };
        scene.push_filter(at(100., 92., 80., 50.), Point::default(), frame(), edges);
        scene.insert_primitive(quad(at(96., 90., 90., 60.), hsla(0.3, 0.6, 0.5, 1.)));
        scene.push_filter(
            at(110., 96., 40., 30.),
            Point::default(),
            frame(),
            filter(0.4),
        );
        scene.insert_primitive(quad(at(112., 98., 30., 20.), ink));
        scene.pop_filter();
        scene.insert_primitive(glyph(shape, 150., 110., hsla(0., 0., 0., 1.)));
        scene.pop_filter();
        scene.finish();

        let want = metal(&mut renderer, &scene, size);
        let contents = Contents::new(&scene, &atlas);
        assert!(contents.items.iter().all(|item| paints(&scene, item)));
        let mut got = Canvas::new(whole(), [0, 0, 0, 255]);
        got.items(contents.items.iter(), &scene, &atlas).unwrap();
        let (most, x, y) = worst(&got, &want);
        assert!(most <= 2, "off by {most} at {x}, {y}");
    }

    /// A panel, a pane of glass on it, and a text that has moved this far over the glass, with another in a layer that
    /// fades. `below` puts the text under the glass instead.
    fn page(tile: AtlasTile, moved: f32, below: bool) -> Scene {
        let mut scene = Scene::default();
        scene.insert_primitive(quad(frame(), hsla(0.1, 0.3, 0.2, 1.)));
        scene.insert_primitive(quad(at(20., 30., 60., 60.), hsla(0.5, 0.9, 0.5, 1.)));
        let text = |x: f32| glyph(tile, x, 60., hsla(0., 0., 1., 1.));
        if below {
            scene.insert_primitive(text(40. + moved));
        }
        scene.insert_primitive(Backdrop {
            blur: 4.,
            opacity: 1.,
            bounds: at(10., 50., 150., 40.),
            content_mask: ContentMask { bounds: frame() },
            corner_radii: round(16.),
            ..Default::default()
        });
        if !below {
            scene.insert_primitive(text(40. + moved));
        }
        scene.push_filter(
            at(100., 100., 60., 40.),
            Point::default(),
            frame(),
            filter(0.5),
        );
        scene.insert_primitive(quad(at(104., 104., 50., 30.), hsla(0.8, 0.9, 0.5, 1.)));
        scene.insert_primitive(glyph(tile, 110. + moved, 110., hsla(0., 0., 1., 1.)));
        scene.pop_filter();
        scene.finish();
        scene
    }

    #[test]
    fn what_moves_is_laid_over_what_metal_drew_before() {
        let (mut renderer, size) = renderer();
        let atlas = renderer.sprite_atlas().clone();
        let tile = shape(&atlas);
        let layer = renderer.layer().unwrap().retain();
        let mut patches = Patches {
            opaque: true,
            ..Default::default()
        };
        let first = page(tile, 0., false);
        let mut camera = crate::metal_renderer::Photographer(&mut renderer, size);
        assert!(!patches.draw(&first, size, &layer, &atlas, &mut camera));
        assert!(patches.drawn(size).is_empty());
        let shown = metal(&mut renderer, &first, size);
        let mut pictures = Vec::new();
        for step in 1..=12 {
            let scene = page(tile, step as f32 * 2., false);
            let mut camera = crate::metal_renderer::Photographer(&mut renderer, size);
            if step == 1 {
                // Nobody knows yet whether it stays this calm.
                assert!(!patches.draw(&scene, size, &layer, &atlas, &mut camera));
                patches.calm = patches.calm.map(|since| since - CALM);
            }
            assert!(patches.draw(&scene, size, &layer, &atlas, &mut camera));
            pictures.push(patches.pictures.len());
            assert!(!patches.shown.is_empty());
            let want = metal(&mut renderer, &scene, size);
            let mut got = shown.clone();
            for region in
                plan(&scene, &patches.now, &patches.then, &patches.shown, whole()).unwrap()
            {
                let patch = patches.shown.iter().find(|patch| patch.rect == region.rect);
                let mut top = patch.unwrap().rest.clone();
                let moving = region.items[region.rest..].iter();
                let moving = moving.map(|index| &patches.now.items[*index]);
                top.items(moving, &scene, &atlas).unwrap();
                for y in top.rect.y0..top.rect.y1 {
                    let width = top.rect.width() as usize * 4;
                    let from = (y - top.rect.y0) as usize * width;
                    let to = (y * FRAME.0 + top.rect.x0) as usize * 4;
                    got.pixels[to..to + width].copy_from_slice(&top.pixels[from..from + width]);
                }
            }
            let (most, x, y) = worst(&got, &want);
            assert!(most <= 2, "step {step}: off by {most} at {x}, {y}");
        }
        // The glass was drawn once, and again when the patch over it had to grow.
        assert!(pictures[11] <= 2, "{pictures:?}");
        // Back where it was, the frame of Metal's is right again.
        let mut camera = crate::metal_renderer::Photographer(&mut renderer, size);
        assert!(patches.draw(&first, size, &layer, &atlas, &mut camera));

        // Another page: the patches stay until the first frame of it is on the screen, whatever is drawn meanwhile.
        let mut there = None;
        for step in 0..3 {
            let other = page(tile, step as f32, true);
            let mut camera = crate::metal_renderer::Photographer(&mut renderer, size);
            assert!(!patches.draw(&other, size, &layer, &atlas, &mut camera));
            let parts = patches.drawn(size);
            assert!(!parts.is_empty());
            let mut camera = crate::metal_renderer::Photographer(&mut renderer, size);
            let pictures = camera.picture(&other, &parts);
            there = there.or(patches.leave(pictures));
        }
        there.unwrap().store(true, Ordering::Release);
        let other = page(tile, 3., true);
        let mut camera = crate::metal_renderer::Photographer(&mut renderer, size);
        assert!(!patches.draw(&other, size, &layer, &atlas, &mut camera));
        assert!(patches.drawn(size).is_empty());
    }

    #[test]
    fn metal_draws_what_moves_under_glass() {
        let (renderer, _) = renderer();
        let tile = shape(renderer.sprite_atlas());
        let regions = |below: bool| {
            let (then, now) = (page(tile, 0., below), page(tile, 4., below));
            let contents = Contents::new(&now, renderer.sprite_atlas());
            plan(
                &now,
                &contents,
                &Contents::new(&then, renderer.sprite_atlas()),
                &[],
                whole(),
            )
            .map(|regions| (regions, contents))
        };
        assert!(regions(true).is_none());
        let (regions, contents) = regions(false).unwrap();
        // The glass and what it shows are Metal's, and a layer that holds something that moves is painted whole.
        for region in &regions {
            let over_glass = region.items[..region.floor]
                .iter()
                .any(|index| contents.items[*index].kind == Kind::Backdrop);
            let fading = region.items[region.rest..]
                .iter()
                .filter(|index| contents.items[**index].layer.is_some())
                .count();
            assert!(over_glass || fading == 2 || region.items.is_empty());
        }
        assert!(regions.iter().any(|region| region.floor > 0));
    }

    #[test]
    fn the_next_picture_of_a_film_differs_from_the_last_in_the_same_tile() {
        let (renderer, _) = renderer();
        let atlas = renderer.sprite_atlas();
        let side = 600;
        let film = |image: usize, shade: u8| {
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(usize::MAX - 1 - image),
                frame_index: 0,
            });
            let bytes = vec![shade; (side * side * 4) as usize];
            let size = size(DevicePixels(side), DevicePixels(side));
            let mut build = || Ok(Some((size, Cow::Borrowed(&bytes[..]))));
            let tile = atlas.get_or_insert_with(key.clone(), &mut build).unwrap();
            let mut scene = Scene::default();
            scene.insert_primitive(PolychromeSprite {
                order: 0,
                pad: 0,
                tile: tile.unwrap(),
                grayscale: false.into(),
                opacity: 1.,
                bounds: at(0., 0., side as f32, side as f32),
                content_mask: ContentMask { bounds: frame() },
                corner_radii: round(0.),
            });
            scene.finish();
            let contents = Contents::new(&scene, atlas);
            assert!(paints(&scene, &contents.items[0]));
            atlas.remove(&key);
            (tile.unwrap(), contents.items[0].hash)
        };
        let (first, second) = (film(0, 10), film(1, 20));
        assert_eq!(first.0, second.0);
        assert_ne!(first.1, second.1);
    }

    #[test]
    fn a_dashed_border_is_left_to_metal() {
        let mut scene = Scene::default();
        scene.insert_primitive(Quad {
            border_widths: Edges::all(ScaledPixels(1.)),
            border_style: BorderStyle::Dashed,
            ..quad(at(4., 4., 40., 20.), hsla(0., 0., 1., 1.))
        });
        scene.finish();
        let contents = Contents::new(&scene, renderer().0.sprite_atlas());
        assert!(!paints(&scene, &contents.items[0]));
    }

    #[test]
    fn a_see_through_window_keeps_what_did_not_move() {
        let rect = Rect {
            x0: 0,
            y0: 0,
            x1: 16,
            y1: 16,
        };
        let moved = Rect { x1: 8, ..rect };
        let mut canvas = Canvas::new(rect, [9, 9, 9, 255]);
        canvas.pixels[..4].copy_from_slice(&[5, 5, 5, 128]);
        canvas.pixels[15 * 4..16 * 4].copy_from_slice(&[5, 5, 5, 128]);
        show_through(&mut canvas, &[moved]).unwrap();
        assert_eq!(canvas.pixels[..4], [5, 5, 5, 128]);
        assert_eq!(canvas.pixels[15 * 4..16 * 4], [0; 4]);
        assert!(show_through(&mut Canvas::new(rect, [0; 4]), &[moved]).is_none());
    }

    fn placed(tile: AtlasTile, bounds: Bounds<ScaledPixels>, radius: f32) -> PolychromeSprite {
        PolychromeSprite {
            order: 0,
            pad: 0,
            tile,
            grayscale: false.into(),
            opacity: 1.,
            bounds,
            content_mask: ContentMask {
                bounds: at(-9000., -9000., 20000., 20000.),
            },
            corner_radii: round(radius),
        }
    }

    fn off_by(bounds: Bounds<ScaledPixels>, radius: f32) -> (u8, usize, usize) {
        let (mut renderer, size) = renderer();
        let atlas = renderer.sprite_atlas().clone();
        let picture = picture(&atlas);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(frame(), hsla(0.1, 0.3, 0.2, 1.)));
        scene.insert_primitive(placed(picture, bounds, radius));
        scene.finish();
        let want = metal(&mut renderer, &scene, size);
        let contents = Contents::new(&scene, &atlas);
        assert!(contents.items.iter().all(|item| paints(&scene, item)));
        let mut got = Canvas::new(whole(), [0, 0, 0, 255]);
        got.items(contents.items.iter(), &scene, &atlas).unwrap();
        worst(&got, &want)
    }

    #[test]
    fn a_rounded_picture_between_pixels_has_soft_edges() {
        for (side, x, y) in [(46., 80., 40.), (46., 80.4, 40.4), (45.6, 80., 40.)] {
            let (most, ..) = off_by(at(x, y, side, side), 10.);
            assert!(most <= 2, "{side} at {x}, {y} is off by {most}");
        }
    }

    /// Numbers that look random and are the same every time.
    struct Dice(u64);
    impl Dice {
        fn roll(&mut self, sides: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % sides
        }
    }

    #[derive(Clone, Debug)]
    enum Thing {
        Flat {
            x: u8,
            y: u8,
            w: u8,
            h: u8,
            hue: u8,
            clear: bool,
            radius: u8,
        },
        Letter {
            x: u8,
            y: u8,
            hue: u8,
        },
        Cover {
            x: u8,
            y: u8,
            radius: u8,
            half: bool,
        },
        Pane {
            x: u8,
            y: u8,
        },
        Group {
            share: u8,
            fade: bool,
            held: Vec<Thing>,
        },
    }

    fn thing(dice: &mut Dice, inner: bool) -> Thing {
        let place = |dice: &mut Dice, most: u64| (dice.roll(most) * 8) as u8;
        match dice.roll(if inner { 7 } else { 10 }) {
            0..=2 => Thing::Flat {
                x: place(dice, 20),
                y: place(dice, 16),
                w: 16 + place(dice, 6),
                h: 16 + place(dice, 5),
                hue: dice.roll(3) as u8,
                clear: dice.roll(2) == 0,
                radius: (dice.roll(3) * 6) as u8,
            },
            3..=5 => Thing::Letter {
                x: place(dice, 22),
                y: place(dice, 18),
                hue: dice.roll(2) as u8,
            },
            6 => Thing::Cover {
                x: place(dice, 21),
                y: place(dice, 17),
                radius: (dice.roll(2) * 6) as u8,
                half: dice.roll(2) == 0,
            },
            7 => Thing::Pane {
                x: place(dice, 16),
                y: place(dice, 14),
            },
            _ => Thing::Group {
                share: 3 + dice.roll(5) as u8,
                fade: dice.roll(2) == 0,
                held: (0..1 + dice.roll(3)).map(|_| thing(dice, true)).collect(),
            },
        }
    }

    fn put(scene: &mut Scene, thing: &Thing, letter: AtlasTile, cover: AtlasTile) {
        match thing {
            &Thing::Flat {
                x,
                y,
                w,
                h,
                hue,
                clear,
                radius,
            } => scene.insert_primitive(Quad {
                corner_radii: round(radius.into()),
                ..quad(
                    at(x.into(), y.into(), w.into(), h.into()),
                    hsla(f32::from(hue) / 3., 0.8, 0.5, if clear { 0.5 } else { 1. }),
                )
            }),
            &Thing::Letter { x, y, hue } => scene.insert_primitive(glyph(
                letter,
                x.into(),
                y.into(),
                hsla(f32::from(hue) / 2., 1., 0.8, 1.),
            )),
            &Thing::Cover { x, y, radius, half } => scene.insert_primitive(PolychromeSprite {
                opacity: if half { 0.5 } else { 1. },
                content_mask: ContentMask { bounds: frame() },
                ..placed(cover, at(x.into(), y.into(), 20., 20.), radius.into())
            }),
            &Thing::Pane { x, y } => scene.insert_primitive(Backdrop {
                blur: 3.,
                opacity: 1.,
                bounds: at(x.into(), y.into(), 40., 24.),
                content_mask: ContentMask { bounds: frame() },
                corner_radii: round(8.),
                ..Default::default()
            }),
            Thing::Group { share, fade, held } => {
                let area = at(24., 16., 120., 96.);
                let filter = Filter {
                    clip: area,
                    fade_bottom: if *fade { 24. } else { 0. },
                    ..filter(f32::from(*share) / 8.)
                };
                scene.push_filter(area, Point::default(), frame(), filter);
                held.iter().for_each(|one| put(scene, one, letter, cover));
                scene.pop_filter();
            }
        }
    }

    #[test]
    fn random_scenes_look_as_metal_draws_them() {
        let (mut renderer, size) = renderer();
        let atlas = renderer.sprite_atlas().clone();
        let (letter, cover) = (shape(&atlas), picture(&atlas));
        let layer = renderer.layer().unwrap().retain();
        let build = |things: &[Thing]| {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(frame(), hsla(0.1, 0.3, 0.2, 1.)));
            things
                .iter()
                .for_each(|one| put(&mut scene, one, letter, cover));
            scene.finish();
            scene
        };
        let (mut patched, mut left) = (0, 0);
        for seed in 1..=1_000 {
            let mut dice = Dice(0x9e37_79b9_7f4a_7c15 ^ (seed * 0x1234_5677));
            (0..5).for_each(|_| {
                dice.roll(2);
            });
            let mut things: Vec<Thing> = (0..4 + dice.roll(9))
                .map(|_| thing(&mut dice, false))
                .collect();
            let mut patches = Patches {
                opaque: true,
                ..Default::default()
            };
            let first = build(&things);
            let mut camera = crate::metal_renderer::Photographer(&mut renderer, size);
            assert!(!patches.draw(&first, size, &layer, &atlas, &mut camera));
            patches.drawn(size);
            let under = metal(&mut renderer, &first, size);
            for step in 0..5 {
                let before = things.clone();
                let one = dice.roll(things.len() as u64) as usize;
                match dice.roll(6) {
                    0 => {
                        let other = dice.roll(things.len() as u64) as usize;
                        things.swap(one, other);
                    }
                    1 => {
                        let copy = things[one].clone();
                        let to = dice.roll(things.len() as u64 + 1) as usize;
                        things.insert(to, copy);
                    }
                    2 if things.len() > 2 => {
                        things.remove(one);
                    }
                    3 => {
                        let moved = things.remove(one);
                        things.push(moved);
                    }
                    _ => things[one] = thing(&mut dice, false),
                }
                let scene = build(&things);
                patches.calm = Some(Instant::now() - CALM);
                patches.unrest = None;
                patches.pictures.clear();
                let mut camera = crate::metal_renderer::Photographer(&mut renderer, size);
                if !patches.draw(&scene, size, &layer, &atlas, &mut camera) {
                    left += 1;
                    break;
                }
                patched += 1;
                let mut got = under.clone();
                for region in
                    plan(&scene, &patches.now, &patches.then, &patches.shown, whole()).unwrap()
                {
                    let patch = patches
                        .shown
                        .iter()
                        .find(|patch| patch.rect == region.rect)
                        .unwrap();
                    let mut top = patch.rest.clone();
                    let moving = region.items[region.rest..]
                        .iter()
                        .map(|index| &patches.now.items[*index]);
                    top.items(moving, &scene, &atlas).unwrap();
                    for y in top.rect.y0..top.rect.y1 {
                        let width = top.rect.width() as usize * 4;
                        let from = (y - top.rect.y0) as usize * width;
                        let to = (y * FRAME.0 + top.rect.x0) as usize * 4;
                        got.pixels[to..to + width].copy_from_slice(&top.pixels[from..from + width]);
                    }
                }
                let want = metal(&mut renderer, &scene, size);
                let (most, x, y) = worst(&got, &want);
                assert!(
                    most <= 4,
                    "seed {seed} step {step}: off by {most} at {x}, {y}\n  before {before:?}\n  after {things:?}"
                );
            }
        }
        assert!(
            patched > left,
            "{patched} frames patched, {left} left to Metal"
        );
    }

    /// A letter right over a pane, within reach of its blur but not on it, that is drawn after the pane and then before it.
    #[test]
    fn a_letter_beside_glass_that_goes_under_it_is_seen() {
        let (mut renderer, size) = renderer();
        let atlas = renderer.sprite_atlas().clone();
        let letter = shape(&atlas);
        let scene = |under: bool| {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(frame(), hsla(0.1, 0.3, 0.2, 1.)));
            let text = glyph(letter, 72., 24., hsla(0., 0., 1., 1.));
            let pane = Backdrop {
                blur: 3.,
                opacity: 1.,
                bounds: at(48., 40., 40., 24.),
                content_mask: ContentMask { bounds: frame() },
                ..Default::default()
            };
            if under {
                scene.insert_primitive(text);
            }
            scene.insert_primitive(pane);
            if !under {
                scene.insert_primitive(quad(at(64., 20., 24., 20.), hsla(0.5, 1., 0.5, 1.)));
                scene.insert_primitive(text);
            } else {
                scene.insert_primitive(quad(at(100., 100., 8., 8.), hsla(0.5, 1., 0.5, 1.)));
            }
            scene.finish();
            scene
        };
        // The same without the square that keeps the letter over the pane.
        let bare = |under: bool| {
            let mut one = scene(under);
            one.quads.truncate(1);
            one
        };
        let (then, now) = (bare(false), bare(true));
        let differ = worst(
            &metal(&mut renderer, &then, size),
            &metal(&mut renderer, &now, size),
        );
        let (then, contents) = (Contents::new(&then, &atlas), Contents::new(&now, &atlas));
        let regions = plan(&now, &contents, &then, &[], whole());
        assert!(differ.0 > 3);
        assert!(regions.is_none_or(|regions| !regions.is_empty()));
    }
}
