use std::cell::Cell;

use anyhow::{Context as _, Result};
use gpui_util::ResultExt;
use windows::{
    Win32::{
        Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM},
        Graphics::Gdi::*,
        UI::WindowsAndMessaging::*,
    },
    core::{PCWSTR, w},
};

use crate::get_module_handle;

const CLASS_NAME: PCWSTR = w!("GPUI::WindowShadow");
/// How far the shadow reaches, in logical pixels.
const REACH: f32 = 24.;

/// The shadow of a window that rounds its own corners. The system only has one for windows with square corners, so
/// this is a window of its own right under the other, which the mouse passes through.
pub(crate) struct WindowShadow {
    hwnd: HWND,
    /// The size of the window and the radius of its corners the shadow was last drawn for, and the scale.
    drawn: Cell<Option<(SIZE, f32, f32)>>,
}

impl WindowShadow {
    pub(crate) fn new(topmost: bool) -> Result<Self> {
        let module = get_module_handle();
        let class = WNDCLASSW {
            lpfnWndProc: Some(procedure),
            hInstance: module.into(),
            lpszClassName: CLASS_NAME,
            ..Default::default()
        };
        // Fails from the second window on, which finds the class there.
        unsafe { RegisterClassW(&class) };
        let mut style = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
        if topmost {
            style |= WS_EX_TOPMOST;
        }
        let hwnd = unsafe {
            CreateWindowExW(
                style,
                CLASS_NAME,
                PCWSTR::null(),
                WS_POPUP,
                0,
                0,
                0,
                0,
                None,
                None,
                Some(module.into()),
                None,
            )
        }
        .context("creating the shadow of a window")?;
        Ok(Self {
            hwnd,
            drawn: Cell::new(None),
        })
    }

    /// Puts the shadow under `window`, whose corners have `radius` pixels.
    pub(crate) fn follow(&self, window: HWND, radius: f32, scale_factor: f32) {
        let mut rect = RECT::default();
        if unsafe { GetWindowRect(window, &mut rect) }
            .log_err()
            .is_none()
        {
            return;
        }
        let size = SIZE {
            cx: rect.right - rect.left,
            cy: rect.bottom - rect.top,
        };
        let reach = (REACH * scale_factor).round() as i32;
        let wanted = Some((size, radius, scale_factor));
        if self.drawn.get() != wanted {
            self.draw(size, reach, radius, scale_factor).log_err();
            self.drawn.set(wanted);
        }
        unsafe {
            SetWindowPos(
                self.hwnd,
                Some(window),
                rect.left - reach,
                rect.top - reach,
                0,
                0,
                SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_SHOWWINDOW,
            )
        }
        .log_err();
    }

    pub(crate) fn hide(&self) {
        unsafe { ShowWindow(self.hwnd, SW_HIDE) }.ok().ok();
    }

    fn draw(&self, window: SIZE, reach: i32, radius: f32, scale_factor: f32) -> Result<()> {
        let size = SIZE {
            cx: window.cx + 2 * reach,
            cy: window.cy + 2 * reach,
        };
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: size.cx,
                // The first row is the top one.
                biHeight: -size.cy,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        unsafe {
            let mut bits = std::ptr::null_mut();
            let bitmap = CreateDIBSection(None, &info, DIB_RGB_COLORS, &mut bits, None, 0)
                .context("creating the picture of a shadow")?;
            let pixels = std::slice::from_raw_parts_mut(
                bits.cast::<u32>(),
                size.cx as usize * size.cy as usize,
            );
            paint(pixels, size.cx as usize, reach as f32, radius, scale_factor);
            let context = CreateCompatibleDC(None);
            let before = SelectObject(context, bitmap.into());
            let updated = UpdateLayeredWindow(
                self.hwnd,
                None,
                None,
                Some(&size),
                Some(context),
                Some(&POINT::default()),
                COLORREF(0),
                Some(&BLENDFUNCTION {
                    BlendOp: AC_SRC_OVER as u8,
                    BlendFlags: 0,
                    SourceConstantAlpha: 255,
                    AlphaFormat: AC_SRC_ALPHA as u8,
                }),
                ULW_ALPHA,
            );
            SelectObject(context, before);
            let _ = DeleteDC(context);
            let _ = DeleteObject(bitmap.into());
            updated.context("showing the picture of a shadow")
        }
    }
}

impl Drop for WindowShadow {
    fn drop(&mut self) {
        unsafe { DestroyWindow(self.hwnd) }.log_err();
    }
}

unsafe extern "system" fn procedure(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    unsafe { DefWindowProcW(window, message, wparam, lparam) }
}

/// Black pixels as see-through as the shadow around a window `reach` pixels in from every side. The same shadow as
/// `fs_framed_blit` in gpui_renderer_wgpu.
fn paint(pixels: &mut [u32], width: usize, reach: f32, radius: f32, unit: f32) {
    let height = pixels.len() / width.max(1);
    let half = [0.5 * width as f32 - reach, 0.5 * height as f32 - reach];
    // How much of what a blur of `sigma` spreads from an edge is still there at `distance` past it.
    let edge = |distance: f32, sigma: f32| 1. / (1. + (1.7 * distance / sigma).exp());
    let outside = |x: f32, y: f32| {
        let corner = [
            (x - reach - half[0]).abs() - half[0] + radius,
            (y - reach - half[1]).abs() - half[1] + radius,
        ];
        corner[0].max(0.).hypot(corner[1].max(0.)) + corner[0].max(corner[1]).min(0.) - radius
    };
    let shade = |x: usize, y: usize| {
        let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
        let distance = outside(x, y);
        // The window covers all of this.
        if distance < -0.49 {
            return 0;
        }
        let line = 0.08 * (unit + 0.5 - distance).clamp(0., 1.);
        let near = 0.12 * edge(distance - 2. * unit, 1.5 * unit);
        let far = 0.12 * edge(outside(x, y - 2. * unit) - 4. * unit, 5. * unit);
        let shadow = 1. - (1. - line) * (1. - near) * (1. - far);
        ((255. * shadow).round() as u32) << 24
    };
    // Rows this far from both ends are all alike.
    let end = ((reach + radius + 2. * unit).ceil() as usize + 1).min(height);
    let alike = end..height.saturating_sub(end);
    for y in (0..end)
        .chain(alike.end.max(end)..height)
        .chain(alike.start..(alike.start + 1).min(alike.end))
    {
        for x in 0..width {
            pixels[y * width + x] = shade(x, y);
        }
    }
    for y in alike.start + 1..alike.end {
        pixels.copy_within(alike.start * width..(alike.start + 1) * width, y * width);
    }
}

#[cfg(test)]
mod tests {
    use super::paint;

    #[test]
    fn a_shadow_fades_outwards_and_leaves_the_window_clear() {
        let (width, height) = (148, 128);
        let mut pixels = vec![1; width * height];
        paint(&mut pixels, width, 24., 12., 1.);
        let alpha = |x: usize, y: usize| pixels[y * width + x] >> 24;

        assert_eq!((alpha(74, 64), alpha(24, 64)), (0, 0));
        assert!(alpha(22, 64) > alpha(14, 64) && alpha(14, 64) > alpha(2, 64));
        assert!(alpha(0, 0) < 3, "nothing is cut off at the end");
        // Lower than the window, and seen where its corner is cut away.
        assert!(alpha(74, 108) > alpha(74, 19));
        assert!(alpha(25, 25) > 20);
        // A row between the corners is a copy of the one before.
        assert_eq!(alpha(20, 60), alpha(20, 61));
        assert!((0..width).all(|x| (0..height).all(|y| pixels[y * width + x] & 0xff_ffff == 0)));

        // A window lower than its two corners.
        paint(&mut pixels[..148 * 60], width, 24., 12., 1.);
        paint(&mut [0; 9], 3, 0., 0., 1.);
    }
}
