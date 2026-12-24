//! Paints quads and glyphs the way the shaders do, with the CPU, for the small parts of a window that keep moving.

use crate::{metal_atlas::MetalAtlas, still::Rect};
use gpui::{
    Background, BorderStyle, Bounds, Corners, DevicePixels, Hsla, LayerEffect, MonochromeSprite,
    PolychromeSprite, Quad, Rgba, ScaledPixels, Scene, Size, TransformationMatrix, Underline,
};

/// The most pixels a picture is painted at that has another size than its own: each of them is mixed from four.
const PICTURE: f32 = 512. * 512.;

/// Part of the frame, as premultiplied BGRA.
#[derive(Clone)]
pub(crate) struct Canvas {
    pub(crate) rect: Rect,
    pub(crate) pixels: Vec<u8>,
}

fn corners(corners: &Corners<ScaledPixels>) -> [f32; 4] {
    [
        corners.top_left.0,
        corners.top_right.0,
        corners.bottom_right.0,
        corners.bottom_left.0,
    ]
}

/// The pixels whose middle lies in `bounds`.
fn middles(bounds: &Bounds<ScaledPixels>) -> Rect {
    let first = |edge: f32| (edge - 0.5).ceil() as i32;
    Rect {
        x0: first(bounds.left().0),
        y0: first(bounds.top().0),
        x1: first(bounds.right().0),
        y1: first(bounds.bottom().0),
    }
}

fn smoothstep(far: f32, at: f32) -> f32 {
    let t = (at / far).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

/// How far `x`, `y` lies outside the rounded `bounds`; less than nothing inside them.
fn outside(x: f32, y: f32, bounds: &Bounds<ScaledPixels>, radii: [f32; 4]) -> f32 {
    let (half_width, half_height) = (bounds.size.width.0 / 2., bounds.size.height.0 / 2.);
    let x = x - bounds.origin.x.0 - half_width;
    let y = y - bounds.origin.y.0 - half_height;
    let radius = nearest(x, y, radii);
    let (x, y) = (
        x.abs() - half_width + radius,
        y.abs() - half_height + radius,
    );
    from_corner(x, y, radius)
}

fn nearest(x: f32, y: f32, radii: [f32; 4]) -> f32 {
    match (x < 0., y < 0.) {
        (true, true) => radii[0],
        (false, true) => radii[1],
        (false, false) => radii[2],
        (true, false) => radii[3],
    }
}

fn from_corner(x: f32, y: f32, radius: f32) -> f32 {
    if radius == 0. {
        return x.max(y);
    }
    x.max(0.).hypot(y.max(0.)) + x.max(y).min(0.) - radius
}

fn rgba(color: Hsla) -> [f32; 4] {
    let color = Rgba::from(color);
    [color.r, color.g, color.b, color.a]
}

/// `above` over `below`, neither premultiplied.
fn over(below: [f32; 4], above: [f32; 4]) -> [f32; 4] {
    let alpha = above[3] + below[3] * (1. - above[3]);
    let by = if alpha == 0. { 1. } else { alpha };
    let part = |i: usize| (above[i] * above[3] + below[i] * below[3] * (1. - above[3])) / by;
    [part(0), part(1), part(2), alpha]
}

/// Bayer's 4x4 pattern, as the shaders dither gradients with.
fn dither(x: i32, y: i32) -> f32 {
    let (x, y) = (x & 3, y & 3);
    let z = x ^ y;
    let threshold = ((z & 1) << 3) | ((y & 1) << 2) | (z & 2) | ((y & 2) >> 1);
    (threshold as f32 + 0.5) / 8. - 1.
}

/// What a background is at a pixel.
enum Fill {
    Flat([f32; 4]),
    Gradient {
        from: [f32; 4],
        to: [f32; 4],
        along: [f32; 3],
        middle: (f32, f32),
    },
}

impl Fill {
    /// None for one that is not painted here.
    fn new(background: &Background, bounds: &Bounds<ScaledPixels>) -> Option<Self> {
        if let Some(color) = background.as_solid() {
            return Some(Self::Flat(rgba(color)));
        }
        let (angle, [from, to]) = background.as_srgb_gradient()?;
        let (width, height) = (bounds.size.width.0, bounds.size.height.0);
        let angle = (angle % 360. - 90.).to_radians();
        let (mut x, mut y) = (angle.cos(), angle.sin());
        if width > height {
            y *= height / width;
        } else {
            x *= width / height;
        }
        let extent = if x.abs() > y.abs() { width } else { height };
        let length = x.hypot(y);
        let span = to.percentage - from.percentage;
        let offset = 0.5 - from.percentage;
        let along = if length == 0. || extent == 0. {
            [0.; 3]
        } else if span == 0. {
            const STEP: f32 = 1e30;
            let by = STEP / (length * extent);
            [x * by, y * by, offset * STEP]
        } else {
            let by = 1. / (length * extent * span);
            [x * by, y * by, offset / span]
        };
        Some(Self::Gradient {
            from: rgba(from.color),
            to: rgba(to.color),
            along,
            middle: (
                bounds.origin.x.0 + width / 2.,
                bounds.origin.y.0 + height / 2.,
            ),
        })
    }

    fn at(&self, x: i32, y: i32) -> [f32; 4] {
        match self {
            Self::Flat(color) => *color,
            Self::Gradient {
                from,
                to,
                along,
                middle,
            } => {
                let (dx, dy) = (x as f32 + 0.5 - middle.0, y as f32 + 0.5 - middle.1);
                let t = (dx * along[0] + dy * along[1] + along[2]).clamp(0., 1.);
                let noise = dither(x, y);
                let mix = |i: usize| from[i] + (to[i] - from[i]) * t;
                [
                    mix(0) + noise / 255.,
                    mix(1) + noise / 255.,
                    mix(2) + noise / 255.,
                    mix(3) + noise * 1.5 / 255.,
                ]
            }
        }
    }
}

pub(crate) fn paints_quad(quad: &Quad) -> bool {
    let bordered = quad.border_widths != Default::default();
    let rounded = corners(&quad.corner_radii) != [0.; 4];
    Fill::new(&quad.background, &quad.bounds).is_some()
        && !(bordered && quad.border_style != BorderStyle::Solid)
        && !(rounded && quad.corner_smoothing != 0.)
}

pub(crate) fn paints_picture(sprite: &PolychromeSprite) -> bool {
    let (tile, size) = (&sprite.tile.bounds.size, &sprite.bounds.size);
    !sprite.grayscale.as_bool()
        && (size.width.0 * size.height.0 <= PICTURE || is_placed(&sprite.bounds, tile))
}

/// Whether every texel of a tile falls on a pixel of its own.
fn is_placed(bounds: &Bounds<ScaledPixels>, tile: &Size<DevicePixels>) -> bool {
    bounds.origin.x.0.fract() == 0.
        && bounds.origin.y.0.fract() == 0.
        && bounds.size.width.0 == tile.width.0 as f32
        && bounds.size.height.0 == tile.height.0 as f32
}

pub(crate) fn paints_layer(layer: &LayerEffect) -> bool {
    let filter = &layer.filter;
    !filter.blurs() && !filter.transforms() && !(filter.rounds() && filter.corner_smoothing != 0.)
}

/// A part of a texture, a byte or four for a pixel.
struct Texels {
    bytes: Vec<u8>,
    width: usize,
    height: usize,
    each: usize,
}

impl Texels {
    /// Between the four texels around `u`, `v`, which count from the corner of the part. Around a picture its edge
    /// goes on, around a shape there is nothing.
    fn between(&self, u: f32, v: f32, channel: usize) -> f32 {
        let (u, v) = (u - 0.5, v - 0.5);
        let (left, top) = (u.floor(), v.floor());
        let (across, down) = (u - left, v - top);
        let (right, bottom) = ((self.width - 1) as f32, (self.height - 1) as f32);
        let at = |x: f32, y: f32| {
            if self.each == 1 && (x < 0. || y < 0. || x > right || y > bottom) {
                return 0.;
            }
            let x = x.clamp(0., right) as usize;
            let y = y.clamp(0., bottom) as usize;
            f32::from(self.bytes[(y * self.width + x) * self.each + channel])
        };
        let upper = at(left, top) * (1. - across) + at(left + 1., top) * across;
        let lower = at(left, top + 1.) * (1. - across) + at(left + 1., top + 1.) * across;
        (upper * (1. - down) + lower * down) / 255.
    }
}

impl Canvas {
    pub(crate) fn new(rect: Rect, pixel: [u8; 4]) -> Self {
        Self {
            rect,
            pixels: pixel.repeat(rect.area() as usize),
        }
    }

    fn at(&self, x: i32, y: i32) -> usize {
        ((y - self.rect.y0) * self.rect.width() + x - self.rect.x0) as usize * 4
    }

    /// Lays a color that is not premultiplied over the pixel at `at`, as the blending of the shaders' target does.
    fn blend(&mut self, at: usize, [r, g, b, a]: [f32; 4]) {
        let a = a.clamp(0., 1.);
        if a <= 0. {
            return;
        }
        let pixel = &mut self.pixels[at..at + 4];
        for (channel, value) in pixel.iter_mut().zip([b, g, r]) {
            let under = f32::from(*channel) * (1. - a);
            *channel = (value.clamp(0., 1.) * a * 255. + under + 0.5) as u8;
        }
        pixel[3] = (a * 255. + f32::from(pixel[3]) * (1. - a) + 0.5) as u8;
    }

    pub(crate) fn quad(&mut self, quad: &Quad) {
        let Some(fill) = Fill::new(&quad.background, &quad.bounds) else {
            return;
        };
        let bounds = &quad.bounds;
        let cover = Rect::around(*bounds);
        let part = cover.cut(middles(&quad.content_mask.bounds)).cut(self.rect);
        if part.is_empty() {
            return;
        }
        let radii = corners(&quad.corner_radii);
        let widths = &quad.border_widths;
        let widths = [widths.top.0, widths.right.0, widths.bottom.0, widths.left.0];
        let shaped = radii != [0.; 4] || widths != [0.; 4];
        let border = rgba(quad.border_color);
        let (left, top) = (bounds.left().0, bounds.top().0);
        let (right, bottom) = (bounds.right().0, bounds.bottom().0);
        let (half_width, half_height) = ((right - left) / 2., (bottom - top) / 2.);
        for y in part.y0..part.y1 {
            let middle_y = y as f32 + 0.5;
            let tall = ((middle_y + 0.5).min(bottom) - (middle_y - 0.5).max(top)).clamp(0., 1.);
            for x in part.x0..part.x1 {
                let middle_x = x as f32 + 0.5;
                let wide = ((middle_x + 0.5).min(right) - (middle_x - 0.5).max(left)).clamp(0., 1.);
                let covered = wide * tall;
                let mut color = fill.at(x, y);
                if shaped {
                    let (cx, cy) = (middle_x - left - half_width, middle_y - top - half_height);
                    let radius = nearest(cx, cy, radii);
                    let near = |width: f32| if width == 0. { -0.5 } else { width };
                    let wide = near(if cx < 0. { widths[3] } else { widths[1] });
                    let high = near(if cy < 0. { widths[0] } else { widths[2] });
                    let (ex, ey) = (cx.abs() - half_width, cy.abs() - half_height);
                    let (rx, ry) = (ex + radius, ey + radius);
                    let round = rx >= 0. && ry >= 0.;
                    let (ix, iy) = (ex + wide, ey + high);
                    if !(ix < -0.5 && iy < -0.5 && !round) {
                        let outer = from_corner(rx, ry, radius);
                        let inner = if rx <= 0. || ry <= 0. {
                            -ix.max(iy)
                        } else if ix > 0. || iy > 0. {
                            -1.
                        } else if wide == high {
                            -(outer + wide)
                        } else {
                            let (a, b) = ((radius - wide).max(0.), (radius - high).max(0.));
                            ((rx / a).hypot(ry / b) - 1.) * (a + b) * -0.5
                        };
                        if inner.max(outer) < 0.5 {
                            let mut border = border;
                            border[3] *= (0.5 - inner).clamp(0., 1.);
                            color = over(color, border);
                        }
                        color[3] *= covered.min((0.5 - outer).clamp(0., 1.));
                        let at = self.at(x, y);
                        self.blend(at, color);
                        continue;
                    }
                }
                color[3] *= covered;
                let at = self.at(x, y);
                self.blend(at, color);
            }
        }
    }

    pub(crate) fn underline(&mut self, line: &Underline) {
        let part = middles(&line.bounds.intersect(&line.content_mask.bounds)).cut(self.rect);
        let color = rgba(line.color);
        for y in part.y0..part.y1 {
            for x in part.x0..part.x1 {
                let at = self.at(x, y);
                self.blend(at, color);
            }
        }
    }

    pub(crate) fn glyph(&mut self, sprite: &MonochromeSprite, atlas: &MetalAtlas) -> Option<()> {
        let bounds = &sprite.bounds;
        let tile = &sprite.tile.bounds;
        let placed =
            sprite.transformation == TransformationMatrix::unit() && is_placed(bounds, &tile.size);
        let part = Rect::around(crate::still::sprite_bounds(sprite))
            .cut(middles(&sprite.content_mask.bounds))
            .cut(self.rect);
        if part.is_empty() || bounds.size.width.0 <= 0. || bounds.size.height.0 <= 0. {
            return Some(());
        }
        let texels = atlas.read(&sprite.tile).map(|(bytes, each)| Texels {
            bytes,
            width: tile.size.width.0 as usize,
            height: tile.size.height.0 as usize,
            each,
        })?;
        let color = rgba(sprite.color);
        if placed {
            let (left, top) = (bounds.origin.x.0 as i32, bounds.origin.y.0 as i32);
            for y in part.y0..part.y1 {
                let row = (y - top) as usize * texels.width;
                for x in part.x0..part.x1 {
                    let ink = texels.bytes[(row + (x - left) as usize) * texels.each];
                    if ink != 0 {
                        let at = self.at(x, y);
                        let alpha = color[3] * f32::from(ink) / 255.;
                        self.blend(at, [color[0], color[1], color[2], alpha]);
                    }
                }
            }
            return Some(());
        }
        // Where a pixel comes from is what undoes the turn.
        let [[xx, xy], [yx, yy]] = sprite.transformation.rotation_scale;
        let [tx, ty] = sprite.transformation.translation;
        let size = xx * yy - xy * yx;
        if size == 0. {
            return Some(());
        }
        let by = (
            texels.width as f32 / bounds.size.width.0,
            texels.height as f32 / bounds.size.height.0,
        );
        for y in part.y0..part.y1 {
            for x in part.x0..part.x1 {
                let (px, py) = (x as f32 + 0.5 - tx, y as f32 + 0.5 - ty);
                let u = ((yy * px - xy * py) / size - bounds.origin.x.0) * by.0;
                let v = ((xx * py - yx * px) / size - bounds.origin.y.0) * by.1;
                if u < 0. || v < 0. || u >= texels.width as f32 || v >= texels.height as f32 {
                    continue;
                }
                let ink = texels.between(u, v, 0);
                if ink > 0. {
                    let at = self.at(x, y);
                    self.blend(at, [color[0], color[1], color[2], color[3] * ink]);
                }
            }
        }
        Some(())
    }

    pub(crate) fn picture(&mut self, sprite: &PolychromeSprite, atlas: &MetalAtlas) -> Option<()> {
        let bounds = &sprite.bounds;
        let part = middles(&bounds.intersect(&sprite.content_mask.bounds)).cut(self.rect);
        if part.is_empty() {
            return Some(());
        }
        let tile = &sprite.tile.bounds;
        let texels = atlas.read(&sprite.tile).map(|(bytes, each)| Texels {
            bytes,
            width: tile.size.width.0 as usize,
            height: tile.size.height.0 as usize,
            each,
        })?;
        let radii = corners(&sprite.corner_radii);
        let rounded = radii != [0.; 4];
        let by = (
            texels.width as f32 / bounds.size.width.0,
            texels.height as f32 / bounds.size.height.0,
        );
        let placed = is_placed(bounds, &tile.size);
        // Only near a corner does it matter how far a pixel is from the edge, unless that lies between two pixels.
        let round = radii.into_iter().fold(0_f32, f32::max).ceil() as i32 + 1;
        let whole = Rect::around(*bounds);
        let (left, top) = (whole.x0, whole.y0);
        let edges = [bounds.left(), bounds.top(), bounds.right(), bounds.bottom()];
        let soft = edges.iter().any(|edge| edge.0.fract() != 0.);
        for y in part.y0..part.y1 {
            let v = (y as f32 + 0.5 - bounds.origin.y.0) * by.1;
            let cornered = rounded && (soft || y < whole.y0 + round || y >= whole.y1 - round);
            let start = self.at(part.x0, y);
            for x in part.x0..part.x1 {
                let at = start + (x - part.x0) as usize * 4;
                let mut share = sprite.opacity;
                if cornered && (soft || x < whole.x0 + round || x >= whole.x1 - round) {
                    let far = outside(x as f32 + 0.5, y as f32 + 0.5, bounds, radii);
                    share *= (0.5 - far).clamp(0., 1.);
                }
                if placed {
                    let from = ((y - top) as usize * texels.width + (x - left) as usize) * 4;
                    let texel = &texels.bytes[from..from + 4];
                    if share == 1. && texel[3] == 255 {
                        self.pixels[at..at + 4].copy_from_slice(texel);
                        continue;
                    }
                    let [b, g, r, a] = [0, 1, 2, 3].map(|channel| f32::from(texel[channel]) / 255.);
                    self.blend(at, [r, g, b, a * share]);
                    continue;
                }
                let u = (x as f32 + 0.5 - bounds.origin.x.0) * by.0;
                let [b, g, r, a] = [0, 1, 2, 3].map(|channel| texels.between(u, v, channel));
                self.blend(at, [r, g, b, a * share]);
            }
        }
        Some(())
    }

    /// Lays what a layer holds over this, faded and cut as the layer says.
    pub(crate) fn layer(&mut self, held: &Self, layer: &LayerEffect) {
        let filter = &layer.filter;
        let area = &layer.destination_clip();
        let part = Rect::around(*area).cut(self.rect);
        let radii = corners(&filter.corners);
        let rounded = radii != [0.; 4];
        for y in part.y0..part.y1 {
            let middle_y = y as f32 + 0.5;
            let mut down = 1_f32;
            if filter.fade_top > 0. {
                down = down.min(smoothstep(filter.fade_top, middle_y - area.top().0));
            }
            if filter.fade_bottom > 0. {
                down = down.min(smoothstep(filter.fade_bottom, area.bottom().0 - middle_y));
            }
            for x in part.x0..part.x1 {
                let at = self.at(x, y);
                let above = &held.pixels[at..at + 4];
                if above == [0; 4] {
                    continue;
                }
                let middle_x = x as f32 + 0.5;
                let mut share = down;
                if filter.fade_left > 0. {
                    share = share.min(smoothstep(filter.fade_left, middle_x - area.left().0));
                }
                if filter.fade_right > 0. {
                    share = share.min(smoothstep(filter.fade_right, area.right().0 - middle_x));
                }
                if rounded {
                    let far = outside(middle_x, middle_y, &filter.clip, radii);
                    share *= (0.5 - far).clamp(0., 1.);
                }
                share *= filter.opacity;
                if share == 1. && above[3] == 255 {
                    self.pixels[at..at + 4].copy_from_slice(above);
                    continue;
                }
                let hides = f32::from(above[3]) / 255. * share;
                for (under, over) in self.pixels[at..at + 4].iter_mut().zip(above) {
                    *under = (f32::from(*over) * share + f32::from(*under) * (1. - hides) + 0.5)
                        .min(255.) as u8;
                }
            }
        }
    }

    /// Paints `items`, which come in their order and hold every layer they touch from its start on. None if a texture
    /// one of them needs is gone.
    pub(crate) fn items<'a>(
        &mut self,
        items: impl Iterator<Item = &'a crate::still::Item>,
        scene: &Scene,
        atlas: &MetalAtlas,
    ) -> Option<()> {
        use crate::still::Kind;
        let mut open: Vec<(usize, Canvas)> = Vec::new();
        let close = |base: &mut Canvas, open: &mut Vec<(usize, Canvas)>| {
            if let Some((layer, held)) = open.pop() {
                let under = open.last_mut().map_or(base, |(_, canvas)| canvas);
                under.layer(&held, &scene.effects[layer]);
            }
        };
        for item in items {
            let chain = item
                .layer
                .map(|layer| scene.filter_chain(layer as usize))
                .unwrap_or_default();
            while open.len() > chain.len()
                || open.iter().zip(&chain).any(|((is, _), wants)| is != wants)
            {
                close(self, &mut open);
            }
            for layer in &chain[open.len()..] {
                open.push((*layer, Canvas::new(self.rect, [0; 4])));
            }
            let canvas = open.last_mut().map_or(&mut *self, |(_, canvas)| canvas);
            let index = item.index as usize;
            match item.kind {
                Kind::Quad => canvas.quad(&scene.quads[index]),
                Kind::Underline => canvas.underline(&scene.underlines[index]),
                Kind::Mono => canvas.glyph(&scene.monochrome_sprites[index], atlas)?,
                Kind::Poly => canvas.picture(&scene.polychrome_sprites[index], atlas)?,
                _ => return None,
            }
        }
        while !open.is_empty() {
            close(self, &mut open);
        }
        Some(())
    }
}
