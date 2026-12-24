//! Paints what a scene holds the way the shaders do, with the CPU, for the parts of a window that keep moving.

use crate::{
    blur::{Blur, Level},
    metal_atlas::MetalAtlas,
    still::{Item, Kind, Rect},
};
use gpui::{
    AtlasTextureId, AtlasTextureKind, AtlasTile, Backdrop, Background, BorderStyle, Bounds,
    Corners, DevicePixels, GAUSSIAN_REACH, Hsla, LayerEffect, MonochromeSprite, Point,
    PolychromeSprite, Quad, Rgba, ScaledPixels, Scene, Size, TransformationMatrix, Underline, size,
};
use gpui_util::collections::FxHashMap;
use std::ops::Range;

/// The most pixels a picture has that is painted at another size than its own: all of it is read again when it moves.
const PICTURE: i32 = 512 * 512;

/// Part of the frame, as premultiplied BGRA.
#[derive(Clone)]
pub(crate) struct Canvas {
    pub(crate) rect: Rect,
    pub(crate) pixels: Vec<u8>,
    /// Outside of this it is as it was made.
    used: Rect,
}

/// What a canvas holds, as far as its colors go.
#[derive(Clone, Copy, PartialEq)]
enum Ink {
    Nothing,
    /// More or less of this one, whose alpha then says everything.
    One([f32; 3]),
    Many,
}

impl Ink {
    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Nothing, ink) | (ink, Self::Nothing) => ink,
            (one, other) if one == other => one,
            _ => Self::Many,
        }
    }
}

/// The tiles of an atlas as the CPU has them, so that a letter is not read again for every frame and every patch it is in.
#[derive(Default)]
pub(crate) struct Tiles {
    held: FxHashMap<(AtlasTextureId, [i32; 4]), Tile>,
    frame: u32,
}

struct Tile {
    /// What tells its picture from any other that was in this place.
    stamp: u64,
    /// The last frame that took it.
    used: u32,
    texels: Texels,
}

/// Where in the atlas a tile is. One picture can be cut in more than one way.
fn key(tile: &AtlasTile) -> (AtlasTextureId, [i32; 4]) {
    let Bounds { origin, size } = tile.bounds;
    let place = [origin.x, origin.y, size.width, size.height].map(|side| side.0);
    (tile.texture_id, place)
}

impl Tiles {
    /// For how many frames that did without a letter it is kept.
    const KEPT: u32 = 240;

    /// Has the tiles of these items there. None if the texture of one is gone.
    pub(crate) fn hold<'a>(
        &mut self,
        items: impl Iterator<Item = &'a Item>,
        scene: &Scene,
        atlas: &MetalAtlas,
    ) -> Option<()> {
        self.frame = self.frame.wrapping_add(1);
        let frame = self.frame;
        let mut missing = Vec::new();
        atlas.with_stamps(|stamp| {
            for item in items {
                let index = item.index as usize;
                let tile = match item.kind {
                    Kind::Mono => &scene.monochrome_sprites[index].tile,
                    Kind::Poly => &scene.polychrome_sprites[index].tile,
                    _ => continue,
                };
                match self.held.get_mut(&key(tile)) {
                    Some(held) if held.used == frame => {}
                    Some(held) if held.stamp == stamp(tile) => held.used = frame,
                    _ => missing.push((*tile, stamp(tile))),
                }
            }
        });
        for (tile, stamp) in missing {
            let key = key(&tile);
            if self.held.get(&key).is_some_and(|held| held.used == frame) {
                continue;
            }
            let texels = Texels::read(&tile, atlas)?;
            let tile = Tile {
                stamp,
                used: frame,
                texels,
            };
            self.held.insert(key, tile);
        }
        Some(())
    }

    /// Lets go of the pictures, which are large, and of letters that were not needed for a while.
    pub(crate) fn settle(&mut self) {
        let frame = self.frame;
        self.held
            .retain(|_, tile| tile.texels.each == 1 && frame.wrapping_sub(tile.used) < Self::KEPT);
    }

    fn get(&self, tile: &AtlasTile) -> Option<&Texels> {
        let held = self.held.get(&key(tile))?;
        Some(&held.texels)
    }
}

/// The scene that is painted, and what its painting takes.
#[derive(Clone, Copy)]
pub(crate) struct Painter<'a> {
    pub(crate) scene: &'a Scene,
    /// What the scene holds.
    pub(crate) items: &'a [Item],
    /// Pictures of those the CPU cannot paint, by their places.
    pub(crate) prints: &'a FxHashMap<usize, &'a Canvas>,
    /// Those the scene shows.
    pub(crate) tiles: &'a Tiles,
    pub(crate) frame: Size<DevicePixels>,
    /// For each backdrop of the scene the first of those that are drawn together with it, all of which show what was
    /// there before any of them.
    pub(crate) runs: &'a [u32],
}

// SAFETY: painting only reads the scene, and nothing of its videos and native views.
unsafe impl Sync for Painter<'_> {}

fn whole(frame: Size<DevicePixels>) -> Bounds<ScaledPixels> {
    let side = |side: DevicePixels| ScaledPixels(side.0 as f32);
    Bounds::new(
        Point::default(),
        size(side(frame.width), side(frame.height)),
    )
}

/// The blur under a pane of glass, and how far from itself what it shows can come from.
fn glass_blur(pane: &Backdrop, frame: Size<DevicePixels>) -> (Blur, i32) {
    let lens = if pane.lens_height > 0. {
        pane.lens_amount.abs().ceil() as i32
    } else {
        0
    };
    (Blur::new(pane.blur, whole(frame), frame, true), lens)
}

/// What of the frame has to be there for `part` of a pane of glass.
pub(crate) fn glass_source(pane: &Backdrop, part: Rect, frame: Size<DevicePixels>) -> Rect {
    let (blur, lens) = glass_blur(pane, frame);
    let part = part.grown(lens).cut(Rect::around(whole(frame)));
    blur.source(part).cut(part.grown(all_of(pane.blur)))
}

/// Where what is drawn shows in a pane of glass, by at least a step of one color.
pub(crate) fn glass_reach(pane: &Backdrop, part: Rect, frame: Size<DevicePixels>) -> Rect {
    let (_, lens) = glass_blur(pane, frame);
    part.grown(lens + (pane.blur * GAUSSIAN_REACH).ceil() as i32 + 1)
}

/// How far a blur spreads anything at all: past four times its standard deviation a gaussian has nothing left.
fn all_of(sigma: f32) -> i32 {
    (sigma * 4.).ceil() as i32 + 2
}

pub(crate) fn paints_glass(pane: &Backdrop) -> bool {
    pane.corner_smoothing == 0. || corners(&pane.corner_radii) == [0.; 4]
}

/// Where in the frame what a pane shows at `x`, `y` comes from.
fn lens_source(x: f32, y: f32, pane: &Backdrop, radii: [f32; 4]) -> (f32, f32) {
    if pane.lens_height <= 0. {
        return (x, y);
    }
    let half = (
        pane.bounds.size.width.0 / 2.,
        pane.bounds.size.height.0 / 2.,
    );
    let from = (
        x - pane.bounds.origin.x.0 - half.0,
        y - pane.bounds.origin.y.0 - half.1,
    );
    let radius = nearest(from.0, from.1, radii);
    let corner = (
        from.0.abs() - half.0 + radius,
        from.1.abs() - half.1 + radius,
    );
    let depth = radius - corner.0.max(0.).hypot(corner.1.max(0.)) - corner.0.max(corner.1).min(0.);
    if depth >= pane.lens_height {
        return (x, y);
    }
    let rim = 1. - depth.max(0.) / pane.lens_height;
    let bend = (1. - (1. - rim * rim).max(0.).sqrt()) * pane.lens_amount;
    let rounder = (radius * 1.5).min(half.0.min(half.1));
    let round = (
        from.0.abs() - half.0 + rounder,
        from.1.abs() - half.1 + rounder,
    );
    let outward = match (round.0 < 0. && round.1 < 0., round.0 > round.1) {
        (true, true) => (1., 0.),
        (true, false) => (0., 1.),
        _ => (round.0.max(0.), round.1.max(0.)),
    };
    let reach = outward.0.hypot(outward.1);
    if reach <= 0. {
        return (x, y);
    }
    let sign = |at: f32| if at == 0. { 0. } else { at.signum() };
    (
        x - bend * sign(from.0) * outward.0 / reach,
        y - bend * sign(from.1) * outward.1 / reach,
    )
}

/// What of a layer shows on `onto`, in the layer's own place, and what has to be drawn in it for that.
fn layer_parts(layer: &LayerEffect, onto: Rect, frame: Size<DevicePixels>) -> (Rect, Rect) {
    let filter = &layer.filter;
    let all = Rect::around(whole(frame));
    let span = layer.destination_scissor_bounds(layer.destination_clip());
    let mut shown = Rect::around(span).cut(onto);
    if shown.is_empty() {
        return (Rect::default(), Rect::default());
    }
    if filter.transforms() {
        let back = |at: i32, middle: ScaledPixels, by: ScaledPixels| {
            middle.0 + (at as f32 - by.0 - middle.0) / filter.scale
        };
        let (middle, by) = (layer.transform_origin, filter.translate);
        // As far again as the four texels a pixel is mixed from.
        shown = Rect {
            x0: back(shown.x0, middle.x, by.x).floor() as i32 - 1,
            y0: back(shown.y0, middle.y, by.y).floor() as i32 - 1,
            x1: back(shown.x1, middle.x, by.x).ceil() as i32 + 1,
            y1: back(shown.y1, middle.y, by.y).ceil() as i32 + 1,
        }
        .cut(Rect::around(layer.source_bounds));
    }
    shown = shown.cut(all);
    if shown.is_empty() || !filter.blurs() {
        return (shown, shown);
    }
    (shown, layer_blur(layer, frame).source(shown))
}

fn layer_blur(layer: &LayerEffect, frame: Size<DevicePixels>) -> Blur {
    let held = layer.blur_reach(whole(frame).size);
    Blur::new(layer.filter.blur, held, frame, false)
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
    let tile = &sprite.tile.bounds.size;
    !sprite.grayscale.as_bool()
        && (tile.width.0 * tile.height.0 <= PICTURE || is_placed(&sprite.bounds, tile))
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
    // One drawn at less than half its size is mixed from more than four texels a pixel.
    filter.scale >= 0.5 && !(filter.rounds() && filter.corner_smoothing != 0.)
}

/// A part of a texture, a byte or four for a pixel.
pub(crate) struct Texels {
    bytes: Vec<u8>,
    width: usize,
    height: usize,
    each: usize,
    /// Which texels are there, across and down. A picture that is cut to its frame goes on beyond that.
    held: [Range<i32>; 2],
}

impl Texels {
    /// None if the texture of the tile is gone.
    pub(crate) fn read(tile: &AtlasTile, atlas: &MetalAtlas) -> Option<Self> {
        let around = usize::from(tile.texture_id.kind == AtlasTextureKind::Polychrome);
        let (bytes, each, held) = atlas.read(tile, around)?;
        Some(Self {
            bytes,
            width: tile.bounds.size.width.0 as usize,
            height: tile.bounds.size.height.0 as usize,
            each,
            held,
        })
    }

    /// Of a shape, between the four texels around `u`, `v`, which count from its corner. There is nothing around it.
    fn between(&self, u: f32, v: f32) -> f32 {
        let (u, v) = (u - 0.5, v - 0.5);
        let (left, top) = (u.floor(), v.floor());
        let (across, down) = (u - left, v - top);
        let (right, bottom) = ((self.width - 1) as f32, (self.height - 1) as f32);
        let at = |x: f32, y: f32| match x < 0. || y < 0. || x > right || y > bottom {
            true => 0.,
            false => f32::from(self.bytes[(y as usize * self.width + x as usize) * self.each]),
        };
        let upper = at(left, top) * (1. - across) + at(left + 1., top) * across;
        let lower = at(left, top + 1.) * (1. - across) + at(left + 1., top + 1.) * across;
        (upper * (1. - down) + lower * down) / 255.
    }
}

/// A picture as it is painted at another size, row by row. Each row is mixed from two of its own, and those from two
/// texels a pixel, which stay the same for all the rows between them.
struct Rows<'a> {
    texels: &'a Texels,
    /// The two texels of each pixel, and the share of the second.
    columns: Vec<(usize, usize, f32)>,
    top: f32,
    by: f32,
    /// Two rows of the picture at the width it is painted.
    held: [(usize, Vec<[f32; 4]>); 2],
    row: Vec<[f32; 4]>,
}

/// The texels around `at` as places among those that are `held`, and the share of the second. The first and the last of
/// them go on past the ends.
fn two(at: f32, held: &Range<i32>) -> (usize, usize, f32) {
    let first = (at - 0.5).floor();
    let place = |at: f32| (at as i32).clamp(held.start, held.end - 1) - held.start;
    let (one, two) = (place(first), place(first + 1.));
    (one as usize, two as usize, at - 0.5 - first)
}

impl<'a> Rows<'a> {
    fn new(texels: &'a Texels, bounds: &Bounds<ScaledPixels>, across: Range<i32>) -> Self {
        let by = texels.width as f32 / bounds.size.width.0;
        let column = |x: i32| two((x as f32 + 0.5 - bounds.origin.x.0) * by, &texels.held[0]);
        Self {
            columns: across.map(column).collect(),
            top: bounds.origin.y.0,
            by: texels.height as f32 / bounds.size.height.0,
            held: [(usize::MAX, Vec::new()), (usize::MAX, Vec::new())],
            row: Vec::new(),
            texels,
        }
    }

    fn hold(&mut self, at: usize, row: usize) {
        if self.held[at].0 == row {
            return;
        }
        if self.held[1 - at].0 == row {
            self.held.swap(0, 1);
            return;
        }
        let width = self.texels.held[0].len() * 4;
        let from = self.texels.bytes[row * width..][..width].as_chunks::<4>().0;
        let mix = |(one, two, share): &(usize, usize, f32)| {
            let (one, two) = (from[*one].map(f32::from), from[*two].map(f32::from));
            [0, 1, 2, 3].map(|i| one[i] + (two[i] - one[i]) * share)
        };
        self.held[at].0 = row;
        self.held[at].1.clear();
        self.held[at].1.extend(self.columns.iter().map(mix));
    }

    fn at(&mut self, y: i32) -> &[[f32; 4]] {
        let (one, two, share) = two((y as f32 + 0.5 - self.top) * self.by, &self.texels.held[1]);
        self.hold(0, one);
        if share == 0. || one == two {
            return &self.held[0].1;
        }
        self.hold(1, two);
        self.row.clear();
        let [upper, lower] = &self.held;
        let rows = upper.1.iter().zip(&lower.1);
        self.row.extend(
            rows.map(|(upper, lower)| {
                [0, 1, 2, 3].map(|i| upper[i] + (lower[i] - upper[i]) * share)
            }),
        );
        &self.row
    }
}

impl Canvas {
    pub(crate) fn new(rect: Rect, pixel: [u8; 4]) -> Self {
        Self {
            rect,
            pixels: pixel.repeat(rect.area() as usize),
            used: Rect::default(),
        }
    }

    /// Something is drawn in `part` of it.
    pub(crate) fn uses(&mut self, part: Rect) {
        self.used = match self.used.is_empty() {
            true => part,
            false => self.used.join(part),
        };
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

    /// The same for a color that is ready for it: premultiplied by nothing yet, counting to 255, and in the order of the
    /// pixels.
    fn tint(&mut self, at: usize, color: [f32; 4], alpha: f32) {
        let under = 1. - alpha;
        for (channel, value) in self.pixels[at..at + 4].iter_mut().zip(color) {
            *channel = (value * alpha + f32::from(*channel) * under + 0.5) as u8;
        }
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
        self.uses(part);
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
        if !part.is_empty() {
            self.uses(part);
        }
        for y in part.y0..part.y1 {
            for x in part.x0..part.x1 {
                let at = self.at(x, y);
                self.blend(at, color);
            }
        }
    }

    fn glyph(&mut self, sprite: &MonochromeSprite, painter: &Painter) -> Option<()> {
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
        let texels = painter.tiles.get(&sprite.tile)?;
        self.uses(part);
        let color = rgba(sprite.color);
        if placed {
            let [r, g, b, a] = color.map(|value| value.clamp(0., 1.) * 255.);
            let (ready, alpha) = ([b, g, r, 255.], a / 255. / 255.);
            let (left, top) = (bounds.origin.x.0 as i32, bounds.origin.y.0 as i32);
            for y in part.y0..part.y1 {
                let row = (y - top) as usize * texels.width;
                for x in part.x0..part.x1 {
                    let ink = texels.bytes[(row + (x - left) as usize) * texels.each];
                    if ink != 0 {
                        let at = self.at(x, y);
                        self.tint(at, ready, alpha * f32::from(ink));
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
                let ink = texels.between(u, v);
                if ink > 0. {
                    let at = self.at(x, y);
                    self.blend(at, [color[0], color[1], color[2], color[3] * ink]);
                }
            }
        }
        Some(())
    }

    fn picture(&mut self, sprite: &PolychromeSprite, painter: &Painter) -> Option<()> {
        let bounds = &sprite.bounds;
        let part = middles(&bounds.intersect(&sprite.content_mask.bounds)).cut(self.rect);
        if part.is_empty() {
            return Some(());
        }
        let texels = painter.tiles.get(&sprite.tile)?;
        self.uses(part);
        let radii = corners(&sprite.corner_radii);
        let rounded = radii != [0.; 4];
        // Only near a corner does it matter how far a pixel is from the edge, unless that lies between two pixels.
        let round = radii.into_iter().fold(0_f32, f32::max).ceil() as i32 + 1;
        let whole = Rect::around(*bounds);
        let edges = [bounds.left(), bounds.top(), bounds.right(), bounds.bottom()];
        let soft = edges.iter().any(|edge| edge.0.fract() != 0.);
        let mut rows = Rows::new(texels, bounds, part.x0..part.x1);
        for y in part.y0..part.y1 {
            let cornered = rounded && (soft || y < whole.y0 + round || y >= whole.y1 - round);
            let start = self.at(part.x0, y);
            let row = &mut self.pixels[start..start + part.width() as usize * 4];
            let texels = rows.at(y);
            for ((pixel, texel), x) in (row.as_chunks_mut::<4>().0.iter_mut())
                .zip(texels)
                .zip(part.x0..)
            {
                let mut share = sprite.opacity;
                if cornered && (soft || x < whole.x0 + round || x >= whole.x1 - round) {
                    let far = outside(x as f32 + 0.5, y as f32 + 0.5, bounds, radii);
                    share *= (0.5 - far).clamp(0., 1.);
                }
                let [b, g, r, a] = *texel;
                let alpha = a / 255. * share;
                for (value, above) in pixel.iter_mut().zip([b, g, r, 255.]) {
                    *value = (above * alpha + f32::from(*value) * (1. - alpha) + 0.5) as u8;
                }
            }
        }
        Some(())
    }

    /// The numbers of `part`, all four a pixel or the alpha alone.
    fn level(&self, part: Rect, each: usize) -> Level {
        let mut part = part.cut(self.rect);
        if part.is_empty() {
            part = Rect::default();
        }
        let mut values = Vec::with_capacity(part.area() as usize * each);
        for y in part.y0..part.y1 {
            let start = self.at(part.x0, y);
            let row = &self.pixels[start..start + part.width() as usize * 4];
            match each {
                1 => values.extend(row.chunks_exact(4).map(|pixel| f32::from(pixel[3]))),
                _ => values.extend(row.iter().map(|value| f32::from(*value))),
            }
        }
        Level {
            rect: part,
            each,
            values,
        }
    }

    /// `part` of this, blurred by `sigma`, or as much of it as comes to anything.
    fn blurred(&self, blur: &Blur, sigma: f32, part: Rect, ink: Ink) -> Self {
        let each = if ink == Ink::Many { 4 } else { 1 };
        // Past its edge a level goes on as it ends.
        let part = part.cut(self.used.grown(all_of(sigma)));
        if self.used.is_empty() || part.is_empty() {
            return Self::new(Rect::default(), [0; 4]);
        }
        let level = blur.run(self.level(self.used.grown(4), each), part);
        let number = |value: f32| (value + 0.5) as u8;
        let mut pixels = vec![0; level.rect.area() as usize * 4];
        match ink {
            Ink::Nothing => {}
            Ink::Many => {
                for (value, from) in pixels.iter_mut().zip(&level.values) {
                    *value = number(*from);
                }
            }
            Ink::One([r, g, b]) => {
                let color = [b, g, r, 1.];
                for (pixel, alpha) in pixels.as_chunks_mut::<4>().0.iter_mut().zip(&level.values) {
                    *pixel = color.map(|share| number(share * alpha));
                }
            }
        }
        Self {
            rect: level.rect,
            pixels,
            used: level.rect,
        }
    }

    /// Between the four pixels around `x`, `y` of the frame, which are the last ones where this ends.
    fn between(&self, x: f32, y: f32) -> [f32; 4] {
        let (x, y) = (x - 0.5, y - 0.5);
        let (left, top) = (x.floor(), y.floor());
        let (across, down) = (x - left, y - top);
        let at = |x: i32, y: i32| {
            let x = x.clamp(self.rect.x0, self.rect.x1 - 1);
            let y = y.clamp(self.rect.y0, self.rect.y1 - 1);
            let at = self.at(x, y);
            &self.pixels[at..at + 4]
        };
        let (left, top) = (left as i32, top as i32);
        let (one, two) = (at(left, top), at(left + 1, top));
        let (three, four) = (at(left, top + 1), at(left + 1, top + 1));
        [0, 1, 2, 3].map(|i| {
            let upper = f32::from(one[i]) * (1. - across) + f32::from(two[i]) * across;
            let lower = f32::from(three[i]) * (1. - across) + f32::from(four[i]) * across;
            upper * (1. - down) + lower * down
        })
    }

    /// Lays `above`, which is premultiplied and counts to 255, over the pixel at `at`.
    fn lay(&mut self, at: usize, above: [f32; 4]) {
        let under = 1. - above[3] / 255.;
        for (pixel, above) in self.pixels[at..at + 4].iter_mut().zip(above) {
            *pixel = (above + f32::from(*pixel) * under + 0.5).min(255.) as u8;
        }
    }

    /// Lays a picture of something over this.
    pub(crate) fn print(&mut self, picture: &Self) {
        let part = picture.used.cut(self.rect);
        if part.is_empty() {
            return;
        }
        self.uses(part);
        for y in part.y0..part.y1 {
            let length = part.width() as usize * 4;
            let (to, from) = (self.at(part.x0, y), picture.at(part.x0, y));
            let to = self.pixels[to..to + length].as_chunks_mut::<4>().0;
            let from = picture.pixels[from..from + length].as_chunks::<4>().0;
            for (pixel, above) in to.iter_mut().zip(from) {
                let under = 255 - u16::from(above[3]);
                for (value, above) in pixel.iter_mut().zip(above) {
                    // Divided by 255 and rounded.
                    let left = u16::from(*value) * under + 128;
                    *value = above.saturating_add(((left + (left >> 8)) >> 8) as u8);
                }
            }
        }
    }

    /// What this holds around a pane of glass, blurred, and how much smaller it is.
    fn under_glass(&self, pane: &Backdrop, frame: Size<DevicePixels>) -> (Level, f32) {
        let part = middles(&pane.bounds.intersect(&pane.content_mask.bounds)).cut(self.rect);
        let (blur, lens) = glass_blur(pane, frame);
        let shown = match part.is_empty() {
            true => Rect::default(),
            false => part.grown(lens).cut(Rect::around(whole(frame))),
        };
        let level = blur.run(self.level(blur.source(shown), 4), shown);
        (level, 1. / (1 << blur.level) as f32)
    }

    /// Bends what [`under_glass`](Self::under_glass) gave within the pane.
    fn glass(&mut self, pane: &Backdrop, (level, by): (Level, f32), frame: Size<DevicePixels>) {
        let bounds = &pane.bounds;
        let part = middles(&bounds.intersect(&pane.content_mask.bounds)).cut(self.rect);
        if part.is_empty() {
            return;
        }
        self.uses(part);
        let all = Rect::around(whole(frame));
        let radii = corners(&pane.corner_radii);
        let tint = rgba(pane.tint);
        let tint = [
            tint[2] * tint[3],
            tint[1] * tint[3],
            tint[0] * tint[3],
            tint[3],
        ];
        let (right, bottom) = (all.x1 as f32 - 0.5, all.y1 as f32 - 0.5);
        for y in part.y0..part.y1 {
            for x in part.x0..part.x1 {
                let (at_x, at_y) = (x as f32 + 0.5, y as f32 + 0.5);
                let covered = (0.5 - outside(at_x, at_y, bounds, radii)).clamp(0., 1.);
                let amount = (covered * pane.opacity).clamp(0., 1.);
                if amount == 0. {
                    continue;
                }
                let (from_x, from_y) = lens_source(at_x, at_y, pane, radii);
                let read = level.between(from_x.min(right) * by, from_y.min(bottom) * by);
                let [b, g, r, a] = read.map(|value| value / 255.);
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let vivid = |value: f32| (luma + (value - luma) * pane.saturation).clamp(0., a);
                let copy = [vivid(b), vivid(g), vivid(r), a];
                let at = self.at(x, y);
                for i in 0..4 {
                    let tinted = copy[i] + (tint[i] - copy[i]) * pane.tint_amount;
                    let under = f32::from(self.pixels[at + i]) * (1. - amount);
                    self.pixels[at + i] =
                        (tinted.clamp(0., 1.) * amount * 255. + under + 0.5) as u8;
                }
            }
        }
    }

    /// Lays `held` over `part` of this, moved by less or more than whole pixels.
    fn shifted(&mut self, held: &Self, by: (f32, f32), opacity: f32, part: Rect) {
        let from = |at: i32, by: f32| {
            let from = at as f32 - by;
            (from.floor() as i32, from - from.floor())
        };
        let ((left, across), (top, down)) = (from(part.x0, by.0), from(part.y0, by.1));
        let shares = [
            (1. - across) * (1. - down) * opacity,
            across * (1. - down) * opacity,
            (1. - across) * down * opacity,
            across * down * opacity,
        ];
        let width = held.rect.width() as usize * 4;
        // Past its edges it goes on as it ends.
        let row = |y: i32| {
            let y = y.clamp(held.rect.y0, held.rect.y1 - 1) - held.rect.y0;
            held.pixels[y as usize * width..][..width]
                .as_chunks::<4>()
                .0
        };
        let column = |x: i32| (x.clamp(held.rect.x0, held.rect.x1 - 1) - held.rect.x0) as usize;
        for y in part.y0..part.y1 {
            let (upper, lower) = (row(top + y - part.y0), row(top + y - part.y0 + 1));
            let start = self.at(part.x0, y);
            let to = &mut self.pixels[start..start + part.width() as usize * 4];
            let mut near = column(left);
            for (pixel, x) in to.as_chunks_mut::<4>().0.iter_mut().zip(left..) {
                let next = column(x + 1);
                let four = [upper[near], upper[next], lower[near], lower[next]];
                near = next;
                if four == [[0; 4]; 4] {
                    continue;
                }
                let mut above = [0.; 4];
                for (texel, share) in four.iter().zip(shares) {
                    for (value, texel) in above.iter_mut().zip(texel) {
                        *value += f32::from(*texel) * share;
                    }
                }
                let under = 1. - above[3] / 255.;
                for (pixel, above) in pixel.iter_mut().zip(above) {
                    *pixel = (above + f32::from(*pixel) * under + 0.5).min(255.) as u8;
                }
            }
        }
    }

    /// Lays what a layer that is scaled or moved holds over this.
    fn moved_layer(&mut self, held: &Self, layer: &LayerEffect, frame: Size<DevicePixels>) {
        let filter = &layer.filter;
        let span = layer.destination_scissor_bounds(layer.destination_clip());
        let forth = |at: i32, middle: ScaledPixels, by: ScaledPixels| {
            middle.0 + (at as f32 - middle.0) * filter.scale + by.0
        };
        let (middle, by) = (layer.transform_origin, filter.translate);
        // Where what is used of it lands, with the pixel around that takes a share of its last ones.
        let lands = Rect {
            x0: forth(held.used.x0 - 1, middle.x, by.x).floor() as i32,
            y0: forth(held.used.y0 - 1, middle.y, by.y).floor() as i32,
            x1: forth(held.used.x1 + 1, middle.x, by.x).ceil() as i32,
            y1: forth(held.used.y1 + 1, middle.y, by.y).ceil() as i32,
        };
        let part = Rect::around(span).cut(self.rect).cut(lands);
        if part.is_empty() || held.used.is_empty() {
            return;
        }
        self.uses(part);
        let area = &layer.source_bounds;
        let radii = corners(&filter.corners);
        let rounded = radii != [0.; 4];
        // Along one axis: the part of the layer the frame holds, where that lands, and what is read of it.
        let axis = |start: f32, end: f32, side: DevicePixels, middle: f32, by: f32| {
            let (start, end) = (start.max(0.), end.min(side.0 as f32));
            let to = move |at: f32| middle + (at - middle) * filter.scale + by;
            let low = start.floor().max(0.) + 0.5;
            let high = (end.ceil().min(side.0 as f32) - 0.5).max(low);
            move |pixel: i32| {
                let at = pixel as f32 + 0.5;
                let from = middle + (at - by - middle) / filter.scale;
                let covered = (at + 0.5).min(to(end)) - (at - 0.5).max(to(start));
                (from, covered.clamp(0., 1.), from.clamp(low, high))
            }
        };
        let (left, right) = (area.left().0, area.right().0);
        let (top, bottom) = (area.top().0, area.bottom().0);
        let across = axis(left, right, frame.width, middle.x.0, by.x.0);
        let down = axis(top, bottom, frame.height, middle.y.0, by.y.0);
        // Of one that is only moved every pixel takes the same shares of four, but at its edges.
        let is_inside = |axis: &dyn Fn(i32) -> (f32, f32, f32), at: i32| {
            let (from, covered, read) = axis(at);
            covered == 1. && from == read
        };
        let inside = |axis: &dyn Fn(i32) -> (f32, f32, f32), part: Range<i32>| {
            let start = part.clone().find(|at| is_inside(axis, *at));
            let end = part.clone().rev().find(|at| is_inside(axis, *at));
            start.unwrap_or(part.end)..end.map_or(part.end, |end| end + 1)
        };
        let middle = if filter.scale == 1. && !filter.fades() && !rounded {
            let (across, down) = (
                inside(&across, part.x0..part.x1),
                inside(&down, part.y0..part.y1),
            );
            Rect {
                x0: across.start,
                y0: down.start,
                x1: across.end,
                y1: down.end,
            }
        } else {
            Rect::default()
        };
        if !middle.is_empty() {
            self.shifted(held, (by.x.0, by.y.0), filter.opacity, middle);
        }
        for y in part.y0..part.y1 {
            let (from_y, tall, read_y) = down(y);
            let is_row = middle.y0 <= y && y < middle.y1;
            let mut fade = 1_f32;
            if filter.fade_top > 0. {
                fade = fade.min(smoothstep(filter.fade_top, from_y - top));
            }
            if filter.fade_bottom > 0. {
                fade = fade.min(smoothstep(filter.fade_bottom, bottom - from_y));
            }
            let mut x = part.x0;
            while x < part.x1 {
                if is_row && x == middle.x0 {
                    x = middle.x1;
                    continue;
                }
                let at_x = x;
                x += 1;
                let (from_x, wide, read_x) = across(at_x);
                let mut share = fade;
                if filter.fade_left > 0. {
                    share = share.min(smoothstep(filter.fade_left, from_x - left));
                }
                if filter.fade_right > 0. {
                    share = share.min(smoothstep(filter.fade_right, right - from_x));
                }
                if rounded {
                    let far = outside(from_x, from_y, &filter.clip, radii);
                    share *= (0.5 - far * filter.scale).clamp(0., 1.);
                }
                share *= filter.opacity * wide * tall;
                if share == 0. {
                    continue;
                }
                let above = held.between(read_x, read_y);
                if above[3] != 0. {
                    let at = self.at(at_x, y);
                    self.lay(at, above.map(|value| value * share));
                }
            }
        }
    }

    /// Lays what a layer holds over this, faded and cut as the layer says.
    fn layer(&mut self, held: &Self, layer: &LayerEffect) {
        let filter = &layer.filter;
        let area = &layer.destination_clip();
        let part = Rect::around(*area).cut(self.rect).cut(held.used);
        if part.is_empty() {
            return;
        }
        self.uses(part);
        let radii = corners(&filter.corners);
        let rounded = radii != [0.; 4];
        if !rounded && !filter.fades() {
            let length = part.width() as usize * 4;
            for y in part.y0..part.y1 {
                let (to, from) = (self.at(part.x0, y), held.at(part.x0, y));
                let to = self.pixels[to..to + length].as_chunks_mut::<4>().0;
                let from = held.pixels[from..from + length].as_chunks::<4>().0;
                for (pixel, above) in to.iter_mut().zip(from) {
                    let above = above.map(|value| f32::from(value) * filter.opacity);
                    let under = 1. - above[3] / 255.;
                    for (value, above) in pixel.iter_mut().zip(above) {
                        *value = (above + f32::from(*value) * under + 0.5) as u8;
                    }
                }
            }
            return;
        }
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
                let (at, from) = (self.at(x, y), held.at(x, y));
                let above = &held.pixels[from..from + 4];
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

    /// Paints `items` of the painter's, which come in their order and hold every layer they touch from its start on. None
    /// if a texture one of them needs is gone.
    pub(crate) fn items(
        &mut self,
        items: impl Iterator<Item = usize>,
        painter: &Painter,
    ) -> Option<()> {
        let Painter {
            scene, frame, runs, ..
        } = *painter;
        /// A layer that is open, what of it shows, and what is in it.
        struct Open {
            layer: usize,
            shown: Rect,
            canvas: Canvas,
            ink: Ink,
        }
        let mut open: Vec<Open> = Vec::new();
        let close = |base: &mut Canvas, open: &mut Vec<Open>| {
            let Some(mut held) = open.pop() else {
                return;
            };
            let layer = &scene.effects[held.layer];
            if layer.filter.blurs() && !held.shown.is_empty() {
                let blur = layer_blur(layer, frame);
                held.canvas = held
                    .canvas
                    .blurred(&blur, layer.filter.blur, held.shown, held.ink);
            }
            let under = match open.last_mut() {
                Some(outer) => {
                    outer.ink = outer.ink.and(held.ink);
                    &mut outer.canvas
                }
                None => base,
            };
            match layer.filter.transforms() {
                true => under.moved_layer(&held.canvas, layer, frame),
                false => under.layer(&held.canvas, layer),
            }
        };
        let mut items = items.peekable();
        while let Some(place) = items.next() {
            let item = &painter.items[place];
            let chain = item
                .layer
                .map(|layer| scene.filter_chain(layer as usize))
                .unwrap_or_default();
            while open.len() > chain.len()
                || open
                    .iter()
                    .zip(&chain)
                    .any(|(is, wants)| is.layer != *wants)
            {
                close(self, &mut open);
            }
            for layer in &chain[open.len()..] {
                let onto = open.last().map_or(self.rect, |outer| outer.canvas.rect);
                let (shown, drawn) = layer_parts(&scene.effects[*layer], onto, frame);
                open.push(Open {
                    layer: *layer,
                    shown,
                    canvas: Canvas::new(drawn, [0; 4]),
                    ink: Ink::Nothing,
                });
            }
            let index = item.index as usize;
            let mut ink = Ink::Many;
            let canvas = open.last_mut().map_or(&mut *self, |held| &mut held.canvas);
            match item.kind {
                Kind::Quad => canvas.quad(&scene.quads[index]),
                Kind::Underline => canvas.underline(&scene.underlines[index]),
                Kind::Mono => {
                    let sprite = &scene.monochrome_sprites[index];
                    canvas.glyph(sprite, painter)?;
                    let [r, g, b, _] = rgba(sprite.color);
                    ink = Ink::One([r, g, b]);
                }
                Kind::Poly => canvas.picture(&scene.polychrome_sprites[index], painter)?,
                Kind::Backdrop => {
                    let mut panes = vec![index];
                    while let Some(next) = items.next_if(|next| {
                        let next = &painter.items[*next];
                        next.kind == Kind::Backdrop && runs[next.index as usize] == runs[index]
                    }) {
                        panes.push(painter.items[next].index as usize);
                    }
                    // Glass in a layer that fades shows nothing from under it.
                    let dims = |held: &Open| scene.effects[held.layer].filter.dims();
                    let root = open.iter().rposition(dims);
                    let flat = (!open.is_empty()).then(|| {
                        let mut flat = match root {
                            Some(_) => Canvas::new(self.rect, [0; 4]),
                            None => self.clone(),
                        };
                        for held in &open[root.unwrap_or(0)..] {
                            flat.print(&held.canvas);
                        }
                        flat
                    });
                    let source = flat.as_ref().unwrap_or(self);
                    let under: Vec<(Level, f32)> = (panes.iter())
                        .map(|pane| source.under_glass(&scene.backdrops[*pane], frame))
                        .collect();
                    let canvas = open.last_mut().map_or(&mut *self, |held| &mut held.canvas);
                    for (pane, under) in panes.into_iter().zip(under) {
                        canvas.glass(&scene.backdrops[pane], under, frame);
                    }
                }
                _ => canvas.print(painter.prints.get(&place)?),
            }
            if let Some(held) = open.last_mut() {
                held.ink = held.ink.and(ink);
            }
        }
        while !open.is_empty() {
            close(self, &mut open);
        }
        Some(())
    }

    /// Whether all of `part` is there.
    pub(crate) fn holds(&self, part: Rect) -> bool {
        part.cut(self.rect) == part
    }

    /// `part` of this alone.
    pub(crate) fn part(self, part: Rect) -> Self {
        if part == self.rect {
            return self;
        }
        let row = |y: i32| -> Range<usize> {
            let start = self.at(part.x0, y);
            start..start + part.width() as usize * 4
        };
        let pixels = (part.y0..part.y1).flat_map(|y| self.pixels[row(y)].iter().copied());
        Self {
            rect: part,
            pixels: pixels.collect(),
            used: self.used.cut(part),
        }
    }
}
