//! Tells what of a frame differs from the last one Metal drew.

use gpui::{
    AtlasTile, Bounds, LayerEffect, MonochromeSprite, ScaledPixels, Scene, TransformationMatrix,
};
use gpui_util::collections::FxHashMap;
use std::hash::{Hash as _, Hasher as _};

/// Whole device pixels, from the first to one past the last.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub(crate) struct Rect {
    pub(crate) x0: i32,
    pub(crate) y0: i32,
    pub(crate) x1: i32,
    pub(crate) y1: i32,
}

impl Rect {
    pub(crate) fn around(bounds: Bounds<ScaledPixels>) -> Self {
        Self {
            x0: bounds.left().0.floor() as i32,
            y0: bounds.top().0.floor() as i32,
            x1: bounds.right().0.ceil() as i32,
            y1: bounds.bottom().0.ceil() as i32,
        }
    }
    pub(crate) fn width(self) -> i32 {
        self.x1 - self.x0
    }
    pub(crate) fn height(self) -> i32 {
        self.y1 - self.y0
    }
    pub(crate) fn grown(self, by: i32) -> Self {
        Self {
            x0: self.x0 - by,
            y0: self.y0 - by,
            x1: self.x1 + by,
            y1: self.y1 + by,
        }
    }
    /// Out to the next multiples of `step`.
    pub(crate) fn stepped(self, step: i32) -> Self {
        Self {
            x0: self.x0.div_euclid(step) * step,
            y0: self.y0.div_euclid(step) * step,
            x1: (self.x1 + step - 1).div_euclid(step) * step,
            y1: (self.y1 + step - 1).div_euclid(step) * step,
        }
    }
    pub(crate) fn area(self) -> i64 {
        i64::from(self.width().max(0)) * i64::from(self.height().max(0))
    }
    pub(crate) fn is_empty(self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }
    pub(crate) fn cut(self, other: Self) -> Self {
        Self {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        }
    }
    pub(crate) fn join(self, other: Self) -> Self {
        Self {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }
    pub(crate) fn meets(self, other: Self) -> bool {
        !self.cut(other).is_empty()
    }
}

/// In the order things that share a draw order are drawn in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub(crate) enum Kind {
    Shadow,
    Backdrop,
    Quad,
    Shader,
    Path,
    Underline,
    Mono,
    Subpixel,
    Poly,
    Surface,
    Native,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Item {
    pub(crate) order: u32,
    pub(crate) kind: Kind,
    /// Its place in the scene's list of its kind.
    pub(crate) index: u32,
    pub(crate) hash: u64,
    /// The pixels it can change.
    pub(crate) rect: Rect,
    /// Its own place, whatever its layers make of it.
    pub(crate) own: Rect,
    /// The layer it is drawn in.
    pub(crate) layer: Option<u32>,
}

impl Item {
    pub(crate) fn comes_before(&self, other: &Self) -> bool {
        (self.order, self.kind) < (other.order, other.kind)
    }
}

/// What `value` looks like to the shaders, but for the first `skip` bytes, which only place it.
fn hash_of<T>(value: &T, skip: usize, seed: u64) -> u64 {
    // SAFETY: The primitives are `repr(C)` structs of 32 bit numbers, padded by fields of their own, which the
    // renderers upload byte for byte as well.
    let bytes = unsafe {
        std::slice::from_raw_parts(std::ptr::from_ref(value).cast::<u8>(), size_of::<T>())
    };
    let mut hasher = gpui_util::collections::FxHasher::default();
    seed.hash(&mut hasher);
    hasher.write(&bytes[skip..]);
    hasher.finish()
}

fn moved(bounds: Bounds<ScaledPixels>, by: &TransformationMatrix) -> Bounds<ScaledPixels> {
    let [[xx, xy], [yx, yy]] = by.rotation_scale;
    let [tx, ty] = by.translation;
    let at = |x: f32, y: f32| (xx * x + xy * y + tx, yx * x + yy * y + ty);
    let (l, t, r, b) = (
        bounds.left().0,
        bounds.top().0,
        bounds.right().0,
        bounds.bottom().0,
    );
    let all = [at(l, t), at(r, t), at(l, b), at(r, b)];
    let pick = |pick: fn(f32, f32) -> f32, of: fn(&(f32, f32)) -> f32| {
        all.iter().map(of).reduce(pick).unwrap_or(0.)
    };
    Bounds::from_corners(
        gpui::point(
            ScaledPixels(pick(f32::min, |p| p.0)),
            ScaledPixels(pick(f32::min, |p| p.1)),
        ),
        gpui::point(
            ScaledPixels(pick(f32::max, |p| p.0)),
            ScaledPixels(pick(f32::max, |p| p.1)),
        ),
    )
}

pub(crate) fn sprite_bounds(sprite: &MonochromeSprite) -> Bounds<ScaledPixels> {
    moved(sprite.bounds, &sprite.transformation)
}

/// A layer, for what is in it: how it looks, and where it lands.
struct Layer {
    hash: u64,
    shown: Option<Rect>,
    clip: Rect,
}

fn layers(scene: &Scene) -> Vec<Layer> {
    let mut all: Vec<Layer> = Vec::with_capacity(scene.effects.len());
    for effect in &scene.effects {
        let mut hasher = gpui_util::collections::FxHasher::default();
        let LayerEffect {
            source_bounds,
            transform_origin,
            destination_bounds,
            content_mask,
            filter,
            parent,
            ..
        } = effect;
        let numbers = |bounds: &Bounds<ScaledPixels>| {
            [
                bounds.origin.x.0,
                bounds.origin.y.0,
                bounds.size.width.0,
                bounds.size.height.0,
            ]
        };
        for value in numbers(source_bounds)
            .into_iter()
            .chain(numbers(destination_bounds))
            .chain(numbers(content_mask))
            .chain(numbers(&filter.clip))
            .chain([
                transform_origin.x.0,
                transform_origin.y.0,
                filter.blur,
                filter.fade_top,
                filter.fade_bottom,
                filter.fade_left,
                filter.fade_right,
                filter.scale,
                filter.translate.x.0,
                filter.translate.y.0,
                filter.corners.top_left.0,
                filter.corners.top_right.0,
                filter.corners.bottom_left.0,
                filter.corners.bottom_right.0,
                filter.corner_smoothing,
                filter.opacity,
            ])
        {
            value.to_bits().hash(&mut hasher);
        }
        let outer = parent.and_then(|parent| all.get(parent));
        outer.map_or(0, |outer| outer.hash).hash(&mut hasher);
        let mut clip = Rect::around(effect.destination_clip());
        if let Some(outer) = outer {
            clip = clip.cut(outer.clip);
        }
        // What a blur or a move makes of its contents can land anywhere in the layer.
        let spreads = filter.blurs() || filter.transforms();
        let shown = match outer {
            Some(Layer {
                shown: Some(shown), ..
            }) => Some(*shown),
            _ => spreads.then_some(clip),
        };
        all.push(Layer {
            hash: hasher.finish(),
            shown,
            clip,
        });
    }
    all
}

/// Everything the scene draws, in the order it is drawn.
pub(crate) fn items(scene: &Scene, stamp: &dyn Fn(&AtlasTile) -> u64) -> Vec<Item> {
    let layers = layers(scene);
    let mut all = Vec::with_capacity(scene.quads.len() + scene.monochrome_sprites.len() * 2);
    let mut push =
        |order: u32, kind: Kind, index: usize, bounds: Bounds<ScaledPixels>, hash: u64| {
            let layer = scene.filtered(order);
            let own = Rect::around(bounds);
            let mut rect = own;
            let mut hash = hash;
            if let Some(layer) = layer.map(|layer| &layers[layer]) {
                rect = layer.shown.unwrap_or_else(|| rect.cut(layer.clip));
                hash = hash.rotate_left(7) ^ layer.hash;
            }
            if !rect.is_empty() {
                all.push(Item {
                    order,
                    kind,
                    index: index as u32,
                    hash,
                    rect,
                    own,
                    layer: layer.map(|layer| layer as u32),
                });
            }
        };
    for (i, p) in scene.shadows.iter().enumerate() {
        let at = p.bounds.intersect(&p.content_mask.bounds);
        push(p.order, Kind::Shadow, i, at, hash_of(p, 4, 1));
    }
    for (i, p) in scene.backdrops.iter().enumerate() {
        let at = p.bounds.intersect(&p.content_mask.bounds);
        push(p.order, Kind::Backdrop, i, at, hash_of(p, 4, 2));
    }
    for (i, p) in scene.quads.iter().enumerate() {
        let at = p.bounds.intersect(&p.content_mask.bounds);
        push(p.order, Kind::Quad, i, at, hash_of(p, 4, 3));
    }
    for (i, p) in scene.shaders.iter().enumerate() {
        let at = p.bounds.intersect(&p.content_mask.bounds);
        push(p.order, Kind::Shader, i, at, hash_of(p, 4, 4));
    }
    let (mut paints, mut curves, mut tiles) = (Vec::new(), Vec::new(), Vec::new());
    for (i, p) in scene.paths.iter().enumerate() {
        p.append_to(&mut paints, &mut curves, &mut tiles);
        let mut hash = 5;
        for paint in &paints {
            hash = hash_of(paint, 0, hash);
        }
        for curve in &curves {
            hash = hash_of(curve, 0, hash);
        }
        paints.clear();
        curves.clear();
        tiles.clear();
        push(p.order(), Kind::Path, i, p.bounds(), hash);
    }
    for (i, p) in scene.underlines.iter().enumerate() {
        let at = p.bounds.intersect(&p.content_mask.bounds);
        push(p.order, Kind::Underline, i, at, hash_of(p, 4, 6));
    }
    for (i, p) in scene.monochrome_sprites.iter().enumerate() {
        let at = sprite_bounds(p).intersect(&p.content_mask.bounds);
        // Its order and the animation that moves it are numbers of this frame alone.
        push(p.order, Kind::Mono, i, at, hash_of(p, 8, stamp(&p.tile)));
    }
    for (i, p) in scene.subpixel_sprites.iter().enumerate() {
        let at = p.bounds.intersect(&p.content_mask.bounds);
        push(
            p.order,
            Kind::Subpixel,
            i,
            at,
            hash_of(p, 4, stamp(&p.tile)),
        );
    }
    for (i, p) in scene.polychrome_sprites.iter().enumerate() {
        let at = p.bounds.intersect(&p.content_mask.bounds);
        push(p.order, Kind::Poly, i, at, hash_of(p, 4, stamp(&p.tile)));
    }
    for (i, p) in scene.surfaces.iter().enumerate() {
        let at = p.bounds.intersect(&p.content_mask.bounds);
        let buffer = objc2_core_foundation::CFRetained::as_ptr(&p.image_buffer).as_ptr();
        let hash = hash_of(
            &p.content_mask,
            0,
            hash_of(&p.bounds, 0, buffer as usize as u64),
        );
        push(p.order, Kind::Surface, i, at, hash);
    }
    for (i, p) in scene.native_views.iter().enumerate() {
        push(p.order, Kind::Native, i, p.bounds, i as u64);
    }
    all.sort_by_key(|item| (item.order, item.kind, item.index));
    all
}

/// What `now` has that `then` had not, by index, and what is gone. Something that lay under another thing and lies over
/// it now, or the other way round, counts as both. `reach` is all that an item shows something of, which for a pane of
/// glass is more than itself.
pub(crate) fn changes(
    then: &[Item],
    now: &[Item],
    reach: impl Fn(&Item) -> Rect,
) -> (Vec<usize>, Vec<Item>) {
    let mut had: FxHashMap<u64, Vec<usize>> = FxHashMap::default();
    // Backwards, so that the first of those that are alike is taken first.
    for (index, item) in then.iter().enumerate().rev() {
        had.entry(item.hash).or_default().push(index);
    }
    let (mut new, mut gone) = (Vec::new(), Vec::new());
    let mut kept: Vec<(usize, Rect)> = Vec::with_capacity(now.len());
    let mut last = 0;
    for (index, item) in now.iter().enumerate() {
        let Some(before) = had.get_mut(&item.hash).and_then(Vec::pop) else {
            new.push(index);
            continue;
        };
        let reaches = reach(item);
        let passed = |(other, rect): &(usize, Rect)| *other > before && rect.meets(reaches);
        if before < last && kept.iter().any(passed) {
            new.push(index);
            gone.push(then[before]);
        }
        last = last.max(before);
        kept.push((before, reaches));
    }
    gone.extend(had.into_values().flatten().map(|index| then[index]));
    (new, gone)
}
