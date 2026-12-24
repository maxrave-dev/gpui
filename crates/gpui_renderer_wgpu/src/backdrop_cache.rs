//! Keeps the blurred image a run of backdrops samples when nothing under it changed, so a frame
//! whose frosted surfaces stand over still content draws them from that copy instead of
//! blurring the frame again and breaking its pass around the blur.

use gpui::{AtlasTextureId, Bounds, DrawOrder, LayerEffect, PaintedPath, ScaledPixels, Scene};
use gpui_util::collections::{FxHashMap, FxHasher};
use smallvec::SmallVec;
use std::hash::Hasher as _;

use crate::layer_cache::{Innermost, push, push_bounds, push_layer_look};

/// How many `Kept` targets each blur level has. Backdrops that stand over each other sample the
/// same texels of the frame, each a blur of its own, so they are kept in different ones.
pub(crate) const SHEETS: usize = 2;

/// The texels each backdrop of a run samples: left, top, width and height.
pub(crate) type Regions = SmallVec<[[u32; 4]; 4]>;

/// What a frame does with one run of backdrops.
#[derive(Clone)]
pub(crate) enum Plan {
    /// Blurs what lies under the run as usual.
    Draw,
    /// Blurs as usual, then copies the parts of the result the run samples into a kept target,
    /// once the frame found the sheet that has room for them, and keeps them under this key.
    Record {
        hash: u64,
        key: Vec<u8>,
        sheet: Option<usize>,
    },
    /// Samples the kept target, which holds the blur an earlier frame made of the same content.
    Reuse { sheet: usize },
}

impl Plan {
    /// The sheet the frame reads or writes for the run.
    pub(crate) fn sheet(&self) -> Option<usize> {
        match self {
            Self::Draw => None,
            Self::Record { sheet, .. } => *sheet,
            Self::Reuse { sheet } => Some(*sheet),
        }
    }
}

/// One kept blur: which part of the kept target holds it and what it was made from.
struct Entry {
    /// Everything the blur follows from. An entry is reused only for equal bytes, so a colliding
    /// hash never shows the wrong surface.
    key: Vec<u8>,
    /// How many times smaller than the frame the kept target is, as a power of two.
    level: usize,
    /// Which of the level's kept targets holds it.
    sheet: usize,
    /// The texels of the kept target the copy holds.
    regions: Regions,
    /// Whether the frame being recorded reused or recorded the entry.
    used: bool,
}

/// The kept blurs, with what each run of backdrops was keyed with last.
#[derive(Default)]
pub(crate) struct BackdropCache {
    entries: FxHashMap<u64, Entry>,
    /// The runs of backdrops by their place in the frame.
    runs: Vec<Run>,
    /// Counts frames, to key runs that keep changing only now and then.
    frame: u32,
}

/// What a run of backdrops was keyed with the last time it was.
#[derive(Default)]
struct Run {
    key: Vec<u8>,
    hash: u64,
    /// How many times in a row its key changed.
    changes: u32,
    /// Whether the entry kept under `hash` is known to hold `key`, because the key has not
    /// changed since that entry was recorded or last compared.
    matches: bool,
}

/// A run whose key changed this many times in a row is keyed only every `RESAMPLE` frames, which
/// spares a frame that scrolls what lies under it from building a key it cannot use.
const SETTLING: u32 = 2;
const RESAMPLE: u32 = 8;

/// How far from a backdrop, in sigmas of its blur, a change still blurs it again. All that lies
/// further out weighs 0.6 % of what its edge shows, and less inwards, which no eye tells apart,
/// while a list that scrolls past a frosted panel at that distance would blur it every frame.
pub(crate) const SEEN: f32 = 2.5;

/// How much of a layer's contents can reach the pixels a backdrop blurs.
#[derive(Clone, Copy)]
enum Reach {
    /// None of it: the layer's composite lands nowhere near.
    Out,
    /// What lies within this area of the layer's own target.
    Within(Bounds<ScaledPixels>),
    /// All of it, since the layer is moved or scaled on its way back.
    All,
}

/// A primitive kind, as written into a key and sorted among the others by draw order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum Item {
    LayerClose,
    LayerOpen,
    Shadow,
    Quad,
    Shader,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    Backdrop,
}

/// Scratch space for building keys, kept between frames for its allocations.
#[derive(Default)]
pub(crate) struct KeyScratch {
    reach: Vec<Reach>,
    items: Vec<(DrawOrder, Item, u32)>,
    pub(crate) textures: SmallVec<[AtlasTextureId; 4]>,
}

impl BackdropCache {
    /// Starts a frame: no entry is used yet.
    pub(crate) fn begin(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        for entry in self.entries.values_mut() {
            entry.used = false;
        }
    }

    /// Whether the frame keys the `run`th run of backdrops. A run whose key keeps changing is
    /// keyed only every few frames.
    pub(crate) fn keys(&self, run: usize) -> bool {
        self.runs
            .get(run)
            .is_none_or(|run| run.changes < SETTLING || self.frame.is_multiple_of(RESAMPLE))
    }

    /// Decides what the frame does with the `run`th run of backdrops, whose key is `key`, its blur
    /// read within `regions` of the target `level` times smaller than the frame, and returns the
    /// key's hash with it. A run is copied only once its key held since it was last keyed, so
    /// backdrops over moving content cost no copies.
    pub(crate) fn plan(
        &mut self,
        run: usize,
        key: &[u8],
        level: usize,
        regions: &Regions,
    ) -> (Plan, u64) {
        if self.runs.len() <= run {
            self.runs.resize_with(run + 1, Run::default);
        }
        let last = &mut self.runs[run];
        let held = last.key == key;
        if !held {
            last.key.clear();
            last.key.extend_from_slice(key);
            last.hash = hash(key);
            last.matches = false;
        }
        last.changes = match held {
            true => 0,
            false => last.changes.saturating_add(1),
        };
        let hash = last.hash;
        if let Some(entry) = self.entries.get_mut(&hash)
            && entry.level == level
            && entry.regions == *regions
            && (last.matches || entry.key == key)
        {
            entry.used = true;
            last.matches = true;
            return (Plan::Reuse { sheet: entry.sheet }, hash);
        }
        last.matches = false;
        let plan = match held && !regions.is_empty() {
            true => Plan::Record {
                hash,
                key: key.to_vec(),
                sheet: None,
            },
            false => Plan::Draw,
        };
        (plan, hash)
    }

    /// Counts a frame that did not key the `run`th run.
    pub(crate) fn skip(&mut self, run: usize) {
        if let Some(run) = self.runs.get_mut(run) {
            run.changes = run.changes.saturating_add(1);
        }
    }

    /// Keeps the copy just made of `regions` of the kept target `level` and `sheet` for the
    /// `run`th run of backdrops, dropping every entry the copy wrote over.
    pub(crate) fn insert(
        &mut self,
        run: usize,
        hash: u64,
        key: Vec<u8>,
        level: usize,
        sheet: usize,
        regions: Regions,
    ) {
        if let Some(run) = self.runs.get_mut(run) {
            run.matches = run.hash == hash;
        }
        self.entries.retain(|_, entry| {
            entry.level != level || entry.sheet != sheet || !any_overlap(&entry.regions, &regions)
        });
        self.entries.insert(
            hash,
            Entry {
                key,
                level,
                sheet,
                regions,
                used: true,
            },
        );
    }

    /// How many blurs are kept.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Ends a frame: drops every entry it neither reused nor recorded.
    pub(crate) fn finish(&mut self) {
        self.entries.retain(|_, entry| entry.used);
    }

    /// Drops every entry, as when the kept targets are released or the frame changes size.
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.runs.clear();
    }
}

/// Whether two regions of one target share a texel.
pub(crate) fn overlaps(a: [u32; 4], b: [u32; 4]) -> bool {
    a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3]
}

/// Whether any region of `a` shares a texel with one of `b`.
pub(crate) fn any_overlap(a: &[[u32; 4]], b: &[[u32; 4]]) -> bool {
    a.iter().any(|a| b.iter().any(|b| overlaps(*a, *b)))
}

/// Writes into `key` everything the frame holds within `region` before `order`, where a run of
/// backdrops starting at `order` blurs it: every primitive drawn there, in draw order, and every
/// layer whose composite lands there with as much of its contents as can reach it. A layer that
/// blurs adds what lies within its blur's reach, a moved or scaled one all of its contents.
/// Orders themselves are left out, since only the order of what is drawn there matters, so the
/// key holds while anything elsewhere in the frame comes and goes. `first` is the index of the
/// run's first backdrop, and `earlier` gives the key hash of each earlier run by the index of its
/// own, `None` for one that had none: backdrops that blur differently are runs of their own even
/// where they share an order.
/// Collects the atlas textures its sprites sample into `scratch.textures`, whose generations the
/// caller adds. Returns false when the run cannot be kept: it lies inside a layer, or what it
/// covers includes a path or an earlier run without a key.
pub(crate) fn write_key(
    scene: &Scene,
    order: DrawOrder,
    first: usize,
    region: Bounds<ScaledPixels>,
    earlier: &[(usize, Option<u64>)],
    scratch: &mut KeyScratch,
    key: &mut Vec<u8>,
) -> bool {
    key.clear();
    scratch.textures.clear();
    scratch.items.clear();
    if scene.filtered(order).is_some() {
        return false;
    }
    push_bounds(key, region);

    // Every layer before the run, outermost first, has closed by the time the run draws.
    let reach = &mut scratch.reach;
    reach.clear();
    for (index, layer) in scene.effects.iter().enumerate() {
        if layer.start >= order {
            break;
        }
        let outer = match layer.parent {
            Some(parent) if parent < index => reach[parent],
            Some(_) => return false,
            None => Reach::Within(region),
        };
        reach.push(layer_reach(layer, outer));
    }
    let reach = &scratch.reach;
    let items = &mut scratch.items;
    // Everything any primitive has to reach to count, so most of the frame is passed over
    // without finding the layer that holds it.
    let mut cover = region;
    let mut anywhere = false;
    for area in reach.iter() {
        match area {
            Reach::Out => {}
            Reach::Within(area) => cover = cover.union(area),
            Reach::All => anywhere = true,
        }
    }
    let touches =
        |reach: Reach, bounds: Bounds<ScaledPixels>, mask: Bounds<ScaledPixels>| match reach {
            Reach::Out => false,
            Reach::All => true,
            Reach::Within(area) => meets(&bounds, &mask, &area),
        };

    for (index, layer) in scene.effects.iter().enumerate() {
        if layer.start >= order {
            break;
        }
        if !matches!(reach[index], Reach::Out) {
            items.push((layer.start, Item::LayerOpen, index as u32));
            items.push((layer.end, Item::LayerClose, u32::MAX - index as u32));
        }
    }
    // Each list is sorted by order, so one sweep over it finds the innermost layer of every
    // primitive. A primitive whose bounds keep clear of everything that counts is passed over
    // first, which is most of the frame. A transformed sprite is looked for where its matrix puts
    // it.
    macro_rules! gather {
        ($list:expr, $item:expr, $lands:expr) => {
            let before = $list.partition_point(|primitive| primitive.order < order);
            gather!($list, before, $item, $lands)
        };
        ($list:expr, $before:expr, $item:expr, $lands:expr) => {
            let mut innermost = Innermost::default();
            for (index, primitive) in $list[..$before].iter().enumerate() {
                let bounds: Bounds<ScaledPixels> = ($lands)(primitive);
                if !anywhere && !near(&bounds, &cover) {
                    continue;
                }
                let reach = match innermost.at(scene, primitive.order) {
                    Some(layer) => reach.get(layer).copied().unwrap_or(Reach::All),
                    None => Reach::Within(region),
                };
                if touches(reach, bounds, primitive.content_mask.bounds) {
                    items.push((primitive.order, $item, index as u32));
                }
            }
        };
    }
    gather!(scene.shadows, Item::Shadow, |p: &gpui::Shadow| p.bounds);
    gather!(scene.quads, Item::Quad, |p: &gpui::Quad| p.bounds);
    gather!(scene.shaders, Item::Shader, |p: &gpui::ShaderQuad| p.bounds);
    gather!(scene.underlines, Item::Underline, |p: &gpui::Underline| p
        .bounds);
    gather!(
        scene.monochrome_sprites,
        Item::MonochromeSprite,
        |p: &gpui::MonochromeSprite| lands(p.bounds, &p.transformation)
    );
    gather!(
        scene.subpixel_sprites,
        Item::SubpixelSprite,
        |p: &gpui::SubpixelSprite| lands(p.bounds, &p.transformation)
    );
    gather!(
        scene.polychrome_sprites,
        Item::PolychromeSprite,
        |p: &gpui::PolychromeSprite| p.bounds
    );
    // Every backdrop before the run is drawn before it, those of its own order among them.
    gather!(
        scene.backdrops,
        first,
        Item::Backdrop,
        |p: &gpui::Backdrop| p.bounds
    );
    let paths = scene.paths.partition_point(|path| path.order() < order);
    if scene.paths[..paths].iter().any(|path: &PaintedPath| {
        let reach = match scene.filtered(path.order()) {
            Some(layer) => reach.get(layer).copied().unwrap_or(Reach::All),
            None => Reach::Within(region),
        };
        touches(reach, path.bounds(), path.bounds())
    }) {
        return false;
    }

    // Each kind's items are in order already, which a stable sort merges in a few passes.
    items.sort();
    push(key, &(items.len() as u32));
    for &(_, item, index) in items.iter() {
        push(key, &(item as u8));
        match item {
            Item::LayerOpen => push_layer_look(key, &scene.effects[index as usize], 0.),
            Item::LayerClose => {}
            Item::Shadow => {
                let mut plain = scene.shadows[index as usize];
                plain.order = 0;
                push(key, &plain);
            }
            Item::Quad => {
                let mut plain = scene.quads[index as usize];
                plain.order = 0;
                push(key, &plain);
            }
            Item::Shader => {
                let mut plain = scene.shaders[index as usize];
                plain.order = 0;
                push(key, &plain);
            }
            Item::Underline => {
                let mut plain = scene.underlines[index as usize];
                plain.order = 0;
                push(key, &plain);
            }
            Item::MonochromeSprite => {
                let mut plain = scene.monochrome_sprites[index as usize];
                plain.order = 0;
                plain.animation = gpui::SpriteAnimationId::NONE;
                note_texture(&mut scratch.textures, plain.tile.texture_id);
                push(key, &plain);
            }
            Item::SubpixelSprite => {
                let mut plain = scene.subpixel_sprites[index as usize];
                plain.order = 0;
                note_texture(&mut scratch.textures, plain.tile.texture_id);
                push(key, &plain);
            }
            Item::PolychromeSprite => {
                let mut plain = scene.polychrome_sprites[index as usize];
                plain.order = 0;
                note_texture(&mut scratch.textures, plain.tile.texture_id);
                push(key, &plain);
            }
            Item::Backdrop => {
                let mut plain = scene.backdrops[index as usize];
                // What an earlier run shows follows from what lies under it, which its own key
                // holds.
                let run = earlier.partition_point(|(start, _)| *start <= index as usize);
                let Some(Some(hash)) = run.checked_sub(1).map(|run| earlier[run].1) else {
                    return false;
                };
                push(key, &hash);
                plain.order = 0;
                push(key, &plain);
            }
        }
    }
    true
}

/// How much of `layer`'s contents can reach the area its parent's contents are read within.
fn layer_reach(layer: &LayerEffect, outer: Reach) -> Reach {
    let area = match outer {
        Reach::Out => return Reach::Out,
        Reach::All => return Reach::All,
        Reach::Within(area) => area,
    };
    let margin = ScaledPixels(match layer.filter.blurs() {
        true => {
            gpui::BlurPasses::for_sigma(layer.filter.blur)
                .source_margin()
                .0
                + 2.
        }
        false => 2.,
    });
    let footprint = layer
        .destination_scissor_bounds(layer.destination_clip())
        .dilate(margin);
    if !footprint.intersects(&area) {
        return Reach::Out;
    }
    match layer.filter.transforms() {
        true => Reach::All,
        false => Reach::Within(area.dilate(margin)),
    }
}

/// Whether `bounds`, grown by a pixel for rounding, reaches into `area`.
#[inline]
fn near(bounds: &Bounds<ScaledPixels>, area: &Bounds<ScaledPixels>) -> bool {
    bounds.origin.x.0 - 1. < area.origin.x.0 + area.size.width.0
        && bounds.origin.x.0 + bounds.size.width.0 + 1. > area.origin.x.0
        && bounds.origin.y.0 - 1. < area.origin.y.0 + area.size.height.0
        && bounds.origin.y.0 + bounds.size.height.0 + 1. > area.origin.y.0
}

/// The area a sprite's matrix puts it within, as `to_device_position_transformed` places its
/// corners.
#[inline]
fn lands(
    bounds: Bounds<ScaledPixels>,
    matrix: &gpui::TransformationMatrix,
) -> Bounds<ScaledPixels> {
    let [[a, b], [c, d]] = matrix.rotation_scale;
    let [x, y] = matrix.translation;
    if a == 1. && b == 0. && c == 0. && d == 1. && x == 0. && y == 0. {
        return bounds;
    }
    let (width, height) = (bounds.size.width.0 / 2., bounds.size.height.0 / 2.);
    let center = (bounds.origin.x.0 + width, bounds.origin.y.0 + height);
    let half = (
        (a * width).abs() + (b * height).abs(),
        (c * width).abs() + (d * height).abs(),
    );
    Bounds {
        origin: gpui::point(
            ScaledPixels(a * center.0 + b * center.1 + x - half.0),
            ScaledPixels(c * center.0 + d * center.1 + y - half.1),
        ),
        size: gpui::size(ScaledPixels(half.0 * 2.), ScaledPixels(half.1 * 2.)),
    }
}

/// Whether what a primitive drawn within `bounds`, grown by a pixel for rounding, and clipped to
/// `mask` lands on can reach into `area`.
#[inline]
fn meets(
    bounds: &Bounds<ScaledPixels>,
    mask: &Bounds<ScaledPixels>,
    area: &Bounds<ScaledPixels>,
) -> bool {
    let left = (bounds.origin.x.0 - 1.)
        .max(mask.origin.x.0)
        .max(area.origin.x.0);
    let top = (bounds.origin.y.0 - 1.)
        .max(mask.origin.y.0)
        .max(area.origin.y.0);
    let right = (bounds.origin.x.0 + bounds.size.width.0 + 1.)
        .min(mask.origin.x.0 + mask.size.width.0)
        .min(area.origin.x.0 + area.size.width.0);
    let bottom = (bounds.origin.y.0 + bounds.size.height.0 + 1.)
        .min(mask.origin.y.0 + mask.size.height.0)
        .min(area.origin.y.0 + area.size.height.0);
    left < right && top < bottom
}

fn note_texture(textures: &mut SmallVec<[AtlasTextureId; 4]>, id: AtlasTextureId) {
    if !textures.contains(&id) {
        textures.push(id);
    }
}

/// The hash a key is kept under.
pub(crate) fn hash(key: &[u8]) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write(key);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Radians, TransformationMatrix, point, size};

    /// A turned or scaled sprite counts where it lands, not everywhere.
    #[test]
    fn a_turned_sprite_lands_around_its_center() {
        let bounds = Bounds {
            origin: point(ScaledPixels(100.), ScaledPixels(40.)),
            size: size(ScaledPixels(20.), ScaledPixels(10.)),
        };
        let turned = TransformationMatrix::unit()
            .translate(bounds.center())
            .rotate(Radians(std::f32::consts::FRAC_PI_2))
            .translate(point(ScaledPixels(-110.), ScaledPixels(-45.)));
        let landed = lands(bounds, &turned);
        for (got, wanted) in [
            (landed.origin.x.0, 105.),
            (landed.origin.y.0, 35.),
            (landed.size.width.0, 10.),
            (landed.size.height.0, 20.),
        ] {
            assert!((got - wanted).abs() < 0.01, "{landed:?}");
        }
        assert!(lands(bounds, &TransformationMatrix::unit()) == bounds);
    }
}
