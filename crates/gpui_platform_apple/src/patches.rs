//! Lays pictures over the last frame Metal drew, for as long as only parts of the window move that the CPU can paint.
//!
//! The driver keeps about a hundred megabytes for a process that draws with Metal, however little it draws, and gives
//! them back two or three seconds after it stops. A line of text that scrolls or a time that ticks would hold them for
//! as long as it does. So what moves is painted by the CPU, over a picture of what lies under it, and Core Animation
//! puts that on the screen.

use crate::{
    metal_atlas::MetalAtlas,
    paint::{
        Canvas, Painter, Tiles, glass_reach, glass_source, paints_glass, paints_layer,
        paints_picture, paints_quad,
    },
    still::{Item, Kind, Rect, changes, items},
};
use dispatch2::DispatchQueue;
use gpui::{Backdrop, DevicePixels, Scene, Size};
use gpui_util::collections::{FxHashMap, FxHashSet, FxHasher};
use objc2::rc::Retained;
use objc2_core_foundation::{CFRetained, CGPoint, CGRect, CGSize};
use objc2_core_graphics::{
    CGBitmapInfo, CGColorRenderingIntent, CGColorSpace, CGDataProvider, CGImage, CGImageAlphaInfo,
    CGImageByteOrderInfo,
};
use objc2_quartz_core::{CALayer, CAMetalLayer, CATransaction, kCAFilterNearest};
use std::{
    ffi::c_void,
    hash::{Hash as _, Hasher as _},
    ops::Range,
    ptr::NonNull,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

/// The window has to have moved this little for this long before Metal rests.
const CALM: Duration = Duration::from_millis(500);
/// How long it draws on after it was asked for too many pictures of what lies under the things that move.
const UNREST: Duration = Duration::from_secs(2);
/// So many frames in a row that each take the CPU this long are more than it can do: Metal takes over for a while.
const SLOW: Duration = Duration::from_millis(25);
const SLOW_FRAMES: u32 = 8;
const REST: Duration = Duration::from_secs(10);
/// How many of those it takes within `UNREST`. A page that has just come up starts one text after the other.
const PICTURES: usize = 24;
/// Without a frame of Metal's for this long, what only such frames need is given back.
const IDLE: Duration = Duration::from_secs(2);
/// A frame of Metal's is on the screen after this long, whether the system said so or not.
const ARRIVAL: Duration = Duration::from_millis(100);
/// How long after the user did something what moves is taken for their doing: they watch it, and Metal is the smoothest.
const TOUCHED: Duration = Duration::from_millis(700);
/// The most pixels all the patches have together, and how many there are.
const AREA: i64 = 9_000_000;
const PATCHES: usize = 256;
/// The most there is to paint for one frame, in pixels of a flat color.
const WORK: i64 = 120_000_000;
/// Both of these for what the user does.
const AREA_TOUCHED: i64 = 1_600_000;
const WORK_TOUCHED: i64 = 12_000_000;
/// Things that move this near to each other share a patch, and a patch starts and ends on such a step, so that one
/// around a text does not grow with every other text.
const STEP: i32 = 32;
/// Where more than this moves, it is cut into cells that stay where they are, and only those in which something moves are
/// painted.
const PART: i64 = 160_000;
const CELL: (i32, i32) = (512, 128);
/// What rests under what moves is painted anew if that has not moved for this long.
const RESTED: Duration = Duration::from_secs(1);

/// A part of the window and what is on it.
struct Region {
    rect: Rect,
    /// What has to be painted for that, since a pane of glass shows what lies around it.
    ground: Rect,
    /// Where it differs from the last frame of Metal's.
    moved: Vec<Rect>,
    /// What touches the ground, in order: first what Metal takes a picture of, then what rests, then what moves.
    items: Vec<usize>,
    floor: usize,
    rest: usize,
    /// What of the last two only Metal can draw.
    prints: Vec<Print>,
    /// Everything the look of the floor depends on.
    reads: Vec<usize>,
    floor_hash: u64,
    rest_hash: u64,
    top_hash: u64,
}

/// Something that stands still over what moves. It is drawn once, on nothing.
struct Print {
    /// Which of the items it is.
    at: usize,
    hash: u64,
    rect: Rect,
}

/// A pane of glass.
#[derive(Clone, Copy)]
struct Pane {
    /// Which of the items it is.
    at: usize,
    /// What it shows something of.
    reach: Rect,
    /// Whether the CPU can paint it.
    paints: bool,
}

#[derive(Default)]
struct Contents {
    items: Vec<Item>,
    panes: Vec<Pane>,
    /// For each backdrop of the scene the first of those that are drawn together with it.
    runs: Vec<u32>,
    /// For each item the first of those that are drawn as one with it: all of the outermost layer it is in, or the glass
    /// that shows the same as it.
    units: Vec<usize>,
    /// For each item whether the CPU can paint it.
    paints: Vec<bool>,
}

impl Contents {
    fn new(scene: &Scene, frame: Size<DevicePixels>, atlas: &MetalAtlas) -> Self {
        let items = atlas.with_stamps(|stamp| items(scene, stamp));
        let is_glass = |item: &Item| item.kind == Kind::Backdrop;
        let blur = |item: &Item| scene.backdrops[item.index as usize].blur;
        let mut runs = vec![0; scene.backdrops.len()];
        for run in items.chunk_by(|one, next| {
            is_glass(one)
                && is_glass(next)
                && (one.order, one.layer) == (next.order, next.layer)
                && blur(one) == blur(next)
        }) {
            for item in run.iter().filter(|item| is_glass(item)) {
                runs[item.index as usize] = run[0].index;
            }
        }
        let panes = items
            .iter()
            .enumerate()
            .filter(|(_, item)| is_glass(item))
            .map(|(at, item)| {
                let pane = &scene.backdrops[item.index as usize];
                Pane {
                    at,
                    reach: glass_reach(pane, item.rect, frame),
                    paints: paints_pane(scene, item),
                }
            });
        let mut units: Vec<usize> = Vec::with_capacity(items.len());
        for (at, item) in items.iter().enumerate() {
            let same = at.checked_sub(1).filter(|before| {
                let before = &items[*before];
                match outermost(scene, item) {
                    Some(layer) => outermost(scene, before) == Some(layer),
                    None => {
                        let run = |item: &Item| runs[item.index as usize];
                        before.layer.is_none()
                            && is_glass(item)
                            && is_glass(before)
                            && run(item) == run(before)
                    }
                }
            });
            units.push(same.map_or(at, |before| units[before]));
        }
        let paints = |item: &Item| match item.kind {
            Kind::Backdrop => paints_pane(scene, item),
            _ => paints(scene, item),
        };
        Self {
            panes: panes.collect(),
            units,
            paints: items.iter().map(paints).collect(),
            items,
            runs,
        }
    }
}

/// What a patch lies on.
#[derive(Clone, Copy)]
struct Floor {
    rect: Rect,
    ground: Rect,
    /// How many of the ground's items the floor holds.
    items: usize,
    hash: u64,
}

impl Contents {
    /// Whether there is glass in the layers this unit is.
    fn has_glass(&self, unit: usize) -> bool {
        self.panes.iter().any(|pane| self.units[pane.at] == unit)
    }
}

struct Patch {
    on: Floor,
    /// What Metal drew of the floor.
    floor: Option<Canvas>,
    rest_hash: u64,
    /// The floor with what rests on it, once that has stayed the same for a frame.
    rest: Option<Canvas>,
    top_hash: u64,
    painted: Instant,
    layer: Retained<CALayer>,
    #[cfg(test)]
    top: Canvas,
}

impl Patch {
    fn new(rect: Rect, painted: Instant, layer: Retained<CALayer>) -> Self {
        Self {
            on: Floor {
                rect,
                ground: rect,
                items: 0,
                hash: 0,
            },
            floor: None,
            rest_hash: 0,
            rest: None,
            top_hash: 0,
            painted,
            layer,
            #[cfg(test)]
            top: Canvas::new(rect, [0; 4]),
        }
    }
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
    /// How many of the last frames were slow.
    slow: u32,
    /// When the user last did something.
    pub(crate) touched: Option<Instant>,
    /// Whether nothing shows through the window.
    pub(crate) opaque: bool,
    /// Whether the next frame has to be one of Metal's if nothing changed.
    pub(crate) insisted: bool,
    /// When Metal was asked for pictures.
    pictures: Vec<Instant>,
    /// When Metal last drew anything.
    pub(crate) drew: Option<Instant>,
    shown: Vec<Patch>,
    /// What lies over things that move and only Metal can draw.
    prints: FxHashMap<u64, Canvas>,
    /// Layers the CPU painted for the last frame, by what is in them.
    layers: FxHashMap<u64, Canvas>,
    tiles: Tiles,
    /// Since when a frame of Metal's is on its way to the screen that has what the patches show, and whether it got
    /// there.
    leaving: Option<(Instant, Arc<AtomicBool>)>,
    colors: Option<Retained<CGColorSpace>>,
}

/// Draws a scene with Metal where nobody sees it, and gives back these parts of the frame: as the window has it, or
/// `alone`, with nothing where nothing is drawn.
pub(crate) trait Camera {
    fn picture(&mut self, scene: &Scene, parts: &[Rect], alone: bool) -> Option<Vec<Canvas>>;
}

fn hash<'a>(items: impl Iterator<Item = &'a Item>) -> u64 {
    let mut hasher = FxHasher::default();
    for item in items {
        item.hash.hash(&mut hasher);
    }
    // Never the same as that of nothing at all.
    hasher.finish() | 1
}

/// Whether the CPU can paint an item, but for glass.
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

/// Whether the CPU can paint a pane of glass: not in a layer that is blurred or moved, where it shows what is under it
/// in another place.
fn paints_pane(scene: &Scene, item: &Item) -> bool {
    let chain = item.layer.map(|layer| scene.filter_chain(layer as usize));
    paints_glass(&scene.backdrops[item.index as usize])
        && chain.unwrap_or_default().into_iter().all(|layer| {
            let layer = &scene.effects[layer];
            paints_layer(layer) && !layer.filter.blurs() && !layer.filter.transforms()
        })
}

/// Whether a picture of an item alone is as good as the item. That of one that shows what lies under it is not.
fn prints(item: &Item) -> bool {
    !matches!(
        item.kind,
        Kind::Backdrop | Kind::Subpixel | Kind::Surface | Kind::Native
    )
}

/// The layer an item is in that no other layer holds.
fn outermost(scene: &Scene, item: &Item) -> Option<usize> {
    let mut layer = item.layer? as usize;
    while let Some(parent) = scene.effects[layer].parent {
        layer = parent;
    }
    Some(layer)
}

/// What is drawn as one with the item at `at` of these.
fn unit(contents: &Contents, items: &[usize], at: usize) -> Range<usize> {
    let one = contents.units[items[at]];
    let is_other = |index: &usize| contents.units[*index] != one;
    let start = items[..at].iter().rposition(is_other);
    let end = items[at..].iter().position(is_other);
    start.map_or(0, |start| start + 1)..end.map_or(items.len(), |end| at + end)
}

/// The cells that these touch.
fn cells(rects: impl Iterator<Item = Rect>, frame: Rect) -> impl Iterator<Item = Rect> {
    let (wide, high) = CELL;
    let mut all = std::collections::BTreeSet::new();
    for rect in rects.map(|rect| rect.cut(frame)) {
        if rect.is_empty() {
            continue;
        }
        for row in rect.y0 / high..=(rect.y1 - 1) / high {
            let across = rect.x0 / wide..=(rect.x1 - 1) / wide;
            all.extend(across.map(|column| (row, column)));
        }
    }
    all.into_iter().map(move |(row, column)| {
        Rect {
            x0: column * wide,
            y0: row * high,
            x1: (column + 1) * wide,
            y1: (row + 1) * high,
        }
        .cut(frame)
    })
}

/// The patches that cover these rects, `shown` among them: one for all that lie near each other, or cells where that
/// would be a large one. None if they come to more than `most`.
fn parts(moved: &[Rect], shown: &[Rect], frame: Rect, most: i64) -> Option<Vec<Rect>> {
    let mut groups: Vec<Rect> = Vec::new();
    for rect in shown.iter().chain(moved) {
        let mut all = rect.stepped(STEP).cut(frame);
        if all.is_empty() {
            continue;
        }
        while let Some(near) = groups.iter().position(|other| other.meets(all)) {
            all = all.join(groups.swap_remove(near));
        }
        groups.push(all);
    }
    let is_cell = |rect: &Rect| cells(std::iter::once(*rect), frame).eq([*rect]);
    let mut parts = Vec::new();
    for all in groups {
        let held = |rects: &'_ [Rect]| -> Vec<Rect> {
            let held = rects.iter().filter(|rect| rect.meets(all));
            held.copied().collect()
        };
        let there = held(shown);
        if there.contains(&all) || all.area() <= PART && !there.iter().any(is_cell) {
            parts.push(all);
        } else {
            parts.extend(cells(there.into_iter().chain(held(moved)), frame));
        }
    }
    let area = parts.iter().map(|rect| rect.area()).sum::<i64>();
    (parts.len() <= PATCHES && area <= most).then_some(parts)
}

/// The parts of the window that differ from `then`, or are patched already, and what is on each. None if the CPU
/// cannot paint what moves there.
fn plan(
    scene: &Scene,
    contents: &Contents,
    then: &Contents,
    shown: &[Floor],
    size: Size<DevicePixels>,
    most: i64,
) -> Option<Vec<Region>> {
    let frame = Rect {
        x0: 0,
        y0: 0,
        x1: size.width.0,
        y1: size.height.0,
    };
    let now = &contents.items;
    let panes: FxHashMap<u32, Rect> = (contents.panes.iter())
        .map(|pane| (now[pane.at].index, pane.reach))
        .collect();
    let (new, gone) = changes(&then.items, now, |item| match item.kind {
        Kind::Backdrop => panes[&item.index],
        _ => item.rect,
    });
    let left = gone.iter().map(|item| item.rect);
    let mut moved: Vec<Rect> = new
        .iter()
        .map(|index| now[*index].rect)
        .chain(left)
        .collect();
    let mut restless: FxHashSet<usize> = new.iter().copied().collect();
    // Glass over what moves moves with it, and so does glass over that.
    let mut over = new;
    for pane in &contents.panes {
        let shows = |index: &usize| {
            now[*index].comes_before(&now[pane.at]) && now[*index].rect.meets(pane.reach)
        };
        let moves = restless.contains(&pane.at)
            || over.iter().any(shows)
            || gone.iter().any(|item| item.rect.meets(pane.reach));
        if !moves {
            continue;
        }
        if !pane.paints {
            return None;
        }
        if restless.insert(pane.at) {
            moved.push(now[pane.at].rect);
            over.push(pane.at);
        }
    }
    // What is in a layer that is blurred has all of it for its rect.
    moved.sort_unstable();
    moved.dedup();
    let patched: Vec<Rect> = shown.iter().map(|floor| floor.rect).collect();
    let parts = parts(&moved, &patched, frame, most)?;
    let backdrops = &scene.backdrops;
    each(&parts, |rect| {
        let known = shown.iter().find(|floor| floor.rect == *rect);
        let moved = moved.iter().filter(|moved| moved.meets(*rect));
        let moved = moved.copied().collect();
        region(backdrops, contents, &restless, known, *rect, moved, size)
    })
    .into_iter()
    .collect()
}

fn region(
    backdrops: &[Backdrop],
    contents: &Contents,
    restless: &FxHashSet<usize>,
    known: Option<&Floor>,
    rect: Rect,
    moved: Vec<Rect>,
    frame: Size<DevicePixels>,
) -> Option<Region> {
    let now = &contents.items;
    let mut ground = known.map_or(rect, |floor| floor.ground);
    loop {
        let items: Vec<usize> = (0..now.len())
            .filter(|index| now[*index].rect.meets(ground))
            .collect();
        let first = items.iter().position(|index| restless.contains(index));
        let rest = first.map_or(items.len(), |first| unit(contents, &items, first).start);
        // The picture that is there does as long as it shows the same and the rest can be painted, though what lies on
        // it stands still by now.
        let kept = known
            .filter(|floor| floor.ground == ground && floor.items <= rest)
            .and_then(|floor| {
                let (known, floor) = (floor, floor.items);
                let same = floor_hash(contents, &items[..floor], ground) == known.hash;
                let prints = same.then(|| over_floor(contents, &items, floor, restless));
                Some((floor, prints??))
            });
        let (floor, prints) = match kept {
            Some(kept) => kept,
            None => {
                let hard =
                    |index: &usize| !contents.paints[*index] || now[*index].kind == Kind::Backdrop;
                let last = items[..rest].iter().rposition(hard);
                let floor = last.map_or(0, |last| unit(contents, &items, last).end);
                (floor, over_floor(contents, &items, floor, restless)?)
            }
        };
        let needs = under_glass(backdrops, contents, &items[floor..], rect, frame);
        if needs.cut(ground) != needs {
            ground = ground.join(needs);
            continue;
        }
        let reads = reads(contents, &items[..floor], ground);
        return Some(Region {
            rect,
            ground,
            moved,
            floor_hash: floor_hash(contents, &items[..floor], ground),
            rest_hash: hash(items[floor..rest].iter().map(|index| &now[*index])),
            top_hash: hash(items[rest..].iter().map(|index| &now[*index])),
            items,
            floor,
            rest,
            prints,
            reads,
        });
    }
}

fn floor_hash(contents: &Contents, floor: &[usize], ground: Rect) -> u64 {
    match floor.is_empty() {
        true => 0,
        false => hash((reads(contents, floor, ground).iter()).map(|index| &contents.items[*index])),
    }
}

/// What the CPU cannot paint of `items` from `floor` on. None if a picture of that would not do.
fn over_floor(
    contents: &Contents,
    items: &[usize],
    floor: usize,
    restless: &FxHashSet<usize>,
) -> Option<Vec<Print>> {
    // Half of something that is drawn as one is in the floor.
    if floor < items.len() && unit(contents, items, floor).start < floor {
        return None;
    }
    let hard = |index: &&usize| !contents.paints[**index];
    let print = |index: &usize| {
        let item = &contents.items[*index];
        let is_still = prints(item) && !restless.contains(index);
        is_still.then_some(Print {
            at: *index,
            hash: item.hash,
            rect: item.own,
        })
    };
    items[floor..].iter().filter(hard).map(print).collect()
}

/// All that has to be painted for `rect` to come out right with the glass among `items` that shows in it.
fn under_glass(
    backdrops: &[Backdrop],
    contents: &Contents,
    items: &[usize],
    rect: Rect,
    frame: Size<DevicePixels>,
) -> Rect {
    let mut all = rect;
    for index in items.iter().rev() {
        let item = &contents.items[*index];
        if item.kind != Kind::Backdrop {
            continue;
        }
        let shown = item.rect.cut(all);
        if !shown.is_empty() {
            let pane = &backdrops[item.index as usize];
            all = all.join(glass_source(pane, shown, frame));
        }
    }
    all
}

/// `floor` and whatever the glass in it shows from around the ground.
fn reads(contents: &Contents, floor: &[usize], ground: Rect) -> Vec<usize> {
    let Some(last) = floor.last() else {
        return Vec::new();
    };
    let mut areas = vec![ground];
    let mut reads = Vec::new();
    let mut panes = contents.panes.iter().rev().peekable();
    for index in (0..=*last).rev() {
        while panes.next_if(|pane| pane.at > index).is_some() {}
        let item = &contents.items[index];
        if !areas.iter().any(|area| area.meets(item.rect)) {
            continue;
        }
        reads.push(index);
        if let Some(pane) = panes.next_if(|pane| pane.at == index) {
            areas.push(pane.reach);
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
        let parts: Vec<Rect> = together
            .iter()
            .map(|index| regions[*index].ground)
            .collect();
        let part = only(scene, now, keep.into_iter());
        let pictures = camera.picture(&part, &parts, false)?;
        for (index, picture) in together.into_iter().zip(pictures) {
            all[index] = Some(picture);
        }
    }
    all.into_iter().collect()
}

/// Pictures of `wanted`, each alone and as it is without its layers.
fn printed(
    scene: &Scene,
    now: &[Item],
    wanted: Vec<&Print>,
    frame: Rect,
    camera: &mut impl Camera,
) -> Option<Vec<(u64, Canvas)>> {
    let mut left = wanted;
    let mut all = Vec::with_capacity(left.len());
    while !left.is_empty() {
        // Those that lie over one another go into one frame each.
        let mut together: Vec<&Print> = Vec::new();
        left.retain(|print| {
            let alone = !together.iter().any(|other| other.rect.meets(print.rect));
            if alone {
                together.push(print);
            }
            !alone
        });
        together.sort_unstable_by_key(|print| print.at);
        let mut part = only(scene, now, together.iter().map(|print| print.at));
        part.effects.clear();
        let parts: Vec<Rect> = together.iter().map(|print| print.rect.cut(frame)).collect();
        let pictures = camera.picture(&part, &parts, true)?;
        all.extend(together.iter().map(|print| print.hash).zip(pictures));
    }
    Some(all)
}

/// Does `work` for each of `items`, on as many threads as there is use for.
fn each<T: Sync, R: Send + Sync>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    struct Job<'a, T, R, F> {
        items: &'a [T],
        done: &'a [OnceLock<R>],
        work: &'a F,
    }
    impl<T: Sync, R: Send + Sync, F: Fn(&T) -> R + Sync> Job<'_, T, R, F> {
        extern "C-unwind" fn run(job: *mut c_void, at: usize) {
            // SAFETY: `apply_f` passes on the job below, which outlives the call.
            let job = unsafe { &*job.cast::<Self>() };
            let _ = job.done[at].set((job.work)(&job.items[at]));
        }

        fn spread(&self) {
            let job = std::ptr::from_ref(self).cast_mut().cast();
            // SAFETY: the job is what `run` takes it for and is only read, all it holds may be shared between threads,
            // and they are done with it when this returns. No queue leaves the choice to the system.
            unsafe { DispatchQueue::apply_f(self.items.len(), None, job, Self::run) };
        }
    }
    let done: Vec<OnceLock<R>> = items.iter().map(|_| OnceLock::new()).collect();
    Job {
        items,
        done: &done,
        work: &work,
    }
    .spread();
    done.into_iter().filter_map(OnceLock::into_inner).collect()
}

/// What to paint a region with.
struct Job<'a> {
    at: usize,
    region: &'a Region,
    floor: Option<&'a Canvas>,
    rest: Option<&'a Canvas>,
    /// Whether what rests is worth keeping: it was the same the last time.
    keeps: bool,
}

impl Job<'_> {
    /// None if a texture that is needed is gone, or if it cannot lie over the frame.
    fn paint(
        &self,
        contents: &Contents,
        painter: &Painter,
        layers: &FxHashMap<usize, &Canvas>,
        opaque: bool,
    ) -> Option<Painted> {
        let region = self.region;
        let paint = |canvas: &mut Canvas, part: Range<usize>| {
            let items = |part: Range<usize>| region.items[part].iter().copied();
            let (mut from, mut at) = (part.start, part.start);
            while at < part.end {
                let Some(layer) = layers.get(&contents.units[region.items[at]]) else {
                    at += 1;
                    continue;
                };
                canvas.items(items(from..at), painter)?;
                canvas.print(layer);
                at = unit(contents, &region.items, at).end;
                from = at;
            }
            canvas.items(items(from..part.end), painter)
        };
        let (rest, mut top) = match self.rest {
            Some(rest) => (None, rest.clone()),
            None => {
                // As the frame is cleared.
                let clear = [0, 0, 0, if opaque { 255 } else { 0 }];
                let mut rest = match self.floor {
                    Some(floor) => floor.clone(),
                    None => Canvas::new(region.ground, clear),
                };
                paint(&mut rest, region.floor..region.rest)?;
                (self.keeps.then(|| rest.clone()), rest)
            }
        };
        paint(&mut top, region.rest..region.items.len())?;
        let mut top = top.part(region.rect);
        if !opaque {
            show_through(&mut top, &region.moved)?;
        }
        Some(Painted { rest, top })
    }
}

/// How much there is to paint for these regions and the layers in them, in pixels of a flat color.
fn work(scene: &Scene, contents: &Contents, regions: &[&Region], layers: &[SharedLayer]) -> i64 {
    let mut all = 0;
    for layer in layers {
        // Each that is in it is laid over what is under it, and most of them are as large as it is.
        let within: FxHashSet<usize> = (contents.items[layer.items.clone()].iter())
            .filter_map(|item| item.layer)
            .flat_map(|layer| scene.filter_chain(layer as usize))
            .collect();
        for within in within {
            let layer_of = &scene.effects[within];
            let filter = &layer_of.filter;
            let area = Rect::around(layer_of.destination_clip())
                .cut(layer.rect)
                .area();
            all += area
                * match (filter.blurs(), filter.scales()) {
                    (true, _) => 8,
                    (_, true) => 12,
                    _ => 2,
                };
        }
    }
    for region in regions {
        all += region.ground.area() * 2;
        for index in &region.items[region.floor..] {
            let item = &contents.items[*index];
            let part = item.rect.cut(region.ground).area();
            let index = item.index as usize;
            all += match item.kind {
                _ if item.layer.is_some() => 0,
                Kind::Backdrop => (region.ground.area() + part) * 4,
                Kind::Quad if scene.quads[index].background.as_solid().is_some() => part,
                Kind::Quad => part * 3,
                Kind::Poly => {
                    let sprite = &scene.polychrome_sprites[index];
                    let (shown, held) = (&sprite.bounds.size, &sprite.tile.bounds.size);
                    let is_scaled = shown.width.0 != held.width.0 as f32;
                    part * if is_scaled { 2 } else { 1 }
                }
                _ => part,
            };
        }
    }
    all
}

/// A layer that shows in some regions.
struct SharedLayer {
    items: Range<usize>,
    hash: u64,
    /// All of it that shows in them.
    rect: Rect,
    regions: usize,
}

impl SharedLayer {
    /// Those of its items that show in the regions or between them.
    fn shown<'a>(&self, contents: &'a Contents) -> impl Iterator<Item = usize> + use<'a> {
        let rect = self.rect;
        (self.items.clone()).filter(move |index| contents.items[*index].rect.meets(rect))
    }
}

/// The outermost layers the CPU paints for these regions. One that more than one of them shows is painted once for all.
fn shared_layers(contents: &Contents, regions: &[&Region]) -> Vec<SharedLayer> {
    let mut all: FxHashMap<usize, (Rect, usize, usize)> = FxHashMap::default();
    for (at, region) in regions.iter().enumerate() {
        for index in &region.items[region.floor..] {
            let item = &contents.items[*index];
            // Glass in a layer may show what is under that.
            if item.layer.is_none() || contents.has_glass(contents.units[*index]) {
                continue;
            }
            let part = item.rect.cut(region.ground);
            let (rect, last, times) =
                all.entry(contents.units[*index])
                    .or_insert((part, usize::MAX, 0));
            *rect = rect.join(part);
            if *last != at {
                (*last, *times) = (at, *times + 1);
            }
        }
    }
    let shared = |(first, (rect, _, regions)): (usize, (Rect, usize, usize))| {
        let length = (contents.units[first..].iter()).position(|unit| *unit != first);
        let items = first..length.map_or(contents.items.len(), |length| first + length);
        SharedLayer {
            hash: hash(contents.items[items.clone()].iter()),
            items,
            rect,
            regions,
        }
    };
    all.into_iter().map(shared).collect()
}

/// What was painted for a region.
struct Painted {
    /// What rests, if that was worth keeping.
    rest: Option<Canvas>,
    top: Canvas,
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

    /// Shows the scene without Metal, if what moves in it is little and the CPU can paint it. False if Metal has to draw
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
        self.now = Contents::new(scene, size, atlas);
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
        let started = Instant::now();
        if self.unrest.is_some_and(|until| started < until) {
            self.calm = None;
            return false;
        }
        let theirs = (self.touched).is_some_and(|at| started.duration_since(at) < TOUCHED);
        let (most, most_work) = match theirs {
            true => (AREA_TOUCHED, WORK_TOUCHED),
            false => (AREA, WORK),
        };
        let shown: Vec<Floor> = self.shown.iter().map(|patch| patch.on).collect();
        let Some(regions) = plan(scene, &self.now, &self.then, &shown, size, most) else {
            self.calm = None;
            return false;
        };
        if regions.is_empty() {
            return !insisted;
        }
        let changed = regions.iter().filter(|region| !self.shows(region));
        let changed: Vec<&Region> = changed.collect();
        let layers = shared_layers(&self.now, &changed);
        if work(scene, &self.now, &changed, &layers) > most_work {
            self.calm = None;
            return false;
        }
        if self.shown.is_empty() {
            let since = *self.calm.get_or_insert(started);
            if started.duration_since(since) < CALM {
                return false;
            }
        }
        let to_do = (&regions[..], &changed[..], &layers[..]);
        match self.patch(scene, to_do, layer, atlas, camera, started) {
            Some(()) => {
                // One that Metal took pictures for says nothing.
                if self.drew != Some(started) {
                    self.slow = match started.elapsed() > SLOW {
                        true => self.slow + 1,
                        false => 0,
                    };
                }
                if self.slow >= SLOW_FRAMES {
                    self.slow = 0;
                    self.unrest = Some(started + REST);
                }
                true
            }
            None => {
                self.calm = None;
                false
            }
        }
    }

    /// Whether the patch of a region is there and shows it as it is.
    fn shows(&self, region: &Region) -> bool {
        self.shown.iter().any(|patch| {
            patch.on.rect == region.rect
                && patch.on.hash == region.floor_hash
                && patch.rest_hash == region.rest_hash
                && patch.top_hash == region.top_hash
        })
    }

    fn patch(
        &mut self,
        scene: &Scene,
        (regions, changed, layers): (&[Region], &[&Region], &[SharedLayer]),
        layer: &CAMetalLayer,
        atlas: &MetalAtlas,
        camera: &mut impl Camera,
        started: Instant,
    ) -> Option<()> {
        let mut floors = self.pictures_of(scene, regions, camera, started)?;
        let taken = (changed.iter())
            .flat_map(|region| region.items[region.floor..].iter())
            .map(|index| &self.now.items[*index]);
        // One that is painted once for several regions is painted between them too.
        let shared = (layers.iter().filter(|layer| layer.regions > 1))
            .flat_map(|layer| layer.shown(&self.now))
            .map(|index| &self.now.items[index]);
        self.tiles.hold(taken.chain(shared), scene, atlas)?;
        let painter = Painter {
            scene,
            items: &self.now.items,
            prints: &(regions.iter().flat_map(|region| &region.prints))
                .filter_map(|print| Some((print.at, self.prints.get(&print.hash)?)))
                .collect(),
            tiles: &self.tiles,
            frame: self.size,
            runs: &self.now.runs,
        };
        let known: Vec<Option<&Patch>> = (regions.iter())
            .map(|region| self.shown.iter().find(|patch| patch.on.rect == region.rect))
            .collect();
        let jobs: Vec<Job> = (regions.iter().zip(&known).enumerate())
            .filter_map(|(at, (region, known))| {
                let floor = floors.get(&at);
                let held = known.and_then(|patch| patch.floor.as_ref());
                let base = known.filter(|patch| {
                    floor.is_none()
                        && patch.on.ground == region.ground
                        && patch.on.hash == region.floor_hash
                        && patch.rest_hash == region.rest_hash
                });
                let is_same = base.is_some_and(|patch| patch.top_hash == region.top_hash);
                (!is_same).then(|| Job {
                    at,
                    region,
                    floor: floor.or(held).filter(|_| region.floor > 0),
                    rest: base.and_then(|patch| patch.rest.as_ref()),
                    keeps: base.is_some() && region.rest > region.floor,
                })
            })
            .collect();
        // Everything is painted before anything is shown: a texture that is gone leaves it to Metal.
        let contents = &self.now;
        let old = std::mem::take(&mut self.layers);
        let mut held: FxHashMap<u64, Canvas> = (old.into_iter())
            .filter(|(hash, canvas)| {
                (layers.iter()).any(|layer| layer.hash == *hash && canvas.holds(layer.rect))
            })
            .collect();
        let missing: Vec<&SharedLayer> = (layers.iter())
            .filter(|layer| layer.regions > 1 && !held.contains_key(&layer.hash))
            .collect();
        let made = each(&missing, |layer| {
            let mut canvas = Canvas::new(layer.rect, [0; 4]);
            canvas.items(layer.shown(contents), &painter)?;
            Some((layer.hash, canvas))
        });
        held.extend(made.into_iter().collect::<Option<Vec<_>>>()?);
        let ready: FxHashMap<usize, &Canvas> = (layers.iter())
            .filter_map(|layer| Some((layer.items.start, held.get(&layer.hash)?)))
            .collect();
        let done = each(&jobs, |job| {
            job.paint(contents, &painter, &ready, self.opaque)
        });
        let done: Option<Vec<Painted>> = done.into_iter().collect();
        let mut painted: FxHashMap<usize, Painted> =
            jobs.iter().map(|job| job.at).zip(done?).collect();
        self.layers = held;
        self.show(regions, &mut floors, &mut painted, layer, started);
        let used: FxHashSet<u64> = (regions.iter())
            .flat_map(|region| region.prints.iter().map(|print| print.hash))
            .collect();
        self.prints.retain(|hash, _| used.contains(hash));
        self.tiles.settle();
        Some(())
    }

    /// Has Metal draw what the regions take of it and is not there yet: gives back the floors, and keeps the prints.
    fn pictures_of(
        &mut self,
        scene: &Scene,
        regions: &[Region],
        camera: &mut impl Camera,
        started: Instant,
    ) -> Option<FxHashMap<usize, Canvas>> {
        let has_floor = |region: &Region| {
            self.shown.iter().any(|patch| {
                patch.on.rect == region.rect
                    && patch.on.ground == region.ground
                    && patch.on.hash == region.floor_hash
            })
        };
        let missing: Vec<usize> = (0..regions.len())
            .filter(|at| regions[*at].floor > 0 && !has_floor(&regions[*at]))
            .collect();
        let mut seen = FxHashSet::default();
        let wanted: Vec<&Print> = (regions.iter().flat_map(|region| &region.prints))
            .filter(|print| !self.prints.contains_key(&print.hash) && seen.insert(print.hash))
            .collect();
        if missing.is_empty() && wanted.is_empty() {
            return Some(FxHashMap::default());
        }
        self.pictures
            .retain(|at| started.duration_since(*at) < UNREST);
        if self.pictures.len() >= PICTURES {
            self.unrest = Some(started + UNREST);
            return None;
        }
        self.pictures.push(started);
        self.drew = Some(started);
        let now = &self.now.items;
        let of: Vec<&Region> = missing.iter().map(|at| &regions[*at]).collect();
        let pictures = floors(scene, now, &of, camera)?;
        let frame = Rect {
            x0: 0,
            y0: 0,
            x1: self.size.width.0,
            y1: self.size.height.0,
        };
        self.prints
            .extend(printed(scene, now, wanted, frame, camera)?);
        Some(missing.into_iter().zip(pictures).collect())
    }

    /// Puts what was painted on the screen.
    fn show(
        &mut self,
        regions: &[Region],
        floors: &mut FxHashMap<usize, Canvas>,
        painted: &mut FxHashMap<usize, Painted>,
        layer: &CAMetalLayer,
        started: Instant,
    ) {
        let scale = layer.contentsScale();
        let height = layer.bounds().size.height;
        let flipped = layer.contentsAreFlipped();
        let mut old = std::mem::take(&mut self.shown);
        at_once(|| {
            for (at, region) in regions.iter().enumerate() {
                let known = old.iter().position(|patch| patch.on.rect == region.rect);
                let mut patch = match known {
                    Some(known) => old.swap_remove(known),
                    None => {
                        let own = CALayer::new();
                        let Rect { x0, y0, .. } = region.rect;
                        let at = |pixels: i32| f64::from(pixels) / scale;
                        let (wide, high) = (at(region.rect.width()), at(region.rect.height()));
                        let y = if flipped {
                            at(y0)
                        } else {
                            height - at(y0) - high
                        };
                        own.setFrame(CGRect::new(
                            CGPoint::new(at(x0), y),
                            CGSize::new(wide, high),
                        ));
                        own.setContentsScale(scale);
                        own.setOpaque(self.opaque);
                        // SAFETY: a constant of the system's.
                        own.setMagnificationFilter(unsafe { kCAFilterNearest });
                        layer.insertSublayer_atIndex(&own, 0);
                        Patch::new(region.rect, started, own)
                    }
                };
                if let Some(floor) = floors.remove(&at) {
                    patch.floor = Some(floor);
                } else if region.floor == 0 {
                    patch.floor = None;
                }
                if patch.rest_hash != region.rest_hash
                    || patch.on.ground != region.ground
                    || patch.on.hash != region.floor_hash
                    || started.duration_since(patch.painted) > RESTED
                {
                    patch.rest = None;
                }
                if let Some(Painted { rest, top }) = painted.remove(&at) {
                    patch.painted = started;
                    if rest.is_some() {
                        patch.rest = rest;
                    }
                    #[cfg(test)]
                    {
                        patch.top = top.clone();
                    }
                    if let Some(image) = image(top, self.opaque, self.colors.as_deref()) {
                        // SAFETY: a CGImage is one of the things a layer takes for its contents.
                        unsafe { patch.layer.setContents(Some(image.as_ref())) };
                    }
                }
                patch.on.ground = region.ground;
                patch.on.items = region.floor;
                patch.on.hash = region.floor_hash;
                patch.rest_hash = region.rest_hash;
                patch.top_hash = region.top_hash;
                self.shown.push(patch);
            }
            old.iter()
                .for_each(|patch| patch.layer.removeFromSuperlayer());
        });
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
        self.shown.iter().map(|patch| patch.on.rect).collect()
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
                if let Some(image) = image(picture, self.opaque, self.colors.as_deref()) {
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
        self.prints.clear();
        self.layers.clear();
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

/// The canvas for a layer to show, which has it as long as it does.
fn image(
    canvas: Canvas,
    opaque: bool,
    colors: Option<&CGColorSpace>,
) -> Option<CFRetained<CGImage>> {
    unsafe extern "C-unwind" fn free(pixels: *mut c_void, _: NonNull<c_void>, _: usize) {
        // SAFETY: the provider calls this once, with the box it was made with.
        drop(unsafe { Box::from_raw(pixels.cast::<Vec<u8>>()) });
    }
    let (width, height) = (canvas.rect.width() as usize, canvas.rect.height() as usize);
    let own;
    let colors = match colors {
        Some(colors) => colors,
        None => {
            own = CGColorSpace::new_device_rgb()?;
            &own
        }
    };
    let pixels = Box::new(canvas.pixels);
    let (data, length) = (pixels.as_ptr().cast(), pixels.len());
    let pixels = Box::into_raw(pixels).cast();
    // SAFETY: the bytes stay where they are until `free` drops them, and nobody writes them.
    let source = unsafe { CGDataProvider::with_data(pixels, data, length, Some(free)) }?;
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

    thread_local! {
        static FRAME: std::cell::Cell<(i32, i32)> = const { std::cell::Cell::new((192, 160)) };
    }

    fn at(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(width), ScaledPixels(height)),
        }
    }

    fn frame() -> Bounds<ScaledPixels> {
        at(0., 0., FRAME.get().0 as f32, FRAME.get().1 as f32)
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
        let size = size(DevicePixels(FRAME.get().0), DevicePixels(FRAME.get().1));
        renderer.update_drawable_size(size);
        (renderer, size)
    }

    fn metal(renderer: &mut MetalRenderer, scene: &Scene, size: Size<DevicePixels>) -> Canvas {
        let mut camera = crate::metal_renderer::Photographer(renderer, size);
        camera.picture(scene, &[whole()], false).unwrap().remove(0)
    }

    fn tiles(contents: &Contents, scene: &Scene, atlas: &MetalAtlas) -> Tiles {
        let mut tiles = Tiles::default();
        tiles.hold(contents.items.iter(), scene, atlas).unwrap();
        tiles
    }

    /// What is on the screen: the patches over the frame that Metal drew last.
    fn seen(patches: &Patches, under: &Canvas) -> Canvas {
        let mut all = under.clone();
        for Patch { top, .. } in &patches.shown {
            for (row, y) in top
                .pixels
                .chunks_exact(top.rect.width() as usize * 4)
                .zip(top.rect.y0..)
            {
                let to = (y * FRAME.get().0 + top.rect.x0) as usize * 4;
                all.pixels[to..to + row.len()].copy_from_slice(row);
            }
        }
        all
    }

    /// The most any channel of any pixel differs by, and where.
    fn worst(one: &Canvas, other: &Canvas) -> (u8, usize, usize) {
        let differences = one.pixels.iter().zip(&other.pixels).enumerate();
        let (most, index) = differences
            .map(|(index, (one, other))| (one.abs_diff(*other), index))
            .max_by_key(|(difference, _)| *difference)
            .unwrap();
        let pixel = index / 4;
        (
            most,
            pixel % FRAME.get().0 as usize,
            pixel / FRAME.get().0 as usize,
        )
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
        let contents = Contents::new(&scene, size, &atlas);
        assert!(contents.items.iter().all(|item| paints(&scene, item)));
        let mut got = Canvas::new(whole(), [0, 0, 0, 255]);
        let painter = Painter {
            scene: &scene,
            items: &contents.items,
            prints: &FxHashMap::default(),
            tiles: &tiles(&contents, &scene, &atlas),
            frame: size,
            runs: &contents.runs,
        };
        got.items(0..contents.items.len(), &painter).unwrap();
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

    /// A frame around nothing that the CPU does not paint, moved this far.
    fn dashed(moved: f32) -> Scene {
        let mut scene = Scene::default();
        scene.insert_primitive(Quad {
            border_widths: Edges::all(ScaledPixels(1.)),
            border_style: BorderStyle::Dashed,
            ..quad(at(4. + moved, 4., 40., 20.), hsla(0., 0., 1., 1.))
        });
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
            let got = seen(&patches, &shown);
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
            let other = dashed(step as f32);
            let mut camera = crate::metal_renderer::Photographer(&mut renderer, size);
            assert!(!patches.draw(&other, size, &layer, &atlas, &mut camera));
            let parts = patches.drawn(size);
            assert!(!parts.is_empty());
            let mut camera = crate::metal_renderer::Photographer(&mut renderer, size);
            let pictures = camera.picture(&other, &parts, false);
            there = there.or(patches.leave(pictures));
        }
        there.unwrap().store(true, Ordering::Release);
        let other = page(tile, 3., true);
        let mut camera = crate::metal_renderer::Photographer(&mut renderer, size);
        assert!(!patches.draw(&other, size, &layer, &atlas, &mut camera));
        assert!(patches.drawn(size).is_empty());
    }

    /// Goes through the scenes with patches, each of which has to look as Metal draws it. Gives back how often Metal was
    /// asked for a picture.
    fn follows(scene: impl Fn(&MetalAtlas, i32) -> Scene, steps: i32, most: u8) -> Vec<usize> {
        let (mut renderer, size) = renderer();
        let atlas = renderer.sprite_atlas().clone();
        let layer = renderer.layer().unwrap().retain();
        let mut patches = Patches {
            opaque: true,
            ..Default::default()
        };
        let first = scene(&atlas, 0);
        let mut camera = crate::metal_renderer::Photographer(&mut renderer, size);
        assert!(!patches.draw(&first, size, &layer, &atlas, &mut camera));
        patches.drawn(size);
        let under = metal(&mut renderer, &first, size);
        let mut pictures = Vec::new();
        for step in 1..=steps {
            let scene = scene(&atlas, step);
            patches.calm = Some(Instant::now() - CALM);
            let mut camera = crate::metal_renderer::Photographer(&mut renderer, size);
            assert!(patches.draw(&scene, size, &layer, &atlas, &mut camera));
            pictures.push(patches.pictures.len());
            let want = metal(&mut renderer, &scene, size);
            let (off, x, y) = worst(&seen(&patches, &under), &want);
            assert!(off <= most, "step {step}: off by {off} at {x}, {y}");
        }
        pictures
    }

    /// Something large moves, and a bar that ends where a cell begins. After some steps a pane of glass comes that lies
    /// in that cell and shows the bar.
    #[test]
    fn glass_that_comes_over_a_cell_shows_what_is_beside_it() {
        FRAME.set((1536, 512));
        for blur in [3., 13.] {
            let scene = |_: &MetalAtlas, step: i32| {
                let by = (step % 7) as f32;
                let mut scene = Scene::default();
                scene.insert_primitive(quad(frame(), hsla(0.1, 0.8, 0.3, 1.)));
                scene.insert_primitive(quad(
                    at(20. + by, 40., 1400., 400.),
                    hsla(0.5, 0.8, 0.5, 0.3),
                ));
                scene.insert_primitive(quad(at(470., 100. + by, 42., 200.), hsla(0., 0., 1., 1.)));
                if step >= 5 {
                    scene.insert_primitive(Backdrop {
                        blur,
                        opacity: 1.,
                        bounds: at(514., 140., 200., 60.),
                        content_mask: ContentMask { bounds: frame() },
                        ..Default::default()
                    });
                }
                scene.finish();
                scene
            };
            follows(scene, 9, 4);
        }
    }

    /// The layer is painted once for both of the regions, with what lies between them.
    #[test]
    fn a_layer_over_two_things_that_move_is_painted_with_all_that_is_in_it() {
        FRAME.set((1536, 512));
        let scene = |atlas: &MetalAtlas, step: i32| {
            let (letter, cover) = (shape(atlas), picture(atlas));
            let mut scene = Scene::default();
            scene.insert_primitive(quad(frame(), hsla(0.1, 0.3, 0.2, 1.)));
            for x in [100., 1000.] {
                scene.insert_primitive(glyph(letter, x + step as f32, 100., hsla(0., 0., 1., 1.)));
            }
            scene.push_filter(
                at(50., 80., 1200., 80.),
                Point::default(),
                frame(),
                filter(0.5),
            );
            for x in [90., 990.] {
                scene.insert_primitive(quad(at(x, 90., 60., 40.), hsla(0.5, 1., 0.5, 0.6)));
            }
            scene.insert_primitive(placed(cover, at(600., 100., 20., 20.), 0.));
            scene.pop_filter();
            scene.finish();
            scene
        };
        follows(scene, 4, 4);
    }

    #[test]
    fn glass_shows_what_moves_under_it() {
        let pictures = follows(
            |atlas, step| page(shape(atlas), step as f32 * 2., true),
            12,
            2,
        );
        // What lies under the text was drawn once, and stays when the text stops.
        assert_eq!(pictures.last(), pictures.get(1));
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
            let contents = Contents::new(&scene, size, atlas);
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
        let scene = dashed(0.);
        let contents = {
            let (renderer, size) = renderer();
            Contents::new(&scene, size, renderer.sprite_atlas())
        };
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
        let contents = Contents::new(&scene, size, &atlas);
        assert!(contents.items.iter().all(|item| paints(&scene, item)));
        let mut got = Canvas::new(whole(), [0, 0, 0, 255]);
        let painter = Painter {
            scene: &scene,
            items: &contents.items,
            prints: &FxHashMap::default(),
            tiles: &tiles(&contents, &scene, &atlas),
            frame: size,
            runs: &contents.runs,
        };
        got.items(0..contents.items.len(), &painter).unwrap();
        worst(&got, &want)
    }

    #[test]
    fn a_picture_that_is_cut_goes_on_past_its_edge() {
        let (mut renderer, size) = renderer();
        let atlas = renderer.sprite_atlas().clone();
        let mut part = picture(&atlas);
        part.bounds.origin.x.0 += 6;
        part.bounds.size.width.0 -= 11;
        let mut scene = Scene::default();
        scene.insert_primitive(quad(frame(), hsla(0.1, 0.3, 0.2, 1.)));
        scene.insert_primitive(placed(part, at(20., 20., 90., 101.), 0.));
        scene.finish();
        let contents = Contents::new(&scene, size, &atlas);
        let mut got = Canvas::new(whole(), [0, 0, 0, 255]);
        let painter = Painter {
            scene: &scene,
            items: &contents.items,
            prints: &FxHashMap::default(),
            tiles: &tiles(&contents, &scene, &atlas),
            frame: size,
            runs: &contents.runs,
        };
        got.items(0..contents.items.len(), &painter).unwrap();
        let (most, x, y) = worst(&got, &metal(&mut renderer, &scene, size));
        assert!(most <= 2, "off by {most} at {x}, {y}");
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
            blur: u8,
            bends: bool,
        },
        /// What only Metal draws.
        Dark {
            x: u8,
            y: u8,
        },
        Group {
            share: u8,
            fade: bool,
            blur: u8,
            /// By how many eighths of a pixel, and how much larger, in sixteenths.
            moved: Option<(u8, u8)>,
            held: Vec<Thing>,
        },
    }

    /// One of the first `kinds` of them: 7 have no glass and nothing that is dark, 9 no group.
    fn thing(dice: &mut Dice, kinds: u64) -> Thing {
        let place = |dice: &mut Dice, most: u64| (dice.roll(most) * 8) as u8;
        match dice.roll(kinds) {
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
                blur: [3, 3, 7, 13][dice.roll(4) as usize],
                bends: dice.roll(2) == 0,
            },
            8 => Thing::Dark {
                x: place(dice, 16),
                y: place(dice, 14),
            },
            _ => {
                let blur = [0, 0, 0, 2, 4, 6, 9, 17][dice.roll(8) as usize];
                let moved = (dice.roll(2) == 0).then(|| (dice.roll(60) as u8, dice.roll(12) as u8));
                let kinds = if blur == 0 && moved.is_none() { 9 } else { 7 };
                Thing::Group {
                    share: 3 + dice.roll(6) as u8,
                    fade: dice.roll(3) == 0,
                    blur,
                    moved,
                    held: (0..1 + dice.roll(3)).map(|_| thing(dice, kinds)).collect(),
                }
            }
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
            &Thing::Pane { x, y, blur, bends } => scene.insert_primitive(Backdrop {
                blur: blur.into(),
                opacity: if bends { 0.9 } else { 1. },
                bounds: at(x.into(), y.into(), 40., 24.),
                content_mask: ContentMask { bounds: frame() },
                corner_radii: round(8.),
                saturation: if bends { 1.5 } else { 1. },
                lens_height: if bends { 9. } else { 0. },
                lens_amount: 14.,
                tint: hsla(0.6, 0.5, 0.4, 0.8),
                tint_amount: if bends { 0.3 } else { 0. },
                ..Default::default()
            }),
            &Thing::Dark { x, y } => {
                let bounds = at(x.into(), y.into(), 32., 20.);
                scene.insert_primitive(gpui::Shadow {
                    order: 0,
                    blur_radius: ScaledPixels(5.),
                    bounds,
                    corner_radii: round(6.),
                    content_mask: ContentMask { bounds: frame() },
                    color: hsla(0., 0., 0., 0.6),
                    shape_bounds: bounds,
                    shape_corner_radii: round(6.),
                    inset: false.into(),
                    element_corner_smoothing: 0.,
                    element_bounds: bounds,
                    element_corner_radii: round(6.),
                });
            }
            Thing::Group {
                share,
                fade,
                blur,
                moved,
                held,
            } => {
                let area = at(24., 16., 120., 96.);
                let mut filter = Filter {
                    clip: area,
                    blur: (*blur).into(),
                    fade_bottom: if *fade { 24. } else { 0. },
                    ..filter(f32::from(*share) / 8.)
                };
                if let Some((by, larger)) = *moved {
                    filter.scale = 0.75 + f32::from(larger) / 16.;
                    filter.translate =
                        point(ScaledPixels(3.4), ScaledPixels(f32::from(by) / 8. - 4.));
                }
                let middle = point(ScaledPixels(84.), ScaledPixels(64.));
                scene.push_filter(area, middle, frame(), filter);
                held.iter().for_each(|one| put(scene, one, letter, cover));
                scene.pop_filter();
            }
        }
    }

    fn is_dark(thing: &Thing) -> bool {
        match thing {
            Thing::Dark { .. } => true,
            Thing::Group { held, .. } => held.iter().any(is_dark),
            _ => false,
        }
    }

    #[test]
    fn random_things_are_painted_as_metal_draws_them() {
        let (mut renderer, size) = renderer();
        let atlas = renderer.sprite_atlas().clone();
        let (letter, cover) = (shape(&atlas), picture(&atlas));
        for seed in 1..=600 {
            let mut dice = Dice(0x51ed_270b_9f4a_7c15 ^ (seed * 0x1234_5677));
            let mut scene = Scene::default();
            scene.insert_primitive(quad(frame(), hsla(0.1, 0.3, 0.2, 1.)));
            let things: Vec<Thing> = (0..1 + dice.roll(4))
                .map(|_| thing(&mut dice, 12))
                .filter(|thing| !is_dark(thing))
                .collect();
            things
                .iter()
                .for_each(|one| put(&mut scene, one, letter, cover));
            scene.finish();
            let contents = Contents::new(&scene, size, &atlas);
            let mut got = Canvas::new(whole(), [0, 0, 0, 255]);
            let painter = Painter {
                scene: &scene,
                items: &contents.items,
                prints: &FxHashMap::default(),
                tiles: &tiles(&contents, &scene, &atlas),
                frame: size,
                runs: &contents.runs,
            };
            got.items(0..contents.items.len(), &painter).unwrap();
            let want = metal(&mut renderer, &scene, size);
            let (most, x, y) = worst(&got, &want);
            assert!(
                most <= 4,
                "seed {seed}: off by {most} at {x}, {y}: {things:?}"
            );
            // Without glass, which shows what is around it, a part comes out as it is in the whole.
            if contents.panes.is_empty() {
                let mut side = |most: i32| dice.roll(most as u64 - 40) as i32;
                let (x0, y0) = (side(FRAME.get().0), side(FRAME.get().1));
                let part = Rect {
                    x0,
                    y0,
                    x1: x0 + 40,
                    y1: y0 + 40,
                };
                let mut piece = Canvas::new(part, [0, 0, 0, 255]);
                piece.items(0..contents.items.len(), &painter).unwrap();
                let whole = got.part(part);
                let off = (piece.pixels.iter().zip(&whole.pixels)).map(|(a, b)| a.abs_diff(*b));
                let most = off.max().unwrap();
                assert!(
                    most <= 1,
                    "seed {seed}: {part:?} is off by {most}: {things:?}"
                );
            }
        }
    }

    /// Metal draws two layers that do the same to one place as one, and those that fade never.
    fn faded(dice: &mut Dice) -> Thing {
        let mut one = thing(dice, 12);
        if let Thing::Group { share, .. } = &mut one {
            *share = 7.min(*share);
        }
        one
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
        for seed in 1..=300 {
            let mut dice = Dice(0x9e37_79b9_7f4a_7c15 ^ (seed * 0x1234_5677));
            (0..5).for_each(|_| {
                dice.roll(2);
            });
            let mut things: Vec<Thing> = (0..4 + dice.roll(9)).map(|_| faded(&mut dice)).collect();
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
                    _ => things[one] = faded(&mut dice),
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
                let got = seen(&patches, &under);
                let want = metal(&mut renderer, &scene, size);
                let (most, x, y) = worst(&got, &want);
                // Metal rounds after every pass of a blur.
                assert!(
                    most <= 6,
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
        let (then, contents) = (
            Contents::new(&then, size, &atlas),
            Contents::new(&now, size, &atlas),
        );
        let regions = plan(&now, &contents, &then, &[], size, AREA);
        assert!(differ.0 > 3);
        assert!(regions.is_none_or(|regions| !regions.is_empty()));
    }
}
