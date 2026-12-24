//! Blurs a part of the frame with the CPU, by the passes the shaders blur it with.

use crate::still::Rect;
use gpui::{BlurPasses, Bounds, DevicePixels, GAUSSIAN_REACH, ScaledPixels, Size};
use std::ops::Range;

/// Part of the frame halved some times: which of its texels, and `each` numbers for every one of them, row by row.
#[derive(Clone)]
pub(crate) struct Level {
    pub(crate) rect: Rect,
    pub(crate) each: usize,
    pub(crate) values: Vec<f32>,
}

/// What one texel is made of: the first one it reads along an axis, and the share of that and of those after it.
#[derive(Clone, Copy, Default)]
struct Taps {
    first: i32,
    shares: [f32; 4],
}

#[derive(Clone, Copy)]
enum Pass {
    Down,
    Up,
}

impl Pass {
    /// Two bilinear taps to either side of where texel `to` lies in the level that is read, of which `ends` holds the
    /// frame. The shaders take both axes at once, four taps to a texel, which comes to the same.
    fn taps(self, to: i32, ends: &Range<i32>) -> Taps {
        let (start, end) = (ends.start as f32, ends.end as f32);
        let (middle, apart) = match self {
            Self::Down => ((to as f32 + 0.5) * 2., 1.),
            Self::Up => ((to as f32 + 0.5) * 0.5, 0.5),
        };
        let mut all = [(0, 0.); 4];
        let mut whole = 0.;
        for (tap, side) in [-1., 1.].into_iter().enumerate() {
            let at = middle + apart * side;
            let share = ((at + 0.5).min(end) - (at - 0.5).max(start)).clamp(0., 1.);
            let from = at.clamp(start + 0.5, end - 0.5) - 0.5;
            let (first, along) = (from.floor(), from.fract());
            all[tap * 2] = (first as i32, share * (1. - along));
            all[tap * 2 + 1] = (first as i32 + 1, share * along);
            whole += share;
        }
        let read = |tap: &&(i32, f32)| tap.1 > 0.;
        let first = all.iter().filter(read).map(|tap| tap.0).min();
        let mut taps = Taps {
            first: first.unwrap_or(ends.start),
            shares: [0.; 4],
        };
        for (at, share) in all.iter().filter(read) {
            taps.shares[(at - taps.first) as usize] += share / whole;
        }
        taps
    }

    /// The texels that `to` reads.
    fn reads(self, to: Range<i32>) -> Range<i32> {
        match self {
            Self::Down => to.start * 2 - 1..to.end * 2 + 1,
            Self::Up => to.start.div_euclid(2) - 1..(to.end - 1).div_euclid(2) + 2,
        }
    }
}

fn cut(range: Range<i32>, ends: &Range<i32>) -> Range<i32> {
    range.start.max(ends.start)..range.end.min(ends.end)
}

fn rect(across: Range<i32>, down: Range<i32>) -> Rect {
    Rect {
        x0: across.start,
        y0: down.start,
        x1: across.end,
        y1: down.end,
    }
}

impl Level {
    fn new(rect: Rect, each: usize) -> Self {
        Self {
            rect,
            each,
            values: vec![0.; rect.area() as usize * each],
        }
    }

    fn stride(&self) -> usize {
        self.rect.width() as usize * self.each
    }

    fn row(&self, y: i32) -> &[f32] {
        let y = y.clamp(self.rect.y0, self.rect.y1 - 1);
        let start = (y - self.rect.y0) as usize * self.stride();
        &self.values[start..start + self.stride()]
    }

    /// Into the level above or below: these texels of it, of a level that holds the frame within `ends`.
    fn pass(&self, pass: Pass, to: Rect, ends: &[Range<i32>; 2]) -> Self {
        let mut down = Self::new(rect(self.rect.x0..self.rect.x1, to.y0..to.y1), self.each);
        let stride = self.stride();
        if stride == 0 {
            return Self::new(to, self.each);
        }
        for (row, y) in down.values.chunks_exact_mut(stride).zip(to.y0..) {
            let taps = pass.taps(y, &ends[1]);
            for (from, share) in (taps.first..).zip(taps.shares) {
                if share != 0. {
                    add(row, self.row(from), share);
                }
            }
        }
        let mut across = Self::new(to, self.each);
        let taps: Vec<Taps> = (to.x0..to.x1).map(|x| pass.taps(x, &ends[0])).collect();
        let width = across.stride();
        if width == 0 {
            return across;
        }
        match self.each {
            1 => across.gather::<1>(&down, &taps),
            _ => across.gather::<4>(&down, &taps),
        }
        across
    }

    fn gather<const EACH: usize>(&mut self, from: &Self, taps: &[Taps]) {
        let (width, stride) = (self.stride(), from.stride());
        let last = from.rect.width() - 1;
        // On the way up two texels in a row nearly always read the same three, in these shares and the other way round.
        const UP: [f32; 4] = [0.375, 0.5, 0.125, 0.];
        let is_even = |at: &usize| {
            let taps = &taps[*at];
            taps.shares == UP && taps.first >= from.rect.x0 && taps.first + 2 < from.rect.x1
        };
        let first = (0..taps.len()).find(is_even).unwrap_or(taps.len());
        let pairs = (first..taps.len().saturating_sub(1))
            .step_by(2)
            .take_while(is_even)
            .count();
        let paired = first..first + pairs * 2;
        let rows = self.values.chunks_exact_mut(width);
        for (row, source) in rows.zip(from.values.chunks_exact(stride)) {
            let (row, source) = (row.as_chunks_mut::<EACH>().0, source.as_chunks::<EACH>().0);
            if !paired.is_empty() {
                let read = (taps[first].first - from.rect.x0) as usize;
                let three = source[read..].windows(3);
                for (pair, three) in row[paired.clone()]
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(three)
                {
                    for at in 0..EACH {
                        let (left, middle, right) =
                            (three[0][at], three[1][at] * UP[1], three[2][at]);
                        pair[0][at] = left * UP[0] + middle + right * UP[2];
                        pair[1][at] = left * UP[2] + middle + right * UP[0];
                    }
                }
            }
            for (at, (texel, taps)) in row.iter_mut().zip(taps).enumerate() {
                if paired.contains(&at) {
                    continue;
                }
                for (at, share) in (taps.first - from.rect.x0..).zip(taps.shares) {
                    let read = &source[at.clamp(0, last) as usize];
                    for (value, read) in texel.iter_mut().zip(read) {
                        *value += read * share;
                    }
                }
            }
        }
    }

    /// A gaussian across and then down, for these texels.
    fn gaussian(&self, sigma: f32, to: Rect, ends: &[Range<i32>; 2]) -> Self {
        let shares = gaussian_shares(sigma);
        let reach = shares.len() as i32 - 1;
        let tall = cut(to.y0 - reach..to.y1 + reach, &(self.rect.y0..self.rect.y1));
        let mut across = Self::new(rect(to.x0..to.x1, tall), self.each);
        let width = across.stride();
        if width == 0 || self.values.is_empty() {
            return Self::new(to, self.each);
        }
        let whole = |at: i32, ends: &Range<i32>| {
            let inside = |by: i32| {
                let share = shares[by.unsigned_abs() as usize];
                ends.contains(&(at + by)).then_some(share)
            };
            (-reach..=reach).filter_map(inside).sum::<f32>().max(0.0001)
        };
        let held = cut(self.rect.x0..self.rect.x1, &ends[0]);
        let top = across.rect.y0;
        for (row, y) in across.values.chunks_exact_mut(width).zip(top..) {
            let source = self.row(y);
            for by in -reach..=reach {
                // The texels of the row whose one this far on is there.
                let part = cut(held.start - by..held.end - by, &(to.x0..to.x1));
                if part.is_empty() {
                    continue;
                }
                let into = |x: i32| (x - to.x0) as usize * self.each;
                let from = |x: i32| (x + by - self.rect.x0) as usize * self.each;
                add(
                    &mut row[into(part.start)..into(part.end)],
                    &source[from(part.start)..from(part.end)],
                    shares[by.unsigned_abs() as usize],
                );
            }
        }
        let across_whole: Vec<f32> = (to.x0..to.x1).map(|x| 1. / whole(x, &ends[0])).collect();
        let mut down = Self::new(to, self.each);
        for (row, y) in down.values.chunks_exact_mut(width).zip(to.y0..) {
            for by in -reach..=reach {
                if ends[1].contains(&(y + by)) {
                    add(row, across.row(y + by), shares[by.unsigned_abs() as usize]);
                }
            }
            let share = 1. / whole(y, &ends[1]);
            for (texel, whole) in row.chunks_exact_mut(self.each).zip(&across_whole) {
                texel.iter_mut().for_each(|value| *value *= whole * share);
            }
        }
        down
    }

    /// Between the four texels around `u`, `v`, which count from the corner of the level. Beyond these the last goes on.
    pub(crate) fn between(&self, u: f32, v: f32) -> [f32; 4] {
        let (u, v) = (u - 0.5, v - 0.5);
        let (left, top) = (u.floor(), v.floor());
        let (across, down) = (u - left, v - top);
        let at = |x: i32, y: i32| {
            let x = x.clamp(self.rect.x0, self.rect.x1 - 1) - self.rect.x0;
            &self.row(y)[x as usize * self.each..][..self.each]
        };
        let (x, y) = (left as i32, top as i32);
        let four = [at(x, y), at(x + 1, y), at(x, y + 1), at(x + 1, y + 1)];
        let shares = [
            (1. - across) * (1. - down),
            across * (1. - down),
            (1. - across) * down,
            across * down,
        ];
        let mut all = [0.; 4];
        for (texel, share) in four.iter().zip(shares) {
            for (value, texel) in all.iter_mut().zip(*texel) {
                *value += texel * share;
            }
        }
        all
    }
}

fn add(into: &mut [f32], from: &[f32], share: f32) {
    for (into, from) in into.iter_mut().zip(from) {
        *into += from * share;
    }
}

/// The share of a texel itself and of those ever further from it.
fn gaussian_shares(sigma: f32) -> Vec<f32> {
    let sigma = sigma.max(0.0001);
    let reach = (sigma * GAUSSIAN_REACH).ceil().min(24.) as i32;
    let share = |by: i32| (-((by * by) as f32) / (2. * sigma * sigma)).exp();
    (0..=reach).map(share).collect()
}

/// A blur of the part of the frame that lies within `held`.
pub(crate) struct Blur {
    passes: BlurPasses,
    /// Of the frame itself and every time it is halved, the texels that hold it, across and down.
    ends: Vec<[Range<i32>; 2]>,
    /// The level it comes back at.
    pub(crate) level: usize,
}

impl Blur {
    /// `halved` for one that need not come back at full size if it is a wide one, as a backdrop's does not.
    pub(crate) fn new(
        sigma: f32,
        held: Bounds<ScaledPixels>,
        frame: Size<DevicePixels>,
        halved: bool,
    ) -> Self {
        let passes = BlurPasses::for_sigma(sigma);
        let deepest = match passes {
            BlurPasses::Gaussian(_) => 0,
            BlurPasses::Pyramid(pyramid) => pyramid.levels,
        };
        let across = (held.left().0, held.right().0, frame.width.0 as f32);
        let down = (held.top().0, held.bottom().0, frame.height.0 as f32);
        let ends = (0..=deepest).map(|level| {
            let shrink = (1_u32 << level) as f32;
            [across, down].map(|(start, end, side)| {
                let start = start.max(0.);
                let end = end.min(side).max(start);
                let first = (start / shrink).floor() as i32;
                first..((end / shrink).ceil() as i32).max(first + 1)
            })
        });
        Self {
            passes,
            ends: ends.collect(),
            level: usize::from(halved && deepest > 0),
        }
    }

    /// The texels each pass writes so that `part` of the frame comes out: those the gaussian does first, then of every
    /// level on the way down to it, and on the way up. The first on the way down is what has to be there of the frame.
    fn steps(&self, part: Rect) -> (Vec<Rect>, Vec<Rect>) {
        let within = |level: usize, all: Rect| {
            let [across, down] = &self.ends[level];
            rect(cut(all.x0..all.x1, across), cut(all.y0..all.y1, down))
        };
        let read =
            |pass: Pass, all: Rect| rect(pass.reads(all.x0..all.x1), pass.reads(all.y0..all.y1));
        let deepest = self.ends.len() - 1;
        let shrink = 1 << self.level;
        let last = Rect {
            x0: part.x0.div_euclid(shrink) - self.level as i32,
            y0: part.y0.div_euclid(shrink) - self.level as i32,
            x1: (part.x1 - 1).div_euclid(shrink) + 1 + self.level as i32,
            y1: (part.y1 - 1).div_euclid(shrink) + 1 + self.level as i32,
        };
        let mut up = vec![within(self.level, last)];
        for level in self.level + 1..=deepest {
            up.push(within(level, read(Pass::Up, up[up.len() - 1])));
        }
        let sigma = match self.passes {
            BlurPasses::Gaussian(sigma) => sigma,
            BlurPasses::Pyramid(pyramid) => pyramid.sigma,
        };
        let reach = gaussian_shares(sigma).len() as i32 - 1;
        let mut down = vec![within(deepest, up[up.len() - 1].grown(reach))];
        for level in (0..deepest).rev() {
            down.push(within(level, read(Pass::Down, down[down.len() - 1])));
        }
        down.reverse();
        up.reverse();
        (down, up)
    }

    /// What of the frame has to be there for `part` of it to come out blurred.
    pub(crate) fn source(&self, part: Rect) -> Rect {
        if part.is_empty() {
            return part;
        }
        self.steps(part).0[0]
    }

    /// `part` of the frame, blurred, or that part halved: see [`level`](Self::level).
    pub(crate) fn run(&self, source: Level, part: Rect) -> Level {
        if part.is_empty() || source.rect.is_empty() {
            return Level::new(Rect::default(), source.each);
        }
        let (down, up) = self.steps(part);
        let deepest = self.ends.len() - 1;
        let mut texels = source;
        for level in 1..=deepest {
            texels = texels.pass(Pass::Down, down[level], &self.ends[level - 1]);
        }
        let sigma = match self.passes {
            BlurPasses::Gaussian(sigma) => sigma,
            BlurPasses::Pyramid(pyramid) => pyramid.sigma,
        };
        texels = texels.gaussian(sigma, up[0], &self.ends[deepest]);
        for (to, level) in up[1..].iter().zip((self.level..deepest).rev()) {
            texels = texels.pass(Pass::Up, *to, &self.ends[level + 1]);
        }
        texels
    }
}
