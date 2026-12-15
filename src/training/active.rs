//! Adaptive (RSI-style) sampling policy for synthetic OCR training data.
//!
//! Mirrors the recursive-self-improvement loop used by the sibling `rsi`
//! crate: the training model *proposes* where to sample next, the synthetic
//! renderer *verifies* proposals with exact labels (ground truth is free —
//! the renderer knows the text), admitted samples drive *retraining*, and a
//! fixed probe set *evaluates* progress.
//!
//! The policy is a two-component mixture over a discrete sampling space
//! (distortion level × font-size band):
//!
//! - **explore** — uniform draws over all cells (unbiased coverage);
//! - **exploit / highlight** — draws proportional to each cell's observed
//!   error EMA (hard-example mining: spend budget where the model currently
//!   fails).
//!
//! Honest caveat (same one `rsi` documents): the verified labels are the
//! load-bearing part — every synthetic sample is exact — while error-weighted
//! placement is curriculum learning whose gains over uniform sampling are
//! bounded. Measure against the uniform arm; don't assume a win.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::synthetic::DistortionConfig;

/// Font-size bands as `(font_size_px, image_height_px)`. The CRNN resizes
/// every input to a fixed height anyway, so the bands mainly vary stroke
/// weight and aspect ratio after resizing: small text stresses the
/// upscaler, large text stresses the fixed-width squeeze.
pub const SIZE_BANDS: [(f32, u32); 3] = [(20.0, 40), (32.0, 64), (44.0, 88)];

/// Number of distortion levels; indexes [`cell_distortion`].
pub const NUM_DISTORTION_LEVELS: usize = 3;

/// Total cells in the sampling space.
pub fn num_cells() -> usize {
    NUM_DISTORTION_LEVELS * SIZE_BANDS.len()
}

/// Map a flat cell index to `(distortion_level, size_band)`.
pub fn cell_coords(index: usize) -> (usize, usize) {
    (index / SIZE_BANDS.len(), index % SIZE_BANDS.len())
}

/// Distortion config for a distortion level: 0 = clean, 1 = mild, 2+ = heavy.
pub fn cell_distortion(level: usize) -> DistortionConfig {
    match level {
        0 => DistortionConfig::none(),
        1 => DistortionConfig::mild(),
        _ => DistortionConfig::heavy(),
    }
}

/// `(font_size_px, image_height_px)` for a size band.
pub fn cell_size_band(band: usize) -> (f32, u32) {
    SIZE_BANDS[band.min(SIZE_BANDS.len() - 1)]
}

/// CJK size bands `(font_size_px, image_height_px)`. The trainer
/// normalizes every input to `input_height` (32px), so the effective
/// glyph size is `font_size * 32 / image_height` — and every Latin band
/// collapses to ~16px effective. Sparse-stroke Latin survives that;
/// dense hanzi (~10-15 strokes/glyph) do not (measured: the first CJK
/// curriculum stalled at ~98-99% probe CER across len-3/8). Holding
/// `image_height` fixed and raising `font_size` yields ~20/24/28px
/// effective glyphs while keeping width diversity across bands.
pub const SIZE_BANDS_CJK: [(f32, u32); 3] = [(40.0, 64), (48.0, 64), (56.0, 64)];

/// `(font_size_px, image_height_px)` for a size band, script-aware.
pub fn cell_size_band_for(cjk: bool, band: usize) -> (f32, u32) {
    if cjk {
        SIZE_BANDS_CJK[band.min(SIZE_BANDS_CJK.len() - 1)]
    } else {
        cell_size_band(band)
    }
}

/// Error-weighted cell proposer. `cell_error` is a per-cell EMA of observed
/// per-sample error rates (0.0 = perfect, 1.0 = all wrong); `propose`
/// mixes uniform draws with draws proportional to that EMA.
pub struct AdaptiveSampler {
    cell_error: Vec<f32>,
    /// Fraction of proposals drawn proportional to cell error; the rest are
    /// uniform. 0.0 degenerates to pure uniform sampling.
    pub exploit_fraction: f32,
    /// Smoothing factor for the error EMA (higher = more reactive).
    ema_alpha: f32,
    rng: StdRng,
}

impl AdaptiveSampler {
    /// `seed` makes every proposal sequence reproducible. `exploit_fraction`
    /// in `[0, 1]`; values outside are clamped.
    pub fn new(seed: u64, exploit_fraction: f32) -> Self {
        Self {
            cell_error: vec![0.0; num_cells()],
            exploit_fraction: exploit_fraction.clamp(0.0, 1.0),
            ema_alpha: 0.3,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// Propose a cell index in `0..num_cells()`. With probability
    /// `exploit_fraction` the draw is proportional to `cell_error`
    /// (falling back to uniform while every cell's error is still zero);
    /// otherwise it is uniform.
    pub fn propose(&mut self) -> usize {
        if self.rng.gen_bool(self.exploit_fraction as f64) {
            let total: f32 = self.cell_error.iter().sum();
            if total > 0.0 {
                let mut pick = self.rng.r#gen::<f32>() * total;
                for (i, &e) in self.cell_error.iter().enumerate() {
                    pick -= e;
                    if pick <= 0.0 {
                        return i;
                    }
                }
                return num_cells() - 1;
            }
        }
        self.rng.gen_range(0..num_cells())
    }

    /// Record the mean observed error rate (0.0–1.0) for `cell`, updating
    /// its EMA. Out-of-range cells are ignored.
    pub fn observe(&mut self, cell: usize, error: f32) {
        if let Some(slot) = self.cell_error.get_mut(cell) {
            *slot = self.ema_alpha * error.clamp(0.0, 1.0) + (1.0 - self.ema_alpha) * *slot;
        }
    }

    /// Current EMA error for `cell` (diagnostics / logging).
    pub fn cell_error(&self, cell: usize) -> f32 {
        self.cell_error.get(cell).copied().unwrap_or(0.0)
    }
}

/// Pick the `k` hardest candidates by observed error. `candidates` pairs a
/// candidate position with its error rate; returns positions ordered by
/// admission priority (highest error first, ties keep candidate order).
/// Deterministic — no RNG, so both experiment arms can share it.
pub fn hardest_first(candidates: &[(usize, f32)], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| {
        candidates[b]
            .1
            .partial_cmp(&candidates[a].1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    order.truncate(k.min(candidates.len()));
    order.into_iter().map(|i| candidates[i].0).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn propose_stays_in_range_and_is_deterministic() {
        let mut a = AdaptiveSampler::new(42, 0.5);
        let mut b = AdaptiveSampler::new(42, 0.5);
        for _ in 0..500 {
            let c = a.propose();
            assert!(c < num_cells());
            assert_eq!(c, b.propose());
        }
    }

    #[test]
    fn exploit_fraction_zero_is_uniform_only() {
        let mut s = AdaptiveSampler::new(7, 0.0);
        for cell in 0..num_cells() {
            s.observe(cell, 1.0);
        }
        // Still uniform draws — exploit_fraction 0 disables error weighting.
        let mut counts = vec![0usize; num_cells()];
        for _ in 0..num_cells() * 200 {
            counts[s.propose()] += 1;
        }
        for &c in &counts {
            assert!(c > 50, "uniform draw starved a cell: {counts:?}");
        }
    }

    #[test]
    fn observed_errors_shift_proposals() {
        let mut s = AdaptiveSampler::new(7, 1.0);
        // One cell at error 1.0, all others 0 → every exploit draw lands there.
        s.observe(0, 1.0);
        for _ in 0..200 {
            assert_eq!(s.propose(), 0);
        }
    }

    #[test]
    fn observe_ema_converges_and_ignores_out_of_range() {
        let mut s = AdaptiveSampler::new(1, 0.5);
        s.observe(usize::MAX, 1.0); // ignored
        s.observe(0, 1.0);
        assert!((s.cell_error(0) - 0.3).abs() < 1e-6);
        s.observe(0, 0.0);
        assert!((s.cell_error(0) - 0.21).abs() < 1e-6);
    }

    #[test]
    fn hardest_first_orders_by_error_then_position() {
        let candidates = [(0usize, 0.1f32), (1, 0.9), (2, 0.9), (3, 0.5)];
        assert_eq!(hardest_first(&candidates, 3), vec![1, 2, 3]);
        assert_eq!(hardest_first(&candidates, 10), vec![1, 2, 3, 0]);
        assert!(hardest_first(&[], 4).is_empty());
    }
}
