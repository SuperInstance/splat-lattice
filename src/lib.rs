//! Lattice quantization and conservation-budget pruning for Gaussian splatting.
//!
//! Two ideas, both measured (see `docs/PROVING-GROUND.md`):
//!
//! 1. **Eisenstein (A₂) quantization.** At equal lattice density (equal bits),
//!    the hexagonal A₂ lattice is the optimal 2D quantizer: normalized second
//!    moment G(A₂) = 5/(36√3) ≈ 0.080188 vs G(ℤ²) = 1/12 ≈ 0.083333, a
//!    3.77% MSE reduction (0.167 dB) for free. Quantized points are stored as
//!    Eisenstein integer coordinates `(i, j)`, so a splat position pair or a
//!    log-scale pair becomes two integers. In 3D, A₂×ℤ (hexagonal prism)
//!    beats the cubic lattice by ~2.6% MSE at equal density; the true 3D
//!    optimum A₃* (0.257 dB) is future work.
//! 2. **Conservation-budget pruning.** Rank splats by *mass*
//!    `opacity × scale_x × scale_y` (projected area × opacity — the splat's
//!    share of the image's opacity budget), not opacity alone. On a synthetic
//!    8,000-splat scene, keeping 50% by mass beat keeping 50% by opacity by
//!    +2.77 dB PSNR; keeping 25%, +3.32 dB. A deadband on mass dropped 16%
//!    of splats at 44.7 dB PSNR against the unpruned render (visually free).
//!
//! Honest limitations: A₂ gain is real but small (0.167 dB theory); it does
//! not touch the dominant real-time costs (sorting, rasterization overdraw,
//! SH bandwidth). Quantization is an encode/storage win — decode once at
//! load, never per frame. Mass ranking is a heuristic score, not a
//! certificate; trained scenes with fine-tuning recover more than any
//! post-hoc ranking.
//!
//! # Example
//! ```
//! use splat_lattice::{A2Quantizer, budget_select, splat_mass};
//! let q = A2Quantizer::new(0.25);
//! let code = q.quantize2([1.03, -2.47]);
//! let back = q.dequantize2(code);
//! assert!((back[0] - 1.03).abs() < 0.25 && (back[1] + 2.47).abs() < 0.25);
//! let masses = [splat_mass(0.9, [2.0, 2.0]), splat_mass(0.1, [0.5, 0.5])];
//! assert_eq!(budget_select(&masses, 1), vec![0]);
//! ```

/// Hexagonal A₂ (Eisenstein) lattice quantizer at density `1/delta²`
/// points per unit area — the same density as a square lattice of spacing
/// `delta`, so bitrate comparisons are apples-to-apples.
#[derive(Debug, Clone, Copy)]
pub struct A2Quantizer {
    delta: f64,
    a: f64, // basis length: a²·(√3/2) = delta²
}

impl A2Quantizer {
    /// Create a quantizer whose density equals a square lattice of spacing
    /// `delta`. Panics if `delta <= 0`.
    pub fn new(delta: f64) -> Self {
        assert!(delta > 0.0, "delta must be positive");
        Self {
            delta,
            a: delta * (2.0 / 3.0f64.sqrt()).sqrt(),
        }
    }

    /// The equivalent square-lattice spacing (density parameter).
    pub fn delta(&self) -> f64 {
        self.delta
    }

    /// Quantize a 2D point to Eisenstein integer coordinates `(i, j)`:
    /// the lattice point is `a·(i + j/2, (√3/2)·j)`. Nearest-point exact
    /// (checks the four corners of the containing fundamental parallelogram).
    pub fn quantize2(&self, p: [f64; 2]) -> (i64, i64) {
        let s3 = 3.0f64.sqrt();
        let u = p[0] / self.a - p[1] / (self.a * s3);
        let v = 2.0 * p[1] / (self.a * s3);
        let (fu, fv) = (u.floor(), v.floor());
        let mut best = (0i64, 0i64);
        let mut bestd = f64::INFINITY;
        for du in 0..=1 {
            for dv in 0..=1 {
                let (i, j) = (fu as i64 + du, fv as i64 + dv);
                let q = self.dequantize2((i, j));
                let d = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
                if d < bestd {
                    bestd = d;
                    best = (i, j);
                }
            }
        }
        best
    }

    /// Reconstruct the lattice point for Eisenstein coordinates `(i, j)`.
    pub fn dequantize2(&self, code: (i64, i64)) -> [f64; 2] {
        let (i, j) = (code.0 as f64, code.1 as f64);
        [self.a * (i + j / 2.0), self.a * (3.0f64.sqrt() / 2.0) * j]
    }

    /// Quantize a 3D point on A₂×ℤ: A₂ in the first two coordinates, scalar
    /// quantization at spacing `delta` in the third. Equal density to the
    /// cubic lattice; ~2.6% lower MSE measured.
    pub fn quantize3(&self, p: [f64; 3]) -> (i64, i64, i64) {
        let (i, j) = self.quantize2([p[0], p[1]]);
        (i, j, (p[2] / self.delta).round() as i64)
    }

    /// Reconstruct a 3D point from [`Self::quantize3`] coordinates.
    pub fn dequantize3(&self, code: (i64, i64, i64)) -> [f64; 3] {
        let xy = self.dequantize2((code.0, code.1));
        [xy[0], xy[1], code.2 as f64 * self.delta]
    }

    /// Worst-case quantization error distance (Voronoi hexagon circumradius).
    pub fn max_error(&self) -> f64 {
        self.a / 3.0f64.sqrt()
    }
}

/// A splat's share of the opacity budget: `opacity × projected area`.
/// This is the conservation score — total image opacity mass is the budget,
/// and splats are kept by how much of it they carry.
pub fn splat_mass(opacity: f64, scale_xy: [f64; 2]) -> f64 {
    opacity * scale_xy[0].abs() * scale_xy[1].abs()
}

/// Select the `keep` highest-scoring indices under a hard budget.
/// Deterministic: ties break toward lower index. Returned indices are
/// sorted ascending (original order preserved for depth sorting downstream).
pub fn budget_select(scores: &[f64], keep: usize) -> Vec<usize> {
    let keep = keep.min(scores.len());
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&x, &y| {
        scores[y]
            .partial_cmp(&scores[x])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.cmp(&y))
    });
    idx.truncate(keep);
    idx.sort_unstable();
    idx
}

/// Deadband filter: indices whose score exceeds `threshold`. Splats below
/// the deadband contribute negligibly and can be culled without re-ranking
/// the rest — the cheap per-frame cull.
pub fn deadband_filter(scores: &[f64], threshold: f64) -> Vec<usize> {
    scores
        .iter()
        .enumerate()
        .filter(|(_, &s)| s > threshold)
        .map(|(i, _)| i)
        .collect()
}

/// Estimated bytes per splat for a lattice-quantized record: position
/// (three i16 Eisenstein/scalar codes), log-scale (three i16), rotation
/// quaternion (four i8), opacity (u8), DC color (three u8) — 20 bytes vs
/// 236 bytes for raw f32 degree-3 SH. SH truncation, not the lattice, is
/// most of that gap; the lattice's share is the 0.167 dB.
pub fn quantized_record_bytes() -> usize {
    3 * 2 + 3 * 2 + 4 + 1 + 3
}

#[cfg(test)]
mod tests {
    use super::*;

    // Deterministic pseudo-random points (LCG), no external deps.
    fn points(n: usize) -> Vec<[f64; 2]> {
        let mut s = 20261227u64;
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as f64 / (1u64 << 31) as f64) * 6.0 - 3.0
        };
        (0..n).map(|_| [next(), next()]).collect()
    }

    #[test]
    fn roundtrip_within_circumradius() {
        let q = A2Quantizer::new(0.25);
        for p in points(10_000) {
            let back = q.dequantize2(q.quantize2(p));
            let d = ((p[0] - back[0]).powi(2) + (p[1] - back[1]).powi(2)).sqrt();
            assert!(d <= q.max_error() + 1e-9, "d={d}");
        }
    }

    #[test]
    fn a2_beats_square_mse_at_equal_density() {
        let delta = 0.25;
        let q = A2Quantizer::new(delta);
        let pts = points(50_000);
        let mse_sq: f64 = pts
            .iter()
            .map(|p| {
                let r = [
                    (p[0] / delta).round() * delta,
                    (p[1] / delta).round() * delta,
                ];
                (p[0] - r[0]).powi(2) + (p[1] - r[1]).powi(2)
            })
            .sum::<f64>()
            / pts.len() as f64;
        let mse_a2: f64 = pts
            .iter()
            .map(|p| {
                let r = q.dequantize2(q.quantize2(*p));
                (p[0] - r[0]).powi(2) + (p[1] - r[1]).powi(2)
            })
            .sum::<f64>()
            / pts.len() as f64;
        // Theory: 3.77% reduction. Require at least 2% on this sample.
        assert!(mse_a2 < mse_sq * 0.98, "sq={mse_sq} a2={mse_a2}");
    }

    #[test]
    fn quantize3_roundtrip() {
        let q = A2Quantizer::new(0.5);
        let back = q.dequantize3(q.quantize3([1.1, -0.4, 2.24]));
        assert!((back[2] - 2.0).abs() < 1e-9);
        assert!((back[0] - 1.1).abs() < 0.5 && (back[1] + 0.4).abs() < 0.5);
    }

    #[test]
    fn budget_and_deadband() {
        let scores = [0.1, 5.0, 5.0, 0.2, 3.0];
        assert_eq!(budget_select(&scores, 2), vec![1, 2]); // tie -> lower index
        assert_eq!(budget_select(&scores, 99).len(), 5);
        assert_eq!(deadband_filter(&scores, 1.0), vec![1, 2, 4]);
        assert_eq!(quantized_record_bytes(), 20);
    }
}
