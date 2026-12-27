//! Lattice quantization, conservation-budget pruning, and dynamic-weave
//! primitives (origin-relative codec, snap trigger, error-weighted event
//! scheduler) for Gaussian splatting.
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

#![forbid(unsafe_code)]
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

// ---------------------------------------------------------------------------
// Weave primitives (0.2.0): origin-relative codec, snap trigger with
// certificate, error-weighted event scheduler. Measured together in a
// dynamic ablation (docs/PROVING-GROUND.md): full weave +2.37 dB over
// opacity/global/round-robin baseline at equal bytes and equal updates;
// minus-one losses mass 1.62, t-minus 0.40, origin 0.35, snap 0.00 dB.
// ---------------------------------------------------------------------------

/// Origin-relative position frame: splats near a shared origin store
/// small offsets instead of global coordinates. At equal total bits
/// (origin overhead charged against the offset bits) this measured
/// +0.35 dB in the dynamic weave and ~1.0 B/splat position saving on
/// clustered static scenes at 50–128 splats/origin. Assignment must be
/// implicit (sorted storage) — an explicit per-splat origin id can
/// erase the gain. Too many origins is catastrophic: overhead per
/// origin must stay amortized over ≳50 splats.
#[derive(Debug, Clone, Copy)]
pub struct OriginFrame {
    /// Frame origin (world coordinates of offset zero).
    pub origin: [f64; 2],
    /// Offset range width covered per axis, centered on `origin`.
    pub extent: f64,
    /// Bits per axis for the offset code.
    pub bits: u32,
}

impl OriginFrame {
    /// Panics if `extent <= 0` or `bits` is 0 or > 31.
    pub fn new(origin: [f64; 2], extent: f64, bits: u32) -> Self {
        assert!(extent > 0.0 && (1..=31).contains(&bits));
        Self {
            origin,
            extent,
            bits,
        }
    }

    /// Quantization step per axis: `extent / 2^bits`.
    pub fn step(&self) -> f64 {
        self.extent / (1u64 << self.bits) as f64
    }

    /// Worst-case reconstruction error distance for an in-extent point:
    /// half the cell diagonal, `step/√2`.
    pub fn max_error(&self) -> f64 {
        self.step() / std::f64::consts::SQRT_2
    }

    /// Encode a point to offset codes. `None` if the point lies outside
    /// the extent (caller must re-anchor or fall back to a global code;
    /// silently clipping is how correlated chain error starts).
    pub fn encode(&self, p: [f64; 2]) -> Option<(u32, u32)> {
        let max = (1u64 << self.bits) - 1;
        let mut code = [0u32; 2];
        for a in 0..2 {
            let t = (p[a] - self.origin[a]) / self.extent + 0.5;
            if !(0.0..=1.0).contains(&t) {
                return None;
            }
            code[a] = ((t * (max as f64 + 1.0)).floor() as u64).min(max) as u32;
        }
        Some((code[0], code[1]))
    }

    /// Decode offset codes back to world coordinates (cell centers).
    pub fn decode(&self, code: (u32, u32)) -> [f64; 2] {
        let n = (1u64 << self.bits) as f64;
        [
            self.origin[0] + ((code.0 as f64 + 0.5) / n - 0.5) * self.extent,
            self.origin[1] + ((code.1 as f64 + 0.5) / n - 0.5) * self.extent,
        ]
    }

    /// Bytes to store one origin + extent header (2×f32 + 2×f16 in 2D;
    /// charge this against the offset-bit budget when comparing frames).
    pub fn header_bytes() -> usize {
        12
    }
}

/// Snap trigger: a splat becomes update-eligible when it crosses a
/// lattice cell boundary of spacing `delta`. Hybrid form — trigger on
/// crossing, send the exact value. Measured honestly: snap timing
/// *loses* mean PSNR at equal update budget (−0.1…−1.0 dB, worse for
/// fast movers); what it buys is the certificate below and
/// zero-scheduler-state candidate generation. Under a hard update
/// budget the certificate breaks (crossed splats queue); it holds only
/// when every crossing is served.
#[derive(Debug, Clone, Copy)]
pub struct SnapTrigger {
    delta: f64,
}

impl SnapTrigger {
    /// Panics if `delta <= 0`.
    pub fn new(delta: f64) -> Self {
        assert!(delta > 0.0, "delta must be positive");
        Self { delta }
    }

    pub fn delta(&self) -> f64 {
        self.delta
    }

    /// Lattice cell containing `p`.
    pub fn cell(&self, p: [f64; 2]) -> (i64, i64) {
        (
            (p[0] / self.delta).floor() as i64,
            (p[1] / self.delta).floor() as i64,
        )
    }

    /// True if `now` is in a different cell than the last sent position.
    pub fn crossed(&self, last_sent: [f64; 2], now: [f64; 2]) -> bool {
        self.cell(last_sent) != self.cell(now)
    }

    /// Worst-case distance from a point to its cell center, `delta/√2`:
    /// exact, speed- and budget-independent — the snap certificate.
    /// (Hybrid exact-value sending doubles the reachable error to
    /// ~`delta·√2` before the next crossing; cell-center holding is
    /// what carries this bound.)
    pub fn certificate(&self) -> f64 {
        self.delta / std::f64::consts::SQRT_2
    }

    /// Cell center nearest `p` (the held value under pure snapping).
    pub fn snap(&self, p: [f64; 2]) -> [f64; 2] {
        [
            ((p[0] / self.delta).floor() + 0.5) * self.delta,
            ((p[1] / self.delta).floor() + 0.5) * self.delta,
        ]
    }
}

/// Confirm-`n` noise gate for snap triggers: require `n` consecutive
/// *changed* observations before firing. Sensor noise σ ≳ delta/10
/// otherwise blows the update budget (σ=delta/4 doubles it). Counting
/// consecutive changed frames — not consecutive frames in the *same*
/// new cell — is essential: same-cell confirmation starves fast movers
/// (|v| ≳ delta/2 per frame never confirms).
#[derive(Debug, Clone, Copy)]
pub struct ConfirmGate {
    needed: u32,
    streak: u32,
}

impl ConfirmGate {
    pub fn new(needed: u32) -> Self {
        Self {
            needed: needed.max(1),
            streak: 0,
        }
    }

    /// Feed one observation: `changed` = cell differs from last sent.
    /// Returns true exactly when the gate fires (then resets).
    pub fn observe(&mut self, changed: bool) -> bool {
        if changed {
            self.streak += 1;
            if self.streak >= self.needed {
                self.streak = 0;
                return true;
            }
        } else {
            self.streak = 0;
        }
        false
    }
}

/// Predicted image-error energy of a splat displaced by `d` from its
/// held position: `(amp·sigma)²·(1−exp(−d²/4sigma²))`.
///
/// This is the t-minus countdown score — count *error*, not motion.
/// Raw displacement urgency loses to round-robin (amplitude- and
/// saturation-blind); error weighting measured +0.47…0.75 dB over
/// round-robin at equal updates, and +0.40 dB over snap-FIFO in the
/// weave. The `sigma²` factor matters whenever splat sizes vary: the
/// MSE of a displaced Gaussian is ∝ amp²·sigma²·(1−exp(−d²/4sigma²)),
/// and omitting sigma² (invisible in constant-sigma scenes) measured
/// −0.66 dB against FIFO in the weave pilot.
pub fn error_score(amp: f64, sigma: f64, displacement: f64) -> f64 {
    if sigma <= 0.0 {
        return 0.0;
    }
    let a = amp * sigma;
    a * a * (1.0 - (-displacement * displacement / (4.0 * sigma * sigma)).exp())
}

/// Conservation token bank for update scheduling: tokens accrue at
/// `rate` per frame up to `cap`; unspent budget is conserved for
/// bursts instead of expiring (spend-or-lose). Banking measured a
/// small genuine gain (+0.04…0.09 dB) *once the score is right*, ~0
/// before — the score is first-order, banking second-order. A cap of
/// ~3× rate prevents one-frame bank dumps; overflow beyond the cap
/// should be force-spent (see [`TokenBank::overflow`]) or dim splats
/// starve permanently below the eligibility threshold.
#[derive(Debug, Clone, Copy)]
pub struct TokenBank {
    rate: f64,
    cap: f64,
    tokens: f64,
}

impl TokenBank {
    /// Panics if `rate <= 0` or `cap < rate`.
    pub fn new(rate: f64, cap: f64) -> Self {
        assert!(rate > 0.0 && cap >= rate);
        Self {
            rate,
            cap,
            tokens: 0.0,
        }
    }

    /// Accrue one frame of budget. Returns tokens that would overflow
    /// the cap — the caller must spend at least this many updates this
    /// frame (on the best remaining candidates) to avoid starvation.
    pub fn accrue(&mut self) -> f64 {
        self.tokens += self.rate;
        (self.tokens - self.cap).max(0.0)
    }

    /// Currently banked tokens.
    pub fn balance(&self) -> f64 {
        self.tokens
    }

    /// Spend up to `n` tokens; returns how many were actually spent.
    pub fn spend(&mut self, n: usize) -> usize {
        let spent = (n as f64).min(self.tokens.floor()).max(0.0) as usize;
        self.tokens -= spent as f64;
        spent
    }
}

/// Select up to `budget` update indices: highest `scores` among
/// `eligible`, deterministic (ties break toward lower index). This is
/// the scheduler core the weave measured; eligibility typically comes
/// from [`SnapTrigger::crossed`], scores from [`error_score`], budget
/// from [`TokenBank`].
pub fn select_updates(scores: &[f64], eligible: &[bool], budget: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len())
        .filter(|&i| eligible.get(i).copied().unwrap_or(false))
        .collect();
    idx.sort_by(|&x, &y| {
        scores[y]
            .partial_cmp(&scores[x])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.cmp(&y))
    });
    idx.truncate(budget);
    idx
}

impl A2Quantizer {
    /// Lego stud: alias of `max_error` under the shared stud name.
    pub fn max_constraint_error(&self) -> f64 {
        self.max_error()
    }
    /// Refusal-style constructor: `None` instead of asserting on bad delta.
    pub fn try_new(delta: f64) -> Option<Self> {
        if delta > 0.0 && delta.is_finite() {
            Some(Self::new(delta))
        } else {
            None
        }
    }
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
    #[test]
    fn origin_frame_roundtrip_and_bounds() {
        let f = OriginFrame::new([0.5, 0.5], 0.25, 6);
        assert!((f.step() - 0.25 / 64.0).abs() < 1e-12);
        for p in points(10_000) {
            let p = [0.5 + p[0] * 0.04, 0.5 + p[1] * 0.04]; // inside extent
            let code = f.encode(p).expect("in extent");
            let back = f.decode(code);
            let d = ((p[0] - back[0]).powi(2) + (p[1] - back[1]).powi(2)).sqrt();
            assert!(d <= f.max_error() + 1e-9, "d={d}");
        }
        assert!(f.encode([2.0, 0.5]).is_none()); // outside: no silent clip
        assert_eq!(OriginFrame::header_bytes(), 12);
    }

    #[test]
    fn snap_certificate_exact() {
        let s = SnapTrigger::new(0.02);
        assert!((s.certificate() - 0.02 / std::f64::consts::SQRT_2).abs() < 1e-15);
        for p in points(10_000) {
            let c = s.snap(p);
            let d = ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)).sqrt();
            assert!(d <= s.certificate() + 1e-9, "d={d}");
        }
        assert!(s.crossed([0.001, 0.0], [0.021, 0.0]));
        assert!(!s.crossed([0.001, 0.0], [0.019, 0.0]));
    }

    #[test]
    fn confirm_gate_counts_changed_not_same_cell() {
        let mut g = ConfirmGate::new(2);
        assert!(!g.observe(true));
        assert!(g.observe(true)); // second consecutive change fires
        assert!(!g.observe(false)); // quiet resets streak
        assert!(!g.observe(true));
        assert!(g.observe(true));
    }

    #[test]
    fn error_score_saturates_and_scales_with_sigma() {
        assert_eq!(error_score(1.0, 0.02, 0.0), 0.0);
        let near = error_score(1.0, 0.02, 0.01);
        let far = error_score(1.0, 0.02, 0.2);
        assert!(far > near && far <= (0.02f64).powi(2) + 1e-12); // saturates at (amp*sigma)^2
                                                                 // sigma^2 factor: doubling sigma quadruples saturated score
        assert!((error_score(1.0, 0.04, 1.0) / far - 4.0).abs() < 0.01);
        assert_eq!(error_score(1.0, 0.0, 1.0), 0.0);
    }

    #[test]
    fn token_bank_conserves_and_reports_overflow() {
        let mut b = TokenBank::new(10.0, 30.0);
        assert_eq!(b.accrue(), 0.0);
        assert_eq!(b.spend(4), 4);
        assert_eq!(b.balance(), 6.0); // unspent conserved, not expired
        b.accrue();
        b.accrue(); // 26
        assert_eq!(b.accrue(), 6.0); // 36 -> 6 over cap must force-spend
        assert_eq!(b.spend(100), 36);
        assert_eq!(b.balance(), 0.0);
    }

    #[test]
    fn select_updates_top_scores_eligible_only() {
        let scores = [0.1, 5.0, 5.0, 9.0, 3.0];
        let elig = [true, true, true, false, true];
        assert_eq!(select_updates(&scores, &elig, 2), vec![1, 2]); // tie -> lower index
        assert_eq!(select_updates(&scores, &elig, 99).len(), 4);
        assert!(select_updates(&scores, &elig, 0).is_empty());
    }
}
