# splat-lattice

Eisenstein A₂ lattice quantization, conservation-budget pruning, and
dynamic-weave primitives (origin-relative codec, snap trigger with
certificate, error-weighted event scheduler) for Gaussian splatting.
Zero dependencies, MIT.

```toml
[dependencies]
splat-lattice = "0.2"
```

## The question

Real-time Gaussian splatting is bounded by memory bandwidth: sorting,
rasterization overdraw, and streaming 59 float32 parameters (236 bytes) per
splat. Compression attacks the bytes; pruning attacks the count. This crate
applies two pieces of constraint geometry to those two levers.

**Quantization on the right lattice.** Scalar rounding quantizes on ℤ².
The hexagonal Eisenstein lattice A₂ is the provably optimal 2D quantizer:
normalized second moment G(A₂) = 5/(36√3) ≈ 0.080188 against
G(ℤ²) = 1/12 ≈ 0.083333 — 3.77% lower MSE (0.167 dB) at *identical density*,
i.e. identical bits. Positions and log-scale pairs quantize to Eisenstein
integer coordinates `(i, j)`. In 3D, A₂×ℤ beats the cubic lattice by ~2.6%.

**Pruning by conservation budget.** A splat's claim on the image is its
opacity mass, `opacity × projected area` — its share of the total opacity
budget. Ranking by mass instead of opacity measured +2.77 dB PSNR at 50%
kept and +3.32 dB at 25% kept on a synthetic scene; a deadband on mass
culls 16% of splats at 44.7 dB (visually free). Full numbers:
[docs/PROVING-GROUND.md](docs/PROVING-GROUND.md).

**The dynamic weave (0.2.0).** Four mechanisms measured together in one
dynamic pipeline at equal bytes and equal updates (2,400 splats, 75% kept,
bursty motion, 3 seeds): full weave **21.16 dB** vs opacity/global/
round-robin baseline **18.79 dB**. Minus-one ablation losses: mass pruning
1.62 dB, error-weighted t-minus scheduling 0.40, origin-relative storage
0.35, snap trigger 0.00 — near-additive (losses sum to the full gain).
The price is tail/latency: mean held age 15.7 vs 9.2 frames, max error
0.51 vs 0.41. Primitives:

- `OriginFrame` — origin-relative offset codec; ~1.0 B/splat position
  saving on clustered scenes at 50–128 splats/origin, overhead charged.
  Implicit (sorted) assignment required; explicit origin ids erase it.
- `SnapTrigger` + `ConfirmGate` — cell-crossing update eligibility with
  exact certificate `delta/√2` (speed/budget-independent *when every
  crossing is served*; a hard budget breaks it). Snap loses mean PSNR at
  equal budget — it buys the bound and zero-state candidate generation.
  Confirm-2 on consecutive *changed* frames gates sensor noise
  (σ ≳ delta/10 otherwise blows the budget).
- `error_score` + `TokenBank` + `select_updates` — t-minus scheduling:
  score = predicted error energy `(amp·sigma)²·(1−exp(−d²/4sigma²))`
  (the sigma² factor is load-bearing; omitting it measured −0.66 dB),
  budget conserved in a capped token bank for bursts.

```rust
use splat_lattice::{error_score, select_updates, OriginFrame, SnapTrigger, TokenBank};

let frame = OriginFrame::new([0.5, 0.5], 0.25, 6);   // ~112 splats/origin
let code = frame.encode([0.53, 0.47]).unwrap();       // None outside extent
let back = frame.decode(code);

let snap = SnapTrigger::new(0.008);
let eligible: Vec<bool> = splats.iter().map(|s| snap.crossed(s.sent, s.now)).collect();
let scores: Vec<f64> = splats.iter()
    .map(|s| error_score(s.amp, s.sigma, s.displacement)).collect();
let mut bank = TokenBank::new(90.0, 270.0);           // rate/frame, cap 3x
let overflow = bank.accrue();                          // must force-spend
let budget = bank.spend(usize::MAX);
let updates = select_updates(&scores, &eligible, budget.max(overflow as usize));
```

## Usage

```rust
use splat_lattice::{A2Quantizer, budget_select, deadband_filter, splat_mass};

let q = A2Quantizer::new(0.25);            // density = square lattice δ=0.25
let code = q.quantize2([1.03, -2.47]);     // Eisenstein integers
let back = q.dequantize2(code);

let masses: Vec<f64> = splats.iter().map(|s| splat_mass(s.opacity, s.scale_xy)).collect();
let keep = budget_select(&masses, 500_000);        // hard budget, deterministic
let alive = deadband_filter(&masses, 0.2);         // cheap cull
```

## Honest limitations

- The A₂ gain is real and free, and small: 0.167 dB. It does not touch
  sorting, overdraw, or spherical-harmonic bandwidth, which dominate.
- Quantization is encode/storage-side. Brute-force A₂ nearest-point measured
  26× scalar rounding on GPU; decode once at load, never per frame.
- Mass ranking is a heuristic score, not a certificate. Post-hoc pruning
  without fine-tuning loses to trained compaction (Compact-3DGS, GS², POP
  report 40–90% count reduction at ≤0.5 dB with training in the loop).
- The weave numbers are synthetic-scene mechanism proof (2D additive,
  no occlusion/camera/scene-cut; scene cut measured −3.62 dB for
  t-minus without a watchdog in its own lane). Mass magnitude is
  flattered by additive rendering; direction is trustworthy.
- A₂×ℤ is not the 3D optimum (A₃* is, 0.257 dB); that is future work.

## Interconnections

Part of the SuperInstance constraint-geometry line: `eisenstein-quantize`
(A₂ quantization core), `conservation-core` (budget object γ+H=C),
`pythagorean-exact` (rational rotors), `entropy-codec` (redundancy-ranked
transforms). Research write-up: `GAUSSIAN-SPLAT-GEOMETRY.md` in
[synergy-brainstorming](https://github.com/SuperInstance/synergy-brainstorming).
