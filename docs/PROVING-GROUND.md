# Proving ground — measured 2026-12-27

Synthetic scene: 8,000 anisotropic splats, 96×96, exact front-to-back alpha
compositing (NumPy reference render; seed 20261227). Lattice MSE: 1M Gaussian
points. GPU timing: NVIDIA Thor (torch), under ~98% background experiment load —
relative costs only.

## A₂ vs square lattice, equal density (equal bits)

| δ | MSE square | MSE A₂ | reduction | gain |
|---|---|---|---|---|
| 0.5 | 0.041659 | 0.040097 | 3.75% | 0.166 dB |
| 0.25 | 0.010416 | 0.010027 | 3.74% | 0.165 dB |
| 0.125 | 0.002602 | 0.002506 | 3.69% | 0.163 dB |

Theory: G(A₂)=5/(36√3)=0.080188 vs G(ℤ²)=1/12=0.083333 → 3.77%, 0.167 dB. Confirmed.
3D A₂×ℤ vs cubic: 2.61% / 2.51% MSE reduction (0.115 / 0.110 dB) at δ=0.5/0.25.

Position quantization in the render (PSNR vs unquantized):

| δ (px) | square | A₂ | gain |
|---|---|---|---|
| 2.0 | 31.76 | 32.14 | +0.37 dB |
| 1.0 | 37.65 | 37.68 | +0.03 dB |
| 0.5 | 43.31 | 43.69 | +0.39 dB |

Noisy at this scene size; sign consistently positive, magnitude ~theory.

GPU encode cost (Thor, contended): square round 0.18 ms/1M points, brute-force
A₂ nearest-point 4.80 ms/1M (26×). Encode-time only — decode once at load.
Per-frame A₂ decode of 4M splats (28.7 ms brute) would blow the frame budget;
do not decode per frame.

## Conservation-budget pruning (keep fraction, PSNR vs full render)

| keep | by opacity | by mass (opacity×area) | random |
|---|---|---|---|
| 50% | 29.15 | **31.92** | 22.35 |
| 25% | 22.11 | **25.43** | 17.70 |

Mass ranking: +2.77 dB at 50%, +3.32 dB at 25% over opacity ranking.

Deadband on mass: threshold 0.05 drops 3.1% of splats at 62.1 dB;
0.1 drops 7.7% at 52.9 dB; 0.2 drops 16.0% at 44.7 dB (visually free).

## Exact-rotor drift (context, not in this crate)

Float32 rotation matrix composed 10⁶ times (16-63-65 Pythagorean angle):
orthogonality error 0.0056, det 1.0040, angle error 3.2×10⁻⁴ rad.
Float64: 4.1×10⁻¹². Exact rational rotor in i128 overflows after ~21
compositions at denominator 65 — exactness is bounded; periodic exact reset
or denominator management is required. Drift is a dynamic/4D-splat concern,
not a static-scene one.

## Dynamic weave ablation (2026-12-27, lane 4)

One pipeline: mass pruning + origin-relative storage (16 implicit origins,
~112 splats/origin, overhead charged to position bits) + hybrid snap-trigger
(delta=0.008, exact values) + error-weighted t-minus scheduling
((amp·sigma)²·(1−exp(−d²/4sigma²)), token bank cap 3u). N0=2400 2D additive
splats, keep 1800, 64×64, T=220 bursty frames, 3 seeds. Equal bytes
(9900 B storage every variant) and equal update allowance (90/frame;
actual 19530–19800).

| variant | PSNR | Δ vs full | mean age (f) | max err |
|---|---|---|---|---|
| full weave | 21.16 | — | 15.7 | 0.505 |
| −mass (opacity) | 19.54 | −1.62 | 15.4 | 0.509 |
| −origin (global) | 20.81 | −0.35 | 16.3 | 0.495 |
| −snap (all eligible) | 21.16 | −0.00 | 17.3 | 0.506 |
| −tminus (snap-FIFO) | 20.76 | −0.40 | 11.8 | 0.387 |
| baseline (opacity+global+RR) | 18.79 | −2.37 | 9.2 | 0.408 |

Minus-one losses sum to 2.37 dB = full−baseline: near-additive. Snap
contributes 0.00 dB (structural gate only; its delta/√2 certificate does
not survive a hard update budget). Pilot finding: amp²-only score (no
sigma²) lost to FIFO by 0.66 dB; the sigma² factor in `error_score` is
the correction. Full record: SPLAT-WEAVE.md in synergy-brainstorming.
