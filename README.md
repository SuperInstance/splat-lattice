# splat-lattice

Eisenstein A₂ lattice quantization and conservation-budget pruning primitives
for Gaussian splatting. Zero dependencies, MIT.

```toml
[dependencies]
splat-lattice = "0.1"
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
- A₂×ℤ is not the 3D optimum (A₃* is, 0.257 dB); that is future work.

## Interconnections

Part of the SuperInstance constraint-geometry line: `eisenstein-quantize`
(A₂ quantization core), `conservation-core` (budget object γ+H=C),
`pythagorean-exact` (rational rotors), `entropy-codec` (redundancy-ranked
transforms). Research write-up: `GAUSSIAN-SPLAT-GEOMETRY.md` in
[synergy-brainstorming](https://github.com/SuperInstance/synergy-brainstorming).
