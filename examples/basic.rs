use splat_lattice::{budget_select, deadband_filter, splat_mass, A2Quantizer};

fn main() {
    // Quantize splat positions (or log-scale pairs) onto the Eisenstein lattice.
    let q = A2Quantizer::new(0.25);
    for p in [[1.03, -2.47], [0.0, 0.0], [-3.9, 4.2]] {
        let code = q.quantize2(p);
        println!("{p:?} -> Eisenstein {code:?} -> {:?}", q.dequantize2(code));
    }
    // Conservation-budget pruning: keep splats by opacity mass, not opacity.
    let splats = [(0.9, [2.0, 2.0]), (0.95, [0.1, 0.1]), (0.3, [3.0, 1.0])];
    let masses: Vec<f64> = splats.iter().map(|&(o, s)| splat_mass(o, s)).collect();
    println!("masses {masses:?}");
    println!("keep 2 by mass: {:?}", budget_select(&masses, 2));
    println!("deadband > 0.5: {:?}", deadband_filter(&masses, 0.5));
}
// (weave primitives exercised in README + tests)
