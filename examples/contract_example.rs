// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use splat_lattice::A2Quantizer;
    let q = A2Quantizer::new(0.25);
    let code = q.quantize2([1.03, -2.47]);
    let back = q.dequantize2(code);
    println!("{code:?} -> {back:?}, max_error {}", q.max_error());
}
