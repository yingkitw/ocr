use ocr::training::ctc::ctc_loss_and_grad;
fn main() {
    let v = 97usize; let blank = 0usize;
    for &(t, l) in &[(64usize, 20usize), (128, 20), (256, 20), (64, 10)] {
        let logits = vec![0.0f32; t * v]; // uniform softmax
        let targets: Vec<usize> = (0..l).map(|i| 1 + (i * 7) % 95).collect();
        let (loss, _) = ctc_loss_and_grad(&logits, &targets, v, blank);
        println!("T={t:>3} L={l:>2} uniform-level loss = {loss:.2}");
    }
}
