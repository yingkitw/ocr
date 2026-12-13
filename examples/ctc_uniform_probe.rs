use ocr::training::ctc::ctc_loss_and_grad;
fn main() {
    let v = 96usize; let blank = 0usize;
    for &(t, l) in &[(16usize,3usize),(24,3),(32,3),(48,3),(16,4),(24,4),(32,4),(32,8),(48,8)] {
        let logits = vec![0.0f32; t * v];
        let targets: Vec<usize> = (0..l).map(|i| 1 + (i * 7) % 95).collect();
        let (loss, _) = ctc_loss_and_grad(&logits, &targets, v, blank);
        println!("T={t:>3} L={l:>2} uniform-level loss = {loss:.2}");
    }
}
