//! Overfit probe: can the CRNN memorize a tiny fixed training set?
//!
//! HEALTH CHECK, not a benchmark. A healthy network drives loss → ~0 on
//! 1–4 fixed samples within a few hundred steps (MEMORY §23). If loss
//! plateaus near its initial value, suspect severed gradients or a broken
//! objective — not "needs more data".
//!
//!   cargo run --release --example overfit_probe -- [--steps 300] [--lr 0.005]

use ocr::recognition::crnn::CrnnConfig;
use ocr::recognition::crnn::CrnnModel;
use ocr::synthetic::TextLineGenerator;
use ocr::training::crnn_trainer::{CrnnTrainer, FullAdamState};
use ocr::utils::Result;

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let mut steps = 300usize;
    let mut lr = 0.005f32;
    let mut texts: Vec<String> = Vec::new();
    let mut font_size = 28.0f32;
    let mut img_h = 64u32;
    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--steps" => steps = iter.next().unwrap().parse().unwrap(),
            "--lr" => lr = iter.next().unwrap().parse().unwrap(),
            "--text" => texts.push(iter.next().unwrap()),
            "--font" => font_size = iter.next().unwrap().parse().unwrap(),
            "--height" => img_h = iter.next().unwrap().parse().unwrap(),
            "--help" | "-h" => {
                println!("usage: overfit_probe [--steps N] [--lr F] [--text S] [--font F] [--height H]");
                return Ok(());
            }
            other => panic!("unknown flag: {other}"),
        }
    }

    if texts.is_empty() {
        texts = vec!["ab".to_string(), "ab".to_string()];
    }
    // Fixed samples, mid-size band — short labels keep T small so each
    // step is fast even in longer runs. Repeat --text for a diverse set.
    let r#gen = TextLineGenerator::with_size(font_size, img_h);
    let samples: Vec<_> = texts.iter().map(|t| r#gen.generate(t)).collect();
    for s in &samples {
        println!("gt: {:?}  ({}x{})", s.ground_truth, s.image.width(), s.image.height());
    }

    let mut trainer = CrnnTrainer::new(CrnnModel::new(CrnnConfig::default()))
        .with_learning_rate(lr);
    let mut adam = FullAdamState::new_like(&trainer.model);

    for step in 1..=steps {
        let loss = trainer.train_batch_full(&samples, &mut adam);
        if step % 25 == 0 || step == 1 || step == steps {
            let preds: Vec<String> = samples
                .iter()
                .map(|s| trainer.model.recognize_from_sample(s))
                .collect();
            println!(
                "step {step:>4}  loss={loss:.4}  preds={preds:?}",
            );
        }
    }
    Ok(())
}
