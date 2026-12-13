//! Inspect what a checkpoint predicts on synthetic samples.
//! usage: inspect_model <model.bin> [--invert] [--logits]
use ocr::synthetic::{SyntheticSample, TextLineGenerator};
use ocr::utils::Result;
use ndarray::Array2;

fn main() -> Result<()> {
    let mut path = None;
    let mut invert = false;
    let mut logits_mode = false;
    for a in std::env::args().skip(1) {
        match a.as_str() {
            "--invert" => invert = true,
            "--logits" => logits_mode = true,
            s => path = Some(s.to_string()),
        }
    }
    let model = ocr::recognition::loader::load_from_path(std::path::Path::new(&path.unwrap()))?;
    let r#gen = TextLineGenerator::with_size(28.0, 64);
    for text in ["HELLO", "World123", "ab"] {
        let mut s: SyntheticSample = r#gen.generate(text);
        if invert {
            let mut lum = s.image.to_luma8();
            image::imageops::invert(&mut lum);
            s.image = image::DynamicImage::ImageLuma8(lum);
        }
        let pred = model.recognize_from_sample(&s);
        println!("gt={text:?} invert={invert} pred={pred:?}");
        if logits_mode {
            let gray = s.image.to_luma8();
            let (w, h) = (gray.width() as usize, gray.height() as usize);
            let mut arr = Array2::zeros((h, w));
            for y in 0..h {
                for x in 0..w {
                    arr[[y, x]] = gray.get_pixel(x as u32, y as u32).0[0] as f32 / 255.0;
                }
            }
            let target_h = model.config.input_height;
            if h != target_h {
                arr = ocr::recognition::crnn::CrnnModel::resize_array2_height(&arr, target_h);
            }
            let logits = model.forward(&arr);
            let (t, v) = logits.dim();
            // per-frame argmax histogram + mean blank logit-prob (softmax)
            let mut argmax_count = vec![0usize; v];
            let mut blank_mass = 0.0f64;
            for ti in 0..t {
                let mut best = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                let mut sum = 0.0f32;
                for j in 0..v {
                    let l = logits[[ti, j]];
                    sum += l.exp();
                    if l > best_v { best_v = l; best = j; }
                }
                argmax_count[best] += 1;
                blank_mass += (logits[[ti, 0]] - sum.ln()).exp() as f64;
            }
            // Per-frame top-3 for the first 12 frames — is non-blank mass real?
            for ti in 0..t.min(12) {
                let mut scored: Vec<(f32, usize)> = (0..v)
                    .map(|j| {
                        let l = logits[[ti, j]];
                        // softmax prob
                        let mut sum = 0.0f32;
                        for jj in 0..v { sum += logits[[ti, jj]].exp(); }
                        (l.exp() / sum, j)
                    })
                    .collect();
                scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                let top3: Vec<String> = scored.iter().take(3).map(|&(p, c)| {
                    let name = if c == 0 { "<b>".into() } else { model.vocab.chars[c-1].to_string() };
                    format!("{name}:{p:.2}")
                }).collect();
                println!("    t={ti:>2} {}", top3.join(" "));
            }
            let top: Vec<(usize, usize)> = {
                let mut c: Vec<(usize, usize)> = argmax_count.iter().copied().enumerate().collect();
                c.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
                c.into_iter().take(6).collect()
            };
            println!("  T={t} V={v} mean_blank_prob={:.3}", blank_mass / t as f64);
            for (cls, n) in top {
                let ch = if cls == 0 { "<blank>".to_string() } else { model.vocab.chars[cls - 1].to_string() };
                println!("    argmax {ch:?} on {n}/{t} frames");
            }
        }
    }
    Ok(())
}
