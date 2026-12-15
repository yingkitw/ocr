//! Decode check for an RSI-trained CRNN checkpoint.
//!
//! Renders fixed strings through the same generator path used by
//! `rsi_train`, loads a `.bin` checkpoint, and prints predicted vs.
//! ground-truth text. A constant-output prediction means CTC collapse —
//! probe CER alone cannot distinguish collapse from weak learning.
//!
//! Usage:
//!   cargo run --release --example probe_crnn_cjk -- runs/cjklite64_tiny3.bin
//!   cargo run --release --example probe_crnn_cjk -- runs/font_tiny16.bin latin

use ocr::synthetic::generator::TextLineGenerator;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| "runs/cjklite_tiny16.bin".to_string());
    let latin = args.next().as_deref() == Some("latin");
    let model = ocr::recognition::loader::load_from_path(std::path::Path::new(&path))
        .unwrap_or_else(|e| panic!("load {path}: {e}"));
    eprintln!("loaded {path} (vocab={})", model.vocab.size());

    let (texts, bands): (Vec<&str>, Vec<(f32, u32)>) = if latin {
        (
            vec![
                "the", "and", "for", "are", "was", "but", "not", "you", "from", "they",
                "hello", "world", "ocr", "text", "test", "data", "code", "rust",
            ],
            vec![(20.0f32, 40u32), (32.0, 64), (44.0, 88)],
        )
    } else {
        (
            vec![
                "中国", "中国人", "会工作", "今天", "我们", "学校", "老师", "学生", "朋友", "时间",
                "现在", "知道", "中国人会工作", "我们今天去学校", "老师和学生",
            ],
            // Must match SIZE_BANDS_CJK in src/training/active.rs exactly.
            vec![(40.0f32, 64u32), (48.0, 64), (56.0, 64)],
        )
    };

    // Sanity: do different strings produce different pixels?
    {
        let g = if latin {
            TextLineGenerator::with_size(32.0, 64)
        } else {
            TextLineGenerator::with_cjk_size(48.0, 64)
        };
        eprintln!("font_count={}", g.font_count());
        let (a, b) = if latin { ("hello", "world") } else { ("中国", "美国") };
        let a = g.generate(a).image.to_luma8();
        let b = g.generate(b).image.to_luma8();
        eprintln!(
            "{a:?} vs {b:?} identical_pixels={} ({}x{} vs {}x{})",
            a.as_raw() == b.as_raw(),
            a.width(),
            a.height(),
            b.width(),
            b.height()
        );
    }

    let mut correct_chars = 0usize;
    let mut total_chars = 0usize;
    for (font_size, img_h) in bands {
        let generator = if latin {
            TextLineGenerator::with_size(font_size, img_h)
        } else {
            TextLineGenerator::with_cjk_size(font_size, img_h)
        };
        for text in &texts {
            let sample = generator.generate(text);
            let pred = model.recognize_from_sample(&sample);
            let pt: Vec<char> = pred.chars().collect();
            let tt: Vec<char> = text.chars().collect();
            let hits = tt.iter().zip(pt.iter()).filter(|(a, b)| a == b).count();
            correct_chars += hits;
            total_chars += tt.len();
            println!("[{font_size}px/{img_h}px] {text:?} -> {pred:?}");
        }
    }
    println!(
        "positional char match: {correct_chars}/{total_chars} ({:.1}%)",
        100.0 * correct_chars as f64 / total_chars as f64
    );
}
