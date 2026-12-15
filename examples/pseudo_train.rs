//! Pseudo-label fine-tuning: teach the CRNN on REAL document line crops
//! labeled by the WebOCR template engine (the working teacher).
//!
//! Pipeline per image: decode → grayscale → `webocr::TemplateOcr` full-page
//! run → each `LineResult` becomes a candidate `SyntheticSample` (crop of
//! the line box + the engine's text as `ground_truth`). Candidates are
//! filtered to printable ASCII (the CRNN vocab is `' '..='~'`), a length
//! window, and a minimum mean char score, then mixed into training batches
//! alongside clean synthetic samples (`--real-frac` controls the ratio).
//!
//! This attacks the two gaps synthetic-only training can't close: real
//! image statistics (noise, photos, scans, unusual fonts) and label scale
//! (every line of every document is a free labeled sample).
//!
//! Caveats:
//! - Line boxes live in the deskewed binarized coordinate space; when the
//!   deskew pass rotates the page the crop can be slightly misaligned. The
//!   generous vertical padding absorbs small skew; heavily skewed pages
//!   produce some noisy crops — the score/charset filters remove most.
//! - Pseudo-labels are only as good as the teacher. `--min-score` trades
//!   quantity for label quality; inspect `harvest` stats before long runs.
//! - The real pool is sampled WITH replacement each round — a small corpus
//!   will be seen many times (fine-tuning, not epoch training).
//!
//!   cargo run --release --example pseudo_train -- \
//!       --images test_images --init-from /tmp/rsi_a8s2.bin \
//!       --rounds 100 --real-frac 0.5 --output /tmp/crnn_real.bin

use ocr::recognition::crnn::CrnnConfig;
use ocr::recognition::model_format;
use ocr::synthetic::{SyntheticSample, TextLineGenerator};
use ocr::training::active::{self, cell_size_band_for};
use ocr::training::crnn_trainer::{levenshtein_distance, CrnnTrainer, FullAdamState};
use ocr::utils::Result;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = Args::parse();
    println!(
        "pseudo_train: images={:?} rounds={} batch={} real_frac={:.2} lr={} seed={} labels={} placement={}",
        args.images, args.rounds, args.batch_size, args.real_frac, args.learning_rate, args.seed, args.labels, args.placement,
    );

    let cjk = args.script.starts_with("cjk");
    // ---- Harvest pseudo-labeled line crops -------------------------------
    // CJK mode uses the union template library (Han + Kana + Hangul +
    // ASCII, ~97k templates) as the teacher; latin keeps the ASCII lib.
    let teacher = if cjk {
        println!("building CJK template teacher (union library)...");
        ocr::webocr::TemplateOcr::with_system_cjk()
            .map_err(|e| ocr::utils::OcrError::ModelLoad(e))?
    } else {
        ocr::webocr::TemplateOcr::new()
            .map_err(|e| ocr::utils::OcrError::ModelLoad(e))?
    };
    // Labels must be representable in the student vocab or CTC targets
    // collapse to blank. CJK modes admit chars in the script vocab
    // (cjk: ASCII+Han+kana+punct; cjk-lite: ~100 hanzi+punct); latin
    // keeps ' '..='~'.
    let label_vocab = match args.script.as_str() {
        "cjk" => Some(ocr::recognition::crnn::Vocabulary::cjk()),
        "cjk-lite" => Some(ocr::recognition::crnn::Vocabulary::cjk_hanzi(100)),
        _ => None,
    };
    let files = collect_images(&args.images)?;
    println!("scanning {} image file(s) for text lines...", files.len());

    let mut pool: Vec<SyntheticSample> = Vec::new();
    let mut lines_seen = 0usize;
    let mut rejected_ascii = 0usize;
    let mut rejected_len = 0usize;
    let mut rejected_score = 0usize;

    for path in &files {
        let Some(gray) = load_gray(path) else {
            eprintln!("  skip {} (decode failed)", path.display());
            continue;
        };
        let (w, h) = (gray.width() as usize, gray.height() as usize);
        let webocr_gray = ocr::webocr::GrayImage {
            width: w,
            height: h,
            data: gray.as_raw().to_vec(),
        };
        let result = teacher.recognize(&webocr_gray);
        for line in &result.lines {
            lines_seen += 1;
            let charset_ok = match &label_vocab {
                Some(v) => line.text.chars().all(|c| v.char_to_idx.contains_key(&c)),
                None => line.text.chars().all(|c| (' '..='~').contains(&c)),
            };
            if !charset_ok {
                rejected_ascii += 1;
                continue;
            }
            let len = line.text.chars().count();
            if len < args.min_len || len > args.max_len {
                rejected_len += 1;
                continue;
            }
            let score = if line.chars.is_empty() {
                0.0
            } else {
                line.chars.iter().map(|c| c.score).sum::<f32>() / line.chars.len() as f32
            };
            if score < args.min_score {
                rejected_score += 1;
                continue;
            }
            if let Some(crop) = crop_line(&gray, line.x0, line.y0, line.x1, line.y1) {
                if crop.width() < args.min_crop_w || crop.height() < args.min_crop_h {
                    continue;
                }
                if let Some(dir) = &args.dump_crops {
                    let safe: String = line
                        .text
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                        .take(40)
                        .collect();
                    let name = format!(
                        "{}_{}_{}_{}.png",
                        path.file_stem().and_then(|s| s.to_str()).unwrap_or("img"),
                        pool.len(),
                        (score * 100.0) as u32,
                        safe
                    );
                    crop.save(Path::new(dir).join(name)).ok();
                }
                pool.push(SyntheticSample {
                    image: image::DynamicImage::ImageLuma8(crop),
                    ground_truth: line.text.clone(),
                });
            }
        }
    }
    println!(
        "harvest: {} lines seen -> {} kept (ascii -{}, len -{}, score -{})",
        lines_seen,
        pool.len(),
        rejected_ascii,
        rejected_len,
        rejected_score,
    );
    if pool.is_empty() {
        eprintln!("no usable pseudo-labeled lines — nothing to train on");
        std::process::exit(1);
    }

    // Hold out ~15% of the pool as a real-data probe — the synthetic probe
    // can't show whether real-image reading improved. Teacher-labeled, so
    // it measures agreement-with-teacher, the best available proxy.
    let mut split_rng = StdRng::seed_from_u64(args.seed ^ 0xBEEF);
    let mut order: Vec<usize> = (0..pool.len()).collect();
    order.shuffle(&mut split_rng);
    let holdout_n = (pool.len() / 7).max(1);
    let mut real_probe: Vec<SyntheticSample> = Vec::new();
    let mut train_pool: Vec<SyntheticSample> = Vec::new();
    for (rank, &i) in order.iter().enumerate() {
        if rank < holdout_n {
            real_probe.push(pool[i].clone());
        } else {
            train_pool.push(pool[i].clone());
        }
    }
    println!(
        "pool split: {} train / {} held-out real probe",
        train_pool.len(),
        real_probe.len()
    );

    // ---- Model + synthetic fallback --------------------------------------
    let base_model = match &args.init_from {
        Some(path) => {
            println!("init-from: {path}");
            ocr::recognition::loader::load_from_path(Path::new(path))?
        }
        None if cjk => {
            let vocab = match args.script.as_str() {
                "cjk-lite" => ocr::recognition::crnn::Vocabulary::cjk_hanzi(100),
                _ => ocr::recognition::crnn::Vocabulary::cjk(),
            };
            let mut cfg = CrnnConfig::tiny();
            cfg.hidden_size = 64;
            cfg.input_height = 64; // dense hanzi need 2x the Latin frame height
            cfg.num_classes = vocab.size();
            ocr::recognition::crnn::CrnnModel::new_with_vocab(cfg, vocab)
        }
        None => ocr::recognition::crnn::CrnnModel::new(CrnnConfig::default()),
    };
    let mut trainer = CrnnTrainer::new(base_model)
        .with_learning_rate(args.learning_rate)
        .with_dctc_lambda(args.dctc_lambda)
        .with_batch_size(args.batch_size);
    let mut adam = FullAdamState::new_like(&trainer.model);
    if cjk {
        println!("student vocab size: {}", trainer.model.vocab.size());
    }

    let generators: Vec<TextLineGenerator> = (0..active::SIZE_BANDS.len())
        .map(|b| {
            let (font_size, image_height) = cell_size_band_for(cjk, b);
            if cjk {
                TextLineGenerator::with_cjk_size(font_size, image_height)
            } else {
                TextLineGenerator::with_size(font_size, image_height)
            }
        })
        .collect();
    let text_pool: Vec<char> = if cjk {
        trainer.model.vocab.chars.clone()
    } else {
        b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?;-:()\"'"
            .iter()
            .map(|&b| b as char)
            .collect()
    };

    // Fixed clean-cell probe (cells 0,1,2 = distortion level 0) so the
    // metric tracks the distribution this run actually trains on.
    let mut probe_rng = StdRng::seed_from_u64(args.seed ^ 0x5EED_5EED);
    let mut probe: Vec<SyntheticSample> = Vec::new();
    for band in 0..active::SIZE_BANDS.len() {
        for _ in 0..args.probe_per_cell {
            let text = random_text(&mut probe_rng, args.max_len.min(16), &text_pool);
            probe.push(generators[band].generate(&text));
        }
    }

    // Adaptive placement (mixture arm): per-crop EMA of the model's error
    // vs the teacher label, sampled proportionally. The 0.05 floor prevents
    // the hard-cell starvation failure mode documented in the thesis (N2).
    // Error is always measured against the teacher label in BOTH label
    // modes, so placement sees the same signal regardless of --labels.
    let adaptive = args.placement == "adaptive";
    let mut weights = vec![1.0f64; train_pool.len()];

    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut best_cer = f32::INFINITY;
    let started = Instant::now();
    println!(
        "probe baseline: cer={:.2}%  real_cer={:.2}%  ({} / {} samples)",
        probe_cer(&trainer, &probe) * 100.0,
        if real_probe.is_empty() {
            f32::NAN
        } else {
            probe_cer(&trainer, &real_probe) * 100.0
        },
        probe.len(),
        real_probe.len()
    );

    for round in 1..=args.rounds {
        let real_n = ((args.batch_size as f32) * args.real_frac).round() as usize;
        let mut batch: Vec<SyntheticSample> = Vec::with_capacity(args.batch_size);
        let cdf: Vec<f64> = if adaptive {
            let mut c = 0.0;
            weights.iter().map(|w| { c += w; c }).collect()
        } else {
            Vec::new()
        };
        for _ in 0..real_n {
            let i = if adaptive {
                let x = rng.gen_range(0.0..1.0) * cdf[cdf.len() - 1];
                cdf.partition_point(|&c| c < x).min(train_pool.len() - 1)
            } else {
                rng.gen_range(0..train_pool.len())
            };
            let crop = &train_pool[i];
            // Forward pass is needed for self-labels AND for the adaptive
            // placement error signal; skipped only for uniform+oracle.
            let pred = if args.labels == "self" || adaptive {
                Some(trainer.model.recognize_from_sample(crop))
            } else {
                None
            };
            if adaptive {
                let p = pred.as_deref().unwrap_or("");
                let gt_len = crop.ground_truth.chars().count().max(1) as f64;
                let err = levenshtein_distance(&crop.ground_truth, p) as f64 / gt_len;
                weights[i] = (0.9 * weights[i] + 0.1 * err).max(0.05);
            }
            batch.push(SyntheticSample {
                image: crop.image.clone(),
                ground_truth: if args.labels == "self" {
                    pred.unwrap()
                } else {
                    crop.ground_truth.clone()
                },
            });
        }
        while batch.len() < args.batch_size {
            let band = rng.gen_range(0..generators.len());
            let text = random_text(&mut rng, args.max_len.min(16), &text_pool);
            batch.push(generators[band].generate(&text));
        }

        let loss = trainer.train_batch_full(&batch, &mut adam);

        let mut line = format!(
            "round {round:>3}/{}  loss={loss:.4}  real={}  {:.1}s",
            args.rounds,
            real_n,
            started.elapsed().as_secs_f32(),
        );
        if round % args.eval_every == 0 || round == args.rounds {
            let cer = probe_cer(&trainer, &probe);
            let real_cer = if real_probe.is_empty() {
                f32::NAN
            } else {
                probe_cer(&trainer, &real_probe)
            };
            // Best checkpoint tracks the REAL probe — that's the metric
            // this run exists to move. Fall back to synthetic when the
            // holdout is empty.
            let select = if real_probe.is_empty() { cer } else { real_cer };
            if select < best_cer {
                best_cer = select;
                if let Some(out) = &args.output {
                    save_model(&trainer.model, out);
                }
            }
            line.push_str(&format!(
                "  probe_cer={:.2}%  real_cer={:.2}%  best={:.2}%",
                cer * 100.0,
                real_cer * 100.0,
                best_cer * 100.0
            ));
        }
        println!("{line}");
    }

    println!(
        "done: best {} cer {:.2}% in {:.1}s",
        if real_probe.is_empty() { "probe" } else { "real-probe" },
        best_cer * 100.0,
        started.elapsed().as_secs_f32()
    );
    Ok(())
}

/// Decode an image file to 8-bit grayscale (first frame for multi-page TIFF).
fn load_gray(path: &Path) -> Option<image::GrayImage> {
    let img = image::open(path).ok()?;
    Some(img.to_luma8())
}

/// Expand a webocr line box into a padded grayscale crop, clamped to bounds.
fn crop_line(
    gray: &image::GrayImage,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> Option<image::GrayImage> {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let line_h = y1.saturating_sub(y0);
    let pad_y = (line_h / 5).max(2);
    let pad_x = 2usize;
    let cx0 = x0.saturating_sub(pad_x).min(w.saturating_sub(1));
    let cy0 = y0.saturating_sub(pad_y).min(h.saturating_sub(1));
    let cx1 = (x1 + pad_x).min(w);
    let cy1 = (y1 + pad_y).min(h);
    if cx1 <= cx0 || cy1 <= cy0 {
        return None;
    }
    Some(
        image::imageops::crop_imm(gray, cx0 as u32, cy0 as u32, (cx1 - cx0) as u32, (cy1 - cy0) as u32)
            .to_image(),
    )
}

/// Recursively collect image files under `specs` (files or directories).
fn collect_images(specs: &[String]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for spec in specs {
        for part in spec.split(',') {
            let path = PathBuf::from(part.trim());
            if path.is_dir() {
                collect_dir(&path, &mut out)?;
            } else {
                out.push(path);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Recursively collect image files under `dir`.
fn collect_dir(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_dir() {
            collect_dir(&p, out)?;
        } else if p.is_file()
            && matches!(
                p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .as_deref(),
                Some("png" | "jpg" | "jpeg" | "tif" | "tiff" | "bmp" | "webp")
            )
        {
            out.push(p);
        }
    }
    Ok(())
}

/// Same charset/length distribution as `rsi_train::random_text`; `pool`
/// is the ASCII set for latin or the model vocab for `--script cjk`.
fn random_text(rng: &mut StdRng, len: usize, pool: &[char]) -> String {
    (0..len).map(|_| pool[rng.gen_range(0..pool.len())]).collect()
}

fn probe_cer(trainer: &CrnnTrainer, probe: &[SyntheticSample]) -> f32 {
    let mut correct = 0usize;
    let mut total = 0usize;
    for s in probe {
        let pred = trainer.model.recognize_from_sample(s);
        let gt = &s.ground_truth;
        let max_len = pred.chars().count().max(gt.chars().count());
        if max_len == 0 {
            continue;
        }
        let dist = levenshtein_distance(&pred, gt);
        correct += max_len - dist.min(max_len);
        total += max_len;
    }
    1.0 - correct as f32 / total.max(1) as f32
}

fn save_model(model: &ocr::recognition::crnn::CrnnModel, output: &str) {
    let bytes = model_format::write_model(model).expect("write_model");
    if let Some(parent) = std::path::Path::new(output).parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let tmp = format!("{output}.tmp");
    std::fs::write(&tmp, &bytes).expect("write model tmp");
    std::fs::rename(&tmp, output).expect("rename model");
    println!("  -> saved {output} ({} bytes)", bytes.len());
}

struct Args {
    images: Vec<String>,
    init_from: Option<String>,
    rounds: usize,
    batch_size: usize,
    real_frac: f32,
    labels: String,
    placement: String,
    min_len: usize,
    max_len: usize,
    min_score: f32,
    min_crop_w: u32,
    min_crop_h: u32,
    seed: u64,
    eval_every: usize,
    probe_per_cell: usize,
    learning_rate: f32,
    dctc_lambda: f32,
    output: Option<String>,
    dump_crops: Option<String>,
    script: String,
}

impl Args {
    fn parse() -> Self {
        let mut a = Args {
            images: Vec::new(),
            init_from: None,
            rounds: 50,
            batch_size: 8,
            real_frac: 0.5,
            labels: "oracle".to_string(),
            placement: "uniform".to_string(),
            min_len: 2,
            max_len: 40,
            min_score: 0.5,
            min_crop_w: 15,
            min_crop_h: 8,
            seed: 7,
            eval_every: 5,
            probe_per_cell: 8,
            learning_rate: 0.001,
            dctc_lambda: 0.0,
            output: None,
            dump_crops: None,
            script: "latin".to_string(),
        };
        let mut iter = std::env::args().skip(1);
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--images" => a.images.push(iter.next().unwrap()),
                "--init-from" => a.init_from = Some(iter.next().unwrap()),
                "--rounds" => a.rounds = iter.next().unwrap().parse().unwrap(),
                "--batch-size" => a.batch_size = iter.next().unwrap().parse().unwrap(),
                "--real-frac" => a.real_frac = iter.next().unwrap().parse().unwrap(),
                "--labels" => a.labels = iter.next().unwrap(),
                "--placement" => a.placement = iter.next().unwrap(),
                "--min-len" => a.min_len = iter.next().unwrap().parse().unwrap(),
                "--max-len" => a.max_len = iter.next().unwrap().parse().unwrap(),
                "--min-score" => a.min_score = iter.next().unwrap().parse().unwrap(),
                "--min-crop-w" => a.min_crop_w = iter.next().unwrap().parse().unwrap(),
                "--min-crop-h" => a.min_crop_h = iter.next().unwrap().parse().unwrap(),
                "--seed" => a.seed = iter.next().unwrap().parse().unwrap(),
                "--eval-every" => a.eval_every = iter.next().unwrap().parse().unwrap(),
                "--probe-per-cell" => a.probe_per_cell = iter.next().unwrap().parse().unwrap(),
                "--lr" | "--learning-rate" => {
                    a.learning_rate = iter.next().unwrap().parse().unwrap()
                }
                "--dctc" => a.dctc_lambda = iter.next().unwrap().parse().unwrap(),
                "--output" | "-o" => a.output = Some(iter.next().unwrap()),
                "--dump-crops" => a.dump_crops = Some(iter.next().unwrap()),
                "--script" => a.script = iter.next().unwrap(),
                "--help" | "-h" => {
                    println!("{}", USAGE);
                    std::process::exit(0);
                }
                other => panic!("unknown flag: {other}"),
            }
        }
        if a.images.is_empty() {
            panic!("--images is required (file or directory, comma-separated)");
        }
        if !matches!(a.script.as_str(), "latin" | "cjk" | "cjk-lite") {
            panic!("--script must be latin|cjk|cjk-lite, got {}", a.script);
        }
        a
    }
}

const USAGE: &str = "\
Pseudo-label fine-tuning: harvest real document line crops labeled by
the WebOCR template engine and mix them into CRNN training batches.

Usage:
  cargo run --release --example pseudo_train -- [OPTIONS]

Options:
  --images <SPEC>        image file(s) or directory(ies), comma-separated
                         (png/jpg/jpeg/tif/tiff/bmp/webp)  [required]
  --init-from <PATH>     warm-start weights (OCR1 model)
  --rounds <N>           training rounds                  [default: 50]
  --batch-size <N>       samples per round                [default: 8]
  --labels <MODE>          oracle|self (self = model pseudo-labels) [default: oracle]
  --placement <MODE>       uniform|adaptive (adaptive = error-weighted real
                           crop sampling, floored at 0.05 to prevent starvation)
                                                        [default: uniform]
  --real-frac <F>        fraction of each batch drawn from the real pool
                                                        [default: 0.5]
  --min-len <N>          minimum label length (chars)     [default: 2]
  --max-len <N>          maximum label length (chars)     [default: 40]
  --min-score <F>        minimum mean char score to keep a line
                                                        [default: 0.5]
  --min-crop-w <N>       minimum crop width (px)         [default: 15]
  --min-crop-h <N>       minimum crop height (px)        [default: 8]
  --seed <N>             RNG seed                         [default: 7]
  --eval-every <N>       probe-eval interval in rounds    [default: 5]
  --probe-per-cell <N>   probe texts per size band        [default: 8]
  --lr <F>               Adam learning rate              [default: 0.001]
  -o, --output <PATH>    save best-probe model here
  --dump-crops <DIR>     save kept line crops as PNGs (label QA)
  --script <NAME>        latin|cjk — cjk uses the union template teacher,
                         Vocabulary::cjk() label filter, and CJK fonts
                                                        [default: latin]
";
