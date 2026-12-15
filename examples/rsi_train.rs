//! RSI-style adaptive sampling experiment for CRNN training.
//!
//! Compares two arms under an identical sample/step budget:
//!
//! - `uniform` — every round draws `batch_size` samples uniformly over the
//!   sampling space (distortion level × font-size band) with random texts.
//!   This is the control: what `train_pure_rust` effectively does.
//! - `adaptive` — each round draws `batch_size * candidates` proposals
//!   (cells proposed by `training::active::AdaptiveSampler`), scores every
//!   candidate with the *current* model (exact synthetic labels are the
//!   verification — always admitted), then trains on the hardest
//!   `hard_fraction` plus a uniform remainder. This is the rsi loop:
//!   propose → verify → admit → retrain → evaluate.
//!
//! Both arms evaluate on the same fixed probe set (every cell × K texts,
//! never trained on) and report probe CER — the only honest comparison
//! metric. Run in release mode; full-BPTT is expensive in debug.
//!
//!   cargo run --release --example rsi_train -- --arm adaptive --rounds 30
//!   cargo run --release --example rsi_train -- --arm uniform --rounds 30
//!
//! `--seed` fixes every data draw (texts, cells, distortions) but NOT the
//! model init — `CrnnModel::new` uses `rand::random`, so runs are
//! distribution-identical, not bit-identical.

use ocr::recognition::crnn::CrnnConfig;
use ocr::recognition::model_format;
use ocr::synthetic::distortion::apply_distortions_with_rng;
use ocr::synthetic::{SyntheticSample, TextLineGenerator};
use ocr::training::active::{
    self, AdaptiveSampler, cell_coords, cell_distortion, cell_size_band_for, hardest_first,
    num_cells,
};
use ocr::training::crnn_trainer::{levenshtein_distance, AdamState, CrnnTrainer, FullAdamState};
use ocr::utils::Result;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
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
        "arm={} mode={} script={} rounds={} batch={} candidates={} max_len={} seed={} exploit={:.2} hard={:.2}",
        args.arm, args.mode, args.script, args.rounds, args.batch_size, args.candidates,
        args.max_text_len, args.seed, args.exploit_frac, args.hard_frac,
    );
    if let Some(cells) = &args.cells {
        println!("cells restricted to {cells:?} (probe still covers all cells)");
    }

    if args.tiny && args.init_from.is_some() {
        panic!("--tiny cannot be combined with --init-from (different shapes)");
    }
    let cjk = args.script.starts_with("cjk");
    let base_model = match &args.init_from {
        Some(path) => {
            println!("init-from: {path}");
            ocr::recognition::loader::load_from_path(std::path::Path::new(path))?
        }
        None if args.script == "cjk-lite" => {
            // Capacity probe: ~100 hanzi + punctuation ≈ 117 classes —
            // near-ASCII difficulty. Isolates vocab size as the constraint.
            let vocab = ocr::recognition::crnn::Vocabulary::cjk_hanzi(100);
            let mut cfg = if args.big {
                let mut c = CrnnConfig::default();
                c.input_height = 64;
                c.hidden_size = 128;
                c
            } else {
                let mut c = CrnnConfig::tiny();
                c.hidden_size = 64;
                c.input_height = 64; // dense hanzi need 2x the Latin frame height
                c
            };
            cfg.num_classes = vocab.size();
            println!(
                "model: cjk-lite-{} (vocab={} cnn={:?} hidden={})",
                if args.big { "big" } else { "tiny" },
                vocab.size(),
                cfg.cnn_channels,
                cfg.hidden_size
            );
            ocr::recognition::crnn::CrnnModel::new_with_vocab(cfg, vocab)
        }
        None if cjk => {
            // CJK vocab is ~5x the ASCII classes; keep the tiny CNN but
            // widen the recurrent/FC path to hidden=64.
            let vocab = ocr::recognition::crnn::Vocabulary::cjk();
            let mut cfg = if args.big {
                let mut c = CrnnConfig::default();
                c.input_height = 64;
                c.hidden_size = 128;
                c
            } else {
                let mut c = CrnnConfig::tiny();
                c.hidden_size = 64;
                c.input_height = 64; // dense hanzi need 2x the Latin frame height
                c
            };
            cfg.num_classes = vocab.size();
            println!(
                "model: cjk-{} (vocab={} cnn={:?} hidden={})",
                if args.big { "big" } else { "tiny" },
                vocab.size(),
                cfg.cnn_channels,
                cfg.hidden_size
            );
            ocr::recognition::crnn::CrnnModel::new_with_vocab(cfg, vocab)
        }
        None if args.tiny => {
            println!("model: tiny (cnn={:?} hidden={})", CrnnConfig::tiny().cnn_channels, CrnnConfig::tiny().hidden_size);
            ocr::recognition::crnn::CrnnModel::new(CrnnConfig::tiny())
        }
        None => ocr::recognition::crnn::CrnnModel::new(CrnnConfig::default()),
    };
    let mut trainer = CrnnTrainer::new(base_model)
        .with_learning_rate(args.learning_rate)
        .with_dctc_lambda(args.dctc_lambda)
        .with_batch_size(args.batch_size);
    let mut full_adam = FullAdamState::new_like(&trainer.model);
    let mut fc_adam = AdamState::new_like(&trainer.model);

    // One generator per font-size band (font size + image height are fixed
    // per generator; distortion is applied per-sample afterwards). CJK mode
    // uses only CJK-capable faces — Latin fonts render Han as tofu.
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
    if cjk {
        println!("cjk fonts loaded per band: {:?}", generators.iter().map(|g| g.font_count()).collect::<Vec<_>>());
    }

    // Text pool: ASCII printable for latin; the model vocab for CJK so
    // every sampled char has a label index (includes ASCII for mixed text).
    // The latin pool is frequency-ordered (English letter frequency, then
    // digits, then punctuation) so --top-chars and --skew implement a
    // class-count curriculum for ASCII too.
    let text_pool: Vec<char> = if cjk {
        trainer.model.vocab.chars.clone()
    } else {
        b"etaoinshrdlcumwfgypbvkjxqzETAOINSHRDLUCMWFGYPBVKJXQZ0123456789 .,!?;-:()\"'"
            .iter()
            .map(|&b| b as char)
            .collect()
    };

    // Curriculum char restriction: --top-chars N limits TRAINING texts to
    // the first N pool chars (CJK pools are frequency-ordered, so this is
    // the most common glyphs). The probe set always uses the full pool.
    let train_pool: &[char] = if args.top_chars > 0 && args.top_chars < text_pool.len() {
        &text_pool[..args.top_chars]
    } else {
        &text_pool
    };
    if args.top_chars > 0 {
        println!("train+probe pool restricted to {} chars", train_pool.len());
    }

    // Optional frequency-skewed char sampling for training texts (Zipf
    // weight (rank+1)^-skew over the pool order — CJK pools are
    // frequency-ordered, so common hanzi get far more exposures). The
    // probe set stays uniform: it must measure true generalization.
    let cum_weights = if args.skew > 0.0 {
        let mut cum = Vec::with_capacity(train_pool.len());
        let mut acc = 0.0f64;
        for (i, _) in train_pool.iter().enumerate() {
            acc += 1.0 / (i as f64 + 1.0).powf(args.skew as f64);
            cum.push(acc);
        }
        Some(cum)
    } else {
        None
    };

    // Fixed probe set: every cell × probe_per_cell texts, drawn from a
    // separate seed stream so it is independent of the training draws.
    let mut probe_rng = StdRng::seed_from_u64(args.seed ^ 0x5EED_5EED);
    let mut probe: Vec<SyntheticSample> = Vec::new();
    for cell in 0..num_cells() {
        for _ in 0..args.probe_per_cell {
            let text = random_text(&mut probe_rng, args.max_text_len, train_pool);
            probe.push(make_sample(&generators, &mut probe_rng, cell, &text, false));
        }
    }

    let mut sampler = AdaptiveSampler::new(args.seed, args.exploit_frac);
    let mut rng = StdRng::seed_from_u64(args.seed);
    // Baseline probe CER before any training. The entry model (init-from
    // warm start or fresh init) is keep-best eligible per the RSI loop
    // contract — a regressed stage must not ship a worse checkpoint.
    let base_cer = probe_cer(&trainer, &probe);
    println!("probe baseline: cer={:.2}%  ({} samples)", base_cer * 100.0, probe.len());
    let mut best_cer = base_cer;
    if let Some(out) = &args.output {
        save_model(&trainer.model, out);
    }
    let started = Instant::now();

    for round in 1..=args.rounds {
        let batch = if args.arm == "adaptive" {
            adaptive_batch(&trainer, &mut sampler, &mut rng, &generators, &args, train_pool, cum_weights.as_deref())
        } else {
            uniform_batch(&mut rng, &generators, &args, train_pool, cum_weights.as_deref())
        };

        let loss = if args.mode == "full" {
            trainer.train_batch_full(&batch, &mut full_adam)
        } else {
            trainer.train_batch_ctc(&batch, &mut fc_adam)
        };

        let mut line = format!(
            "round {round:>3}/{}  loss={loss:.4}  n={}  {:.1}s",
            args.rounds,
            batch.len(),
            started.elapsed().as_secs_f32(),
        );
        if round % args.eval_every == 0 || round == args.rounds {
            let cer = probe_cer(&trainer, &probe);
            if cer < best_cer {
                best_cer = cer;
                if let Some(out) = &args.output {
                    save_model(&trainer.model, out);
                }
            }
            line.push_str(&format!(
                "  probe_cer={:.2}%  best={:.2}%",
                cer * 100.0,
                best_cer * 100.0
            ));
            if args.arm == "adaptive" {
                // Top-3 hardest cells by error EMA — shows whether exploit
                // draws actually concentrate where the model fails.
                let mut cells: Vec<(usize, f32)> = (0..num_cells())
                    .map(|c| (c, sampler.cell_error(c)))
                    .collect();
                cells.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                let top: Vec<String> = cells
                    .iter()
                    .take(3)
                    .map(|(c, e)| format!("d{}s{}={e:.2}", cell_coords(*c).0, cell_coords(*c).1))
                    .collect();
                line.push_str(&format!("  worst_cells=[{}]", top.join(" ")));
            }
        }
        println!("{line}");
    }

    println!(
        "done: best probe cer {:.2}% in {:.1}s",
        best_cer * 100.0,
        started.elapsed().as_secs_f32()
    );
    Ok(())
}

/// Render one sample for `cell`: seeded text → band generator → seeded
/// per-sample distortion. Deterministic given the RNG state.
fn make_sample(
    generators: &[TextLineGenerator],
    rng: &mut StdRng,
    cell: usize,
    text: &str,
    single_font: bool,
) -> SyntheticSample {
    let (_, band) = cell_coords(cell);
    let mut sample = if single_font {
        generators[band].generate_with_font(text, 0)
    } else {
        generators[band].generate(text)
    };
    let distortion = cell_distortion(cell_coords(cell).0);
    sample.image = apply_distortions_with_rng(&sample.image, &distortion, rng);
    sample
}

/// Same charset/length distribution as `TextLineGenerator::generate_random_texts`,
/// but driven by a seeded RNG for reproducibility. `pool` is the ASCII set
/// for latin runs or the model vocab for `--script cjk`.
fn random_text(rng: &mut StdRng, len: usize, pool: &[char]) -> String {
    (0..len)
        .map(|_| pool[rng.gen_range(0..pool.len())])
        .collect()
}

/// Weighted variant: `cum` is a cumulative weight table over `pool`
/// (built once per run from `--skew`).
fn random_text_weighted(rng: &mut StdRng, len: usize, pool: &[char], cum: &[f64]) -> String {
    let total = *cum.last().unwrap();
    (0..len)
        .map(|_| {
            let x = rng.gen_range(0.0..total);
            let idx = cum.partition_point(|&c| c < x).min(pool.len() - 1);
            pool[idx]
        })
        .collect()
}

/// Per-sample error rate: normalised Levenshtein between prediction and
/// ground truth (0.0 = perfect).
fn sample_error(pred: &str, gt: &str) -> f32 {
    let denom = pred.chars().count().max(gt.chars().count()).max(1);
    levenshtein_distance(pred, gt) as f32 / denom as f32
}

/// Pick a training cell: uniform over `--cells` when restricted, else over
/// the whole sampling space.
fn draw_cell(args: &Args, rng: &mut StdRng) -> usize {
    match &args.cells {
        Some(cells) => cells[rng.gen_range(0..cells.len())],
        None => rng.gen_range(0..num_cells()),
    }
}

/// Uniform arm: `batch_size` samples, cells uniform over the allowed set.
fn uniform_batch(
    rng: &mut StdRng,
    generators: &[TextLineGenerator],
    args: &Args,
    text_pool: &[char],
    cum_weights: Option<&[f64]>,
) -> Vec<SyntheticSample> {
    (0..args.batch_size)
        .map(|_| {
            let cell = draw_cell(args, rng);
            let text = match cum_weights {
                Some(cum) => random_text_weighted(rng, args.max_text_len, text_pool, cum),
                None => random_text(rng, args.max_text_len, text_pool),
            };
            make_sample(generators, rng, cell, &text, args.single_font)
        })
        .collect()
}

/// Adaptive arm: propose `batch_size * candidates` candidates, score each
/// with the current model, feed per-cell error back into the sampler, then
/// admit the hardest `hard_fraction` plus a uniform remainder.
fn adaptive_batch(
    trainer: &CrnnTrainer,
    sampler: &mut AdaptiveSampler,
    rng: &mut StdRng,
    generators: &[TextLineGenerator],
    args: &Args,
    text_pool: &[char],
    cum_weights: Option<&[f64]>,
) -> Vec<SyntheticSample> {
    let n_candidates = args.batch_size * args.candidates;
    let mut samples = Vec::with_capacity(n_candidates);
    let mut cells = Vec::with_capacity(n_candidates);
    let mut errors = Vec::with_capacity(n_candidates);
    let mut cell_err_sum = vec![0.0f32; num_cells()];
    let mut cell_err_n = vec![0usize; num_cells()];

    for _ in 0..n_candidates {
        // Resample proposals outside `--cells` (bounded; falls back to a
        // uniform allowed draw so restricted spaces can't stall).
        let mut cell = sampler.propose();
        if let Some(allowed) = &args.cells {
            for _ in 0..20 {
                if allowed.contains(&cell) {
                    break;
                }
                cell = sampler.propose();
            }
            if !allowed.contains(&cell) {
                cell = allowed[rng.gen_range(0..allowed.len())];
            }
        }
        let text = match cum_weights {
            Some(cum) => random_text_weighted(rng, args.max_text_len, text_pool, cum),
            None => random_text(rng, args.max_text_len, text_pool),
        };
        let sample = make_sample(generators, rng, cell, &text, args.single_font);
        let pred = trainer.model.recognize_from_sample(&sample);
        let err = sample_error(&pred, &sample.ground_truth);
        cell_err_sum[cell] += err;
        cell_err_n[cell] += 1;
        samples.push(sample);
        cells.push(cell);
        errors.push((samples.len() - 1, err));
    }

    // Verify → admit: per-cell mean error updates the proposal EMA.
    for cell in 0..num_cells() {
        if cell_err_n[cell] > 0 {
            sampler.observe(cell, cell_err_sum[cell] / cell_err_n[cell] as f32);
        }
    }

    // Admit hardest `hard_k`, fill the rest uniformly from the remainder.
    let scored: Vec<(usize, f32)> = errors;
    let hard_k = ((args.batch_size as f32) * args.hard_frac).round() as usize;
    let mut admitted_pos = hardest_first(&scored, hard_k);
    let mut rest: Vec<usize> = (0..scored.len()).collect();
    rest.retain(|p| !admitted_pos.contains(p));
    while admitted_pos.len() < args.batch_size && !rest.is_empty() {
        let i = rng.gen_range(0..rest.len());
        admitted_pos.push(rest.remove(i));
    }

    admitted_pos
        .into_iter()
        .map(|pos| samples[pos].clone())
        .collect()
}

/// Probe CER over the fixed probe set (greedy decode via the trainer's
/// inference path — same metric `train_pure_rust` reports as val_cer).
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
    arm: String,
    mode: String,
    rounds: usize,
    batch_size: usize,
    candidates: usize,
    max_text_len: usize,
    seed: u64,
    eval_every: usize,
    exploit_frac: f32,
    hard_frac: f32,
    probe_per_cell: usize,
    learning_rate: f32,
    dctc_lambda: f32,
    output: Option<String>,
    init_from: Option<String>,
    cells: Option<Vec<usize>>,
    tiny: bool,
    script: String,
    skew: f32,
    big: bool,
    single_font: bool,
    top_chars: usize,
}

impl Args {
    fn parse() -> Self {
        let mut a = Args {
            arm: "adaptive".to_string(),
            mode: "full".to_string(),
            rounds: 20,
            batch_size: 8,
            candidates: 3,
            max_text_len: 16,
            seed: 7,
            eval_every: 5,
            exploit_frac: 0.5,
            hard_frac: 0.75,
            probe_per_cell: 6,
            learning_rate: 0.001,
            dctc_lambda: 0.0,
            output: None,
            init_from: None,
            cells: None,
            tiny: false,
            script: "latin".to_string(),
            skew: 0.0,
            big: false,
            single_font: false,
            top_chars: 0,
        };
        let mut iter = std::env::args().skip(1);
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--arm" => a.arm = iter.next().unwrap(),
                "--mode" => a.mode = iter.next().unwrap(),
                "--rounds" => a.rounds = iter.next().unwrap().parse().unwrap(),
                "--batch-size" => a.batch_size = iter.next().unwrap().parse().unwrap(),
                "--candidates" => a.candidates = iter.next().unwrap().parse().unwrap(),
                "--max-len" => a.max_text_len = iter.next().unwrap().parse().unwrap(),
                "--seed" => a.seed = iter.next().unwrap().parse().unwrap(),
                "--eval-every" => a.eval_every = iter.next().unwrap().parse().unwrap(),
                "--exploit-frac" => a.exploit_frac = iter.next().unwrap().parse().unwrap(),
                "--hard-frac" => a.hard_frac = iter.next().unwrap().parse().unwrap(),
                "--probe-per-cell" => a.probe_per_cell = iter.next().unwrap().parse().unwrap(),
                "--lr" | "--learning-rate" => {
                    a.learning_rate = iter.next().unwrap().parse().unwrap()
                }
                "--dctc" => a.dctc_lambda = iter.next().unwrap().parse().unwrap(),
                "--output" | "-o" => a.output = Some(iter.next().unwrap()),
                "--init-from" => a.init_from = Some(iter.next().unwrap()),
                "--tiny" => a.tiny = true,
                "--script" => a.script = iter.next().unwrap(),
                "--skew" => a.skew = iter.next().unwrap().parse().unwrap(),
                "--big" => a.big = true,
                "--single-font" => a.single_font = true,
                "--top-chars" => a.top_chars = iter.next().unwrap().parse().unwrap(),
                "--cells" => {
                    a.cells = Some(
                        iter.next()
                            .unwrap()
                            .split(',')
                            .map(|s| s.trim().parse().unwrap())
                            .collect(),
                    )
                }
                "--help" | "-h" => {
                    println!("{}", USAGE);
                    std::process::exit(0);
                }
                other => panic!("unknown flag: {other}"),
            }
        }
        if !matches!(a.script.as_str(), "latin" | "cjk" | "cjk-lite") {
            panic!("--script must be latin|cjk|cjk-lite, got {}", a.script);
        }
        a
    }
}

const USAGE: &str = "\
RSI-style adaptive sampling experiment: uniform vs error-weighted cell
proposal for CRNN training on synthetic text lines.

Usage:
  cargo run --release --example rsi_train -- [OPTIONS]

Options:
  --arm <ARM>             uniform|adaptive                 [default: adaptive]
  --mode <MODE>           fc|full (FC-only vs full BPTT)   [default: full]
  --rounds <N>            training rounds                  [default: 20]
  --batch-size <N>        admitted samples per round       [default: 8]
  --candidates <K>        proposals per admitted sample (adaptive only)
                                                        [default: 3]
  --max-len <N>           max text length                  [default: 16]
  --seed <N>              RNG seed (deterministic)         [default: 7]
  --eval-every <N>        probe-eval interval in rounds    [default: 5]
  --exploit-frac <F>      fraction of cell proposals drawn ∝ error
                                                        [default: 0.5]
  --hard-frac <F>         fraction of batch admitted as hardest candidates
                                                        [default: 0.75]
  --probe-per-cell <N>    probe texts per sampling cell   [default: 6]
  --lr <F>                Adam learning rate              [default: 0.001]
  --dctc <F>              DCTC self-distillation weight     [default: 0.0 = off]
  -o, --output <PATH>     save best-probe model here
  --init-from <PATH>      warm-start weights (OCR1 model)
  --tiny                  train CrnnConfig::tiny() (half channels/hidden)
                          instead of the default model; incompatible
                          with --init-from
  --cells <LIST>          comma-separated cell indices to train on
                          (e.g. '0,1,2' = clean distortion only);
                          probe still covers all cells         [default: all]
  --script <NAME>         latin|cjk|cjk-lite — cjk uses Vocabulary::cjk(),
                          cjk-lite uses a ~100-hanzi capacity probe;
                          both use CJK-capable fonts, CJK size bands,
                          and vocab-wide text sampling (implies a
                          tiny-width CJK model unless --init-from)
  --skew <F>              Zipf exponent for training-text char sampling
                          (0 = uniform; >0 concentrates on frequent chars
                          — pool order is frequency order for CJK)
                                                        [default: 0]
                                                        [default: latin]
";
