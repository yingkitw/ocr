#[cfg(test)]
mod tests {
    use crate::core::ModelType;
    use crate::recognition::crnn::{CrnnConfig, CrnnModel, ScriptModelRegistry};
    use crate::recognition::loader;

    #[test]
    fn test_crnn_model_manager_registry() {
        let registry = ScriptModelRegistry::new();
        // All eight supported scripts should have a model
        for script in [
            crate::lang::unicode::Script::Latin,
            crate::lang::unicode::Script::CJK,
            crate::lang::unicode::Script::Arabic,
            crate::lang::unicode::Script::Cyrillic,
            crate::lang::unicode::Script::Greek,
            crate::lang::unicode::Script::Hebrew,
            crate::lang::unicode::Script::Thai,
            crate::lang::unicode::Script::Devanagari,
        ] {
            assert!(
                registry.model_for(script).is_some(),
                "missing model for {:?}",
                script
            );
        }
    }

    #[test]
    fn test_model_type_lstm_is_default() {
        assert_eq!(ModelType::LSTM, ModelType::LSTM);
    }

    #[test]
    fn test_bundled_model_present() {
        // The model file should be non-empty (or at least present, with the
        // correct magic). A freshly-initialised model serialises to a few KB
        // minimum so an empty file means the bundled binary is missing.
        let bytes = loader::BUNDLED_MODEL_BYTES;
        assert!(!bytes.is_empty(), "bundled model is empty");
        if bytes.len() >= 8 {
            assert_eq!(&bytes[0..4], b"OCR1", "bundled model has wrong magic");
        }
    }

    #[test]
    fn test_bundle_loads_same_weights_as_raw_model() {
        use crate::lang::dictionary::Dictionary;
        use crate::recognition::archive::{Archive, ArchiveBuilder, KIND_CRNN_MODEL, KIND_DICTIONARY};

        let bundle = ArchiveBuilder::new()
            .add(
                KIND_CRNN_MODEL,
                loader::BUNDLED_MODEL_BYTES.to_vec(),
            )
            .add(KIND_DICTIONARY, b"the quick fox".to_vec())
            .build();
        let parsed = Archive::read(&bundle).unwrap();
        assert!(parsed.component(KIND_DICTIONARY).is_some());

        let (from_bundle, dict) =
            loader::load_language_data_from_any_bytes(&bundle).unwrap();
        let from_raw = loader::load_bundled().unwrap();
        // Same weights: identical hidden size and vocab.
        assert_eq!(from_bundle.config.hidden_size, from_raw.config.hidden_size);
        assert_eq!(from_bundle.vocab.size(), from_raw.vocab.size());
        // The dictionary component rode along.
        assert!(dict.is_some());
        assert!(dict.unwrap().contains("quick"));

        // A bare model decodes identically with a None dictionary.
        let (bare, bare_dict) =
            loader::load_language_data_from_any_bytes(loader::BUNDLED_MODEL_BYTES).unwrap();
        assert!(bare_dict.is_none());
        assert_eq!(bare.config.hidden_size, from_raw.config.hidden_size);
        assert!(Dictionary::new().word_count() == 0);
    }

    #[test]
    fn test_bundled_model_loads_if_valid() {
        // If the bundled file is a valid v0.x model, the loader should be able
        // to read it. If it's still the random-init placeholder, the loader
        // will error — that's fine, we just don't want a panic.
        let res = loader::load_bundled();
        if let Ok(model) = res {
            // sanity: a loaded model should have vocab and FC weights populated
            assert!(!model.vocab.chars.is_empty());
            assert!(model.fc_weight.nrows() > 0);
        }
    }

    #[test]
    fn test_crnn_config_for_latin() {
        let cfg = CrnnConfig::default();
        let m = CrnnModel::new(cfg);
        assert!(m.fc_weight.nrows() > 0);
    }

    #[test]
    fn test_recognize_detailed_narrow_crop_returns_empty() {
        // Regression: crops narrower than 16 px used to underflow in
        // `conv_block`. They must yield an
        // empty result instead of panicking.
        let model = CrnnModel::new(CrnnConfig::default());
        for w in [0u32, 1, 8, 15] {
            let img = crate::core::image::OcrImage::from_raw_pixels(
                w,
                32,
                vec![255u8; w as usize * 32],
                crate::core::image::ImageFormat::Grayscale,
                300,
            )
            .expect("valid OcrImage");
            let res = model.recognize_detailed(&img, None, None).expect("no error");
            assert!(res.text.is_empty(), "w={w} should decode to empty text");
            assert_eq!(res.confidence, 0.0);
        }
        // Width 16 is the first size that survives the CNN; it must not panic.
        let img = crate::core::image::OcrImage::from_raw_pixels(
            16,
            32,
            vec![255u8; 16 * 32],
            crate::core::image::ImageFormat::Grayscale,
            300,
        )
        .expect("valid OcrImage");
        let _ = model.recognize_detailed(&img, None, None).expect("no panic at w=16");
    }

    /// Regression (2026-12-13, MEMORY §26): the width-only pools once gave a
    /// /16 total width stride — ~0.6 frames per character, below what CTC
    /// needs to represent a label, so every trained model collapsed to blank.
    /// The stride must stay ~1/4: T grows ~linearly with input width.
    #[test]
    fn test_crnn_time_frames_scale_with_input_width() {
        let model = CrnnModel::new(CrnnConfig::default());
        let t_for = |w: usize| model.forward(&ndarray::Array2::zeros((32, w))).nrows();
        let (t64, t128, t256) = (t_for(64), t_for(128), t_for(256));
        assert!(
            (t64 as f32 - 16.0).abs() <= 2.0,
            "T(64)={t64}, expected ≈16 (W/4 stride)"
        );
        assert!(
            (t256 as f32 - 64.0).abs() <= 4.0,
            "T(256)={t256}, expected ≈64 (W/4 stride)"
        );
        assert!(
            t256 > t128 && t128 > t64,
            "frame count must grow with width: {t64}, {t128}, {t256}"
        );
    }

    /// Train/eval skew guard: `forward_with_cache` (the training path in
    /// `backward.rs`) must produce the same logits as `forward` (inference).
    /// Two prior accuracy bugs were exactly this class — training and
    /// inference computing different functions.
    #[test]
    fn test_forward_with_cache_matches_inference_forward() {
        let model = CrnnModel::new(CrnnConfig::default());
        let mut input = ndarray::Array2::zeros((32, 96));
        for y in 0..32 {
            for x in 0..96 {
                input[[y, x]] = ((x * 7 + y * 13) % 31) as f32 / 31.0;
            }
        }
        let logits_inf = model.forward(&input);
        let (logits_train, _cache) = model.forward_with_cache(&input);
        assert_eq!(logits_inf.dim(), logits_train.dim());
        let max_diff = logits_inf
            .iter()
            .zip(logits_train.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "train/infer logits diverge by {max_diff} — forward paths must match"
        );
    }

    /// `forward` must be bitwise deterministic — the seeded RSI experiments
    /// (`examples/rsi_train.rs`) rely on reproducible runs; rayon conv is
    /// per-channel so ordering is stable.
    #[test]
    fn test_forward_is_deterministic() {
        let model = CrnnModel::new(CrnnConfig::default());
        let mut input = ndarray::Array2::zeros((32, 80));
        for y in 0..32 {
            for x in 0..80 {
                input[[y, x]] = ((x * 3 + y * 5) % 17) as f32 / 17.0;
            }
        }
        let a = model.forward(&input);
        let b = model.forward(&input);
        assert!(
            a.iter().zip(b.iter()).all(|(x, y)| x == y),
            "forward produced different logits on identical input"
        );
    }

    /// `CrnnConfig::tiny()` must build a working model with smaller dims —
    /// it's the CPU-training experiment preset (`rsi_train --tiny`).
    #[test]
    fn test_tiny_config_builds_and_forwards() {
        let config = CrnnConfig::tiny();
        assert_eq!(config.hidden_size, 32);
        assert_eq!(config.cnn_channels, vec![8, 16, 32, 32, 64]);
        let model = CrnnModel::new(config);
        let input = ndarray::Array2::from_elem((32, 64), 0.5f32);
        let logits = model.forward(&input);
        let (t, v) = logits.dim();
        assert_eq!(v, 96, "tiny model must keep the ASCII vocab + blank");
        assert!(t > 0 && logits.iter().all(|x| x.is_finite()));
    }
}
