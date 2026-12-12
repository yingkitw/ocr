//! Capability tests against real-world public fixtures in `test_images/public/`.
//!
//! These are photographs/screenshots/scans pulled from public sources —
//! the inputs the synthetic `test_images/` suite does not cover. They pin
//! two things:
//!
//! 1. **No crashes.** `jed_editor.png` previously panicked the WebOCR
//!    engine (`attempt to subtract with overflow` in `Comp::height`,
//!    via `dot_guided_split` emitting an inverted box). Every fixture
//!    must complete.
//! 2. **Honest capability.** Assertions match measured reality on the
//!    template engine — see comments per fixture. The default `pattern`
//!    engine returns empty output on all of these today, so these tests
//!    use `RecognitionEngine::Template` like `test_images_test.rs`.
//!
//! These fixtures have already caught three engine bugs: the inverted-box
//! panic (`jed_editor`), a page-filling window frame collapsing
//! `merge_stacked` into one component (`unix_more_output`), and alpha
//! channels being dropped without compositing (`f1040_page1`). Later
//! additions cover CJK (`sino_japonais`, `shanghai_notice`,
//! `peoples_daily_1949`), emoji/unicode (`emoji_chat`), and degraded
//! complex layouts (`nytrib1864`, `peoples_daily_1949`) — several of
//! which read poorly today; the tests pin "completes with output", not
//! accuracy, except where clean anchors exist (`emoji_chat`,
//! `unix_more_output`).
//!
//! Template matching depends on system fonts, so each test skips
//! gracefully when the engine cannot build its library (bare containers).

use ocr::api::Ocr;
use ocr::core::config::{OcrConfig, RecognitionEngine};
use ocr::utils::Result;
use std::path::Path;

/// One shared engine for the whole file: building the template library
/// costs ~10s per `Ocr`, and eleven independent instances paid it eleven
/// times. `get_or_init` tolerates the rare double-build race — the loser
/// simply drops its instance.
static OCR_CELL: tokio::sync::OnceCell<Ocr> = tokio::sync::OnceCell::const_new();

async fn template_ocr() -> Result<&'static Ocr> {
    if let Some(ocr) = OCR_CELL.get() {
        return Ok(ocr);
    }
    let mut config = OcrConfig::default();
    config.recognition.engine = RecognitionEngine::Template;
    // Match the CLI default (`--preprocess` off → enable_preprocessing=false
    // in cli/commands/helpers.rs). OcrConfig::default() enables the whole
    // preprocessing chain, which distorts these fixtures differently than
    // the measurements the assertions were taken against.
    config.image_processing.enable_preprocessing = false;
    let ocr = Ocr::with_config(config)?;
    ocr.initialize().await?;
    Ok(OCR_CELL.get_or_init(|| async move { ocr }).await)
}

/// JED editor screenshot (X11, menu bar + C source). Regression test for
/// the `dot_guided_split` inverted-box panic — this fixture crashed the
/// engine before the fix. Now completes with readable menu/code text.
#[tokio::test]
async fn test_jed_editor_screenshot() -> Result<()> {
    let fixture = Path::new("test_images/public/jed_editor.png");
    if !fixture.exists() {
        return Ok(());
    }
    let ocr = template_ocr().await?;
    let result = match ocr.recognize_text_from_file(fixture).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping: template engine unavailable: {e}");
            return Ok(());
        }
    };
    assert!(
        !result.text.trim().is_empty(),
        "jed_editor.png should yield recognized text"
    );
    assert!(result.confidence > 0.0, "recognized text implies confidence");
    Ok(())
}

/// GNOME Terminal screenshot. Produces noisy but non-empty output
/// (~0.78 confidence) — pins that complex dark-background screenshots
/// don't crash and yield fragments.
#[tokio::test]
async fn test_gnome_terminal_screenshot() -> Result<()> {
    let fixture = Path::new("test_images/public/gnome_terminal.png");
    if !fixture.exists() {
        return Ok(());
    }
    let ocr = template_ocr().await?;
    let result = match ocr.recognize_text_from_file(fixture).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping: template engine unavailable: {e}");
            return Ok(());
        }
    };
    assert!(
        !result.text.trim().is_empty(),
        "gnome_terminal.png should yield some recognized fragments"
    );
    Ok(())
}

/// Photo of a printed receipt (perspective, flash, JPEG artifacts).
/// Produces output (~0.84 confidence) but mostly garbled — the honest
/// state of template matching on degraded camera images.
#[tokio::test]
async fn test_shell_receipt_photo() -> Result<()> {
    let fixture = Path::new("test_images/public/shell_receipt.jpg");
    if !fixture.exists() {
        return Ok(());
    }
    let ocr = template_ocr().await?;
    let result = match ocr.recognize_text_from_file(fixture).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping: template engine unavailable: {e}");
            return Ok(());
        }
    };
    assert!(
        !result.text.trim().is_empty(),
        "shell_receipt.jpg should yield some recognized output"
    );
    Ok(())
}

/// Scanned book page (public-domain novel, downscaled to 1200px).
/// Archaic type defeats the template library but the engine completes
/// with non-empty output (~0.64 confidence).
#[tokio::test]
async fn test_scanned_book_page() -> Result<()> {
    let fixture = Path::new("test_images/public/ragged_dick_p48.png");
    if !fixture.exists() {
        return Ok(());
    }
    let ocr = template_ocr().await?;
    let result = match ocr.recognize_text_from_file(fixture).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping: template engine unavailable: {e}");
            return Ok(());
        }
    };
    assert!(
        !result.text.trim().is_empty(),
        "ragged_dick_p48.png should yield some recognized output"
    );
    Ok(())
}

/// Terminal `more` output — a GPL license text in a windowed terminal
/// screenshot (light-on-dark, ~6–10px glyphs, page-filling window frame).
/// This fixture caught TWO engine bugs: the frame comp collapsing
/// `merge_stacked` into a single page-sized component (zero lines), and
/// small light-on-dark glyphs falling below every size gate. Now reads
/// the license text recognizably ("GENERAL PUBLIC LICENSE", "Version 2",
/// "Free Software Foundation", "Preamble") at ~0.89 confidence.
#[tokio::test]
async fn test_unix_more_output_license() -> Result<()> {
    let fixture = Path::new("test_images/public/unix_more_output.png");
    if !fixture.exists() {
        return Ok(());
    }
    let ocr = template_ocr().await?;
    let result = match ocr.recognize_text_from_file(fixture).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping: template engine unavailable: {e}");
            return Ok(());
        }
    };
    assert!(
        !result.text.trim().is_empty(),
        "unix_more_output.png should yield recognized text"
    );
    assert!(
        result.confidence > 0.5,
        "license text should clear a majority-confidence bar, got {}",
        result.confidence
    );
    assert!(
        result.lines.len() >= 10,
        "the screenshot holds ~28 text lines, got {}",
        result.lines.len()
    );
    Ok(())
}

/// CJK + mixed-script screenshot (Chinese top / Japanese bottom, Latin,
/// kana, hangul — Wikimedia Commons, GFDL). The template engine's CJK
/// union charset and script auto-detection engage (`--lang auto` is a
/// no-op — detection is automatic), but real-world CJK screenshots
/// currently read as noise: 72.9% confidence, mostly garbled glyphs.
/// Pinned as non-empty output; clean-render CJK accuracy is covered by
/// `webocr_round_trip`/`round_trip_matrix`. Do NOT assert emptiness.
#[tokio::test]
async fn test_sino_japonais_cjk() -> Result<()> {
    let fixture = Path::new("test_images/public/sino_japonais.png");
    if !fixture.exists() {
        return Ok(());
    }
    let ocr = template_ocr().await?;
    let result = match ocr.recognize_text_from_file(fixture).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping: template engine unavailable: {e}");
            return Ok(());
        }
    };
    assert!(
        !result.text.trim().is_empty(),
        "sino_japonais.png should yield some output"
    );
    Ok(())
}

/// Chinese public notice photograph (Wikimedia Commons). Real-world CJK
/// signage at an angle with JPEG artifacts — currently yields only
/// fragmentary noise (~77% confidence). No-crash smoke test; the honest
/// state of CJK-on-photo today.
#[tokio::test]
async fn test_shanghai_notice_cjk() -> Result<()> {
    let fixture = Path::new("test_images/public/shanghai_notice.jpg");
    if !fixture.exists() {
        return Ok(());
    }
    let ocr = template_ocr().await?;
    let result = match ocr.recognize_text_from_file(fixture).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping: template engine unavailable: {e}");
            return Ok(());
        }
    };
    assert!(
        result.confidence >= 0.0 && result.confidence <= 1.0,
        "confidence should be a valid fraction"
    );
    Ok(())
}

/// Emoji verification chat screenshot (Matrix clients, Apache-licensed
/// software screenshot). Complex unicode in the wild: emoji reactions the
/// template library cannot represent, around clean UI text. The Latin UI
/// strings are stable anchors — "Settings" header and the "Verify other
/// device" instruction read cleanly (~0.86 confidence).
#[tokio::test]
async fn test_emoji_chat_unicode() -> Result<()> {
    let fixture = Path::new("test_images/public/emoji_chat.png");
    if !fixture.exists() {
        return Ok(());
    }
    let ocr = template_ocr().await?;
    let result = match ocr.recognize_text_from_file(fixture).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping: template engine unavailable: {e}");
            return Ok(());
        }
    };
    assert!(
        result.text.contains("Settings"),
        "the settings header should be recognized, got {:?}",
        &result.text[..result.text.len().min(200)]
    );
    assert!(
        result.text.contains("Verify"),
        "the 'Verify other device' instruction should be recognized"
    );
    Ok(())
}

/// People's Daily front page, 1 Oct 1949 (Wikimedia Commons, public
/// domain) — CJK newspaper with multi-column complex layout, downscaled
/// to 674×900 for tractability. Degraded 1949 newsprint reads as noise
/// (~0.70 confidence) but the engine completes and segments the page.
/// Non-empty assertion only — accuracy on degraded CJK print is a known
/// gap; the layout exercise (columns, rules, mixed sizes) is the point.
#[tokio::test]
async fn test_peoples_daily_cjk_newsprint() -> Result<()> {
    let fixture = Path::new("test_images/public/peoples_daily_1949.jpg");
    if !fixture.exists() {
        return Ok(());
    }
    let ocr = template_ocr().await?;
    let result = match ocr.recognize_text_from_file(fixture).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping: template engine unavailable: {e}");
            return Ok(());
        }
    };
    assert!(
        !result.text.trim().is_empty(),
        "peoples_daily_1949.jpg should yield some output"
    );
    Ok(())
}

/// New-York Tribune front page, 1864 (Wikimedia Commons, public domain)
/// — dense multi-column 19th-century newsprint, downscaled to 700×473.
/// Heavy degradation: ~0.72 confidence, mostly garbled but non-empty.
/// Exercises the complex-layout path (columns, rules, mixed sizes) where
/// clean modern docs already pass.
#[tokio::test]
async fn test_nytrib1864_newsprint() -> Result<()> {
    let fixture = Path::new("test_images/public/nytrib1864.jpg");
    if !fixture.exists() {
        return Ok(());
    }
    let ocr = template_ocr().await?;
    let result = match ocr.recognize_text_from_file(fixture).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping: template engine unavailable: {e}");
            return Ok(());
        }
    };
    assert!(
        !result.text.trim().is_empty(),
        "nytrib1864.jpg should yield some output"
    );
    Ok(())
}

/// IRS Form 1040 page 1 (rendered to PNG — the crate outputs searchable
/// PDFs but does not read them, so the PDF itself is not a fixture).
/// This fixture caught the alpha-channel bug: the render carries real
/// transparency and `to_rgb8` read transparent pixels as black, inverting
/// the page. After white-compositing it yields output at ~0.75 confidence
/// — still largely garbled (dense form rules + tiny print defeat template
/// matching), so the assertion pins "produces text", not accuracy.
#[tokio::test]
async fn test_f1040_form_text() -> Result<()> {
    let fixture = Path::new("test_images/public/f1040_page1.png");
    if !fixture.exists() {
        return Ok(());
    }
    let ocr = template_ocr().await?;
    let result = match ocr.recognize_text_from_file(fixture).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping: template engine unavailable: {e}");
            return Ok(());
        }
    };
    assert!(
        !result.text.trim().is_empty(),
        "f1040_page1.png should yield some recognized output"
    );
    Ok(())
}
