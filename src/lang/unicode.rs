//! Unicode handling operations
//!
//! Script detection and classification for multi-language OCR routing.

use crate::utils::Result;

/// Unicode handler
pub struct UnicodeHandler;

impl UnicodeHandler {
    /// Normalize text
    pub fn normalize(text: &str) -> Result<String> {
        Ok(text.to_string())
    }
}

/// Supported Unicode scripts for OCR
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Script {
    Latin,
    CJK, // Chinese, Japanese, Korean
    Arabic,
    Cyrillic,
    Greek,
    Hebrew,
    Thai,
    Devanagari,
    Other,
}

impl Script {
    /// Detect the dominant script in a text sample
    pub fn detect(text: &str) -> Script {
        let mut counts = std::collections::HashMap::new();
        for ch in text.chars() {
            let script = Self::classify_char(ch);
            *counts.entry(script).or_insert(0) += 1;
        }

        counts
            .into_iter()
            .max_by_key(|&(_, count)| count)
            .map(|(script, _)| script)
            .unwrap_or(Script::Latin)
    }

    /// Detect scripts with percentages
    pub fn detect_distribution(text: &str) -> Vec<(Script, f32)> {
        if text.is_empty() {
            return vec![(Script::Latin, 1.0)];
        }

        let mut counts = std::collections::HashMap::new();
        let total = text.chars().count() as f32;

        for ch in text.chars() {
            let script = Self::classify_char(ch);
            *counts.entry(script).or_insert(0usize) += 1;
        }

        let mut result: Vec<(Script, f32)> = counts
            .into_iter()
            .map(|(s, c)| (s, c as f32 / total))
            .collect();
        result.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        result
    }

    /// Classify a single character to its script
    pub fn classify_char(ch: char) -> Script {
        let cp = ch as u32;
        match cp {
            // Latin
            0x0041..=0x007A | 0x00C0..=0x017F | 0x0180..=0x024F => Script::Latin,
            // CJK
            0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x3000..=0x303F
            | 0x3040..=0x309F
            | 0x30A0..=0x30FF
            | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2A6DF => Script::CJK,
            // Arabic
            0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF => Script::Arabic,
            // Cyrillic
            0x0400..=0x04FF | 0x0500..=0x052F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => {
                Script::Cyrillic
            }
            // Greek
            0x0370..=0x03FF | 0x1F00..=0x1FFF => Script::Greek,
            // Hebrew
            0x0590..=0x05FF | 0xFB1D..=0xFB4F => Script::Hebrew,
            // Thai
            0x0E00..=0x0E7F => Script::Thai,
            // Devanagari
            0x0900..=0x097F | 0xA8E0..=0xA8FF => Script::Devanagari,
            // Common (digits, punctuation, symbols)
            0x0020..=0x0040 | 0x007B..=0x007E => {
                Script::Latin // Default to Latin for common chars
            }
            _ => Script::Other,
        }
    }

    /// Recommended OCR engine config for this script
    pub fn recommended_config(&self) -> &'static str {
        match self {
            Script::Latin => "crnn_latin",
            Script::CJK => "crnn_cjk",
            Script::Arabic => "crnn_arabic",
            Script::Cyrillic => "crnn_cyrillic",
            Script::Greek => "crnn_greek",
            Script::Hebrew => "crnn_hebrew",
            Script::Thai => "crnn_thai",
            Script::Devanagari => "crnn_devanagari",
            Script::Other => "crnn_latin",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_latin() {
        assert_eq!(Script::detect("Hello World"), Script::Latin);
    }

    #[test]
    fn test_detect_cjk() {
        assert_eq!(Script::detect("你好世界"), Script::CJK);
    }

    #[test]
    fn test_detect_cyrillic() {
        assert_eq!(Script::detect("Привет"), Script::Cyrillic);
    }

    #[test]
    fn test_classify_char() {
        assert_eq!(Script::classify_char('A'), Script::Latin);
        assert_eq!(Script::classify_char('漢'), Script::CJK);
        assert_eq!(Script::classify_char('1'), Script::Latin);
    }

    #[test]
    fn test_detect_distribution() {
        let dist = Script::detect_distribution("Hello 你好");
        assert!(dist.iter().any(|(s, _)| *s == Script::Latin));
        assert!(dist.iter().any(|(s, _)| *s == Script::CJK));
    }

    /// Every non-Latin script the router supports must be detected from
    /// real sample text — a misrouted script silently produces garbage.
    #[test]
    fn test_detect_each_supported_script() {
        let cases: &[(Script, &str)] = &[
            (Script::Arabic, "مرحبا بالعالم"),
            (Script::Greek, "Γειά σου Κόσμε"),
            (Script::Hebrew, "שלום עולם"),
            (Script::Thai, "สวัสดีชาวโลก"),
            (Script::Devanagari, "नमस्ते दुनिया"),
            (Script::CJK, "你好世界"),
            (Script::CJK, "こんにちは世界"), // hiragana+kanji mix stays CJK
            (Script::CJK, "안녕하세요"),       // hangul
            (Script::Cyrillic, "Привет мир"),
        ];
        for (expected, text) in cases {
            assert_eq!(
                Script::detect(text),
                *expected,
                "detect({text:?}) routed to wrong script"
            );
        }
    }

    /// Accented European Latin must stay Latin — the #1 real-world
    /// misclassification risk for a Unicode-range classifier.
    #[test]
    fn test_detect_accented_latin_stays_latin() {
        for text in [
            "Crème brûlée",
            "Zürich straße",
            "Łódź — zażółć gęślą jaźń",
            "Ærøskøbing",
            "naïve café",
        ] {
            assert_eq!(Script::detect(text), Script::Latin, "{text:?}");
        }
    }

    /// Mixed-script text routes to the majority script; distribution must
    /// report both shares and sum to ~1.0.
    #[test]
    fn test_mixed_script_majority_and_distribution() {
        // 3 Latin letters vs 2 CJK chars → Latin wins.
        assert_eq!(Script::detect("abc世界"), Script::Latin);
        // 2 Latin letters vs 4 CJK chars → CJK wins.
        assert_eq!(Script::detect("ab世界世界"), Script::CJK);

        let dist = Script::detect_distribution("Hello 世界");
        let total: f32 = dist.iter().map(|(_, p)| p).sum();
        assert!((total - 1.0).abs() < 1e-5, "shares must sum to 1, got {total}");
        assert!(dist[0].1 >= dist[1].1, "distribution must be sorted desc");
    }

    /// Edge cases: empty text, digits/punctuation-only, emoji, CJK ext-B.
    #[test]
    fn test_detect_edge_cases() {
        assert_eq!(Script::detect(""), Script::Latin); // documented default
        assert_eq!(Script::detect("123 !?.,"), Script::Latin); // common → Latin
        assert_eq!(Script::classify_char('😀'), Script::Other);
        // CJK Extension B (SIP) must classify as CJK, not Other.
        assert_eq!(Script::classify_char('\u{20000}'), Script::CJK);
        // Fullwidth digit is outside every letter range → Other.
        assert_eq!(Script::classify_char('\u{FF11}'), Script::Other);
    }

    /// `recommended_config` must return a non-empty engine tag for every
    /// script — the router consumes this string downstream.
    #[test]
    fn test_recommended_config_covers_all_scripts() {
        for script in [
            Script::Latin,
            Script::CJK,
            Script::Arabic,
            Script::Cyrillic,
            Script::Greek,
            Script::Hebrew,
            Script::Thai,
            Script::Devanagari,
            Script::Other,
        ] {
            assert!(!script.recommended_config().is_empty());
        }
    }
}
