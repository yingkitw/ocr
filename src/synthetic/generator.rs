//! Text-line image generator for synthetic OCR training data

use image::{DynamicImage, GrayImage, Luma};
use imageproc::drawing::draw_text_mut;
use rusttype::{Font, Scale};

/// A single synthetic training sample
#[derive(Debug, Clone)]
pub struct SyntheticSample {
    /// Generated image containing text
    pub image: DynamicImage,
    /// Ground truth text string
    pub ground_truth: String,
}

/// Generator for synthetic text-line images
pub struct TextLineGenerator {
    /// Loaded fonts for rendering
    fonts: Vec<Font<'static>>,
    /// Font size in pixels
    font_size: f32,
    /// Target image height
    image_height: u32,
    /// Background color (white = 255)
    background_color: Luma<u8>,
    /// Text color (black = 0)
    text_color: Luma<u8>,
    /// Horizontal padding in pixels
    padding: u32,
    /// Whether to use variable spacing between characters
    variable_spacing: bool,
}

impl Default for TextLineGenerator {
    fn default() -> Self {
        let mut fonts = Vec::new();
        // Load a curated pool of system fonts for appearance diversity.
        // Empty vec => bitmap-font fallback downstream.
        for data in Self::default_font_datas() {
            if fonts.len() >= 24 {
                break;
            }
            if let Some(font) = Font::try_from_vec(data) {
                fonts.push(font);
            }
        }

        Self {
            fonts,
            font_size: 32.0,
            image_height: 64,
            background_color: Luma([255]),
            text_color: Luma([0]),
            padding: 16,
            variable_spacing: false,
        }
    }
}

impl TextLineGenerator {
    /// Create with a specific font size and image height
    pub fn with_size(font_size: f32, image_height: u32) -> Self {
        Self {
            font_size,
            image_height,
            ..Self::default()
        }
    }

    /// Add a font from raw TTF/OTF bytes
    pub fn add_font(&mut self, font_data: Vec<u8>) {
        if let Some(font) = Font::try_from_vec(font_data) {
            self.fonts.push(font);
        }
    }

    /// Create with a specific font size and image height, using ONLY
    /// CJK-capable system faces. Latin fonts lack Han/kana glyphs and
    /// would render tofu boxes, so the pool is kept separate from
    /// `default_font_datas`.
    pub fn with_cjk_size(font_size: f32, image_height: u32) -> Self {
        let mut fonts = Vec::new();
        for data in Self::cjk_font_datas() {
            if fonts.len() >= 12 {
                break;
            }
            if let Some(font) = Font::try_from_vec(data) {
                fonts.push(font);
            }
        }
        Self {
            fonts,
            font_size,
            image_height,
            background_color: Luma([255]),
            text_color: Luma([0]),
            padding: 16,
            variable_spacing: false,
        }
    }

    /// Number of loaded fonts (0 = bitmap fallback)
    pub fn font_count(&self) -> usize {
        self.fonts.len()
    }

    /// Set padding
    pub fn with_padding(mut self, padding: u32) -> Self {
        self.padding = padding;
        self
    }

    /// Enable variable character spacing
    pub fn with_variable_spacing(mut self) -> Self {
        self.variable_spacing = true;
        self
    }

    /// Generate a single text-line image
    pub fn generate(&self, text: &str) -> SyntheticSample {
        self.generate_with_options(text, None)
    }

    /// Generate with a specific font index
    pub fn generate_with_font(&self, text: &str, font_index: usize) -> SyntheticSample {
        self.generate_with_options(text, Some(font_index))
    }

    fn generate_with_options(&self, text: &str, font_index: Option<usize>) -> SyntheticSample {
        // Use TTF font rendering if fonts are available. With no explicit
        // index, pick deterministically from the text hash so seeded runs
        // stay reproducible while samples vary across typefaces.
        if !self.fonts.is_empty() {
            let idx = font_index.unwrap_or_else(|| Self::font_index_for(text, self.fonts.len()));
            if let Some(font) = self.fonts.get(idx) {
                return self.render_with_ttf(text, font);
            }
        }

        // Fallback: bitmap font rendering (no TTF fonts available)
        let image = crate::synthetic::bitmap_font::render_text_bitmap(
            text,
            self.image_height,
            self.background_color,
            self.text_color,
            self.padding,
        );

        SyntheticSample {
            image,
            ground_truth: text.to_string(),
        }
    }

    fn render_with_ttf(&self, text: &str, font: &Font) -> SyntheticSample {
        let scale = Scale::uniform(self.font_size);

        // Calculate text width using font metrics
        let text_width = self.measure_text_width(text, font, scale);
        let img_width = text_width + self.padding * 2;
        let img_height = self.image_height;

        // Create grayscale image with background color
        let mut image = GrayImage::from_pixel(img_width, img_height, self.background_color);

        // Calculate vertical position to center text
        let v_metrics = font.v_metrics(scale);
        let ascent = v_metrics.ascent;
        let baseline_y = (img_height as f32 + ascent * 0.7) / 2.0;

        // Draw text
        draw_text_mut(
            &mut image,
            self.text_color,
            self.padding as i32,
            baseline_y as i32 - self.font_size as i32,
            scale,
            font,
            text,
        );

        SyntheticSample {
            image: DynamicImage::ImageLuma8(image),
            ground_truth: text.to_string(),
        }
    }

    /// Generate a batch of samples from a list of texts
    pub fn generate_batch(&self, texts: &[String]) -> Vec<SyntheticSample> {
        let mut samples = Vec::with_capacity(texts.len());
        for text in texts {
            samples.push(self.generate(text));
        }
        samples
    }

    /// Generate samples with random font selection per text
    pub fn generate_batch_mixed_fonts(&self, texts: &[String]) -> Vec<SyntheticSample> {
        if self.fonts.is_empty() {
            return self.generate_batch(texts);
        }

        let mut samples = Vec::with_capacity(texts.len());
        for (i, text) in texts.iter().enumerate() {
            let font_idx = i % self.fonts.len();
            samples.push(self.generate_with_font(text, font_idx));
        }
        samples
    }

    /// Generate random text samples of given length
    pub fn generate_random_texts(&self, count: usize, text_length: usize) -> Vec<String> {
        use rand::seq::SliceRandom;
        use rand::thread_rng;

        let chars: Vec<char> = ('a'..='z')
            .chain('A'..='Z')
            .chain('0'..='9')
            .chain(" .,!?;-:()\"'".chars())
            .collect();

        let mut rng = thread_rng();
        let mut texts = Vec::with_capacity(count);

        for _ in 0..count {
            let text: String = (0..text_length)
                .map(|_| *chars.choose(&mut rng).unwrap())
                .collect();
            texts.push(text);
        }

        texts
    }

    fn measure_text_width(&self, text: &str, font: &Font, scale: Scale) -> u32 {
        let mut width = 0.0f32;
        for glyph in font.layout(text, scale, rusttype::point(0.0, 0.0)) {
            if let Some(bb) = glyph.pixel_bounding_box() {
                width = width.max(bb.max.x as f32);
            }
        }
        (width as u32).max(1)
    }

    /// FNV-1a hash → font index. Deterministic per text so seeded training
    /// and probe sets remain reproducible across runs and machines.
    fn font_index_for(text: &str, n_fonts: usize) -> usize {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in text.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        (h % n_fonts as u64) as usize
    }

    /// Candidate system font paths, ordered by diversity value. Multiple OS
    /// roots are tried; missing paths are skipped. Covers sans/serif/mono/
    /// display/casual categories so samples vary in stroke contrast, width,
    /// and terminal style — the appearance axes a single-font corpus lacks.
    fn default_font_datas() -> Vec<Vec<u8>> {
        const SUPP: &str = "/System/Library/Fonts/Supplemental";
        const SYS: &str = "/System/Library/Fonts";
        const LINUX: &str = "/usr/share/fonts/truetype";
        const WIN: &str = "C:/Windows/Fonts";
        let names = [
            // sans
            "Arial.ttf", "Verdana.ttf", "Trebuchet MS.ttf", "Helvetica.ttc",
            "Arial Narrow.ttf", "Geneva.ttf", "Tahoma.ttf",
            // serif
            "Georgia.ttf", "Times New Roman.ttf", "Palatino.ttf",
            "Baskerville.ttc", "Hoefler Text.ttc", "Cambria.ttf",
            // mono
            "Courier New.ttf", "Monaco.ttf", "Consolas.ttf",
            // display / casual
            "Impact.ttf", "Arial Black.ttf", "Comic Sans MS.ttf",
            "Chalkboard.ttc", "MarkerFelt.ttc", "AmericanTypewriter.ttc",
            // rounded / script-ish
            "Arial Rounded Bold.ttf", "Noteworthy.ttc", "Bradley Hand.ttc",
        ];
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for name in names {
            for root in [SUPP, SYS, LINUX, WIN] {
                let p = format!("{root}/{name}");
                if seen.contains(&p) {
                    continue;
                }
                if let Ok(data) = std::fs::read(&p) {
                    seen.insert(p);
                    out.push(data);
                    break;
                }
            }
        }
        // Linux/Windows fallbacks not covered by the names above.
        for p in [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/georgia.ttf",
            "C:/Windows/Fonts/times.ttf",
            "C:/Windows/Fonts/consola.ttf",
        ] {
            if let Ok(data) = std::fs::read(p) {
                out.push(data);
            }
        }
        out
    }

    /// CJK-capable font files, one entry per face (first existing path per
    /// face wins). Covers the Han + Kana blocks; Hangul needs a Korean face
    /// and is not covered here. `.ttc` collections load at face index 0.
    fn cjk_font_datas() -> Vec<Vec<u8>> {
        let faces: &[&[&str]] = &[
            // sans (go-to Chinese face on macOS)
            &[
                "/System/Library/Fonts/Hiragino Sans GB.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                "C:/Windows/Fonts/msyh.ttc",
            ],
            // sans bold / second sans
            &[
                "/System/Library/Fonts/STHeiti Medium.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                "C:/Windows/Fonts/msyhbd.ttc",
            ],
            // heiti light
            &["/System/Library/Fonts/STHeiti Light.ttc"],
            // serif / song
            &[
                "/System/Library/Fonts/Supplemental/Songti.ttc",
                "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
                "C:/Windows/Fonts/simsun.ttc",
            ],
            // supplementary serif (SimSun/variable Noto often live in the
            // user font dir rather than the system Supplemental folder)
            &[
                "/System/Library/Fonts/Supplemental/SimSun.ttf",
                "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            ],
            // variable sans
            &["/System/Library/Fonts/Supplemental/NotoSansSC-VariableFont_wght.ttf"],
        ];
        let mut out = Vec::new();
        for paths in faces {
            for p in *paths {
                if let Ok(data) = std::fs::read(p) {
                    out.push(data);
                    break;
                }
            }
        }
        // User-font-dir fallbacks (~/Library/Fonts on macOS).
        if let Ok(home) = std::env::var("HOME") {
            for name in [
                "SimSun.ttf",
                "NotoSansSC-VariableFont_wght.ttf",
                "NotoSansCJK-Regular.ttc",
            ] {
                let p = format!("{home}/Library/Fonts/{name}");
                if let Ok(data) = std::fs::read(&p) {
                    out.push(data);
                }
            }
        }
        out
    }
}

/// Character-level synthetic sample for training per-character classifiers
#[derive(Debug, Clone)]
pub struct CharacterSample {
    pub image: GrayImage,
    pub character: char,
    pub font_index: usize,
}

/// Generator for individual character images (useful for pattern-matching template training)
pub struct CharacterGenerator {
    generator: TextLineGenerator,
    target_size: (u32, u32),
}

impl CharacterGenerator {
    pub fn new(target_size: (u32, u32)) -> Self {
        Self {
            generator: TextLineGenerator::with_size(28.0, target_size.1),
            target_size,
        }
    }

    pub fn add_font(&mut self, font_data: Vec<u8>) {
        self.generator.add_font(font_data);
    }

    /// Generate an image for a single character, centered and normalized
    pub fn generate(&self, character: char, font_index: usize) -> CharacterSample {
        let text = character.to_string();
        let sample = self.generator.generate_with_font(&text, font_index);

        // Resize to target size
        let resized = sample.image.resize_exact(
            self.target_size.0,
            self.target_size.1,
            image::imageops::FilterType::Lanczos3,
        );

        let gray = resized.to_luma8();

        CharacterSample {
            image: gray,
            character,
            font_index,
        }
    }

    /// Generate all ASCII printable characters for each loaded font
    pub fn generate_all_ascii(&self) -> Vec<CharacterSample> {
        let mut samples = Vec::new();
        let chars: Vec<char> = (' '..='~').collect();

        for font_idx in 0..self.generator.fonts.len() {
            for &ch in &chars {
                samples.push(self.generate(ch, font_idx));
            }
        }

        samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_simple_text() {
        let generator = TextLineGenerator::default();
        let sample = generator.generate("Hello");
        assert_eq!(sample.ground_truth, "Hello");
        assert!(sample.image.width() > 0);
        assert!(sample.image.height() > 0);
    }

    #[test]
    fn test_generate_batch() {
        let generator = TextLineGenerator::default();
        let texts = vec![
            "Hello".to_string(),
            "World".to_string(),
            "Test123".to_string(),
        ];
        let samples = generator.generate_batch(&texts);
        assert_eq!(samples.len(), 3);
        for (i, sample) in samples.iter().enumerate() {
            assert_eq!(sample.ground_truth, texts[i]);
        }
    }

    #[test]
    fn test_generate_random_texts() {
        let generator = TextLineGenerator::default();
        let texts = generator.generate_random_texts(10, 20);
        assert_eq!(texts.len(), 10);
        for text in &texts {
            assert_eq!(text.len(), 20);
        }
    }

    #[test]
    fn test_character_generator() {
        let generator = CharacterGenerator::new((28, 28));
        let sample = generator.generate('A', 0);
        assert_eq!(sample.character, 'A');
        assert_eq!(sample.image.width(), 28);
        assert_eq!(sample.image.height(), 28);
    }
}
