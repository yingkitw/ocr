use ocr::synthetic::generator::TextLineGenerator;
fn main() {
    let g = TextLineGenerator::with_cjk_size(48.0, 64);
    eprintln!("fonts={}", g.font_count());
    for t in ["中国", "美国", "日本", "学校", "的", "一", "会工作"] {
        let s = g.generate(t);
        let gimg = s.image.to_luma8();
        let (w, h) = (gimg.width(), gimg.height());
        let mut ink = 0usize; let mut dark = 0usize; let mut mn = 255u8;
        for p in gimg.pixels() {
            let v = p.0[0]; mn = mn.min(v);
            if v < 128 { ink += 1; }
            if v < 64 { dark += 1; }
        }
        let n = (w * h) as usize;
        eprintln!("{t}: {w}x{h} ink={:.1}% dark={:.1}% min={}", ink as f64 / n as f64 * 100.0, dark as f64 / n as f64 * 100.0, mn);
        // column ink profile: which x ranges have ink
        let mut cols = vec![0usize; w as usize];
        for (i, p) in gimg.pixels().enumerate() {
            if p.0[0] < 128 { cols[i % w as usize] += 1; }
        }
        let nz: Vec<usize> = cols.iter().enumerate().filter(|(_, c)| **c > 0).map(|(i, _)| i).collect();
        eprintln!("   ink cols: first={} last={} count={}", nz.first().copied().unwrap_or(0), nz.last().copied().unwrap_or(0), nz.len());
    }
}
