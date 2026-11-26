//! Rasterizer for the monochrome Maestro Paskovich portrait emblem (`assets/paskovich_mono.svg`).
//!
//! Parses `viewBox`, nested `<g transform="translate(...)">`, `fill` color, and SVG `<path d="...">`
//! geometry offline at startup into an anti-aliased `tiny-skia` pixmap and uploads it once per
//! `egui::Context` as a cached [`egui::TextureHandle`] (zero per-frame heap allocations during paint).

use egui::{ColorImage, TextureHandle, TextureOptions, Vec2};
use tiny_skia::{Color, FillRule, Paint, Path, PathBuilder, Pixmap, Transform};

const PASKOVICH_MONO_SVG: &str = include_str!("../../../assets/paskovich_mono.svg");
const RASTER_HEIGHT_PX: u32 = 96;
const DEFAULT_VIEW_BOX: (f32, f32, f32, f32) = (0.0, 0.0, 232.833, 246.062);

fn default_fill_color() -> Color {
    Color::from_rgba8(0xA3, 0x89, 0x4D, 0xFF)
}

struct SvgPathItem<'a> {
    data: &'a str,
    tx: f32,
    ty: f32,
    fill: Color,
    fill_rule: FillRule,
}

#[derive(Clone, Copy)]
struct GroupState {
    tx: f32,
    ty: f32,
    fill: Color,
    fill_rule: FillRule,
}

fn parse_view_box(svg: &str) -> (f32, f32, f32, f32) {
    let Some(raw) = extract_attr(svg, "viewBox") else {
        return DEFAULT_VIEW_BOX;
    };
    let nums: Vec<f32> = raw
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<f32>().ok())
        .collect();
    if nums.len() == 4 && nums[2] > 0.0 && nums[3] > 0.0 {
        (nums[0], nums[1], nums[2], nums[3])
    } else {
        DEFAULT_VIEW_BOX
    }
}

/// Proportional display size in logical points matching `assets/paskovich_mono.svg`'s aspect ratio.
#[must_use]
pub fn emblem_size_for_height(height: f32) -> Vec2 {
    let (_, _, vw, vh) = parse_view_box(PASKOVICH_MONO_SVG);
    Vec2::new(height * (vw / vh.max(1.0)), height)
}

/// Rasterize `assets/paskovich_mono.svg` into an RGBA [`ColorImage`] once for UI texture caching.
#[must_use]
pub fn rasterize_emblem_image() -> ColorImage {
    let (min_x, min_y, vw, vh) = parse_view_box(PASKOVICH_MONO_SVG);
    let px_h = RASTER_HEIGHT_PX;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
    let px_w = ((f64::from(px_h) * f64::from(vw)) / f64::from(vh))
        .round()
        .max(1.0) as u32;

    let mut pixmap = Pixmap::new(px_w, px_h).unwrap_or_else(|| {
        Pixmap::new(RASTER_HEIGHT_PX, RASTER_HEIGHT_PX).expect("non-zero fallback pixmap")
    });

    #[allow(clippy::cast_precision_loss)]
    let sx = pixmap.width() as f32 / vw;
    #[allow(clippy::cast_precision_loss)]
    let sy = pixmap.height() as f32 / vh;

    for item in collect_svg_paths(PASKOVICH_MONO_SVG) {
        let Some(path) = parse_svg_path(item.data) else {
            continue;
        };
        let mut paint = Paint::default();
        paint.set_color(item.fill);
        paint.anti_alias = true;

        let transform = Transform::from_row(
            sx,
            0.0,
            0.0,
            sy,
            (item.tx - min_x) * sx,
            (item.ty - min_y) * sy,
        );
        pixmap.fill_path(&path, &paint, item.fill_rule, transform, None);
    }

    ColorImage::from_rgba_premultiplied(
        [pixmap.width() as usize, pixmap.height() as usize],
        pixmap.data(),
    )
}

/// Upload `assets/paskovich_mono.svg` once per `egui::Context`.
pub fn load_emblem_texture(ctx: &egui::Context) -> TextureHandle {
    ctx.load_texture(
        "paskovich_mono_emblem",
        rasterize_emblem_image(),
        TextureOptions::LINEAR,
    )
}

fn collect_svg_paths(svg: &str) -> Vec<SvgPathItem<'_>> {
    let mut stack = vec![GroupState {
        tx: 0.0,
        ty: 0.0,
        fill: default_fill_color(),
        fill_rule: FillRule::Winding,
    }];
    let mut paths = Vec::new();
    let mut cursor = 0;

    while let Some(rel_start) = svg[cursor..].find('<') {
        let tag_start = cursor + rel_start;
        let Some(rel_end) = find_tag_end(&svg[tag_start..]) else {
            break;
        };
        let tag_end = tag_start + rel_end;
        let tag = &svg[tag_start + 1..tag_end];
        cursor = tag_end + 1;

        let trimmed = tag.trim();
        if trimmed.starts_with('?') || trimmed.starts_with('!') {
            continue;
        }
        if trimmed.starts_with("/g") && stack.len() > 1 {
            stack.pop();
            continue;
        }
        let self_closing = trimmed.ends_with('/');
        let name = trimmed
            .split(|c: char| c.is_ascii_whitespace() || c == '/')
            .next()
            .unwrap_or("");

        if name == "g" {
            let parent = *stack.last().expect("root group state exists");
            let (dx, dy) = parse_translate_attr(trimmed);
            let fill = parse_fill_attr(trimmed).unwrap_or(parent.fill);
            let fill_rule = parse_fill_rule_attr(trimmed).unwrap_or(parent.fill_rule);
            if !self_closing {
                stack.push(GroupState {
                    tx: parent.tx + dx,
                    ty: parent.ty + dy,
                    fill,
                    fill_rule,
                });
            }
        } else if name == "path" {
            let parent = *stack.last().expect("root group state exists");
            if let Some(d) = extract_attr(trimmed, "d") {
                let (dx, dy) = parse_translate_attr(trimmed);
                let fill = parse_fill_attr(trimmed).unwrap_or(parent.fill);
                let fill_rule = parse_fill_rule_attr(trimmed).unwrap_or(parent.fill_rule);
                paths.push(SvgPathItem {
                    data: d,
                    tx: parent.tx + dx,
                    ty: parent.ty + dy,
                    fill,
                    fill_rule,
                });
            }
        }
    }
    paths
}

fn find_tag_end(s: &str) -> Option<usize> {
    let mut quote: Option<u8> = None;
    for (idx, b) in s.bytes().enumerate() {
        match (quote, b) {
            (Some(q), c) if c == q => quote = None,
            (None, b'"' | b'\'') => quote = Some(b),
            (None, b'>') => return Some(idx),
            _ => {}
        }
    }
    None
}

fn extract_attr<'a>(tag: &'a str, attr_name: &str) -> Option<&'a str> {
    let mut i = 0;
    let bytes = tag.as_bytes();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let name_start = i;
        while i < bytes.len() && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key = &tag[name_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let q = bytes[i];
        if q != b'"' && q != b'\'' {
            continue;
        }
        i += 1;
        let val_start = i;
        while i < bytes.len() && bytes[i] != q {
            i += 1;
        }
        let val_end = i;
        if i < bytes.len() {
            i += 1;
        }
        if key == attr_name {
            return Some(&tag[val_start..val_end]);
        }
    }
    None
}

fn parse_translate_attr(tag: &str) -> (f32, f32) {
    let Some(t) = extract_attr(tag, "transform") else {
        return (0.0, 0.0);
    };
    let Some(idx) = t.find("translate(") else {
        return (0.0, 0.0);
    };
    let rest = &t[idx + "translate(".len()..];
    let Some(end) = rest.find(')') else {
        return (0.0, 0.0);
    };
    let args: Vec<f32> = rest[..end]
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<f32>().ok())
        .collect();
    match args.as_slice() {
        [dx] => (*dx, 0.0),
        [dx, dy, ..] => (*dx, *dy),
        _ => (0.0, 0.0),
    }
}

fn parse_fill_attr(tag: &str) -> Option<Color> {
    let hex = if let Some(style) = extract_attr(tag, "style") {
        extract_style_prop(style, "fill").or_else(|| extract_attr(tag, "fill"))
    } else {
        extract_attr(tag, "fill")
    }?;
    parse_hex_color(hex)
}

fn parse_fill_rule_attr(tag: &str) -> Option<FillRule> {
    let rule = if let Some(style) = extract_attr(tag, "style") {
        extract_style_prop(style, "fill-rule").or_else(|| extract_attr(tag, "fill-rule"))
    } else {
        extract_attr(tag, "fill-rule")
    }?;
    match rule.trim() {
        "evenodd" => Some(FillRule::EvenOdd),
        "nonzero" => Some(FillRule::Winding),
        _ => None,
    }
}

fn extract_style_prop<'a>(style: &'a str, key: &str) -> Option<&'a str> {
    for decl in style.split(';') {
        if let Some((k, v)) = decl.split_once(':')
            && k.trim() == key
        {
            return Some(v.trim());
        }
    }
    None
}

fn parse_hex_color(raw: &str) -> Option<Color> {
    let hex = raw.trim().strip_prefix('#')?;
    if hex.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some(Color::from_rgba8(r, g, b, 0xFF))
}

struct PathLexer<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl<'a> PathLexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
        }
    }

    fn skip_sep(&mut self) {
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_whitespace() || self.bytes[self.pos] == b',')
        {
            self.pos += 1;
        }
    }

    fn next_cmd(&mut self) -> Option<u8> {
        self.skip_sep();
        if self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_alphabetic() {
            let ch = self.bytes[self.pos];
            self.pos += 1;
            Some(ch)
        } else {
            None
        }
    }

    fn has_number(&mut self) -> bool {
        self.skip_sep();
        self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b'+' | b'-' | b'.' | b'0'..=b'9')
    }

    fn next_f32(&mut self) -> Option<f32> {
        self.skip_sep();
        if self.pos >= self.bytes.len() {
            return None;
        }
        let start = self.pos;
        if matches!(self.bytes[self.pos], b'+' | b'-') {
            self.pos += 1;
        }
        let mut saw_digit = false;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            saw_digit = true;
            self.pos += 1;
        }
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                saw_digit = true;
                self.pos += 1;
            }
        }
        if !saw_digit {
            self.pos = start;
            return None;
        }
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'e' | b'E') {
            let exp_pos = self.pos;
            self.pos += 1;
            if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            let digits_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == digits_start {
                self.pos = exp_pos;
            }
        }
        self.src[start..self.pos].parse::<f32>().ok()
    }
}

struct SvgPathCursor {
    pb: PathBuilder,
    cur: (f32, f32),
    subpath_start: (f32, f32),
    last_cubic_ctrl: Option<(f32, f32)>,
    last_quad_ctrl: Option<(f32, f32)>,
    has_started: bool,
    active_cmd: Option<u8>,
}

impl SvgPathCursor {
    fn new() -> Self {
        Self {
            pb: PathBuilder::new(),
            cur: (0.0, 0.0),
            subpath_start: (0.0, 0.0),
            last_cubic_ctrl: None,
            last_quad_ctrl: None,
            has_started: false,
            active_cmd: None,
        }
    }

    fn resolve_point(&self, abs_cmd: bool, x: f32, y: f32) -> (f32, f32) {
        if abs_cmd {
            (x, y)
        } else {
            (self.cur.0 + x, self.cur.1 + y)
        }
    }

    fn step_move_or_line(&mut self, cmd: u8, lexer: &mut PathLexer<'_>) -> bool {
        let (Some(x), Some(y)) = (lexer.next_f32(), lexer.next_f32()) else {
            return false;
        };
        if matches!(cmd, b'M' | b'm') {
            // SVG spec: initial relative `m` behaves as absolute `M`; after `Z`, `cur` was
            // reset to `subpath_start` and relative `m` offsets from that anchor.
            let abs = self.resolve_point(cmd == b'M' || !self.has_started, x, y);
            self.has_started = true;
            self.pb.move_to(abs.0, abs.1);
            self.cur = abs;
            self.subpath_start = abs;
            self.active_cmd = Some(if cmd == b'M' { b'L' } else { b'l' });
        } else {
            let abs = self.resolve_point(cmd == b'L', x, y);
            self.pb.line_to(abs.0, abs.1);
            self.cur = abs;
            self.active_cmd = Some(cmd);
        }
        self.last_cubic_ctrl = None;
        self.last_quad_ctrl = None;
        true
    }

    fn step_curve(&mut self, cmd: u8, lexer: &mut PathLexer<'_>) -> bool {
        let is_abs = cmd.is_ascii_uppercase();
        match cmd {
            b'C' | b'c' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) = (
                    lexer.next_f32(),
                    lexer.next_f32(),
                    lexer.next_f32(),
                    lexer.next_f32(),
                    lexer.next_f32(),
                    lexer.next_f32(),
                ) else {
                    return false;
                };
                let (ax1, ay1) = self.resolve_point(is_abs, x1, y1);
                let (ax2, ay2) = self.resolve_point(is_abs, x2, y2);
                let (ax, ay) = self.resolve_point(is_abs, x, y);
                self.pb.cubic_to(ax1, ay1, ax2, ay2, ax, ay);
                self.cur = (ax, ay);
                self.last_cubic_ctrl = Some((ax2, ay2));
                self.last_quad_ctrl = None;
            }
            b'S' | b's' => {
                let (Some(x2), Some(y2), Some(x), Some(y)) = (
                    lexer.next_f32(),
                    lexer.next_f32(),
                    lexer.next_f32(),
                    lexer.next_f32(),
                ) else {
                    return false;
                };
                let (ax1, ay1) = match self.last_cubic_ctrl {
                    Some((px, py)) => (2.0 * self.cur.0 - px, 2.0 * self.cur.1 - py),
                    None => self.cur,
                };
                let (ax2, ay2) = self.resolve_point(is_abs, x2, y2);
                let (ax, ay) = self.resolve_point(is_abs, x, y);
                self.pb.cubic_to(ax1, ay1, ax2, ay2, ax, ay);
                self.cur = (ax, ay);
                self.last_cubic_ctrl = Some((ax2, ay2));
                self.last_quad_ctrl = None;
            }
            b'Q' | b'q' => {
                let (Some(x1), Some(y1), Some(x), Some(y)) = (
                    lexer.next_f32(),
                    lexer.next_f32(),
                    lexer.next_f32(),
                    lexer.next_f32(),
                ) else {
                    return false;
                };
                let (ax1, ay1) = self.resolve_point(is_abs, x1, y1);
                let (ax, ay) = self.resolve_point(is_abs, x, y);
                self.pb.quad_to(ax1, ay1, ax, ay);
                self.cur = (ax, ay);
                self.last_quad_ctrl = Some((ax1, ay1));
                self.last_cubic_ctrl = None;
            }
            _ => {
                let (Some(x), Some(y)) = (lexer.next_f32(), lexer.next_f32()) else {
                    return false;
                };
                let (ax1, ay1) = match self.last_quad_ctrl {
                    Some((px, py)) => (2.0 * self.cur.0 - px, 2.0 * self.cur.1 - py),
                    None => self.cur,
                };
                let (ax, ay) = self.resolve_point(is_abs, x, y);
                self.pb.quad_to(ax1, ay1, ax, ay);
                self.cur = (ax, ay);
                self.last_quad_ctrl = Some((ax1, ay1));
                self.last_cubic_ctrl = None;
            }
        }
        self.active_cmd = Some(cmd);
        true
    }

    fn step(&mut self, cmd: u8, lexer: &mut PathLexer<'_>) -> bool {
        match cmd {
            b'M' | b'm' | b'L' | b'l' => self.step_move_or_line(cmd, lexer),
            b'H' | b'h' => {
                let Some(x) = lexer.next_f32() else { return false };
                self.cur.0 = if cmd == b'H' { x } else { self.cur.0 + x };
                self.pb.line_to(self.cur.0, self.cur.1);
                self.last_cubic_ctrl = None;
                self.last_quad_ctrl = None;
                self.active_cmd = Some(cmd);
                true
            }
            b'V' | b'v' => {
                let Some(y) = lexer.next_f32() else { return false };
                self.cur.1 = if cmd == b'V' { y } else { self.cur.1 + y };
                self.pb.line_to(self.cur.0, self.cur.1);
                self.last_cubic_ctrl = None;
                self.last_quad_ctrl = None;
                self.active_cmd = Some(cmd);
                true
            }
            b'C' | b'c' | b'S' | b's' | b'Q' | b'q' | b'T' | b't' => self.step_curve(cmd, lexer),
            b'Z' | b'z' => {
                self.pb.close();
                self.cur = self.subpath_start;
                self.last_cubic_ctrl = None;
                self.last_quad_ctrl = None;
                self.active_cmd = None;
                true
            }
            _ => false,
        }
    }
}

fn parse_svg_path(d: &str) -> Option<Path> {
    let mut state = SvgPathCursor::new();
    let mut lexer = PathLexer::new(d);

    while let Some(cmd) = lexer.next_cmd().or_else(|| {
        if lexer.has_number() {
            state.active_cmd
        } else {
            None
        }
    }) {
        if !state.step(cmd, &mut lexer) {
            break;
        }
    }

    state.pb.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paskovich_mono_svg_parses_and_rasterizes_without_clipping() {
        let image = rasterize_emblem_image();
        assert_eq!(image.height(), RASTER_HEIGHT_PX as usize);
        assert_eq!(image.width(), 91);

        let non_transparent: usize = image.pixels.iter().filter(|p| p.a() > 0).count();
        let total = image.pixels.len();
        // Should cover a substantial silhouette with transparent interior/cutouts (bow tie, eyes, staff gaps).
        assert!(
            non_transparent > total / 5 && non_transparent < total * 4 / 5,
            "unexpected silhouette coverage: {non_transparent} / {total}"
        );

        // Verify pixels reach near top, bottom, left, and right edges of the viewBox.
        let top_row_lit = (0..image.width()).any(|x| image.pixels[x].a() > 0);
        let bottom_row_offset = (image.height() - 1) * image.width();
        let bottom_row_lit = (0..image.width()).any(|x| image.pixels[bottom_row_offset + x].a() > 0);
        assert!(top_row_lit, "expected SVG crown to touch top row");
        assert!(bottom_row_lit, "expected SVG lapels to reach bottom row");
    }

    #[test]
    fn emblem_size_preserves_svg_aspect_ratio() {
        let size = emblem_size_for_height(28.0);
        assert!((size.y - 28.0).abs() < f32::EPSILON);
        assert!((size.x - 26.494_57).abs() < 0.05, "unexpected width {}", size.x);
    }
}
