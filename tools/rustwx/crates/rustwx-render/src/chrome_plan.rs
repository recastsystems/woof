//! Header and colour bar for a planned canvas (`layout_plan`).
//!
//! The header spans the canvas's content width, not the map's, so a tall
//! map cannot cut its metadata line.  Its rows carry the same facts the
//! lanes already compose, arranged for reading:
//!
//! * row 1: the title with its units, and the valid time with the lead;
//! * row 2: init time, domain and model, and the source label.
//!
//! A frame too narrow for the valid time beside the title (the table's
//! `two_row_min_content_w`) takes a third row.  The colour bar is exactly
//! the map's height beside it, or exactly its width under it, so no bar
//! runs past the map and no unit label floats over it: the units are in
//! the title.

use std::collections::HashMap;
use std::sync::OnceLock;

use image::RgbaImage;
use serde::Deserialize;

use crate::color::Rgba;
use crate::colorbar;
use crate::colormap::{LegendMode, LeveledColormap};
use crate::layout_plan::{BarSide, CanvasPlan, PlanRect};
use crate::presentation::ColorbarPresentation;
use crate::text;

const UNITS_JSON: &str = include_str!("../data/units.json");

#[derive(Deserialize)]
struct UnitsTable {
    display: HashMap<String, String>,
}

fn units_table() -> &'static HashMap<String, String> {
    static TABLE: OnceLock<HashMap<String, String>> = OnceLock::new();
    TABLE.get_or_init(|| {
        serde_json::from_str::<UnitsTable>(UNITS_JSON)
            .expect("data/units.json is compiled in and parsed by a unit test")
            .display
    })
}

/// How a unit spelling reaches the reader (`degF` prints `°F`).  A
/// spelling the table does not list prints as it is, and a display string
/// the chrome font cannot draw falls back to the lane's own spelling.
pub fn display_units(raw: &str) -> String {
    let raw = raw.trim();
    match units_table().get(raw) {
        Some(display) if text::chrome_font_covers(display) => display.clone(),
        _ => raw.to_string(),
    }
}

/// [`display_units`] for the colour bar of a fixed canvas (a postage stamp), which draws in the fixed face: the
/// display spelling when that face draws it, else the lane's own.
pub fn fixed_display_units(raw: &str) -> String {
    let display = display_units(raw);
    if text::fixed_font_covers(&display) { display } else { raw.trim().to_string() }
}

/// U+2212 for a negative tick when the chrome font has it: a hyphen is
/// shorter than a plus and reads as a dash beside a number.
pub fn signed_label(label: &str) -> String {
    static HAS_MINUS: OnceLock<bool> = OnceLock::new();
    let has_minus = *HAS_MINUS.get_or_init(|| text::chrome_font_covers("\u{2212}"));
    match label.strip_prefix('-') {
        Some(rest) if has_minus => format!("\u{2212}{rest}"),
        _ => label.to_string(),
    }
}

/// The header's text, arranged from the strings the lanes compose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanHeaderText {
    /// Title with units, e.g. `2m AGL Temperature (°F)`.
    pub title: String,
    /// `Valid 05/26 17Z | F002`, when the lane gave a valid time.
    pub when: Option<String>,
    /// `Init 05/26 15Z | d01 3 km | WRF` and anything else the lane said.
    pub meta: String,
    /// The provenance label (`source: ArWen`), right-aligned.
    pub right: Option<String>,
}

fn present(text: Option<&str>) -> Option<&str> {
    text.map(str::trim).filter(|text| !text.is_empty())
}

/// A title without its trailing `(d01 3 km)` grid label: a sheet's panel
/// labels name the member, and the domain is already in the sheet header.
pub fn without_domain_label(title: &str) -> String {
    split_domain_label(title).0
}

/// A trailing `(d01 3 km)` grid label: it names the domain, which is
/// metadata, so it moves from the title to the metadata row.
pub(crate) fn split_domain_label(title: &str) -> (String, Option<String>) {
    let trimmed = title.trim();
    if let Some(body) = trimmed.strip_suffix(')') {
        if let Some(open) = body.rfind(" (") {
            let inner = &body[open + 2..];
            let mut chars = inner.chars();
            if chars.next() == Some('d') && chars.next().is_some_and(|ch| ch.is_ascii_digit()) {
                return (body[..open].trim_end().to_string(), Some(inner.to_string()));
            }
        }
    }
    (trimmed.to_string(), None)
}

/// A title that names its units once, in the display spelling: `raw` is the
/// lane's own spelling of the units.  A title that already names them in
/// the display spelling keeps them; one that names them in the lane's own
/// spelling (`Ensemble mean 2 m temperature (degF)`, or a mesh field's
/// `ter [1e3 m]`) has that group respelled in place; any other title gets
/// them appended.
///
/// THE BREAKAGE THIS CLOSES (a 10-member HRRR ensemble on its planned
/// canvas, 14 Dec 2026): the ensemble lane titles its maps with the units
/// in its own spelling, and the header appended the display spelling after
/// them, so every map whose units the table respells read them twice:
/// "Ensemble mean 2 m temperature (degF) (°F)", "Ensemble max 2-5 km
/// updraft helicity (m2 s-2) (m²/s²)".
pub fn title_with_units(title: String, raw: &str) -> String {
    let raw = raw.trim();
    let display = display_units(raw);
    if title.is_empty() || display.is_empty() || title.contains(&format!("({display})")) {
        return title;
    }
    for own in [format!("({raw})"), format!("[{raw}]")] {
        if let Some(at) = title.rfind(&own) {
            return format!("{}({display}){}", &title[..at], &title[at + own.len()..]);
        }
    }
    format!("{title} ({display})")
}

pub(crate) fn is_lead_token(token: &str) -> bool {
    let mut chars = token.chars();
    chars.next() == Some('F') && chars.next().is_some_and(|ch| ch.is_ascii_digit())
}

impl PlanHeaderText {
    pub fn compose(
        title: Option<&str>,
        units: Option<&str>,
        subtitle_left: Option<&str>,
        subtitle_center: Option<&str>,
        subtitle_right: Option<&str>,
    ) -> Self {
        let (base, domain) = split_domain_label(present(title).unwrap_or(""));
        let title = match present(units) {
            Some(raw) => title_with_units(base, raw),
            None => base,
        };
        let tokens: Vec<&str> = present(subtitle_left)
            .map(|left| left.split(" | ").map(str::trim).filter(|t| !t.is_empty()).collect())
            .unwrap_or_default();
        let valid = tokens.iter().copied().find(|token| token.starts_with("Valid "));
        let lead = tokens.iter().copied().find(|token| is_lead_token(token));
        let when = valid.map(|valid| match lead {
            Some(lead) => format!("{valid} | {lead}"),
            None => valid.to_string(),
        });
        let mut meta: Vec<String> = Vec::new();
        let mut rest: Vec<&str> = Vec::new();
        for token in &tokens {
            let used_in_when = when.is_some() && (Some(*token) == valid || Some(*token) == lead);
            if used_in_when {
                continue;
            }
            if token.starts_with("Init") && meta.is_empty() {
                meta.push(token.to_string());
            } else {
                rest.push(token);
            }
        }
        if let Some(domain) = domain.as_deref() {
            meta.push(domain.to_string());
        }
        for token in rest {
            // `Δx 3 km` (or a resampled mesh's `render grid 15 km`) repeats
            // the spacing the domain label already carries.
            let repeats_domain = token
                .strip_prefix("Δx ")
                .or_else(|| token.strip_prefix("render grid "))
                .is_some_and(|spacing| domain.as_deref().is_some_and(|d| d.ends_with(spacing)));
            if !repeats_domain {
                meta.push(token.to_string());
            }
        }
        if let Some(center) = present(subtitle_center) {
            meta.push(center.to_string());
        }
        Self {
            title,
            when,
            meta: meta.join(" | "),
            right: present(subtitle_right).map(str::to_string),
        }
    }
}

fn ellipsized_px(text: &str, width: u32, size: f32, bold: bool) -> String {
    if text::text_width_px(text, size, bold) <= width {
        return text.to_string();
    }
    let mut chars: Vec<char> = text.chars().collect();
    while !chars.is_empty() {
        chars.pop();
        let candidate: String = chars.iter().collect::<String>().trim_end().to_string() + "...";
        if text::text_width_px(&candidate, size, bold) <= width {
            return candidate;
        }
    }
    String::new()
}

fn draw_on_baseline(
    img: &mut RgbaImage,
    text_value: &str,
    x: i32,
    baseline: f32,
    color: Rgba,
    size: f32,
    bold: bool,
) {
    let top = (baseline - text::ascent_px(size, bold)).round() as i32;
    text::draw_text_px(img, text_value, x, top, color, size, bold);
}

fn draw_right_on_baseline(
    img: &mut RgbaImage,
    text_value: &str,
    right: i32,
    baseline: f32,
    color: Rgba,
    size: f32,
    bold: bool,
) {
    let width = text::text_width_px(text_value, size, bold) as i32;
    draw_on_baseline(img, text_value, right - width, baseline, color, size, bold);
}

/// The title and metadata inks of the active theme's map chrome, for a
/// frame drawn outside the map renderer (a section) that carries the same
/// header.
pub fn header_inks() -> (Rgba, Rgba) {
    let presentation = crate::presentation::RenderPresentation::for_mode_from_env(
        crate::presentation::ProductVisualMode::FilledMeteorology,
    );
    (presentation.chrome.title_color, presentation.chrome.subtitle_color)
}

/// A label strip's text (a sheet member's or a pair leg's name), semibold
/// at `size` px, left-aligned in the strip at `(x, y)` of height `h`.
pub fn draw_strip_label(img: &mut RgbaImage, label: &str, x: u32, y: u32, h: u32, color: Rgba, size: f32) {
    let baseline = y as f32 + h as f32 * 0.72;
    draw_on_baseline(img, label, x as i32, baseline, color, size, true);
}

/// A strip caption's facts on lines no wider than its map: packed in order
/// at " | "; a fact wider than a line (a long source line) starts a line of
/// its own and breaks at its " · " separators, then at its spaces.
pub fn strip_fact_lines(facts: &[String], width: u32, size: f32) -> Vec<String> {
    let mut cut = false;
    let mut lines = Vec::new();
    let mut waiting: Vec<&str> = Vec::new();
    for fact in facts.iter().map(|fact| fact.trim()).filter(|fact| !fact.is_empty()) {
        if text::text_width_px(fact, size, false) <= width {
            waiting.push(fact);
            continue;
        }
        lines.extend(pack_tokens(&std::mem::take(&mut waiting), " | ", width, size, false, &mut cut));
        let parts: Vec<&str> = fact.split(" · ").collect();
        lines.extend(pack_tokens(&parts, " · ", width, size, false, &mut cut));
    }
    lines.extend(pack_tokens(&waiting, " | ", width, size, false, &mut cut));
    lines
}

/// One strip map's text rows, inside `row` (which ends where the map
/// starts): the name, then its facts on the rows the plan gave them
/// ([`crate::layout_plan::LayoutTable::plan_strip_for`]).
pub fn draw_strip_caption(
    img: &mut RgbaImage,
    strip: &crate::layout_plan::StripPlan,
    row: crate::layout_plan::PlanRect,
    caption: &crate::StripCaption,
    name_color: Rgba,
    fact_color: Rgba,
) {
    let name = ellipsized_px(caption.name.trim(), row.w, strip.name_px, true);
    draw_strip_label(img, &name, row.x, row.y, strip.name_row_h, name_color, strip.name_px);
    let lines = strip_fact_lines(&caption.facts, row.w, strip.fact_px);
    for (index, line) in lines.iter().take(strip.fact_rows as usize).enumerate() {
        let baseline = (row.y + strip.name_row_h) as f32 + strip.fact_row_h as f32 * (index as f32 + 0.66);
        draw_on_baseline(img, line, row.x as i32, baseline, fact_color, strip.fact_px, false);
    }
}

/// A panel label on lines no wider than `width`, wrapped at its spaces; `None` when one of its words is wider.
pub(crate) fn label_lines(label: &str, width: u32, size: f32) -> Option<Vec<String>> {
    let words: Vec<&str> = label.split(' ').filter(|word| !word.is_empty()).collect();
    let mut cut = false;
    let lines = pack_tokens(&words, " ", width, size, true, &mut cut);
    (!cut).then_some(lines)
}

/// Draw the planned header.  Returns true when any text had to be cut
/// (the layout law says it never should; the caller reports it).
pub fn draw_plan_header(
    img: &mut RgbaImage,
    plan: &CanvasPlan,
    header: &PlanHeaderText,
    title_color: Rgba,
    meta_color: Rgba,
) -> bool {
    if plan.header.h == 0 || plan.header_rows == 0 {
        return false;
    }
    let left = plan.header.x as i32;
    let right = plan.header.right() as i32;
    let width = plan.header.w;
    let gap = (24.0 * plan.scale).round() as u32;
    let title_baseline = plan.pad_top as f32 + plan.title_row_h as f32 * 0.72;
    let row_baseline = |row: u32| {
        plan.pad_top as f32
            + plan.title_row_h as f32
            + plan.meta_row_h as f32 * (row as f32 - 1.0)
            + plan.meta_row_h as f32 * 0.70
    };
    let mut cut = false;

    // Row 1: the title, and the valid time beside it when there is room.
    let when = header.when.as_deref();
    let when_w = when.map(|when| text::text_width_px(when, plan.meta_px, true)).unwrap_or(0);
    let mut when_on_title_row = plan.header_rows == 2 && when.is_some();
    let title_room = |beside: bool| if beside { width.saturating_sub(when_w + gap) } else { width };
    let fits = |size: f32, room: u32| text::text_width_px(&header.title, size, true) <= room;
    let mut title_size = plan.title_px;
    if !fits(title_size, title_room(when_on_title_row)) {
        if fits(plan.title_min_px, title_room(when_on_title_row)) {
            title_size = plan.title_min_px;
        } else if when_on_title_row && fits(plan.title_px, width) {
            when_on_title_row = false;
        } else if when_on_title_row && fits(plan.title_min_px, width) {
            when_on_title_row = false;
            title_size = plan.title_min_px;
        } else {
            title_size = plan.title_min_px;
            when_on_title_row = false;
        }
    }
    let title = ellipsized_px(&header.title, title_room(when_on_title_row), title_size, true);
    cut |= title != header.title;
    draw_on_baseline(img, &title, left, title_baseline, title_color, title_size, true);
    if when_on_title_row {
        if let Some(when) = when {
            draw_right_on_baseline(img, when, right, title_baseline, title_color, plan.meta_px, true);
        }
    }

    // The metadata rows.  A valid time that did not fit on the title row
    // opens the next row; on a three-row header it has that row to itself.
    let right_label = header.right.as_deref();
    let right_w = right_label
        .map(|label| text::text_width_px(label, plan.meta_px, false))
        .unwrap_or(0);
    // THE BREAKAGE THIS CLOSES (3.0.16 fold check, 15 Dec 2026): a map with no valid time of its own in the header
    // (hub-height) has the source line alone on its row, where nothing measured it: on a 132 x 300 domain
    // "WOOF 3.0.16 · Init ERA5 ..." started off the canvas, at "3.0.16". Counted as a cut, it is wrapped.
    cut |= right_w > width;
    let meta_rows: Vec<(Option<&str>, String)> = if plan.header_rows >= 3 {
        vec![
            (when.filter(|_| !when_on_title_row), String::new()),
            (None, header.meta.clone()),
        ]
    } else {
        vec![(when.filter(|_| !when_on_title_row), header.meta.clone())]
    };
    for (index, (bold_part, regular_part)) in meta_rows.iter().enumerate() {
        let baseline = row_baseline(index as u32 + 1);
        let reserve = if index == 0 && right_w > 0 { right_w + gap } else { 0 };
        let room = width.saturating_sub(reserve);
        let mut x = left;
        let mut used = 0u32;
        if let Some(bold_part) = bold_part {
            let fitted = ellipsized_px(bold_part, room, plan.meta_px, true);
            cut |= fitted != *bold_part;
            draw_on_baseline(img, &fitted, x, baseline, title_color, plan.meta_px, true);
            used = text::text_width_px(&fitted, plan.meta_px, true) + gap / 2;
            x += used as i32;
        }
        if !regular_part.is_empty() {
            let fitted = ellipsized_px(regular_part, room.saturating_sub(used), plan.meta_px, false);
            cut |= fitted != *regular_part;
            draw_on_baseline(img, &fitted, x, baseline, meta_color, plan.meta_px, false);
        }
        if index == 0 {
            if let Some(label) = right_label {
                draw_right_on_baseline(img, label, right, baseline, meta_color, plan.meta_px, false);
            }
        }
    }
    cut
}

/// A header laid out on as many rows as its words need (`wrapped_plan_header`): the title's lines, then the metadata
/// rows, each its bold part (the valid time), its regular part (init, domain, model, grid spacing...) and its
/// right-aligned part (the source line, or a run of its " · " segments).
#[derive(Debug, Clone, PartialEq)]
pub struct WrappedPlanHeader {
    pub title_px: f32,
    pub title_lines: Vec<String>,
    pub meta_lines: Vec<(String, String, String)>,
    /// True when a single word was wider than the whole header and had to be shortened.
    pub cut: bool,
}

/// Whether the planned header as drawn on its own rows (draw_plan_header) cuts any of its text.
pub fn plan_header_cuts(plan: &CanvasPlan, header: &PlanHeaderText) -> bool {
    let ink = Rgba::with_alpha(0, 0, 0, 255);
    draw_plan_header(&mut RgbaImage::new(1, 1), plan, header, ink, ink)
}

/// `tokens` packed in order onto lines at most `width` pixels wide, joined by `sep`; a token wider than a line is
/// split at its spaces, and a word wider than a line is shortened (said in the flag).
fn pack_tokens(tokens: &[&str], sep: &str, width: u32, size: f32, bold: bool, cut: &mut bool) -> Vec<String> {
    let fits = |text: &str| text::text_width_px(text, size, bold) <= width;
    let mut lines: Vec<String> = Vec::new();
    let mut line = String::new();
    for token in tokens {
        let trial = if line.is_empty() { token.to_string() } else { format!("{line}{sep}{token}") };
        if fits(&trial) {
            line = trial;
            continue;
        }
        if !line.is_empty() {
            lines.push(std::mem::take(&mut line));
        }
        if fits(token) {
            line = token.to_string();
            continue;
        }
        let words: Vec<&str> = token.split(' ').filter(|word| !word.is_empty()).collect();
        for word in words {
            let trial = if line.is_empty() { word.to_string() } else { format!("{line} {word}") };
            if fits(&trial) {
                line = trial;
            } else {
                if !line.is_empty() {
                    lines.push(std::mem::take(&mut line));
                }
                if fits(word) {
                    line = word.to_string();
                } else {
                    *cut = true;
                    lines.push(ellipsized_px(word, width, size, bold));
                }
            }
        }
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

/// The planned header on as many rows as it needs, every word drawn at the plan's own sizes: the title on one line, else
/// wrapped at its spaces; then the valid time and the metadata, packed at their " | "
/// separators; then the source line right-aligned on the last metadata row when it fits beside it, else on rows of its
/// own, wrapped at its " · " separators. Used where the header on its planned rows would cut a word
/// (plan_header_cuts); a header that fits is drawn as it always was.
/// THE BREAKAGE THIS PREVENTS (12 Dec 2026): on a tall auto-layout map the planned header cut the valid time to "Valid
/// 12/12..." beside a long licence credit, or ran the start of the source line off the canvas ("nit HRDPS ..."); the
/// header must never cut the model's name, the grid spacing, the valid time or the licence credit.
pub fn wrapped_plan_header(plan: &CanvasPlan, header: &PlanHeaderText) -> WrappedPlanHeader {
    let width = plan.header.w.max(1);
    let gap = (24.0 * plan.scale).round() as u32;
    let mut cut = false;
    let title = header.title.trim();
    let (title_px, title_lines) = if title.is_empty() {
        (plan.title_px, Vec::new())
    } else if text::text_width_px(title, plan.title_px, true) <= width {
        (plan.title_px, vec![title.to_string()])
    } else {
        // Wrapped at its " | " pieces first, and at the spaces of a piece only when that piece is wider than a line, so
        // a piece a line holds ("Valid 12/18 18Z", "80 m above ground") is never split. A title with no " | " is one
        // piece, wrapped at its spaces as before.
        // THE BREAKAGE THIS CLOSES (3.0.18 header lane, 17 Dec 2026): on a 480 px wide hub-height map the title
        // "Wind shear exponent ... | 80 m-100 m above ground | Valid 12/18 18Z | F000" was wrapped at its spaces
        // alone, and the valid time broke across two lines as "Valid 12/18" / "18Z | F000".
        let pieces: Vec<&str> = title.split(" | ").map(str::trim).filter(|piece| !piece.is_empty()).collect();
        (plan.title_px, pack_tokens(&pieces, " | ", width, plan.title_px, true, &mut cut))
    };
    let size = plan.meta_px;
    let bold_w = |text: &str| text::text_width_px(text, size, true);
    let regular_w = |text: &str| text::text_width_px(text, size, false);
    let line_w = |bold: &str, regular: &str| match (bold.is_empty(), regular.is_empty()) {
        (true, _) => regular_w(regular),
        (false, true) => bold_w(bold),
        (false, false) => bold_w(bold) + gap / 2 + regular_w(regular),
    };
    let mut meta_lines: Vec<(String, String, String)> = Vec::new();
    let mut bold = header.when.as_deref().map(str::trim).unwrap_or("").to_string();
    if !bold.is_empty() && bold_w(&bold) > width {
        let parts: Vec<&str> = bold.split(" | ").collect();
        let mut lines = pack_tokens(&parts, " | ", width, size, true, &mut cut);
        bold = lines.pop().unwrap_or_default();
        meta_lines.extend(lines.into_iter().map(|line| (line, String::new(), String::new())));
    }
    let mut regular = String::new();
    for token in header.meta.split(" | ").map(str::trim).filter(|token| !token.is_empty()) {
        let trial = if regular.is_empty() { token.to_string() } else { format!("{regular} | {token}") };
        if line_w(&bold, &trial) <= width {
            regular = trial;
            continue;
        }
        if !bold.is_empty() || !regular.is_empty() {
            meta_lines.push((std::mem::take(&mut bold), std::mem::take(&mut regular), String::new()));
        }
        let mut lines = pack_tokens(&[token], " | ", width, size, false, &mut cut);
        regular = lines.pop().unwrap_or_default();
        meta_lines.extend(lines.into_iter().map(|line| (String::new(), line, String::new())));
    }
    if !bold.is_empty() || !regular.is_empty() {
        meta_lines.push((bold, regular, String::new()));
    }
    if let Some(right) = header.right.as_deref().map(str::trim).filter(|text| !text.is_empty()) {
        let beside = meta_lines
            .last()
            .is_some_and(|(bold, regular, _)| line_w(bold, regular) + gap + regular_w(right) <= width);
        if beside {
            if let Some(last) = meta_lines.last_mut() {
                last.2 = right.to_string();
            }
        } else {
            let parts: Vec<&str> = right.split(" · ").collect();
            for line in pack_tokens(&parts, " · ", width, size, false, &mut cut) {
                meta_lines.push((String::new(), String::new(), line));
            }
        }
    }
    WrappedPlanHeader { title_px, title_lines, meta_lines, cut }
}

/// The height of `wrapped` on `plan`'s rows: the plan's top and bottom pads, a title row per title line and a
/// metadata row per metadata line.
pub fn wrapped_header_height(plan: &CanvasPlan, wrapped: &WrappedPlanHeader) -> u32 {
    let planned_rows = plan.title_row_h + u32::from(plan.header_rows.saturating_sub(1)) * plan.meta_row_h;
    let pad_bottom = plan.header.h.saturating_sub(plan.pad_top + planned_rows);
    let title_lines = wrapped.title_lines.len().max(1) as u32;
    plan.pad_top + title_lines * plan.title_row_h + wrapped.meta_lines.len() as u32 * plan.meta_row_h + pad_bottom
}

/// Draw `wrapped` (wrapped_plan_header) in `plan`'s header band.
pub fn draw_wrapped_plan_header(
    img: &mut RgbaImage,
    plan: &CanvasPlan,
    wrapped: &WrappedPlanHeader,
    title_color: Rgba,
    meta_color: Rgba,
) {
    let left = plan.header.x as i32;
    let right = plan.header.right() as i32;
    let gap = (24.0 * plan.scale).round() as u32;
    for (index, line) in wrapped.title_lines.iter().enumerate() {
        let baseline = plan.pad_top as f32 + plan.title_row_h as f32 * (index as f32 + 0.72);
        draw_on_baseline(img, line, left, baseline, title_color, wrapped.title_px, true);
    }
    let meta_top = plan.pad_top as f32 + plan.title_row_h as f32 * wrapped.title_lines.len().max(1) as f32;
    for (index, (bold, regular, right_part)) in wrapped.meta_lines.iter().enumerate() {
        let baseline = meta_top + plan.meta_row_h as f32 * (index as f32 + 0.70);
        let mut x = left;
        if !bold.is_empty() {
            draw_on_baseline(img, bold, x, baseline, title_color, plan.meta_px, true);
            x += (text::text_width_px(bold, plan.meta_px, true) + gap / 2) as i32;
        }
        if !regular.is_empty() {
            draw_on_baseline(img, regular, x, baseline, meta_color, plan.meta_px, false);
        }
        if !right_part.is_empty() {
            draw_right_on_baseline(img, right_part, right, baseline, meta_color, plan.meta_px, false);
        }
    }
}

/// A tick label shortened to fit `span` pixels: thousands as `k`.
fn compact_label(label: &str, value: f64, span: u32, size: f32) -> String {
    if text::text_width_px(label, size, false) <= span || value.abs() < 1000.0 {
        return label.to_string();
    }
    let thousands = value / 1000.0;
    let compact = if (thousands - thousands.round()).abs() < 1e-9 {
        format!("{}k", thousands.round() as i64)
    } else {
        format!("{thousands:.1}k")
    };
    signed_label(&compact)
}

/// The labels of a bar's ticks: thousands as `k` where a label is wider than `span` ([`compact_label`]), and every number in
/// full on a bar where that would change one.
///
/// THE BREAKAGE THIS CLOSES (a typhoon's sea-level pressure, 24 Dec 2026): 1000, 1010, 1020, 1030 and 1040 hPa stood
/// under the bar as `1k`, `1.0k`, `1.0k`, `1.0k`, `1.0k`.
fn bar_labels(ticks: &[f64], texts: &[String], lo: f64, hi: f64, span: u32, size: f32) -> Vec<String> {
    let full: Vec<String> = texts.iter().map(|text| signed_label(text)).collect();
    let short: Vec<String> =
        full.iter().zip(ticks).map(|(label, value)| compact_label(label, *value, span, size)).collect();
    // One place of thousands holds whole hundreds.
    let changed = ticks.iter().zip(full.iter().zip(&short)).any(|(value, (full, short))| {
        (lo..=hi).contains(value) && full != short && (value / 100.0 - (value / 100.0).round()).abs() > 1e-6
    });
    if changed { full } else { short }
}

/// The colour bar for a planned canvas: the swatches, a tick mark on the
/// label side, and the labels, thinned so neighbours keep the table's
/// spacing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_plan_colorbar(
    img: &mut RgbaImage,
    plan: &CanvasPlan,
    bar: PlanRect,
    side: BarSide,
    cmap: &LeveledColormap,
    mode: LegendMode,
    presentation: ColorbarPresentation,
    ticks: &[f64],
    texts: &[String],
    lo: f64,
    hi: f64,
) {
    let (x, y, w, h) = colorbar::draw_pointed_ends(
        img, cmap, (bar.x, bar.y, bar.w, bar.h), side == BarSide::Right, presentation,
    );
    let bar = PlanRect { x, y, w, h };
    match side {
        BarSide::Right => colorbar::draw_vertical_colorbar(
            img, cmap, bar.x, bar.y, bar.w, bar.h, mode, presentation,
        ),
        BarSide::Bottom => {
            colorbar::draw_colorbar(img, cmap, bar.x, bar.y, bar.w, bar.h, mode, presentation)
        }
    }
    let range = hi - lo;
    if !(range > 0.0) || ticks.is_empty() {
        return;
    }
    let tick_color = if presentation.tick_color == Rgba::TRANSPARENT {
        presentation.frame_color
    } else {
        presentation.tick_color
    };
    let size = plan.tick_px;
    let line_h = text::line_height_px(size, false) as i32;
    let tick_len = (4.0 * plan.scale).round().max(2.0) as u32;
    let min_spacing = (plan.tick_spacing_px as f64 * 0.6).max(line_h as f64 + 4.0);
    let mut last: Option<f64> = None;
    let mut last_right = i32::MIN / 4;
    // An end label may stand a little past its bar, never against the canvas edge.
    let overhang = if plan.header.x >= 8 { 8 } else { plan.header.x.saturating_sub(2) as i32 };
    let labels = bar_labels(ticks, texts, lo, hi, plan.bar_label_span, size);
    for (value, label) in ticks.iter().zip(labels.iter()) {
        let frac = (value - lo) / range;
        if !frac.is_finite() || !(-1e-9..=1.0 + 1e-9).contains(&frac) {
            continue;
        }
        let frac = crate::render::legend_tick_position(cmap, *value, lo, range).clamp(0.0, 1.0);
        let label_w = text::text_width_px(label, size, false) as i32;
        match side {
            BarSide::Right => {
                let y = bar.y as f64 + (1.0 - frac) * (bar.h.saturating_sub(1)) as f64;
                let py = y.round() as u32;
                for dx in 0..tick_len {
                    put(img, bar.right() + dx, py, tick_color);
                }
                if last.is_some_and(|previous| (previous - y).abs() < min_spacing) {
                    continue;
                }
                last = Some(y);
                let top = (y.round() as i32 - line_h / 2)
                    .clamp(0, img.height() as i32 - line_h);
                text::draw_text_px(
                    img,
                    label,
                    (bar.right() + plan.bar_tick_gap) as i32,
                    top,
                    presentation.label_color,
                    size,
                    false,
                );
            }
            BarSide::Bottom => {
                let x = bar.x as f64 + frac * (bar.w.saturating_sub(1)) as f64;
                let px = x.round() as u32;
                for dy in 0..tick_len {
                    put(img, px, bar.bottom() + dy, tick_color);
                }
                let left = (x.round() as i32 - label_w / 2)
                    .clamp(bar.x as i32 - overhang, bar.right() as i32 + overhang - label_w)
                    .clamp(0, img.width() as i32 - label_w);
                let spaced = last.is_none_or(|previous| (x - previous) >= min_spacing);
                if !spaced || left < last_right + (8.0 * plan.scale) as i32 {
                    continue;
                }
                last = Some(x);
                last_right = left + label_w;
                text::draw_text_px(
                    img,
                    label,
                    left,
                    (bar.bottom() + plan.bar_tick_gap) as i32,
                    presentation.label_color,
                    size,
                    false,
                );
            }
        }
    }
    draw_band_names(img, plan, bar, side, cmap, presentation, texts);
}

/// The names of a bar's bands between its edge labels: every name, or none when one does not fit.
///
/// Beside a bar a name may take two lines and shrink to ten pixels, and it keeps clear of the edge labels above and
/// below it. Under a bar it stands on the edge labels' own row, between the two labels of its band.
fn draw_band_names(
    img: &mut RgbaImage, plan: &CanvasPlan, bar: PlanRect, side: BarSide, cmap: &LeveledColormap,
    presentation: ColorbarPresentation, edges: &[String],
) {
    let bands = cmap.band_names.len();
    if bands == 0 {
        return;
    }
    let widest_edge = edges.iter().map(|label| text::text_width_px(label, plan.tick_px, false)).max().unwrap_or(0);
    let edge_h = text::line_height_px(plan.tick_px, false);
    let mut size = plan.tick_px;
    let placed = loop {
        let line_h = text::line_height_px(size, false);
        let fit: Option<Vec<Vec<String>>> = match side {
            BarSide::Right => {
                let room = img.width().saturating_sub(bar.right() + plan.bar_tick_gap + 4);
                let height = (bar.h / bands as u32).saturating_sub(edge_h + 4);
                cmap.band_names.iter().map(|name| {
                    let whole = text::text_width_px(name, size, false) <= room;
                    let lines: Vec<String> = if whole { vec![name.clone()] }
                        else { name.split_whitespace().map(str::to_owned).collect() };
                    (lines.len() as u32 * line_h <= height
                        && lines.iter().all(|line| text::text_width_px(line, size, false) <= room)).then_some(lines)
                }).collect()
            }
            BarSide::Bottom => {
                let room = (bar.w / bands as u32).saturating_sub(widest_edge + (8.0 * plan.scale) as u32);
                cmap.band_names.iter()
                    .map(|name| (text::text_width_px(name, size, false) <= room).then(|| vec![name.clone()])).collect()
            }
        };
        match fit {
            Some(lines) => break lines,
            None if size > 10.0 => size = (size - 1.0).max(10.0),
            None => return,
        }
    };
    let line_h = text::line_height_px(size, false) as i32;
    for (band, lines) in placed.iter().enumerate() {
        let centre = (band as f64 + 0.5) / bands as f64;
        for (row, line) in lines.iter().enumerate() {
            let (x, y) = match side {
                BarSide::Right => {
                    let middle = bar.y as f64 + (1.0 - centre) * bar.h as f64;
                    let top = middle.round() as i32 - line_h * lines.len() as i32 / 2 + line_h * row as i32;
                    ((bar.right() + plan.bar_tick_gap) as i32, top)
                }
                BarSide::Bottom => {
                    let middle = bar.x as f64 + centre * bar.w as f64;
                    let width = text::text_width_px(line, size, false) as i32;
                    (middle.round() as i32 - width / 2,
                     (bar.bottom() + plan.bar_tick_gap) as i32 + (edge_h as i32 - line_h) / 2)
                }
            };
            text::draw_text_px(img, line, x, y, presentation.label_color, size, false);
        }
    }
}

fn put(img: &mut RgbaImage, x: u32, y: u32, color: Rgba) {
    if x < img.width() && y < img.height() {
        img.put_pixel(x, y, color.to_image_rgba());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_units_table_parses_and_every_display_string_is_drawable() {
        let table = units_table();
        assert!(table.len() > 10);
        for (raw, display) in table {
            assert!(
                text::chrome_font_covers(display),
                "{raw} -> {display:?} has a glyph the chrome font cannot draw"
            );
        }
        assert_eq!(display_units("degF"), "°F");
        assert_eq!(display_units("not-a-unit"), "not-a-unit");
    }

    #[test]
    fn a_negative_tick_uses_the_minus_sign_and_zero_is_never_signed() {
        assert_eq!(signed_label("-20"), "\u{2212}20");
        assert_eq!(signed_label("20"), "20");
        let labels = text::format_tick_labels(&[-0.2 + 0.2, 0.2]);
        assert_eq!(signed_label(&labels[0]), "0");
    }

    #[test]
    fn the_header_moves_the_domain_to_metadata_and_puts_units_in_the_title() {
        let header = PlanHeaderText::compose(
            Some("2m AGL Temperature (d01 3 km)"),
            Some("degF"),
            Some("Init 05/26 15Z | F002 | Valid 05/26 17Z | WRF | Δx 3 km"),
            None,
            Some("source: ArWen"),
        );
        assert_eq!(header.title, "2m AGL Temperature (°F)");
        assert_eq!(header.when.as_deref(), Some("Valid 05/26 17Z | F002"));
        assert_eq!(header.meta, "Init 05/26 15Z | d01 3 km | WRF");
        assert_eq!(header.right.as_deref(), Some("source: ArWen"));
    }

    /// A source line alone on its row (a hub-height map has no valid time beside it) and wider than the row is a cut
    /// header, so the map gets the rows it needs; one that fits is drawn as it was.
    #[test]
    fn a_source_line_alone_on_its_row_is_wrapped_when_it_is_wider_than_the_row() {
        let plan = crate::LayoutTable::builtin().plan_map(0.44, crate::SizeClass::Standard, 1.0);
        let source = "WOOF 3.0.16 · Init ERA5 2024-07-15 18Z · Contains modified Copernicus C3S information 2025";
        let header = |right: &str| PlanHeaderText {
            title: "Hub wind speed (m/s)".into(),
            when: None,
            meta: "Init 07/15 20Z | F003 | WOOF".into(),
            right: Some(right.into()),
        };
        assert!(text::text_width_px(source, plan.meta_px, false) > plan.header.w);
        assert!(plan_header_cuts(&plan, &header(source)));
        let wrapped = wrapped_plan_header(&plan, &header(source));
        assert!(!wrapped.cut);
        let drawn: Vec<&str> = wrapped.meta_lines.iter().map(|line| line.2.as_str()).filter(|line| !line.is_empty()).collect();
        assert_eq!(drawn.join(" · "), source);
        assert!(!plan_header_cuts(&plan, &header("source: WOOF 3.0.16")));
    }

    #[test]
    fn a_title_that_names_its_units_in_the_lanes_spelling_names_them_once_in_the_display_spelling() {
        // The ensemble lane's titles (14 Dec 2026: "(degF) (°F)" and "(m2 s-2) (m²/s²)").
        for (title, raw, want) in [
            ("Ensemble mean 2 m temperature (degF)", "degF", "Ensemble mean 2 m temperature (°F)"),
            ("Ensemble max 2-5 km updraft helicity (m2 s-2)", "m2 s-2", "Ensemble max 2-5 km updraft helicity (m²/s²)"),
            ("Ensemble mean 10 m wind speed (kt)", "kt", "Ensemble mean 10 m wind speed (kt)"),
            ("Ensemble max 24 h total precipitation (since 12/12 00Z) (in)", "in",
             "Ensemble max 24 h total precipitation (since 12/12 00Z) (in)"),
            ("Ensemble mean 2 m temperature (°F)", "degF", "Ensemble mean 2 m temperature (°F)"),
            // A lane that leaves the units to the header (the control maps) gets them appended, as before.
            ("2m AGL Temperature", "degF", "2m AGL Temperature (°F)"),
            ("Updraft Helicity 2-5 km", "m2/s2", "Updraft Helicity 2-5 km (m²/s²)"),
        ] {
            let header = PlanHeaderText::compose(Some(title), Some(raw), Some("Valid Mon 14 Dec 18Z"), None, None);
            assert_eq!(header.title, want, "{title} with units {raw}");
            assert_eq!(header.title.matches('(').count(), want.matches('(').count(), "{}", header.title);
        }
        assert_eq!(title_with_units(String::new(), "degF"), "");
        assert_eq!(title_with_units("Orography".into(), ""), "Orography");
        // An unstructured mesh's field names its units in square brackets.
        assert_eq!(title_with_units("ter [1e3 m]".into(), "1e3 m"), "ter (1e3 m)");
    }

    #[test]
    fn a_header_without_a_valid_time_keeps_every_token() {
        let header = PlanHeaderText::compose(Some("Orography"), None, Some("F000 | WRF"), None, None);
        assert_eq!(header.title, "Orography");
        assert_eq!(header.when, None);
        assert_eq!(header.meta, "F000 | WRF");
    }

    #[test]
    fn digits_are_set_in_one_width_so_a_lead_time_does_not_shift() {
        let a = text::text_width_px("F009 | Valid 05/26 17Z", 15.0, true);
        let b = text::text_width_px("F010 | Valid 05/26 18Z", 15.0, true);
        let c = text::text_width_px("F111 | Valid 11/11 11Z", 15.0, true);
        assert_eq!(a, b);
        assert_eq!(b, c);
    }

    #[test]
    fn a_large_tick_label_is_compacted_to_fit_its_gutter() {
        assert_eq!(compact_label("12000", 12000.0, 20, 14.0), "12k");
        assert_eq!(compact_label("1500", 1500.0, 20, 14.0), "1.5k");
        assert_eq!(compact_label("120", 120.0, 20, 14.0), "120");
    }

    #[test]
    fn no_number_on_a_bar_is_changed_by_shortening_it() {
        let labels = |ticks: &[f64]| {
            let texts: Vec<String> = ticks.iter().map(|value| text::format_tick(*value)).collect();
            bar_labels(ticks, &texts, ticks[0], ticks[ticks.len() - 1], 20, 14.0)
        };
        assert_eq!(labels(&[980.0, 990.0, 1000.0, 1010.0, 1020.0]), ["980", "990", "1000", "1010", "1020"]);
        assert_eq!(labels(&[1000.0, 1250.0, 1500.0]), ["1000", "1250", "1500"]);
        // Shortened without a loss: as before.
        assert_eq!(labels(&[4800.0, 5000.0, 5200.0]), ["4.8k", "5k", "5.2k"]);
        assert_eq!(labels(&[0.0, 500.0, 12000.0]), ["0", "500", "12k"]);
    }
}

#[cfg(test)]
mod band_name_tests {
    use super::*;
    use crate::colormap::{ColormapBuildOptions, Extend, LegendControls};
    use crate::layout_plan::{LayoutTable, SizeClass};

    fn drawn(aspect: f64, names: &[&str]) -> (RgbaImage, BarSide) {
        let levels = [0.0, 82.7, 86.1, 89.2, 93.0, 96.0, 101.0];
        let palette: Vec<Rgba> = (0..6u8).map(|band| Rgba::new(40 * band, 90, 250 - 40 * band)).collect();
        let mut cmap = LeveledColormap::from_palette_with_options(&palette, &levels, Extend::Both, None,
            ColormapBuildOptions {
                legend: LegendControls { mode: LegendMode::Thresholds, ..LegendControls::default() },
                ..ColormapBuildOptions::default()
            });
        cmap.band_names = names.iter().map(|name| (*name).to_owned()).collect();
        let plan = LayoutTable::builtin().plan_map(aspect, SizeClass::Standard, 1.0);
        let mut img = RgbaImage::new(plan.canvas_w, plan.canvas_h);
        draw_plan_colorbar(&mut img, &plan, plan.bar.unwrap(), plan.bar_side, &cmap, LegendMode::Thresholds,
            crate::presentation::RenderPresentation::for_mode(
                crate::presentation::ProductVisualMode::FilledMeteorology).colorbar, &levels,
            &text::format_tick_labels(&levels), 0.0, 101.0);
        (img, plan.bar_side)
    }

    /// Every name or none: half a list of class names would put a name beside the wrong end of the scale.
    #[test]
    fn class_names_are_drawn_all_together_or_not_at_all() {
        let classes = ["low", "moderate", "high", "very high", "extreme", "very extreme"];
        let long = ["low", "moderate", "high", "very high", "extreme",
            "a-class-name-far-longer-than-any-band-of-any-colour-bar-has-room-for-in-this-picture"];
        let mut sides = [false, false];
        for aspect in [0.5, 1.0, 1.8, 2.6] {
            let (bare, side) = drawn(aspect, &[]);
            let (named, _) = drawn(aspect, &classes);
            let (refused, _) = drawn(aspect, &long);
            assert!(bare.as_raw() == refused.as_raw(), "{aspect}: part of a list was drawn");
            if side == BarSide::Bottom {
                assert!(bare.as_raw() != named.as_raw(), "{aspect}: the six class names fit under this bar");
            }
            sides[usize::from(side == BarSide::Bottom)] = true;
        }
        assert_eq!(sides, [true, true], "both sides of the bar were tried");
    }
}

#[cfg(test)]
mod wrapped_header_tests {
    use super::*;
    use crate::layout_plan::{LayoutTable, SizeClass};

    #[test]
    fn a_wrapped_header_keeps_every_word_inside_its_width() {
        let header = PlanHeaderText::compose(
            Some("Composite Reflectivity / UH (Core zoom 3-4.7 km) incl. parameterised convection"),
            Some("dBZ"),
            Some("Init 12/12 06Z | F006 | Valid 12/12 12Z | hex | render grid 3.07 km"),
            None,
            Some("Init ICON 2026-12-12 06Z · Deutscher Wetterdienst, modified"),
        );
        for aspect in [0.4, 0.2, 3.0] {
            let plan = LayoutTable::builtin().plan_map(aspect, SizeClass::Standard, 1.0);
            let wrapped = wrapped_plan_header(&plan, &header);
            assert!(!wrapped.cut, "{aspect}: {wrapped:?}");
            for line in &wrapped.title_lines {
                assert!(text::text_width_px(line, wrapped.title_px, true) <= plan.header.w, "{line}");
            }
            let mut words: Vec<String> = wrapped.title_lines.clone();
            for (bold, regular, right) in &wrapped.meta_lines {
                let mut width = 0;
                if !bold.is_empty() {
                    width += text::text_width_px(bold, plan.meta_px, true);
                }
                if !regular.is_empty() {
                    width += text::text_width_px(regular, plan.meta_px, false);
                }
                assert!(width <= plan.header.w, "{aspect}: {bold} {regular}");
                if !right.is_empty() {
                    assert!(text::text_width_px(right, plan.meta_px, false) <= plan.header.w, "{right}");
                }
                words.extend([bold.clone(), regular.clone(), right.clone()]);
            }
            let all = words.join(" ");
            for word in ["parameterised", "convection", "Valid 12/12 12Z", "hex", "3.07 km", "Deutscher", "modified"] {
                assert!(all.contains(word), "{aspect}: {word} missing from {all}");
            }
            assert!(wrapped_header_height(&plan, &wrapped) >= plan.header.h || !plan_header_cuts(&plan, &header));
        }
    }

    #[test]
    fn a_wrapped_title_keeps_each_piece_a_line_holds_on_one_line() {
        // A hub-height title carries its height, valid time and lead as " | " pieces. On a narrow map each piece a
        // line holds stays whole on one line; only a piece wider than a line is wrapped at its spaces. 3.0.17 broke
        // "Valid 12/18 18Z" across two lines on a 480 px wide map (aspect 140 / 480).
        let title = "Wind shear exponent between adjacent requested heights (1) | 80 m-100 m above ground \
                     | Valid 12/18 18Z | F000";
        let header = PlanHeaderText::compose(
            Some(title),
            Some("1"),
            Some("Init 12/18 18Z | F000 | WOOF-NAM · log speed ratio / log AGL height ratio"),
            None,
            Some("Source label · Init GFS 2026-12-17 18Z"),
        );
        assert_eq!(header.title, title);
        let mut narrow = 0;
        for aspect in [140.0 / 480.0, 0.2, 0.4, 0.6] {
            let plan = LayoutTable::builtin().plan_map(aspect, SizeClass::Standard, 1.0);
            let wrapped = wrapped_plan_header(&plan, &header);
            if wrapped.title_lines.len() < 2 {
                continue;
            }
            narrow += 1;
            assert!(!wrapped.cut, "{aspect}: {wrapped:?}");
            for piece in title.split(" | ") {
                if text::text_width_px(piece, wrapped.title_px, true) <= plan.header.w {
                    assert!(
                        wrapped.title_lines.iter().any(|line| line.contains(piece)),
                        "{aspect}: {piece:?} is split across {:?}",
                        wrapped.title_lines
                    );
                }
            }
            for line in &wrapped.title_lines {
                assert!(text::text_width_px(line, wrapped.title_px, true) <= plan.header.w, "{aspect}: {line}");
                assert!(!line.starts_with('|') && !line.ends_with('|'), "{aspect}: {line:?}");
            }
        }
        assert!(narrow > 0, "no aspect wrapped the title");
        // A title with no " | " wraps at its spaces exactly as before.
        let plain = PlanHeaderText::compose(
            Some("Composite Reflectivity / UH (Core zoom 3-4.7 km) incl. parameterised convection"),
            Some("dBZ"),
            None,
            None,
            None,
        );
        let plan = LayoutTable::builtin().plan_map(0.2, SizeClass::Standard, 1.0);
        let wrapped = wrapped_plan_header(&plan, &plain);
        let words: Vec<&str> = plain.title.split(' ').collect();
        let mut cut = false;
        assert_eq!(wrapped.title_lines, pack_tokens(&words, " ", plan.header.w.max(1), plan.title_px, true, &mut cut));
    }

    #[test]
    fn a_rate_names_its_units_in_the_display_spelling() {
        assert_eq!(display_units("mm h-1"), "mm/h");
        // The fixed face (a postage stamp's colour bar) draws the display spellings too.
        for (raw, display) in [("degF", "°F"), ("m2 s-2", "m²/s²"), ("mm h-1", "mm/h"), ("m s-1", "m/s"), ("kt", "kt")] {
            assert_eq!(fixed_display_units(raw), display);
        }
        let header = PlanHeaderText::compose(Some("Ensemble max freezing rain rate (mm h-1)"), Some("mm h-1"), None, None, None);
        assert_eq!(header.title, "Ensemble max freezing rain rate (mm/h)");
    }

    #[test]
    fn a_header_its_rows_hold_is_not_wrapped() {
        let header = PlanHeaderText::compose(
            Some("2m AGL Temperature (d01 3 km)"),
            Some("degF"),
            Some("Init 05/26 15Z | F002 | Valid 05/26 17Z | WRF"),
            None,
            Some("source: ArWen"),
        );
        let plan = LayoutTable::builtin().plan_map(1.0, SizeClass::Standard, 1.0);
        assert!(!plan_header_cuts(&plan, &header));
    }
}
