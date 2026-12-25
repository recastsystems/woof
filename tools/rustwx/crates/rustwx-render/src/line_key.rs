//! A line key: the names of a map's line sets (an ensemble's members on a paintball or spaghetti map), each after a
//! short piece of its line, drawn in the legend column beside the map, where a colour bar goes, and never over the map.
//!
//! THE BREAKAGE THE PIECES OF LINE CLOSE (science check, 23 Dec 2026): a name stood alone, in its line's colour
//! darkened until small type reads on a light page. Darkened, the colours no longer told the members apart: 5 of 10
//! names, and 30 of 40, were nearer to another member's line than to their own.
//!
//! THE BREAKAGE THIS CLOSES (gpuwm 3.0.16, a 10-member HRRR ensemble, 14 Dec 2026): the
//! paintball key was drawn as map labels at grid points near the domain's north-east corner. Once the ensemble maps
//! showed the whole domain on the control map's canvas (968 x 796, map box 854 x 704 at (16, 76)), "Member 1" to
//! "Member 10" sat inside the frame, over the members' outlines, while the legend column beside the frame stood
//! empty.
//!
//! The key takes the slot a colour bar has: a column beside the map from its top (a planned canvas's right gutter,
//! or the fixed layout's vertical bar room), or rows under it (a wide map's bottom bar band). The map box is the one
//! a colour-bar map of the same canvas has, so a paintball's map and georef stay the control map's. Labels are set
//! as large as the slot holds them all, from the colour bar's tick size down to about seven tenths of it: each on one
//! line where that is large enough, else a long label wrapping at its spaces. A roster that still does not fit (about 45 members in a 700 px column) is set once
//! more with the words every label shares ("Member") as a heading and the rest ("1", "2", ...) in columns. A roster of
//! long names beyond that (the site's 16-member storm-scale roster, `gpuwm/data/roster-storm-scale-16.json`) is set
//! with each label's place number in front ("3 HRRR start, start and edges nudged ..."), so every member stays told
//! apart, and each name as whole as the column's height holds, wrapped, its last line cut; the render says so.
//!
//! THE BREAKAGE THE NUMBERS CLOSE (fold check of this key, 15 Dec 2026): with that roster's 16 names in the run's
//! 70 px column every label was cut to one line, so members 3, 4 and 16 all read "HRRR start, st..." and members 10
//! to 13 all read "HRRR start nu...", while half the column stood empty; drawn on the map before, each read whole.

use image::RgbaImage;

use crate::color::Rgba;

/// How a key's labels flow in their slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyFlow {
    /// Down a column beside the map, from its top.
    Column,
    /// Along rows under the map, from its left.
    Rows,
}

/// Where a key may draw, in canvas pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeySlot {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub flow: KeyFlow,
}

/// One line of text a key draws: its top-left corner and its box in canvas pixels. `entry` names the label it
/// belongs to; `None` is the shared heading of a compact key.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyLine {
    pub entry: Option<usize>,
    pub text: String,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// The piece of line drawn before a label, in canvas pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeySwatch {
    pub entry: usize,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// A key laid out in its slot, at one text size.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyLayout {
    pub size: f32,
    pub lines: Vec<KeyLine>,
    /// One for each label, before its first line.
    pub swatches: Vec<KeySwatch>,
    /// Every label is drawn whole, inside the slot. False only for a roster too long for the slot even in its
    /// compact form: each label keeps its place number and is cut to its room, and the render warns.
    pub whole: bool,
}

/// How the key's face measures text: the width of a line and the height of a row at a size.
pub struct KeyFace<'a> {
    pub width: &'a dyn Fn(&str, f32) -> u32,
    pub line_h: &'a dyn Fn(f32) -> u32,
}

/// The sizes tried, largest first: nine steps from `largest` down to `smallest`.
fn sizes(largest: f32, smallest: f32) -> Vec<f32> {
    let largest = largest.max(smallest);
    let steps = 8;
    (0..=steps).map(|k| largest - (largest - smallest) * k as f32 / steps as f32).collect()
}

/// The piece of line before a label in rows of `line_h`: its width and height.
fn swatch_size(line_h: u32) -> (u32, u32) {
    (((line_h as f32) * 0.8).round().max(8.0) as u32, ((line_h as f32) * 0.28).round().max(3.0) as u32)
}

/// The room a label's text leaves on its left for its piece of line.
fn indent(line_h: u32) -> u32 {
    swatch_size(line_h).0 + ((line_h as f32) * 0.25).round().max(3.0) as u32
}

/// Each label's piece of line, level with the middle of the label's first line of text.
fn swatches(lines: &[KeyLine]) -> Vec<KeySwatch> {
    let mut out: Vec<KeySwatch> = Vec::new();
    for line in lines {
        let Some(entry) = line.entry else { continue };
        if out.iter().any(|swatch| swatch.entry == entry) {
            continue;
        }
        let (w, h) = swatch_size(line.h);
        out.push(KeySwatch { entry, x: line.x.saturating_sub(indent(line.h)), y: line.y + line.h.saturating_sub(h) / 2, w, h });
    }
    out
}

/// `label` broken at its spaces into lines no wider than `room`; None when one word alone is wider.
fn wrap(label: &str, room: u32, size: f32, face: &KeyFace) -> Option<Vec<String>> {
    let label = label.trim();
    if (face.width)(label, size) <= room {
        return Some(vec![label.to_string()]);
    }
    let mut lines: Vec<String> = Vec::new();
    for word in label.split_whitespace() {
        if (face.width)(word, size) > room {
            return None;
        }
        match lines.last_mut() {
            Some(line) if (face.width)(&format!("{line} {word}"), size) <= room => {
                line.push(' ');
                line.push_str(word);
            }
            _ => lines.push(word.to_string()),
        }
    }
    Some(lines)
}

fn row_gap(line_h: u32) -> u32 {
    ((line_h as f32) * 0.35).round().max(1.0) as u32
}

fn column_gap(line_h: u32) -> u32 {
    ((line_h as f32) * 0.8).round().max(4.0) as u32
}

/// The whole labels down one column at `size`, or None when they do not all fit. `one_line`: no label is wrapped.
fn column(labels: &[&str], slot: KeySlot, size: f32, face: &KeyFace, one_line: bool) -> Option<Vec<KeyLine>> {
    let lh = (face.line_h)(size);
    let gap = row_gap(lh);
    let room = slot.w.checked_sub(indent(lh))?;
    let mut lines = Vec::new();
    let mut y = slot.y;
    for (entry, label) in labels.iter().enumerate() {
        let own = wrap(label, room, size, face)?;
        if one_line && own.len() > 1 {
            return None;
        }
        for text in own {
            let w = (face.width)(&text, size);
            lines.push(KeyLine { entry: Some(entry), text, x: slot.x + indent(lh), y, w, h: lh });
            y += lh;
        }
        y += gap;
    }
    (y.saturating_sub(gap) <= slot.y + slot.h).then_some(lines)
}

/// Items along rows at `size`, wrapping to a new row at the slot's right edge, or None when they do not all fit.
fn rows(items: &[(Option<usize>, String)], slot: KeySlot, size: f32, face: &KeyFace) -> Option<Vec<KeyLine>> {
    let lh = (face.line_h)(size);
    let (gap_x, gap_y) = (column_gap(lh), row_gap(lh));
    let mut lines = Vec::new();
    let (mut x, mut y) = (slot.x, slot.y);
    for (entry, text) in items {
        let w = (face.width)(text, size);
        // A shared heading names no line of its own.
        let before = entry.map_or(0, |_| indent(lh));
        if before + w > slot.w {
            return None;
        }
        if x > slot.x && x + before + w > slot.x + slot.w {
            x = slot.x;
            y += lh + gap_y;
        }
        lines.push(KeyLine { entry: *entry, text: text.clone(), x: x + before, y, w, h: lh });
        x += before + w + gap_x;
    }
    (y + lh <= slot.y + slot.h).then_some(lines)
}

/// The heading over a grid of items, the grid filled down each column then across, or None when it does not fit.
fn grid(heading: &str, items: &[(Option<usize>, String)], slot: KeySlot, size: f32, face: &KeyFace)
        -> Option<Vec<KeyLine>> {
    let lh = (face.line_h)(size);
    let gap = row_gap(lh);
    let mut lines = Vec::new();
    let mut top = slot.y;
    for text in wrap(heading, slot.w, size, face)? {
        let w = (face.width)(&text, size);
        lines.push(KeyLine { entry: None, text, x: slot.x, y: top, w, h: lh });
        top += lh;
    }
    top += gap;
    let before = indent(lh);
    let cell = before + items.iter().map(|(_, text)| (face.width)(text, size)).max().unwrap_or(0) + column_gap(lh);
    let columns = (((slot.w + column_gap(lh)) / cell.max(1)) as usize).max(1);
    let per_column = items.len().div_ceil(columns).max(1);
    if top + per_column as u32 * (lh + gap) - gap > slot.y + slot.h {
        return None;
    }
    for (k, (entry, text)) in items.iter().enumerate() {
        let (c, r) = (k / per_column, k % per_column);
        let w = (face.width)(text, size);
        if before + w > slot.w {
            return None;
        }
        lines.push(KeyLine { entry: *entry, text: text.clone(), x: slot.x + c as u32 * cell + before,
                             y: top + r as u32 * (lh + gap), w, h: lh });
    }
    Some(lines)
}

/// The words every label starts with, when every label has a word after them ("Member" of "Member 1".."Member 51").
fn shared_heading(labels: &[&str]) -> Option<(String, Vec<String>)> {
    let words: Vec<Vec<&str>> = labels.iter().map(|label| label.split_whitespace().collect()).collect();
    let shortest = words.iter().map(Vec::len).min()?;
    let mut shared = 0;
    while shared + 1 < shortest && words.iter().all(|w| w[shared] == words[0][shared]) {
        shared += 1;
    }
    (shared > 0).then(|| (words[0][..shared].join(" "), words.iter().map(|w| w[shared..].join(" ")).collect()))
}

/// `text` cut with an ellipsis to `room`.
fn cut(text: &str, room: u32, size: f32, face: &KeyFace) -> String {
    if (face.width)(text, size) <= room {
        return text.to_string();
    }
    let mut chars: Vec<char> = text.chars().collect();
    while !chars.is_empty() {
        chars.pop();
        let candidate = chars.iter().collect::<String>().trim_end().to_string() + "...";
        if (face.width)(&candidate, size) <= room {
            return candidate;
        }
    }
    String::new()
}

/// `label` with its place number in front ("3 HRRR start, ..."), unless its last word is that number already
/// ("Member 3").
fn numbered(k: usize, label: &str) -> String {
    let label = label.trim();
    let number = (k + 1).to_string();
    if label.split_whitespace().last() == Some(number.as_str()) {
        label.to_string()
    } else {
        format!("{number} {label}")
    }
}

/// `text` in lines no wider than `room`: broken at its spaces, after a hyphen or slash of a word too wide for a line,
/// and between letters only in a piece wider still.
fn wrap_breaking(text: &str, room: u32, size: f32, face: &KeyFace) -> Vec<String> {
    let fits = |piece: &str| (face.width)(piece, size) <= room;
    // The pieces, each with whether a space comes before it (the first piece of a word).
    let mut pieces: Vec<(bool, String)> = Vec::new();
    for word in text.split_whitespace() {
        let mut parts: Vec<String> = Vec::new();
        if fits(word) {
            parts.push(word.to_string());
        } else {
            let mut current = String::new();
            for ch in word.chars() {
                current.push(ch);
                if ch == '-' || ch == '/' {
                    parts.push(std::mem::take(&mut current));
                }
            }
            if !current.is_empty() {
                parts.push(current);
            }
            let mut fine = Vec::new();
            for part in parts {
                if fits(&part) {
                    fine.push(part);
                    continue;
                }
                let mut current = String::new();
                for ch in part.chars() {
                    let mut next = current.clone();
                    next.push(ch);
                    if !current.is_empty() && !fits(&next) {
                        fine.push(std::mem::replace(&mut current, ch.to_string()));
                    } else {
                        current = next;
                    }
                }
                if !current.is_empty() {
                    fine.push(current);
                }
            }
            parts = fine;
        }
        pieces.extend(parts.into_iter().enumerate().map(|(i, part)| (i == 0, part)));
    }
    let mut lines: Vec<String> = Vec::new();
    for (spaced, piece) in pieces {
        if let Some(line) = lines.last_mut() {
            let joined = if spaced { format!("{line} {piece}") } else { format!("{line}{piece}") };
            if fits(&joined) {
                *line = joined;
                continue;
            }
        }
        lines.push(piece);
    }
    lines
}

/// Numbered labels ([`numbered`]) down one column at `size`, each given the lines it needs while the column's height
/// lasts, shared out evenly (a short label takes only its own); a label given fewer lines than it needs ends cut.
/// With whether every label is whole; None when the column cannot give every label one line.
fn numbered_column(texts: &[String], slot: KeySlot, size: f32, face: &KeyFace) -> Option<(Vec<KeyLine>, bool)> {
    let n = texts.len() as u32;
    if n == 0 {
        return None;
    }
    let lh = (face.line_h)(size).max(1);
    let gap = row_gap(lh);
    let before = indent(lh);
    let room = slot.w.checked_sub(before)?;
    // n labels of their lines and n - 1 gaps in the slot's height.
    let budget = (slot.h + gap).checked_sub(n * gap)? / lh;
    if budget < n {
        return None;
    }
    let wrapped: Vec<Vec<String>> = texts.iter().map(|text| wrap_breaking(text, room, size, face)).collect();
    let need: Vec<u32> = wrapped.iter().map(|own| own.len().max(1) as u32).collect();
    let given = |cap: u32| need.iter().map(|&lines| lines.min(cap)).sum::<u32>();
    let most = need.iter().copied().max().unwrap_or(1);
    let mut cap = 1;
    while cap < most && given(cap + 1) <= budget {
        cap += 1;
    }
    let mut spare = budget - given(cap);
    let whole = given(most) <= budget;
    let mut lines = Vec::new();
    let mut y = slot.y;
    for (entry, own) in wrapped.iter().enumerate() {
        let mut take = need[entry].min(cap);
        if need[entry] > take && spare > 0 {
            take += 1;
            spare -= 1;
        }
        let take = take as usize;
        for (i, text) in own.iter().take(take).enumerate() {
            let text = if i + 1 == take && own.len() > take { cut(&own[i..].join(" "), room, size, face) } else { text.clone() };
            let w = (face.width)(&text, size);
            if w > room {
                return None;
            }
            lines.push(KeyLine { entry: Some(entry), text, x: slot.x + before, y, w, h: lh });
            y += lh;
        }
        y += gap;
    }
    Some((lines, whole))
}

/// Lay out `labels` in `slot`, each after a piece of its line, as large as the slot holds them all whole between
/// `largest` and `smallest`.
pub fn layout_line_key(labels: &[&str], slot: KeySlot, largest: f32, smallest: f32, face: &KeyFace) -> KeyLayout {
    let (size, lines, whole) = lay_out(labels, slot, largest, smallest, face);
    KeyLayout { size, swatches: swatches(&lines), lines, whole }
}

/// The text of [`layout_line_key`]: its size, its lines, and whether every label is whole.
fn lay_out(labels: &[&str], slot: KeySlot, largest: f32, smallest: f32, face: &KeyFace) -> (f32, Vec<KeyLine>, bool) {
    let sizes = sizes(largest, smallest);
    // Down a column a short name ("Member 10") reads best on one line, if a little smaller.
    if slot.flow == KeyFlow::Column {
        for &size in &sizes {
            if let Some(lines) = column(labels, slot, size, face, true) {
                return (size, lines, true);
            }
        }
    }
    let whole: Vec<(Option<usize>, String)> =
        labels.iter().enumerate().map(|(k, label)| (Some(k), label.trim().to_string())).collect();
    for &size in &sizes {
        let lines = match slot.flow {
            KeyFlow::Column => column(labels, slot, size, face, false),
            KeyFlow::Rows => rows(&whole, slot, size, face),
        };
        if let Some(lines) = lines {
            return (size, lines, true);
        }
    }
    if let Some((heading, rest)) = shared_heading(labels) {
        let items: Vec<(Option<usize>, String)> = rest.into_iter().enumerate().map(|(k, text)| (Some(k), text)).collect();
        for &size in &sizes {
            let lines = match slot.flow {
                KeyFlow::Column => grid(&heading, &items, slot, size, face),
                KeyFlow::Rows => {
                    let mut flowing = vec![(None, heading.clone())];
                    flowing.extend(items.iter().cloned());
                    rows(&flowing, slot, size, face)
                }
            };
            if let Some(lines) = lines {
                return (size, lines, true);
            }
        }
    }
    // Too long for the slot whole even compact: every label keeps its place number in front, so the members stay
    // told apart, and as much of its name as the slot holds, at the smallest size. Down the column: each name wrapped
    // in its share of the column's height, its last line cut.
    let texts: Vec<String> = labels.iter().enumerate().map(|(k, label)| numbered(k, label)).collect();
    if slot.flow == KeyFlow::Column {
        if let Some((lines, whole)) = numbered_column(&texts, slot, smallest, face) {
            return (smallest, lines, whole);
        }
    }
    // Too many for even one line each: in as many columns (or rows) as the slot needs, each label cut to its cell.
    let size = smallest;
    let lh = (face.line_h)(size);
    let gap = row_gap(lh);
    let pitch = lh + gap;
    let before = indent(lh);
    let lines = match slot.flow {
        KeyFlow::Column => {
            let per_column = (((slot.h + gap) / pitch.max(1)) as usize).max(1);
            let columns = labels.len().div_ceil(per_column).max(1);
            let cell = slot.w / columns as u32;
            texts.iter().enumerate().map(|(k, label)| {
                let text = cut(label, cell.saturating_sub(column_gap(lh) / 2 + before), size, face);
                let w = (face.width)(&text, size);
                KeyLine { entry: Some(k), text, x: slot.x + (k / per_column) as u32 * cell + before,
                          y: slot.y + (k % per_column) as u32 * pitch, w, h: lh }
            }).collect()
        }
        KeyFlow::Rows => {
            let rows_fit = (((slot.h + gap) / pitch.max(1)) as usize).max(1);
            let per_row = labels.len().div_ceil(rows_fit).max(1);
            let cell = slot.w / per_row as u32;
            texts.iter().enumerate().map(|(k, label)| {
                let text = cut(label, cell.saturating_sub(column_gap(lh) / 2 + before), size, face);
                let w = (face.width)(&text, size);
                KeyLine { entry: Some(k), text, x: slot.x + (k % per_row) as u32 * cell + before,
                          y: slot.y + (k / per_row) as u32 * pitch, w, h: lh }
            }).collect()
        }
    };
    (size, lines, false)
}

/// Draw a laid-out key: before each label a piece of its line in `colors`, and every word in `text_color`.
pub(crate) fn draw_line_key(img: &mut RgbaImage, layout: &KeyLayout, colors: &[Rgba], text_color: Rgba,
                            draw: &dyn Fn(&mut RgbaImage, &str, i32, i32, Rgba, f32)) {
    for swatch in &layout.swatches {
        let Some(color) = colors.get(swatch.entry) else { continue };
        for y in swatch.y..(swatch.y + swatch.h).min(img.height()) {
            for x in swatch.x..(swatch.x + swatch.w).min(img.width()) {
                img.put_pixel(x, y, image::Rgba([color.r, color.g, color.b, 255]));
            }
        }
    }
    for line in &layout.lines {
        draw(img, &line.text, line.x as i32, line.y as i32, text_color, layout.size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout_plan::{BarSide, LayoutTable, SizeClass};

    fn planned_face() -> (Box<dyn Fn(&str, f32) -> u32>, Box<dyn Fn(f32) -> u32>) {
        (Box::new(|text: &str, size: f32| crate::text::text_width_px(text, size, true)),
         Box::new(|size: f32| crate::text::line_height_px(size, true)))
    }

    fn members(n: usize) -> Vec<String> {
        (1..=n).map(|k| format!("Member {k}")).collect()
    }

    fn overlaps(a: &KeyLine, b: &KeyLine) -> bool {
        a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h
    }

    /// Every label of 10, 16 and 30 members, and of long names, is whole, off the map box, inside the canvas, apart
    /// from every other label and set no smaller than seven tenths of the bar's tick size, on a tall map (a right
    /// gutter), the run's two domain shapes and a wide map (a bottom band).
    #[test]
    fn every_label_is_whole_off_the_map_and_apart_on_every_plan() {
        let (width, line_h) = planned_face();
        let face = KeyFace { width: &*width, line_h: &*line_h };
        let table = LayoutTable::builtin();
        let long: Vec<String> = (1..=16).map(|k| format!("RRFS ensemble member {k:02}")).collect();
        // d01 of the run (854 x 704 map), d02 (864 x 694), a tall nest, and a CONUS-wide map.
        for aspect in [854.0 / 704.0, 864.0 / 694.0, 0.7, 1.9] {
            let plan = table.plan_map(aspect, SizeClass::Standard, 1.0);
            let bar = plan.bar.expect("a single map's plan has a bar slot");
            let margin = plan.header.x;
            let slot = match plan.bar_side {
                BarSide::Right => KeySlot { x: bar.x, y: bar.y, w: plan.canvas_w - margin - bar.x, h: bar.h,
                                            flow: KeyFlow::Column },
                BarSide::Bottom => KeySlot { x: bar.x, y: bar.y, w: bar.w, h: plan.canvas_h - margin - bar.y,
                                             flow: KeyFlow::Rows },
            };
            for labels in [members(10), members(16), members(30), long.clone()] {
                let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
                let key = layout_line_key(&refs, slot, plan.tick_px, plan.tick_px * 0.72, &face);
                let what = format!("aspect {aspect:.3} ({:?} bar), {} labels: {key:?}", plan.bar_side, labels.len());
                assert!(key.whole, "{what}");
                assert!(key.size >= plan.tick_px * 0.72 - 1e-3, "{what}");
                let drawn: Vec<usize> = key.lines.iter().filter_map(|l| l.entry).collect();
                for k in 0..labels.len() {
                    assert!(drawn.contains(&k), "label {k} is not drawn: {what}");
                }
                let map = &plan.map;
                for (n, line) in key.lines.iter().enumerate() {
                    let off_map = line.x >= map.right() || line.x + line.w <= map.x
                        || line.y >= map.bottom() || line.y + line.h <= map.y;
                    assert!(off_map, "{line:?} is over the map box {map:?}: {what}");
                    assert!(line.x + line.w <= plan.canvas_w && line.y + line.h <= plan.canvas_h, "{line:?}: {what}");
                    assert!(line.x >= slot.x && line.x + line.w <= slot.x + slot.w
                        && line.y >= slot.y && line.y + line.h <= slot.y + slot.h, "{line:?} outside {slot:?}: {what}");
                    for other in &key.lines[n + 1..] {
                        assert!(!overlaps(line, other), "{line:?} overlaps {other:?}: {what}");
                    }
                }
                // Before each label stands one piece of its line, inside the slot and off every word.
                assert_eq!(key.swatches.iter().map(|s| s.entry).collect::<Vec<_>>(), (0..labels.len()).collect::<Vec<_>>(), "{what}");
                for swatch in &key.swatches {
                    let first = key.lines.iter().find(|l| l.entry == Some(swatch.entry)).unwrap();
                    assert!(swatch.x >= slot.x && swatch.x + swatch.w < first.x && swatch.w >= 8 && swatch.h >= 3
                        && swatch.y >= first.y && swatch.y + swatch.h <= first.y + first.h, "{swatch:?} {first:?}: {what}");
                    for line in &key.lines {
                        assert!(swatch.x + swatch.w <= line.x || line.x + line.w <= swatch.x
                            || swatch.y + swatch.h <= line.y || line.y + line.h <= swatch.y, "{swatch:?} on {line:?}: {what}");
                    }
                }
                // The whole text of each label is on the canvas, in order: its own lines, after the shared heading
                // when the key is compact.
                let heading = key.lines.iter().filter(|l| l.entry.is_none()).map(|l| l.text.as_str())
                    .collect::<Vec<_>>().join(" ");
                for (k, label) in labels.iter().enumerate() {
                    let own = key.lines.iter().filter(|l| l.entry == Some(k)).map(|l| l.text.as_str())
                        .collect::<Vec<_>>().join(" ");
                    let text = if heading.is_empty() { own } else { format!("{heading} {own}") };
                    assert_eq!(text, label.as_str(), "{what}");
                }
            }
        }
    }

    /// The run's 10 members are each on one line on both of its domains, no smaller than three quarters of the colour
    /// bar's tick size.
    #[test]
    fn ten_members_are_each_on_one_line_on_the_runs_domains() {
        let (width, line_h) = planned_face();
        let face = KeyFace { width: &*width, line_h: &*line_h };
        for aspect in [854.0 / 704.0, 864.0 / 694.0] {
            let plan = LayoutTable::builtin().plan_map(aspect, SizeClass::Standard, 1.0);
            let bar = plan.bar.unwrap();
            let slot = KeySlot { x: bar.x, y: bar.y, w: plan.canvas_w - plan.header.x - bar.x, h: bar.h,
                                 flow: KeyFlow::Column };
            let labels = members(10);
            let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
            let key = layout_line_key(&refs, slot, plan.tick_px, plan.tick_px * 0.72, &face);
            assert!(key.whole && key.lines.len() == 10, "{key:?}");
            assert!(key.size >= plan.tick_px * 0.75, "{key:?}");
        }
    }

    /// A roster too long for the column at full length is set with its shared words once, as a heading, and every
    /// member's own part whole: 51 members in the run's 694 px d02 column.
    #[test]
    fn a_roster_too_long_for_the_column_keeps_every_member_whole_under_a_shared_heading() {
        let (width, line_h) = planned_face();
        let face = KeyFace { width: &*width, line_h: &*line_h };
        let plan = LayoutTable::builtin().plan_map(864.0 / 694.0, SizeClass::Standard, 1.0);
        let bar = plan.bar.unwrap();
        let slot = KeySlot { x: bar.x, y: bar.y, w: plan.canvas_w - plan.header.x - bar.x, h: bar.h,
                             flow: KeyFlow::Column };
        let labels = members(51);
        let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        let key = layout_line_key(&refs, slot, plan.tick_px, plan.tick_px * 0.72, &face);
        assert!(key.whole, "{key:?}");
        assert_eq!(key.lines[0].entry, None);
        assert_eq!(key.lines[0].text, "Member");
        for k in 0..51 {
            let line = key.lines.iter().find(|l| l.entry == Some(k)).expect("every member is drawn");
            assert_eq!(line.text, (k + 1).to_string());
            assert!(line.x + line.w <= slot.x + slot.w && line.y + line.h <= slot.y + slot.h, "{line:?}");
        }
    }

    /// The site's 16-member storm-scale roster (`gpuwm/data/roster-storm-scale-16.json`), whose names are far too
    /// long for the column whole: every member is still told apart. Each label starts with its place number, and down
    /// the run's two columns each has at least two lines of its name, a short name reads whole, and the column's
    /// height is used; every line is inside the slot and apart from the others, and the render is told it is cut.
    /// Before, every name was cut to one line: members 3, 4 and 16 all read "HRRR start, st...".
    #[test]
    fn a_roster_of_long_names_keeps_every_member_numbered_and_apart() {
        let roster = [
            "HRRR start, the control",
            "RRFS start",
            "HRRR start, start and edges nudged toward a global ensemble member",
            "HRRR start, start and edges nudged away from that member",
            "RRFS start with stochastic physics",
            "HRRR start, ECMWF edges",
            "HRRR start from 6 hours earlier",
            "HRRR start, second physics (Thompson and MYJ)",
            "RRFS start from 6 hours earlier",
            "HRRR start nudged toward a second ensemble pattern, Thompson and YSU",
            "HRRR start nudged away from that pattern, Thompson and MYJ",
            "HRRR start nudged toward a third ensemble pattern, NSSL two-moment and MYNN",
            "HRRR start nudged away from that pattern, Morrison and YSU",
            "HRRR start, wetter soil and warmer sea",
            "HRRR start, drier soil and cooler sea",
            "HRRR start, stochastic physics only",
        ];
        let (width, line_h) = planned_face();
        let face = KeyFace { width: &*width, line_h: &*line_h };
        let table = LayoutTable::builtin();
        for aspect in [854.0 / 704.0, 864.0 / 694.0, 1.9] {
            let plan = table.plan_map(aspect, SizeClass::Standard, 1.0);
            let bar = plan.bar.expect("a single map's plan has a bar slot");
            let margin = plan.header.x;
            let slot = match plan.bar_side {
                BarSide::Right => KeySlot { x: bar.x, y: bar.y, w: plan.canvas_w - margin - bar.x, h: bar.h,
                                            flow: KeyFlow::Column },
                BarSide::Bottom => KeySlot { x: bar.x, y: bar.y, w: bar.w, h: plan.canvas_h - margin - bar.y,
                                             flow: KeyFlow::Rows },
            };
            let key = layout_line_key(&roster, slot, plan.tick_px, plan.tick_px * 0.72, &face);
            let what = format!("aspect {aspect:.3} ({:?} bar), slot {slot:?}: {key:?}", plan.bar_side);
            // A wide map's band under it may hold the names whole; the run's columns cannot.
            assert!(!key.whole || slot.flow == KeyFlow::Rows, "{what}");
            assert!(key.size >= plan.tick_px * 0.72 - 1e-3, "{what}");
            let mut texts = Vec::new();
            for k in 0..roster.len() {
                let own: Vec<&KeyLine> = key.lines.iter().filter(|l| l.entry == Some(k)).collect();
                assert!(!own.is_empty(), "member {} is not drawn: {what}", k + 1);
                let joined = own.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join(" ");
                if key.whole {
                    assert_eq!(joined, roster[k], "{what}");
                    continue;
                }
                assert!(own[0].text.starts_with(&format!("{} ", k + 1)), "member {}: {:?}: {what}", k + 1, own[0]);
                if slot.flow == KeyFlow::Column {
                    assert!(own.len() >= 2 || roster[k].len() < 12, "member {} has one line: {what}", k + 1);
                }
                texts.push(joined);
            }
            if slot.flow == KeyFlow::Column {
                assert_eq!(texts[1], "2 RRFS start", "{what}");
                assert_eq!(texts[0], "1 HRRR start, the control", "{what}");
                let bottom = key.lines.iter().map(|l| l.y + l.h).max().unwrap();
                assert!(bottom > slot.y + slot.h * 3 / 4, "the column's height is left unused below {bottom}: {what}");
            }
            for (n, line) in key.lines.iter().enumerate() {
                assert!(line.w > 0 && line.x >= slot.x && line.x + line.w <= slot.x + slot.w
                    && line.y >= slot.y && line.y + line.h <= slot.y + slot.h, "{line:?} outside {slot:?}: {what}");
                for other in &key.lines[n + 1..] {
                    assert!(!overlaps(line, other), "{line:?} overlaps {other:?}: {what}");
                }
            }
        }
        // A label already ending in its number keeps it once.
        assert_eq!(numbered(2, "Member 3"), "Member 3");
        assert_eq!(numbered(2, "Lagged 3 h"), "3 Lagged 3 h");
    }

    /// A label's piece of line is in its line's own colour and its words in the key's one ink, whatever the colour.
    #[test]
    fn a_name_stands_after_its_own_line_and_is_set_in_one_ink() {
        let (width, line_h) = planned_face();
        let face = KeyFace { width: &*width, line_h: &*line_h };
        let slot = KeySlot { x: 4, y: 4, w: 90, h: 60, flow: KeyFlow::Column };
        let key = layout_line_key(&["Member 1", "Member 2"], slot, 14.0, 10.0, &face);
        let colors = [Rgba::with_alpha(255, 187, 120, 255), Rgba::with_alpha(17, 119, 187, 255)];
        let ink = Rgba::with_alpha(30, 30, 30, 255);
        let mut img = RgbaImage::from_pixel(100, 70, image::Rgba([255; 4]));
        let inks = std::cell::RefCell::new(Vec::new());
        draw_line_key(&mut img, &key, &colors, ink, &|_, _, _, _, color, _| inks.borrow_mut().push(color));
        assert!(inks.borrow().iter().all(|color| *color == ink), "{inks:?}");
        for swatch in &key.swatches {
            let at = img.get_pixel(swatch.x + swatch.w / 2, swatch.y + swatch.h / 2).0;
            let line = colors[swatch.entry];
            assert_eq!(at, [line.r, line.g, line.b, 255]);
        }
    }

    /// Only a roster beyond even the compact form is cut, and the layout says so.
    #[test]
    fn a_roster_beyond_the_slot_is_cut_and_says_so() {
        let (width, line_h) = planned_face();
        let face = KeyFace { width: &*width, line_h: &*line_h };
        let slot = KeySlot { x: 0, y: 0, w: 60, h: 40, flow: KeyFlow::Column };
        let labels: Vec<String> = (1..=30).map(|k| format!("Run {k} of a family")).collect();
        let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        let key = layout_line_key(&refs, slot, 14.0, 10.0, &face);
        assert!(!key.whole);
        assert_eq!(key.lines.len(), 30);
    }
}
