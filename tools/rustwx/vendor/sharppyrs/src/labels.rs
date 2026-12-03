//! Where the words of one picture have been put, so that a label is never
//! written on another.
//!
//! The skew-T and the hodograph are ports of SHARPpy's widgets, which place
//! every label at a fixed offset from the thing it names. That holds at the
//! desktop size they were drawn for. In a small frame with large type (a
//! phone's skew-T, `text_scale` up to 2) the offsets are smaller than the
//! words: "OMEGA" lay on "+10" and "-10", a height marker on both, the
//! surface temperature on the axis numbers, "LCL" on "0 C=8853'", and the
//! hodograph's storm-motion labels on its ring numbers and on each other.
//!
//! A [`LabelBook`] is made for one draw pass. Each label is laid out, and
//! moved by the first of its `slides` that leaves it off every label placed
//! before it; the order of the calls is the order of importance.

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Vec2};

/// How much two labels' boxes may share before they count as overlapping,
/// px: a text box holds a little air round its glyphs.
const SLACK: f32 = 1.0;

/// The labels placed so far in one draw pass.
#[derive(Default, Debug)]
pub(crate) struct LabelBook {
    taken: Vec<Rect>,
}

/// One label to place: where it would stand by itself, and what it may do
/// when that place is taken.
pub(crate) struct Label<'a> {
    pub pos: Pos2,
    pub anchor: Align2,
    pub text: &'a str,
    pub font: &'a FontId,
    pub color: Color32,
    /// Moves tried in order after the label's own place.
    pub slides: &'a [Vec2],
    /// Drawn even where no place is free (at the place where it covers
    /// least); a label that is not a `must` is left out instead.
    pub must: bool,
    /// Filled behind the words, with this margin, to blank what is under them.
    pub backing: Option<(Color32, Vec2)>,
}

/// The area two boxes share, px^2.
pub(crate) fn shared(a: Rect, b: Rect) -> f32 {
    let w = a.max.x.min(b.max.x) - a.min.x.max(b.min.x) - SLACK;
    let h = a.max.y.min(b.max.y) - a.min.y.max(b.min.y) - SLACK;
    if w > 0.0 && h > 0.0 { w * h } else { 0.0 }
}

impl LabelBook {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// A box nothing placed later may lie on (a label another routine drew).
    pub(crate) fn take(&mut self, rect: Rect) {
        self.taken.push(rect);
    }

    /// How much of `rect` lies on labels placed before, px^2.
    pub(crate) fn covered(&self, rect: Rect) -> f32 {
        self.taken.iter().map(|t| shared(*t, rect)).sum()
    }

    #[cfg(test)]
    pub(crate) fn is_free(&self, rect: Rect) -> bool {
        self.covered(rect) == 0.0
    }

    /// Where `rect` goes: its own place if that is free and inside `within`,
    /// else the first of `slides` that is. With `must`, when none is free,
    /// the candidate inside `within` that covers least (its own place if
    /// none is inside). `None`: there is no place and it need not be drawn.
    pub(crate) fn place(
        &self,
        rect: Rect,
        within: Rect,
        slides: &[Vec2],
        must: bool,
    ) -> Option<Vec2> {
        let mut best: Option<(f32, Vec2)> = None;
        for slide in std::iter::once(Vec2::ZERO).chain(slides.iter().copied()) {
            let moved = rect.translate(slide);
            if !within.contains_rect(moved) {
                continue;
            }
            let covered = self.covered(moved);
            if covered == 0.0 {
                return Some(slide);
            }
            if best.is_none_or(|(least, _)| covered < least) {
                best = Some((covered, slide));
            }
        }
        if must {
            Some(best.map_or(Vec2::ZERO, |(_, slide)| slide))
        } else {
            None
        }
    }

    /// Lay a label out, place it, draw it with `painter` and remember it.
    /// Returns the box it was drawn in, or `None` when it was left out.
    pub(crate) fn put(
        &mut self,
        painter: &Painter,
        within: Rect,
        label: Label<'_>,
    ) -> Option<Rect> {
        let galley = painter.layout_no_wrap(label.text.to_owned(), label.font.clone(), label.color);
        let rect = label.anchor.anchor_size(label.pos, galley.size());
        let slide = self.place(rect, within, label.slides, label.must)?;
        let rect = rect.translate(slide);
        // What is blanked behind the words is the label's box: the next
        // label keeps clear of the margin too.
        let mut held = rect;
        if let Some((color, margin)) = label.backing {
            held = rect.expand2(margin);
            painter.rect_filled(held, 0.0, color);
        }
        painter.galley(rect.min, galley, label.color);
        self.taken.push(held);
        Some(rect)
    }
}

/// The size `text` takes in `font`, px.
pub(crate) fn measure(painter: &Painter, text: &str, font: &FontId) -> Vec2 {
    painter
        .layout_no_wrap(text.to_owned(), font.clone(), Color32::WHITE)
        .size()
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{pos2, vec2};

    fn rect(x: f32, y: f32, w: f32, h: f32) -> Rect {
        Rect::from_min_size(pos2(x, y), vec2(w, h))
    }
    const ALL: Rect = Rect {
        min: pos2(0.0, 0.0),
        max: pos2(1000.0, 1000.0),
    };

    #[test]
    fn a_free_place_is_kept() {
        let mut book = LabelBook::new();
        book.take(rect(10.0, 10.0, 40.0, 20.0));
        let slides = [vec2(0.0, 30.0)];
        assert_eq!(
            book.place(rect(100.0, 10.0, 40.0, 20.0), ALL, &slides, true),
            Some(Vec2::ZERO)
        );
        // boxes that only touch do not overlap
        assert_eq!(
            book.place(rect(50.0, 10.0, 40.0, 20.0), ALL, &slides, false),
            Some(Vec2::ZERO)
        );
        assert!(book.is_free(rect(10.0, 30.0, 40.0, 20.0)));
    }

    #[test]
    fn a_taken_place_takes_the_first_slide_that_is_free() {
        // The phone skew-T's top left: "OMEGA" is placed, then "+10" and
        // "-10" would lie on it and on each other.
        let mut book = LabelBook::new();
        book.take(rect(50.0, 20.0, 60.0, 22.0));
        let wish = rect(55.0, 30.0, 30.0, 22.0);
        assert!(!book.is_free(wish));
        let slides = [vec2(0.0, 5.0), vec2(0.0, 12.0), vec2(0.0, 40.0)];
        // the first two still lie on it; the third is the first free one
        assert_eq!(book.place(wish, ALL, &slides, false), Some(vec2(0.0, 12.0)));
        book.take(wish.translate(vec2(0.0, 12.0)));
        // the next label of the same row finds that one taken as well
        let next = rect(70.0, 42.0, 30.0, 22.0);
        assert_eq!(
            book.place(next, ALL, &[vec2(20.0, 0.0), vec2(40.0, 0.0)], false),
            Some(vec2(20.0, 0.0))
        );
    }

    #[test]
    fn with_no_free_place_a_label_is_left_out_unless_it_must_be_drawn() {
        let mut book = LabelBook::new();
        book.take(rect(0.0, 0.0, 200.0, 200.0));
        let wish = rect(50.0, 50.0, 40.0, 20.0);
        let slides = [vec2(0.0, 30.0), vec2(120.0, 0.0)];
        assert_eq!(book.place(wish, ALL, &slides, false), None);
        // what must be drawn goes where it covers least: partly outside the taken box
        assert_eq!(book.place(wish, ALL, &slides, true), Some(vec2(120.0, 0.0)));
    }

    #[test]
    fn a_slide_never_takes_a_label_out_of_its_frame() {
        let mut book = LabelBook::new();
        book.take(rect(100.0, 100.0, 60.0, 20.0));
        let frame = rect(90.0, 90.0, 100.0, 60.0);
        let wish = rect(110.0, 105.0, 40.0, 20.0);
        // above would be free but is outside the frame; below is inside it
        assert_eq!(
            book.place(wish, frame, &[vec2(0.0, -40.0), vec2(0.0, 20.0)], false),
            Some(vec2(0.0, 20.0))
        );
        // a label whose own place is outside the frame and has nowhere to go is not moved at all
        assert_eq!(
            book.place(rect(0.0, 0.0, 40.0, 20.0), frame, &[], true),
            Some(Vec2::ZERO)
        );
    }

    #[test]
    fn every_label_put_in_one_pass_is_clear_of_the_others() {
        // Twelve labels wished onto three spots, each with the same ladder
        // of slides, as the right-hand column of a small skew-T asks.
        let mut book = LabelBook::new();
        let slides: Vec<Vec2> = (1..12)
            .flat_map(|k| [vec2(0.0, 24.0 * k as f32), vec2(0.0, -24.0 * k as f32)])
            .collect();
        let mut placed: Vec<Rect> = Vec::new();
        for i in 0..12 {
            let wish = rect(400.0, 300.0 + 3.0 * (i % 3) as f32, 90.0, 22.0);
            let slide = book
                .place(wish, ALL, &slides, false)
                .expect("a place on the ladder");
            let at = wish.translate(slide);
            book.take(at);
            placed.push(at);
        }
        for (i, a) in placed.iter().enumerate() {
            for b in &placed[i + 1..] {
                assert_eq!(shared(*a, *b), 0.0, "{a:?} on {b:?}");
            }
        }
    }
}
