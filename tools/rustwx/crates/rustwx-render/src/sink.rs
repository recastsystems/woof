//! A second output beside the PNG for every finished product (data tiles).
//!
//! Every lane (direct, derived, generic `var:`, windowed) ends in the save path with one finished
//! [`MapRenderRequest`]: the plane in display units, its colour scale, its contour layers and its wind
//! layers. The colour bands the PNG is drawn with are built from that request by [`crate::build_colormap`]
//! under the active plot style. A sink installed here is handed the same request and the same band list,
//! built once, before the PNG is drawn, so a second output made from them cannot drift from the picture:
//! one product-table row, one value array, one band list.
//!
//! With no sink installed this is one atomic load and nothing changes.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::colormap::{ColormapBuildOptions, LeveledColormap};
use crate::presentation::StaticPlotStyle;
use crate::request::MapRenderRequest;
use crate::RenderSaveTiming;

/// What a second output does with each finished product.
pub trait ProductSink: Send + Sync {
    /// `colormap` is the exact band list the PNG of `request` is coloured with. Returns true when the PNG is
    /// to be drawn as well, false when this product is to have the sink's output only.
    fn accept(&self, request: &MapRenderRequest, colormap: &LeveledColormap, output_path: &Path) -> bool;
    /// A composite sheet (one PNG of several member maps, such as the four precipitation-type categories): each
    /// member's request, its own product-table slug and its band list. The sheet's PNG is drawn as before.
    fn accept_members(&self, _members: &[(&MapRenderRequest, &str, LeveledColormap)], _output_path: &Path) {}
    /// After the PNG of a product the sink accepted is drawn: the highs and lows that picture shows, per contour
    /// layer of the request (index, then `(row, column, value, score)` of each, in the order the picture chose them).
    fn drawn(&self, _request: &MapRenderRequest, _output_path: &Path, _extrema: &[DrawnExtrema]) {}
}

/// The highs and lows one contour layer's picture shows, as the PNG lane chose them on its canvas.
#[derive(Debug, Clone, Default)]
pub struct DrawnExtrema {
    pub contour: usize,
    pub highs: Vec<(usize, usize, f64, f64)>,
    pub lows: Vec<(usize, usize, f64, f64)>,
}

thread_local! {
    static DRAWN: std::cell::RefCell<Option<Vec<DrawnExtrema>>> = const { std::cell::RefCell::new(None) };
}

/// Called by the extrema pass with what this picture shows: kept only while a sink is waiting for this PNG.
pub(crate) fn note_extrema(contour: usize, highs: Vec<(usize, usize, f64, f64)>, lows: Vec<(usize, usize, f64, f64)>) {
    DRAWN.with(|d| {
        if let Some(v) = d.borrow_mut().as_mut() {
            v.push(DrawnExtrema { contour, highs, lows });
        }
    });
}

/// Around the drawing of a PNG the sink accepted: start recording, draw, hand the sink what was drawn.
pub(crate) fn around_png<R>(request: &MapRenderRequest, output_path: &Path, draw: impl FnOnce() -> R) -> R {
    let Some(sink) = SINK.get().filter(|_| !BYPASS.with(|b| b.get())) else { return draw() };
    // A render worker waiting inside `draw` can pick up another product and draw it whole on this thread: each keeps
    // its own list, and the one waiting finds its own again.
    let waiting = DRAWN.with(|d| d.borrow_mut().replace(Vec::new()));
    let out = draw();
    let drawn = DRAWN.with(|d| std::mem::replace(&mut *d.borrow_mut(), waiting)).unwrap_or_default();
    sink.drawn(request, output_path, &drawn);
    out
}

static SINK: OnceLock<Box<dyn ProductSink>> = OnceLock::new();

/// Output paths whose product a sink took in place of the PNG (`RW_OUTPUTS=tiles`): no picture was written there.
static TAKEN: Mutex<Option<HashSet<PathBuf>>> = Mutex::new(None);

/// Record that the product meant for `path` went to the sink alone, with no PNG.
pub fn note_taken(path: &Path) {
    if let Ok(mut t) = TAKEN.lock() {
        t.get_or_insert_with(HashSet::new).insert(path.to_path_buf());
    }
}

/// Whether a sink took the product meant for `path` with no PNG: the lanes' bookkeeping (the artifact identity
/// read back from the written file) asks this before calling a missing picture a failure.
pub fn taken_by_sink(path: &Path) -> bool {
    TAKEN.lock().ok().is_some_and(|t| t.as_ref().is_some_and(|s| s.contains(path)))
}

/// Install the process's sink. False when one is already installed (the first one stays).
pub fn install(sink: Box<dyn ProductSink>) -> bool {
    SINK.set(sink).is_ok()
}

/// Whether a sink is installed in this process (the globe's tile writer: `RW_OUTPUTS` names `tiles`). The product
/// path asks this to draw every hour and view of a run in one style (rustwx-products
/// `plot_design::styles_fixed_for_the_run`).
pub fn installed() -> bool {
    SINK.get().is_some()
}

/// The band list a PNG of `request` is coloured with under `plot_style` (the rasteriser's own call).
pub fn colormap_for(request: &MapRenderRequest, plot_style: StaticPlotStyle) -> LeveledColormap {
    crate::build_colormap(
        &request.scale,
        ColormapBuildOptions { render_density: plot_style.render_density(request.render_density), legend: request.legend },
    )
}

thread_local! {
    static BYPASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with the sink out of the way on this thread (a sink drawing a PNG of its own, such as the parity
/// test's fill-only picture, must not be handed it again).
pub fn without_sink<R>(f: impl FnOnce() -> R) -> R {
    BYPASS.with(|b| b.set(true));
    let out = f();
    BYPASS.with(|b| b.set(false));
    out
}

/// Called by the save path. `Some` when the sink took the product and no PNG is to be drawn.
pub(crate) fn intercept(request: &MapRenderRequest, output_path: &Path, plot_style: StaticPlotStyle) -> Option<RenderSaveTiming> {
    if BYPASS.with(|b| b.get()) {
        return None;
    }
    let sink = SINK.get()?;
    let started = Instant::now();
    let cmap = colormap_for(request, plot_style);
    if sink.accept(request, &cmap, output_path) {
        return None;
    }
    note_taken(output_path);
    Some(RenderSaveTiming {
        total_ms: started.elapsed().as_millis(),
        georeference_absent_reason: Some("data tiles only: no PNG was drawn for this product".to_string()),
        ..Default::default()
    })
}

/// Called by the composite-sheet path with its member maps before the sheet is drawn.
pub fn offer_members(members: &[MapRenderRequest], member_slugs: &[&str], output_path: &Path) {
    let Some(sink) = SINK.get() else { return };
    let style = StaticPlotStyle::from_env();
    let rows: Vec<(&MapRenderRequest, &str, LeveledColormap)> =
        members.iter().zip(member_slugs.iter()).map(|(r, s)| (r, *s, colormap_for(r, style))).collect();
    sink.accept_members(&rows, output_path);
}
