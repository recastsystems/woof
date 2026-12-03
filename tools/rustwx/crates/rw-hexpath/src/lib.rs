//! The cells a path on the globe crosses, cell-exact, on a hex (Voronoi) mesh: the library the section, the curtain,
//! the sounding and the cell probe share, native and in the page (wasm32). Contract: DESIGN-sections.md, sections 2
//! and 7.
//!
//! Input is the mesh as the page has it: cell centres from `cells.wcc` (file order) and neighbours from `cells.wcn`
//! (same order, written once per mesh by `rw_hexpath neighbours`). Native code reads the same two files, so the page
//! and the writer always agree on which cells a path crosses.
//!
//! A path is a list of points (unit vectors); each leg between two points is the short great circle. A leg is walked
//! cell to cell: from the cell holding its start, the exit is the first point of the leg where it meets the bisector
//! plane between the cell's centre and one of its neighbours (`p . (x_n - x_c) = 0`), and the walk steps into that
//! neighbour. On a Voronoi mesh this is the cell boundary itself, so the result is exact: every crossed cell once,
//! in order, its crossing length the arc inside it, the lengths summing to the path's length.
//!
//! Measured with a numpy twin of this walk on the 20 km mesh: 441, 427 and 468 cells for 6,560, 6,672 and 7,347 km
//! paths; every step to a neighbour; lengths summing to the great-circle distance to 1 m.
//!
//! The parts:
//! - [`mesh`]: the cell file's tiles and centres (decoded as the page decodes them, in f64), the neighbour lists, the
//!   cell holding a point;
//! - [`walk`]: the walk itself;
//! - [`polygon`]: a cell's exact corners (circumcentres of its dual triangles), for outlines;
//! - [`wcn`]: the neighbour file `cells.wcn` (format, reader; the native writer from the grid's `cellsOnCell`);
//! - [`wasm`]: the page's side, a plain C ABI over linear memory (no bindings crate).
//!
//! A mesh may be loaded tile by tile (the page fetches tiles as a walk reaches them): any call that needs a tile not
//! loaded yet answers [`Need`] with the tiles to fetch, and is simply asked again once they are in.

pub mod mesh;
pub mod polygon;
pub mod walk;
pub mod wcn;
#[cfg(target_arch = "wasm32")]
pub mod wasm;

pub use mesh::{Mesh, Need, TileRow};
pub use walk::{walk, WalkError};

/// One crossed cell, in path order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crossed {
    /// The cell's position in `cells.wcc` file order (the order of every plane and column file).
    pub pos: u32,
    /// Where the path enters and leaves the cell, km from the path's start.
    pub s0_km: f64,
    pub s1_km: f64,
    /// The entry and exit points, unit vectors.
    pub enter: [f64; 3],
    pub exit: [f64; 3],
    /// Which leg of the path (0-based) the crossing belongs to.
    pub leg: u16,
}

/// Earth radius the site and the cell file use, km.
pub const R_KM: f64 = 6371.229;
/// Longest leg walked, degrees of arc: a leg near 180 degrees has no single short great circle.
pub const MAX_LEG_DEG: f64 = 179.0;
