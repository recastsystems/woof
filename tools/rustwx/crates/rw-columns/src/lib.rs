//! Native model-level columns of a hex run that has level planes (`levels/`, woof-wxlevels/1): the column companion
//! that cross sections and soundings read. Contract: GLOBE-ALL-LEVELS-2026-11-27/DESIGN-sections.md, sections 1 and 7.
//! Off by default: a run gets columns only when its orchestration asks for them (`gpuwm-hex levels RUN --columns`).
//!
//! # Files, relative to the run's tile folder
//!
//! ```text
//! columns/index.json                 schema woof-wxcolumns/1
//! columns/hours/HHH.json             marker: every column file of the hour is whole
//! columns/<field>/HHH.wcx            one field, one hour, every cell, every level (WCX1)
//! columns/static/zgrid.wcx           the run's interface heights, m (WCX1, grid "interface", hour 0, written once)
//! columns/presets/HHH.json           paths chosen from the hour's data (jet, front), plain names
//! columns/style/<field>.json         a section's colours for the field over every level and hour (fill_style JSON)
//! columns/sounding-style.json        the sounding renderer's colours (sharppyrs SkewTStyle and hodograph bands)
//! ```
//!
//! # WCX1, little endian
//!
//! ```text
//! bytes 0-3   'WCX1'
//! bytes 4-7   uint32 H: header length
//! bytes 8..   H bytes of JSON: {"field","grid","levels","hour","cells","order":"cells.wcc","cellsSha256",
//!             "block":1024,"scheme":"lorenzo","units","coding":[one per level, as the WCP1 header's "coding"]}
//! then        uint64 offsets[blocks + 1]: absolute byte offset of each block; the last is the file's size
//! then        the blocks
//! ```
//!
//! A reader takes the first 64 KiB in one read: the writer keeps header and offsets inside it (about 31 KB at
//! 1,472,532 cells) and a reader reads again only when `8 + H + 8 * (blocks + 1)` says it must.
//!
//! Block `b` holds cells `b * 1024 .. min((b + 1) * 1024, cells)` of `cells.wcc` file order (n cells, L levels): one
//! zlib stream of `2 * n * L` bytes, the high bytes of all residuals, then the low bytes. Residuals are cell-major
//! (cell i, level k at `i * L + k`). With `code[i][k]` the WCP1 code of that cell, level and hour:
//!
//! ```text
//! r[i][k] = code[i][k] - code[i][k - 1]        (code[i][-1] = 0)      up the column
//! d[i][k] = r[i][k] - r[i - 1][k]              (r[-1][k] = 0)         then cell to cell, level by level
//! stored  = zigzag16(d[i][k]), all arithmetic mod 65536
//! ```
//!
//! Codes are exactly the level planes' codes (0 no value, 1 clear, 2.. by the level's coding), so a column's value is
//! bit for bit the value the globe shows at that cell and level.
//!
//! Measured on hour 0 of the 20 km L127 run (DESIGN-sections.md 1): 0.70 of the planes' bytes for the same 14 fields
//! (819 MB an hour against 1,150 MB); a 441-cell path touches 15 to 24 blocks a field.
//!
//! # Modules
//!
//! Both builds (native and the page's wasm32): [`wcx`] (the block codec and the header), [`coding`] (a level's
//! code to its value), [`cells`] (the cell file's centres), [`column`] (a cell's sounding column: heights, dewpoint,
//! omega) and [`numbers`] (the sounding renderer's own analysis of that column). The `native` feature adds the
//! writer, the run-folder reader, heights, index, presets, styles and the look; `wasm` holds the page's C ABI.

pub mod cells;
pub mod coding;
pub mod column;
pub mod numbers;
pub mod wcx;

#[cfg(feature = "native")]
pub mod heights;
#[cfg(feature = "native")]
pub mod index;
#[cfg(feature = "native")]
pub mod look;
#[cfg(feature = "native")]
pub mod presets;
#[cfg(feature = "native")]
pub mod read;
#[cfg(feature = "native")]
pub mod style;
#[cfg(feature = "native")]
pub mod write;

#[cfg(target_arch = "wasm32")]
pub mod wasm;

/// The file magic.
pub const MAGIC: [u8; 4] = *b"WCX1";
/// Cells a block, in `cells.wcc` file order.
pub const BLOCK_CELLS: usize = 1024;
/// What a reader takes first: header and block offsets.
pub const FIRST_READ: usize = 64 * 1024;
/// The one residual scheme of version 1.
pub const SCHEME: &str = "lorenzo";
/// The index schema.
pub const INDEX_SCHEMA: &str = "woof-wxcolumns/1";

/// The fields written as columns in version 1: what a section and a sounding draw. A new one is one more id here and
/// the row's `columns` flag in the level table; the ids are the level table's own (`levels/index.json` `fields[].id`).
pub const COLUMN_FIELDS: &[&str] = &[
    "temperature", "theta", "u", "v", "w", "rh", "qv", "pressure", "qc", "qi", "qs", "qr", "qg", "reflectivity",
];

/// The deflate level of the blocks (the level the design's sizes were measured at, and the planes' own).
pub const DEFLATE_LEVEL: u32 = 6;

/// The relative path of one field's column file for an hour: `columns/<field>/HHH.wcx`.
pub fn column_file(field: &str, hour: u32) -> String {
    format!("columns/{field}/{hour:03}.wcx")
}

/// The interface heights file, written once a run.
pub const ZGRID_FILE: &str = "columns/static/zgrid.wcx";

/// Every error of this crate: one plain sentence naming the file or the step.
#[derive(Debug)]
pub struct ColumnsError(pub String);

impl std::fmt::Display for ColumnsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ColumnsError {}

impl From<std::io::Error> for ColumnsError {
    fn from(e: std::io::Error) -> Self {
        ColumnsError(e.to_string())
    }
}

impl From<serde_json::Error> for ColumnsError {
    fn from(e: serde_json::Error) -> Self {
        ColumnsError(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, ColumnsError>;

pub fn fail<T>(msg: impl Into<String>) -> Result<T> {
    Err(ColumnsError(msg.into()))
}
