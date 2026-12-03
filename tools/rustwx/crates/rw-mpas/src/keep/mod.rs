//! The mesh side of a hex store's keep: the store's maps, built once per store, and one forecast hour read once
//! and served on the mesh's cells or on any view's grid.
//!
//! A store keeps several views of one mesh (the globe, the tier grids, a limited-area domain), and before this every
//! view of every hour read the history again, rebuilt the nearest-cell map, the triangle weights and the cell spacing
//! from the mesh again, wrote a WRF-shaped work frame and had the importer read it back. The mesh and the views do not
//! change between hours, so their maps are built once ([`maps::StoreMaps`], written by `rw_mpas_keepplan`), and the
//! hour is read once ([`hour::HourSource`]).
//!
//! What is served is the same numbers the work frame holds: [`hour::HourSource::view_field`] returns, for a frame
//! variable, exactly the f32 words today's `rw_mpas_convert --remap cells --field-set record` writes for it, and the
//! proof of that is a comparer over real frames (BUILD-A.md), not a tolerance.

pub mod cells;
pub mod hour;
pub mod levels;
pub mod maps;
pub mod plan;

pub use hour::{FieldSet, HourIdentity, HourSource, RemapKind};
pub use maps::{FrameMeta, LinearMap, MetaValue, StoreMaps, ViewMap, MAPS_FILE, MAPS_SCHEMA, OFF_POINT};

use std::fmt;

/// Why a keep refused. [`KeepError::exit_code`] is what a keep command exits with: 2 for the two refusals a caller
/// acts on by name (stale maps, a field the hour does not hold), 1 for the rest.
#[derive(Debug)]
pub enum KeepError {
    /// The store's maps were built for another mesh or another view plan, or their files do not match their record.
    /// THE BREAKAGE THIS PREVENTS: an hour scattered through another mesh's or another plan's cell map puts every
    /// value at the wrong place, and nothing downstream can tell.
    StaleMaps(String),
    /// A field was asked for that the hour does not hold.
    MissingField(String),
    /// Any other refusal, with its reason.
    Refusal(String),
    Io(std::io::Error),
    Mpas(crate::MpasError),
}

impl KeepError {
    pub fn exit_code(&self) -> u8 {
        match self {
            KeepError::StaleMaps(_) | KeepError::MissingField(_) => 2,
            _ => 1,
        }
    }

    /// The refusal's name, as a keep command prints it first (`stale-maps`, `missing-field`, ...).
    pub fn reason(&self) -> &'static str {
        match self {
            KeepError::StaleMaps(_) => "stale-maps",
            KeepError::MissingField(_) => "missing-field",
            KeepError::Refusal(_) => "refused",
            KeepError::Io(_) => "io",
            KeepError::Mpas(_) => "mpas",
        }
    }
}

impl fmt::Display for KeepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KeepError::StaleMaps(m) => write!(f, "stale maps: {m}"),
            KeepError::MissingField(m) => write!(f, "missing field: {m}"),
            KeepError::Refusal(m) => write!(f, "{m}"),
            KeepError::Io(e) => write!(f, "io: {e}"),
            KeepError::Mpas(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for KeepError {}

impl From<std::io::Error> for KeepError {
    fn from(e: std::io::Error) -> Self {
        KeepError::Io(e)
    }
}

impl From<crate::MpasError> for KeepError {
    fn from(e: crate::MpasError) -> Self {
        KeepError::Mpas(e)
    }
}

impl From<serde_json::Error> for KeepError {
    fn from(e: serde_json::Error) -> Self {
        KeepError::Refusal(format!("json: {e}"))
    }
}

/// A rayon pool of `threads` (0: rayon's default), the one place a keep sizes its parallelism.
pub fn pool_of(threads: usize) -> Result<rayon::ThreadPool, KeepError> {
    pool(threads)
}

pub(crate) fn pool(threads: usize) -> Result<rayon::ThreadPool, KeepError> {
    let mut builder = rayon::ThreadPoolBuilder::new();
    if threads > 0 {
        builder = builder.num_threads(threads);
    }
    builder.build().map_err(|e| KeepError::Refusal(format!("thread pool: {e}")))
}
