//! Region culler: cut a limited-area mesh out of a global MPAS parent file.
//!
//! This is the production Rust arm of the regional mesh path. Its match target
//! is MPAS-Limited-Area v2.2 (commit edc556e17, 2025-04-01), the tool that
//! minted the pinned native reference culls, and the goal is BYTE IDENTITY
//! with that tool's output for the same region on the same parent: header,
//! variable order, attributes, masks, connectivity, coordinate subsets, and
//! the METIS graph file.
//!
//! The region request is DATA: the crate's existing [`Shape`] rows
//! (`cap` / `lat_lon_box` / `polygon`), the same rows `--spec` refinement
//! regions use. Adding a region is a JSON row, never a code path.
//!
//! ## The measured conventions this module reproduces
//!
//! Measured on the native culls of x1.40962 and x4.163842 (records of
//! 2026-08-25, five cull-measurement JSONs) and confirmed against the tool's
//! own source:
//!
//! * Exactly three variables are added: `bdyMaskCell`, `bdyMaskEdge`,
//!   `bdyMaskVertex` (int32, no attributes), defined FIRST, before the parent
//!   variables. On a parent that already carries them (a static file), the
//!   parent's copies are dropped and these take their place.
//! * Cell masks: 0 interior, rings 1..7 outward. Internally the tool marks
//!   interior 1 and rings 2..8, then subtracts 1 on write.
//! * Edge/vertex masks: MIN of the adjacent cell masks when every adjacent
//!   cell is marked, else MAX (so a rim element takes its one marked cell's
//!   value). Derived on the GLOBAL mesh before subsetting.
//! * Element order is the parent subset order, overall and within every mask
//!   class. Nothing is block-sorted; `indexTo*ID` is rewritten to a contiguous
//!   `1..N` and no parent-index map is stored.
//! * Connectivity entries pointing at culled elements become 0. Valid-slot
//!   zeros therefore appear ONLY on mask-7 elements, and only in
//!   `cellsOnCell`, `cellsOnEdge`, `edgesOnEdge` (inside the declared
//!   `nEdgesOnEdge` row length, which is NOT shrunk), `cellsOnVertex` and
//!   `edgesOnVertex`. `edgesOnCell`, `verticesOnCell` and `verticesOnEdge`
//!   acquire none, because every edge and vertex of a marked cell is marked.
//! * Global attributes: only `on_a_sphere` and `sphere_radius` survive, in
//!   that order, with the parent's own attribute type and bytes.
//! * Per-variable attributes: `units` then `long_name`, copied from the
//!   parent with the tool's exact partial-failure rule -- a variable with no
//!   `units` gets NEITHER attribute, even when `long_name` exists.
//! * Output format matches the parent's classic format (CDF-1/2/5).
//! * Euler characteristic `V - E + F = 1`: the region is a disk.
//!
//! ## One deliberate divergence from the native tool
//!
//! The tool reindexes with `map[field - 1]` in numpy, so a stored 0 reads
//! `map[N-1]` -- the map entry of the LAST global element. When the last
//! global element is outside the region that entry is 0 and the wrap is
//! invisible; when it is inside, the tool writes that element's regional index
//! into slots that mean "no neighbour". This module maps stored 0 to 0
//! always, and the receipt records whether the parent would have tripped the
//! wrap ([`CullReceipt::native_wrap_divergence`]). Both pinned parents have
//! their last cell, edge and vertex outside the region, so the outputs are
//! byte-identical there.

use std::io::Write as _;
use std::path::Path;

use serde::Serialize;

use crate::error::{MpasError, MpasResult};
use crate::mesh::density::Shape;
use crate::mesh::geom::{cross as cross3, dot as dot3, norm as norm3};

use rw_store::netcdf_classic::{
    NcAttr, NcAttrValue, NcClassicWriter, NcData, NcDim, NcFormat, NcOwned, NcSlab, NcType, NcVarDef,
};

/// Boundary layers the native tool grows outward, spelled from its source
/// (`LimitedArea.num_boundary_layers = 8`): interior 1 plus rings 2..8,
/// written out as 0..7.
pub const NUM_BOUNDARY_LAYERS: i32 = 8;

const INSIDE: i32 = 1;
const UNMARKED: i32 = 0;

/// The eleven fields whose VALUES are element indices and are rewritten
/// through the renumber maps, exactly the native tool's `indexingFields`
/// table. The second column names which map rewrites the values.
const INDEXING_FIELDS: [(&str, ElemClass); 11] = [
    ("indexToCellID", ElemClass::Cell),
    ("indexToEdgeID", ElemClass::Edge),
    ("indexToVertexID", ElemClass::Vertex),
    ("cellsOnEdge", ElemClass::Cell),
    ("edgesOnCell", ElemClass::Edge),
    ("edgesOnEdge", ElemClass::Edge),
    ("cellsOnCell", ElemClass::Cell),
    ("verticesOnCell", ElemClass::Vertex),
    ("verticesOnEdge", ElemClass::Vertex),
    ("edgesOnVertex", ElemClass::Edge),
    ("cellsOnVertex", ElemClass::Cell),
];

/// Which element family a dimension or a map belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElemClass {
    Cell,
    Edge,
    Vertex,
}

// ===========================================================================
// Raw classic-format reader
// ===========================================================================
//
// The cull is a byte-level subset: most variables are copied row-for-row with
// no numeric decode at all, which is what makes "coordinate fields match
// exactly" a construction property instead of a hope. `netcrust` reads
// everything through f64 promotion, so this private reader parses the classic
// header itself -- the same grammar `rw_store::netcdf_classic` writes, proven
// byte-for-byte against netCDF-C goldens -- and hands out raw slabs at the
// parent's own stored offsets.

mod raw {
    use crate::error::{MpasError, MpasResult};

    pub const NC_BYTE: u32 = 1;
    pub const NC_CHAR: u32 = 2;
    pub const NC_SHORT: u32 = 3;
    pub const NC_INT: u32 = 4;
    pub const NC_FLOAT: u32 = 5;
    pub const NC_DOUBLE: u32 = 6;

    pub fn type_size(t: u32) -> MpasResult<usize> {
        Ok(match t {
            NC_BYTE | NC_CHAR => 1,
            NC_SHORT => 2,
            NC_INT | NC_FLOAT => 4,
            NC_DOUBLE => 8,
            other => {
                return Err(MpasError::Refusal(format!(
                    "parent carries nc_type {other}, outside the classic type set; \
                     a slab of unknown width cannot be subset without corrupting \
                     every later variable"
                )))
            }
        })
    }

    #[derive(Debug, Clone)]
    pub struct RawDim {
        pub name: String,
        pub len: usize,
        pub unlimited: bool,
    }

    #[derive(Debug, Clone)]
    pub struct RawAttr {
        pub name: String,
        pub nc_type: u32,
        /// Value bytes, unpadded (`nelems * type_size`), exactly as stored.
        pub value: Vec<u8>,
    }

    #[derive(Debug, Clone)]
    pub struct RawVar {
        pub name: String,
        pub dimids: Vec<usize>,
        pub attrs: Vec<RawAttr>,
        pub nc_type: u32,
        pub begin: u64,
        pub is_record: bool,
        /// Unpadded bytes of one slab (whole array for fixed variables, one
        /// record's worth for record variables).
        pub slab_bytes: usize,
        /// Bytes one slab occupies on disk, padding included.
        pub slab_stride: u64,
    }

    /// A parent's bytes: mapped read-only, so a cut reads the pages of the rows it keeps and
    /// nothing else.  THE COST THIS REMOVES (North America 3 km blend, 30 Nov 2026): the whole
    /// file was read into memory first (`std::fs::read`), 188 GB resident for a 190 GB start of
    /// which the cut kept 12 %.
    pub enum RawBytes {
        Mapped(memmap2::Mmap),
        Owned(Vec<u8>),
    }

    impl std::ops::Deref for RawBytes {
        type Target = [u8];
        fn deref(&self) -> &[u8] {
            match self {
                RawBytes::Mapped(m) => m,
                RawBytes::Owned(v) => v,
            }
        }
    }

    pub struct RawNc {
        pub bytes: RawBytes,
        pub version: u8,
        pub numrecs: u64,
        pub dims: Vec<RawDim>,
        pub gattrs: Vec<RawAttr>,
        pub vars: Vec<RawVar>,
        pub record_stride: u64,
    }

    struct Cursor<'a> {
        b: &'a [u8],
        pos: usize,
        nonneg8: bool,
        offset8: bool,
    }

    impl<'a> Cursor<'a> {
        fn take(&mut self, n: usize) -> MpasResult<&'a [u8]> {
            if self.pos + n > self.b.len() {
                return Err(MpasError::Refusal(format!(
                    "classic header truncated at byte {}: wanted {n} more",
                    self.pos
                )));
            }
            let s = &self.b[self.pos..self.pos + n];
            self.pos += n;
            Ok(s)
        }
        fn u32(&mut self) -> MpasResult<u32> {
            Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
        }
        fn nonneg(&mut self) -> MpasResult<u64> {
            if self.nonneg8 {
                Ok(u64::from_be_bytes(self.take(8)?.try_into().unwrap()))
            } else {
                Ok(self.u32()? as u64)
            }
        }
        fn offset(&mut self) -> MpasResult<u64> {
            if self.offset8 {
                Ok(u64::from_be_bytes(self.take(8)?.try_into().unwrap()))
            } else {
                Ok(self.u32()? as u64)
            }
        }
        fn name(&mut self) -> MpasResult<String> {
            let len = self.nonneg()? as usize;
            let bytes = self.take(len)?.to_vec();
            let pad = (4 - (len % 4)) % 4;
            self.take(pad)?;
            String::from_utf8(bytes).map_err(|_| {
                MpasError::Refusal("classic header carries a non-UTF-8 name".to_string())
            })
        }
        fn attr_list(&mut self) -> MpasResult<Vec<RawAttr>> {
            let tag = self.u32()?;
            let n = self.nonneg()? as usize;
            if tag == 0 {
                if n != 0 {
                    return Err(MpasError::Refusal(
                        "classic header ABSENT attribute list with nonzero count".to_string(),
                    ));
                }
                return Ok(Vec::new());
            }
            if tag != 0x0C {
                return Err(MpasError::Refusal(format!(
                    "classic header expected NC_ATTRIBUTE, found tag 0x{tag:X}"
                )));
            }
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let name = self.name()?;
                let nc_type = self.u32()?;
                let nelems = self.nonneg()? as usize;
                let width = type_size(nc_type)?;
                let raw_len = nelems * width;
                let value = self.take(raw_len)?.to_vec();
                let pad = (4 - (raw_len % 4)) % 4;
                self.take(pad)?;
                out.push(RawAttr {
                    name,
                    nc_type,
                    value,
                });
            }
            Ok(out)
        }
    }

    impl RawNc {
        pub fn open(path: &std::path::Path) -> MpasResult<Self> {
            let file = std::fs::File::open(path)?;
            // SAFETY: the parent is an input this process only reads; a writer truncating it
            // underneath a cut is the same fault it was when the bytes were read whole.
            let bytes = match unsafe { memmap2::Mmap::map(&file) } {
                Ok(map) => RawBytes::Mapped(map),
                Err(_) => RawBytes::Owned(std::fs::read(path)?),
            };
            if bytes.len() < 8 || &bytes[0..3] != b"CDF" {
                return Err(MpasError::Refusal(format!(
                    "{} is not a classic netCDF file (no CDF magic); the culler \
                     subsets classic bytes and cannot read HDF5",
                    path.display()
                )));
            }
            let version = bytes[3];
            let (nonneg8, offset8) = match version {
                1 => (false, false),
                2 => (false, true),
                5 => (true, true),
                other => {
                    return Err(MpasError::Refusal(format!(
                        "classic version byte {other} is not CDF-1/2/5"
                    )))
                }
            };
            let mut c = Cursor {
                b: &bytes,
                pos: 4,
                nonneg8,
                offset8,
            };
            let numrecs = c.nonneg()?;
            if !nonneg8 && numrecs == u32::MAX as u64 {
                return Err(MpasError::Refusal(
                    "parent numrecs is STREAMING (0xFFFFFFFF); the record count is \
                     unknowable without walking the tail and the native cull would \
                     read it the same wrong way".to_string(),
                ));
            }

            // dim_list
            let tag = c.u32()?;
            let ndims = c.nonneg()? as usize;
            let mut dims = Vec::with_capacity(ndims);
            if tag == 0x0A {
                for _ in 0..ndims {
                    let name = c.name()?;
                    let len = c.nonneg()? as usize;
                    dims.push(RawDim {
                        name,
                        len,
                        unlimited: len == 0,
                    });
                }
            } else if !(tag == 0 && ndims == 0) {
                return Err(MpasError::Refusal(format!(
                    "classic header expected NC_DIMENSION, found tag 0x{tag:X}"
                )));
            }

            let gattrs = c.attr_list()?;

            // var_list
            let tag = c.u32()?;
            let nvars = c.nonneg()? as usize;
            let mut vars: Vec<RawVar> = Vec::with_capacity(nvars);
            if tag == 0x0B {
                for _ in 0..nvars {
                    let name = c.name()?;
                    let nd = c.nonneg()? as usize;
                    let mut dimids = Vec::with_capacity(nd);
                    for _ in 0..nd {
                        dimids.push(c.nonneg()? as usize);
                    }
                    let attrs = c.attr_list()?;
                    let nc_type = c.u32()?;
                    let _vsize = c.nonneg()?;
                    let begin = c.offset()?;
                    for &d in &dimids {
                        if d >= dims.len() {
                            return Err(MpasError::Refusal(format!(
                                "variable {name} names dimid {d} but only {} dims exist",
                                dims.len()
                            )));
                        }
                    }
                    let is_record = dimids.first().is_some_and(|&d| dims[d].unlimited);
                    let mut elems: usize = 1;
                    for (axis, &d) in dimids.iter().enumerate() {
                        if is_record && axis == 0 {
                            continue;
                        }
                        if dims[d].unlimited {
                            return Err(MpasError::Refusal(format!(
                                "variable {name} uses the record dimension past axis 0"
                            )));
                        }
                        elems = elems.checked_mul(dims[d].len).ok_or_else(|| {
                            MpasError::Refusal(format!("variable {name} slab overflows usize"))
                        })?;
                    }
                    let width = type_size(nc_type)?;
                    let slab_bytes = elems * width;
                    let slab_stride = ((slab_bytes as u64) + 3) & !3;
                    vars.push(RawVar {
                        name,
                        dimids,
                        attrs,
                        nc_type,
                        begin,
                        is_record,
                        slab_bytes,
                        slab_stride,
                    });
                }
            } else if !(tag == 0 && nvars == 0) {
                return Err(MpasError::Refusal(format!(
                    "classic header expected NC_VARIABLE, found tag 0x{tag:X}"
                )));
            }

            // Record stride, honouring the sole-record-variable exception.
            let record_vars: Vec<usize> = (0..vars.len()).filter(|&i| vars[i].is_record).collect();
            if record_vars.len() == 1 {
                let i = record_vars[0];
                if matches!(vars[i].nc_type, NC_CHAR | NC_BYTE | NC_SHORT) {
                    vars[i].slab_stride = vars[i].slab_bytes as u64;
                }
            }
            let record_stride: u64 = record_vars.iter().map(|&i| vars[i].slab_stride).sum();

            Ok(RawNc {
                bytes,
                version,
                numrecs,
                dims,
                gattrs,
                vars,
                record_stride,
            })
        }

        pub fn var(&self, name: &str) -> Option<&RawVar> {
            self.vars.iter().find(|v| v.name == name)
        }

        pub fn dim_len(&self, name: &str) -> MpasResult<usize> {
            self.dims
                .iter()
                .find(|d| d.name == name)
                .map(|d| if d.unlimited { self.numrecs as usize } else { d.len })
                .ok_or_else(|| {
                    MpasError::Refusal(format!("parent has no {name} dimension"))
                })
        }

        /// One slab's raw bytes (whole array for fixed vars, one record for
        /// record vars).
        pub fn slab(&self, v: &RawVar, record: u64) -> MpasResult<&[u8]> {
            let start = if v.is_record {
                v.begin + record * self.record_stride
            } else {
                if record != 0 {
                    return Err(MpasError::Refusal(format!(
                        "{} is a fixed variable; record {record} does not exist",
                        v.name
                    )));
                }
                v.begin
            } as usize;
            let end = start + v.slab_bytes;
            if end > self.bytes.len() {
                return Err(MpasError::Refusal(format!(
                    "variable {} slab runs past the end of the file ({} > {})",
                    v.name,
                    end,
                    self.bytes.len()
                )));
            }
            Ok(&self.bytes[start..end])
        }

        pub fn read_i32(&self, name: &str) -> MpasResult<Vec<i32>> {
            let v = self
                .var(name)
                .ok_or_else(|| MpasError::Refusal(format!("parent has no variable {name}")))?;
            if v.nc_type != NC_INT {
                return Err(MpasError::Refusal(format!(
                    "parent {name} is nc_type {} where NC_INT was required",
                    v.nc_type
                )));
            }
            if v.is_record {
                return Err(MpasError::Refusal(format!(
                    "parent {name} is a record variable; the mesh topology the cull \
                     walks must be time-invariant"
                )));
            }
            Ok(self
                .slab(v, 0)?
                .chunks_exact(4)
                .map(|c| i32::from_be_bytes(c.try_into().unwrap()))
                .collect())
        }

        /// Cell coordinates as f64. A grid parent stores NC_DOUBLE; a static
        /// parent stores NC_FLOAT, which the native tool's numpy reader
        /// promotes exactly -- and the pinned records show the static cull
        /// selecting the identical element set as its grid cull, so the
        /// promoted walk reproduces both.
        pub fn read_coords(&self, name: &str) -> MpasResult<Vec<f64>> {
            let v = self
                .var(name)
                .ok_or_else(|| MpasError::Refusal(format!("parent has no variable {name}")))?;
            if v.is_record {
                return Err(MpasError::Refusal(format!(
                    "parent {name} is a record variable; cell coordinates must be \
                     time-invariant"
                )));
            }
            match v.nc_type {
                NC_DOUBLE => Ok(self
                    .slab(v, 0)?
                    .chunks_exact(8)
                    .map(|c| f64::from_be_bytes(c.try_into().unwrap()))
                    .collect()),
                NC_FLOAT => Ok(self
                    .slab(v, 0)?
                    .chunks_exact(4)
                    .map(|c| f32::from_be_bytes(c.try_into().unwrap()) as f64)
                    .collect()),
                other => Err(MpasError::Refusal(format!(
                    "parent {name} is nc_type {other} where a float coordinate was \
                     required; the boundary walk has no defined arithmetic there"
                ))),
            }
        }
    }
}

use raw::{RawAttr, RawNc, RawVar};

// ===========================================================================
// Spherical helpers, transcribed from the native tool
// ===========================================================================
//
// These deliberately mirror limited_area/mesh.py operation-for-operation
// rather than reusing `geom.rs`: the walk's SELECTIONS (nearest cell, next
// path cell) are comparisons of transcendental expressions, and the safest
// route to the same selections is the same expression shapes.

#[inline]
fn latlon_to_xyz(lat: f64, lon: f64) -> [f64; 3] {
    [
        lon.cos() * lat.cos(),
        lon.sin() * lat.cos(),
        lat.sin(),
    ]
}

/// Haversine arc length, the tool's `sphere_distance` with radius 1.
#[inline]
fn sphere_distance(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let s1 = (0.5 * (lat2 - lat1)).sin();
    let s2 = (0.5 * (lon2 - lon1)).sin();
    2.0 * (s1 * s1 + lat1.cos() * lat2.cos() * s2 * s2).sqrt().asin()
}

/// The tool's `rotate_about_vector` (Glenn Murray's formulas), verbatim.
/// Also MPAS's `mpas_rotate_about_vector` with the rotation origin at 0 --
/// the static builder's `mpas_in_cell` port reflects through it.
pub(crate) fn rotate_about_vector(x: [f64; 3], u: [f64; 3], theta: f64) -> [f64; 3] {
    let (xx, y, z) = (x[0], x[1], x[2]);
    let (a, b, w) = (u[0], u[1], u[2]);
    let vw2 = b * b + w * w;
    let uw2 = a * a + w * w;
    let uv2 = a * a + b * b;
    let m = (a * a + b * b + w * w).sqrt();
    let ct = theta.cos();
    let st = theta.sin();
    [
        (a * (a * xx + b * y + w * z) + (xx * vw2 + a * (-b * y - w * z)) * ct + m * (-w * y + b * z) * st) / (m * m),
        (b * (a * xx + b * y + w * z) + (y * uw2 + b * (-a * xx - w * z)) * ct + m * (w * xx - a * z) * st) / (m * m),
        (w * (a * xx + b * y + w * z) + (z * uv2 + w * (-a * xx - b * y)) * ct + m * (-b * xx + a * y) * st) / (m * m),
    ]
}

/// The tool's `xyz_to_latlon`, verbatim including its epsilon ladder.
fn xyz_to_latlon(p: [f64; 3]) -> (f64, f64) {
    let (x, y, z) = (p[0], p[1], p[2]);
    let eps = 1.0e-10f64;
    let lat = z.asin();
    let lon;
    if x.abs() > eps {
        if y.abs() > eps {
            let mut l = (y / x).abs().atan();
            if x <= 0.0 && y >= 0.0 {
                l = std::f64::consts::PI - l;
            } else if x <= 0.0 && y <= 0.0 {
                l += std::f64::consts::PI;
            } else if x >= 0.0 && y <= 0.0 {
                l = 2.0 * std::f64::consts::PI - l;
            }
            lon = l;
        } else if x > 0.0 {
            lon = 0.0;
        } else {
            lon = std::f64::consts::PI;
        }
    } else if y.abs() > eps {
        if y > 0.0 {
            lon = 0.5 * std::f64::consts::PI;
        } else {
            lon = 1.5 * std::f64::consts::PI;
        }
    } else {
        lon = 0.0;
    }
    (lat, lon)
}

// ===========================================================================
// The cell topology the mark phase walks
// ===========================================================================

/// The slice of the global mesh the cell-mark phase needs. Borrowed so tests
/// can drive the phase from a golden container without a netCDF file.
pub struct CellTopo<'a> {
    pub n_cells: usize,
    pub max_edges: usize,
    /// Radians.
    pub lat: &'a [f64],
    /// Radians, any wrap.
    pub lon: &'a [f64],
    pub n_edges_on_cell: &'a [i32],
    /// 1-based, row-major `[n_cells * max_edges]`, exactly as the file stores it.
    pub cells_on_cell: &'a [i32],
}

impl CellTopo<'_> {
    fn check(&self) -> MpasResult<()> {
        if self.lat.len() != self.n_cells
            || self.lon.len() != self.n_cells
            || self.n_edges_on_cell.len() != self.n_cells
            || self.cells_on_cell.len() != self.n_cells * self.max_edges
        {
            return Err(MpasError::Refusal(format!(
                "cell topology shapes disagree with nCells={}: lat {}, lon {}, \
                 nEdgesOnCell {}, cellsOnCell {}; a walk over misaligned arrays \
                 marks the wrong cells silently",
                self.n_cells,
                self.lat.len(),
                self.lon.len(),
                self.n_edges_on_cell.len(),
                self.cells_on_cell.len()
            )));
        }
        for c in 0..self.n_cells {
            let deg = self.n_edges_on_cell[c];
            if deg < 1 || deg as usize > self.max_edges {
                return Err(MpasError::Refusal(format!(
                    "cell {c} has nEdgesOnCell={deg} outside 1..={}; its neighbour \
                     row cannot be walked",
                    self.max_edges
                )));
            }
            for s in 0..deg as usize {
                let v = self.cells_on_cell[c * self.max_edges + s];
                if v < 1 || v as usize > self.n_cells {
                    return Err(MpasError::Refusal(format!(
                        "parent cellsOnCell[cell={c},slot={s}]={v} is outside \
                         1..={} in a VALID slot; the native tool would index the \
                         mask array out of range there, so this parent cannot be \
                         culled compatibly",
                        self.n_cells
                    )));
                }
            }
        }
        Ok(())
    }

    /// Greedy nearest-cell descent, the tool's `MeshHandler.nearest_cell`:
    /// start at cell 0, move to any neighbour at least as close, repeat until
    /// stationary.
    pub fn nearest_cell(&self, lat: f64, lon: f64) -> usize {
        let mut nearest = 0usize;
        let mut current = usize::MAX;
        // The walk keeps its 3.0.8 rule (move to a neighbour at least as close), so every
        // walk that ended before ends on the same cell. A walk that comes back to a cell it
        // has already visited (two cells exactly the same distance away) would repeat
        // forever; it stops on that cell instead.
        let mut visited = std::collections::HashSet::new();
        while nearest != current {
            current = nearest;
            if !visited.insert(current) {
                return current;
            }
            let current_distance =
                sphere_distance(self.lat[current], self.lon[current], lat, lon);
            nearest = current;
            let mut nearest_distance = current_distance;
            for s in 0..self.n_edges_on_cell[current] as usize {
                let i = (self.cells_on_cell[current * self.max_edges + s] - 1) as usize;
                let d = sphere_distance(self.lat[i], self.lon[i], lat, lon);
                if d <= nearest_distance {
                    nearest = i;
                    nearest_distance = d;
                }
            }
        }
        nearest
    }
}

/// What the mark phase measured, for the receipt.
#[derive(Debug, Clone, Serialize)]
pub struct MarkStats {
    /// Parent index (0-based) of the flood-fill seed cell.
    pub seed_cell_index0: usize,
    /// Cells marked by the boundary walk before the fill.
    pub boundary_path_cells: usize,
    /// Cells at each output mask value 0..7, in order.
    pub ring_cell_counts: [usize; 8],
}

/// Mark the region on the GLOBAL mesh: boundary walk, flood fill, then the
/// eight native layers. Returns the global mask with the tool's INTERNAL
/// values: 0 outside, 1 interior, 2..8 rings outward.
pub fn mark_region_cells(
    topo: &CellTopo<'_>,
    boundary_loops: &[Vec<(f64, f64)>],
    seed: (f64, f64),
) -> MpasResult<(Vec<i32>, MarkStats)> {
    topo.check()?;
    let mut mask = vec![UNMARKED; topo.n_cells];

    // --- boundary walk, one loop at a time --------------------------------
    for points in boundary_loops {
        mark_boundary(topo, points, &mut mask)?;
    }
    let boundary_path_cells = mask.iter().filter(|&&m| m == INSIDE).count();

    // --- flood fill from the seed's nearest cell --------------------------
    let in_cell = topo.nearest_cell(seed.0, seed.1);
    if mask[in_cell] == INSIDE {
        return Err(MpasError::Refusal(format!(
            "the interior seed's nearest cell {in_cell} is ON the boundary path; \
             a flood fill from a path cell leaks to both sides and marks the \
             whole sphere. Pick a region whose interior point sits inside the \
             walked boundary"
        )));
    }
    {
        let mut stack = vec![in_cell];
        while let Some(ic) = stack.pop() {
            for s in 0..topo.n_edges_on_cell[ic] as usize {
                let j = (topo.cells_on_cell[ic * topo.max_edges + s] - 1) as usize;
                if mask[j] == UNMARKED {
                    mask[j] = INSIDE;
                    stack.push(j);
                }
            }
        }
        // The seed itself is marked by its own neighbours' sweeps in the
        // native tool; a 1-cell region would leave it unmarked, so state it.
        if mask[in_cell] == UNMARKED {
            return Err(MpasError::Refusal(format!(
                "flood fill marked nothing around seed cell {in_cell}; the region \
                 is smaller than one cell and has no interior to keep"
            )));
        }
    }

    // --- the eight native layers ------------------------------------------
    // Layer L walks cells with mask in [1, L) from the seed and gives every
    // unmarked neighbour the value L. Transcribed with the tool's own
    // negate-while-visiting trick so the visit set is identical.
    for layer in 1..=NUM_BOUNDARY_LAYERS {
        let mut stack = vec![in_cell];
        while let Some(ic) = stack.pop() {
            for s in 0..topo.n_edges_on_cell[ic] as usize {
                let j = (topo.cells_on_cell[ic * topo.max_edges + s] - 1) as usize;
                if mask[j] >= INSIDE && layer > mask[j] {
                    mask[j] = -mask[j];
                    stack.push(j);
                } else if mask[j] == 0 {
                    mask[j] = layer;
                }
            }
        }
        for m in mask.iter_mut() {
            *m = m.abs();
        }
    }

    let mut ring_cell_counts = [0usize; 8];
    for &m in &mask {
        if m > 0 {
            ring_cell_counts[(m - 1) as usize] += 1;
        }
    }

    // The measured native invariant: adjacent marked cells never differ by
    // more than 1. A violation means the layer growth above diverged.
    for c in 0..topo.n_cells {
        if mask[c] == 0 {
            continue;
        }
        for s in 0..topo.n_edges_on_cell[c] as usize {
            let j = (topo.cells_on_cell[c * topo.max_edges + s] - 1) as usize;
            if mask[j] != 0 && (mask[c] - mask[j]).abs() > 1 {
                return Err(MpasError::Refusal(format!(
                    "cells {c} and {j} carry masks {} and {} yet are neighbours; \
                     the native rings never jump by more than 1, so this mask \
                     would not byte-match any native cull",
                    mask[c], mask[j]
                )));
            }
        }
    }

    Ok((
        mask,
        MarkStats {
            seed_cell_index0: in_cell,
            boundary_path_cells,
            ring_cell_counts,
        },
    ))
}

/// The tool's `mark_boundary`: nearest cells to the loop points, connected
/// pairwise by a great-circle cell walk.
fn mark_boundary(
    topo: &CellTopo<'_>,
    points: &[(f64, f64)],
    mask: &mut [i32],
) -> MpasResult<()> {
    if points.len() < 2 {
        return Err(MpasError::Refusal(format!(
            "a boundary loop of {} point(s) encloses nothing",
            points.len()
        )));
    }
    let boundary_cells: Vec<usize> = {
        use rayon::prelude::*;
        points
            .par_iter()
            .map(|&(lat, lon)| topo.nearest_cell(lat, lon))
            .collect()
    };
    for &c in &boundary_cells {
        mask[c] = INSIDE;
    }

    for i in 0..boundary_cells.len() {
        let source = boundary_cells[i];
        let target = boundary_cells[(i + 1) % boundary_cells.len()];
        if source == target {
            continue;
        }
        let pta = latlon_to_xyz(topo.lat[source], topo.lon[source]);
        let ptb = latlon_to_xyz(topo.lat[target], topo.lon[target]);
        let mut plane = cross3(pta, ptb);
        let n = norm3(plane);
        plane = [plane[0] / n, plane[1] / n, plane[2] / n];

        let mut i_cell = source;
        // The native walk keeps `k` across iterations; a step where no
        // neighbour qualifies would silently reuse the previous k there. Here
        // it is a named refusal instead, because that reuse loops forever.
        let mut steps = 0usize;
        while i_cell != target {
            mask[i_cell] = INSIDE;
            let mut minangle = f64::INFINITY;
            let mut k: Option<usize> = None;
            let mindist = sphere_distance(
                topo.lat[i_cell],
                topo.lon[i_cell],
                topo.lat[target],
                topo.lon[target],
            );
            for s in 0..topo.n_edges_on_cell[i_cell] as usize {
                let v = (topo.cells_on_cell[i_cell * topo.max_edges + s] - 1) as usize;
                let dist = sphere_distance(
                    topo.lat[v],
                    topo.lon[v],
                    topo.lat[target],
                    topo.lon[target],
                );
                if dist > mindist {
                    continue;
                }
                let pt = latlon_to_xyz(topo.lat[v], topo.lon[v]);
                let angle = (0.5 * std::f64::consts::PI - dot3(plane, pt).acos()).abs();
                if angle < minangle {
                    minangle = angle;
                    k = Some(v);
                }
            }
            i_cell = k.ok_or_else(|| {
                MpasError::Refusal(format!(
                    "boundary walk stalled at cell {i_cell}: no neighbour is at \
                     least as close to the target as the cell itself. The native \
                     tool loops forever here; the region's boundary segment \
                     cannot be traced on this mesh"
                ))
            })?;
            steps += 1;
            if steps > topo.n_cells {
                return Err(MpasError::Refusal(
                    "boundary walk exceeded nCells steps without reaching its \
                     target; the segment is cycling and the native tool would \
                     never terminate either"
                        .to_string(),
                ));
            }
        }
    }
    Ok(())
}

/// Edge masks from cell masks on the GLOBAL mesh: MIN of the two adjacent
/// cells when both are marked, else MAX.
pub fn edge_masks_from_cells(
    cell_mask: &[i32],
    cells_on_edge: &[i32],
    n_edges: usize,
) -> MpasResult<Vec<i32>> {
    if cells_on_edge.len() != n_edges * 2 {
        return Err(MpasError::Refusal(format!(
            "cellsOnEdge has {} values where nEdges={n_edges} demands {}",
            cells_on_edge.len(),
            n_edges * 2
        )));
    }
    let mut out = vec![0i32; n_edges];
    for e in 0..n_edges {
        let mut vals = [0i32; 2];
        for s in 0..2 {
            let v = cells_on_edge[e * 2 + s];
            if v < 1 || v as usize > cell_mask.len() {
                return Err(MpasError::Refusal(format!(
                    "parent cellsOnEdge[edge={e},slot={s}]={v} is outside 1..={}; \
                     the native mask rule reads the LAST cell's mask for such a \
                     slot, which is not a rule at all, so this parent is refused",
                    cell_mask.len()
                )));
            }
            vals[s] = cell_mask[(v - 1) as usize];
        }
        let mn = vals[0].min(vals[1]);
        out[e] = if mn > 0 { mn } else { vals[0].max(vals[1]) };
    }
    Ok(out)
}

/// Vertex masks from cell masks on the GLOBAL mesh, same MIN-else-MAX rule
/// over the `vertexDegree` adjacent cells.
pub fn vertex_masks_from_cells(
    cell_mask: &[i32],
    cells_on_vertex: &[i32],
    n_vertices: usize,
    vertex_degree: usize,
) -> MpasResult<Vec<i32>> {
    if cells_on_vertex.len() != n_vertices * vertex_degree {
        return Err(MpasError::Refusal(format!(
            "cellsOnVertex has {} values where nVertices={n_vertices} x degree \
             {vertex_degree} demands {}",
            cells_on_vertex.len(),
            n_vertices * vertex_degree
        )));
    }
    let mut out = vec![0i32; n_vertices];
    for vx in 0..n_vertices {
        let mut mn = i32::MAX;
        let mut mx = i32::MIN;
        for s in 0..vertex_degree {
            let v = cells_on_vertex[vx * vertex_degree + s];
            if v < 1 || v as usize > cell_mask.len() {
                return Err(MpasError::Refusal(format!(
                    "parent cellsOnVertex[vertex={vx},slot={s}]={v} is outside \
                     1..={}; the native mask rule reads the LAST cell's mask for \
                     such a slot, which is not a rule at all, so this parent is \
                     refused",
                    cell_mask.len()
                )));
            }
            let m = cell_mask[(v - 1) as usize];
            mn = mn.min(m);
            mx = mx.max(m);
        }
        out[vx] = if mn > 0 { mn } else { mx };
    }
    Ok(out)
}

/// The tool's `scan()`: a global -> regional renumber map. Marked elements
/// get 1..K in parent order; unmarked stay 0.
pub fn renumber_map(mask: &[i32]) -> Vec<i32> {
    let mut out = vec![0i32; mask.len()];
    let mut next = 1i32;
    for (i, &m) in mask.iter().enumerate() {
        if m > 0 {
            out[i] = next;
            next += 1;
        }
    }
    out
}

// ===========================================================================
// Boundary points from a Shape row
// ===========================================================================

/// Turn a [`Shape`] row into the boundary loops and interior seed the mark
/// phase consumes. Everything in radians.
///
/// * `polygon` -- the vertices verbatim, joined by great-circle walks, which
///   is exactly the native tool's `custom` type. The seed is the normalised
///   vertex centroid ([`Shape::interior_point`]); any interior point selects
///   the same flood-fill component, so the output does not depend on it.
/// * `cap` -- the native `circle` type: 100 points swept around the centre by
///   `rotate_about_vector`, endpoints duplicated, same K-axis selection rule.
/// * `lat_lon_box` -- boundary sampled along its parallels and meridians at
///   `BOX_SAMPLES_PER_SIDE` points per side. The native tool has no box type;
///   a box's east-west sides follow PARALLELS here, where a 4-vertex polygon
///   would cut great circles, so the two are different regions by design.
pub fn boundary_from_shape(shape: &Shape) -> MpasResult<(Vec<Vec<(f64, f64)>>, (f64, f64))> {
    const BOX_SAMPLES_PER_SIDE: usize = 100;
    let loops: Vec<Vec<(f64, f64)>> = match shape {
        Shape::Polygon { vertices_deg } => {
            if vertices_deg.len() < 3 {
                return Err(MpasError::Refusal(format!(
                    "a polygon region of {} vertices encloses nothing",
                    vertices_deg.len()
                )));
            }
            vec![vertices_deg
                .iter()
                .map(|v| (v[0].to_radians(), v[1].to_radians()))
                .collect()]
        }
        Shape::Cap {
            center_deg,
            radius_km,
        } => {
            let lat = center_deg[0].to_radians();
            let lon = center_deg[1].to_radians();
            let radius = radius_km * 1000.0 / crate::mesh::geom::EARTH_RADIUS_M;
            if !(radius > 0.0 && radius < std::f64::consts::PI) {
                return Err(MpasError::Refusal(format!(
                    "cap radius {radius_km} km is {radius:.4} rad on the sphere; \
                     outside (0, pi) there is no circle to trace"
                )));
            }
            let c = latlon_to_xyz(lat, lon);
            // The native circle: K = x-hat unless the centre is near it.
            let mut k = [1.0, 0.0, 0.0];
            if dot3(k, c).abs() >= 0.9 {
                k = [0.0, 1.0, 0.0];
            }
            let mut s = cross3(c, k);
            let n = norm3(s);
            s = [s[0] / n, s[1] / n, s[2] / n];
            let p0 = rotate_about_vector(c, s, radius);
            // numpy linspace(0, 2*pi, 100): step computed once, endpoint set
            // exactly, mirrored so a future native circle oracle can match.
            let step = (2.0 * std::f64::consts::PI) / 99.0;
            let mut pts = Vec::with_capacity(100);
            for i in 0..100 {
                let r = if i == 99 {
                    2.0 * std::f64::consts::PI
                } else {
                    i as f64 * step
                };
                pts.push(xyz_to_latlon(rotate_about_vector(p0, c, r)));
            }
            vec![pts]
        }
        Shape::LatLonBox { lat_deg, lon_deg } => {
            let (lat0, lat1) = (
                lat_deg[0].to_radians().min(lat_deg[1].to_radians()),
                lat_deg[0].to_radians().max(lat_deg[1].to_radians()),
            );
            let lon0 = lon_deg[0].to_radians();
            let mut span = lon_deg[1].to_radians() - lon0;
            let tau = std::f64::consts::TAU;
            span = ((span % tau) + tau) % tau;
            if span == 0.0 {
                return Err(MpasError::Refusal(
                    "lat_lon_box longitude span is zero; the box has no width".to_string(),
                ));
            }
            let n = BOX_SAMPLES_PER_SIDE;
            let mut pts: Vec<(f64, f64)> = Vec::with_capacity(4 * n);
            // Counter-clockwise: south side west->east, east meridian up,
            // north side east->west, west meridian down.
            for i in 0..n {
                pts.push((lat0, lon0 + span * i as f64 / n as f64));
            }
            for i in 0..n {
                pts.push((lat0 + (lat1 - lat0) * i as f64 / n as f64, lon0 + span));
            }
            for i in 0..n {
                pts.push((lat1, lon0 + span * (n - i) as f64 / n as f64));
            }
            for i in 0..n {
                pts.push((lat1 - (lat1 - lat0) * i as f64 / n as f64, lon0));
            }
            vec![pts]
        }
    };
    let seed_xyz = shape.interior_point();
    let (lat, lon) = crate::mesh::geom::lat_lon(seed_xyz);
    Ok((loops, (lat, lon)))
}

// ===========================================================================
// The file-level cull
// ===========================================================================

/// Everything a cull measured, for the receipt file.
#[derive(Debug, Clone, Serialize)]
pub struct CullReceipt {
    pub engine: String,
    pub parent_file: String,
    pub parent_sha256: String,
    pub region: Shape,
    pub parent_cells: usize,
    pub parent_edges: usize,
    pub parent_vertices: usize,
    pub region_cells: usize,
    pub region_edges: usize,
    pub region_vertices: usize,
    /// V - E + F. A disk is 1; anything else is a torn or doubled region.
    pub euler_v_minus_e_plus_f: i64,
    pub mark: MarkStats,
    /// Edge and vertex counts at each output mask value 0..7.
    pub ring_edge_counts: [usize; 8],
    pub ring_vertex_counts: [usize; 8],
    /// True when the parent's LAST cell/edge/vertex is inside the region --
    /// the one condition under which the native tool's `map[field-1]` numpy
    /// wrap writes a real index where this culler writes the 0 sentinel.
    /// False on both pinned parents, so false means byte-identical.
    pub native_wrap_divergence: [bool; 3],
    pub output_file: String,
    pub output_bytes: u64,
    pub output_sha256: String,
    pub graph_file: Option<String>,
    pub graph_sha256: Option<String>,
    /// The upstream build identity, retained here rather than falsely stamped
    /// as the identity of the final regional grid.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upstream_static_provenance: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provenance_grid_sha256: Option<String>,
}

/// The outermost-ring value a culled file stores in `bdyMaskCell`.
const PARENT_OUTERMOST_RING: i32 = NUM_BOUNDARY_LAYERS - 1;

/// Make a culled parent walkable, or return `None` for a whole-sphere one.
///
/// WHY A CULLED PARENT IS ADMITTED AT ALL. A limited-area mesh is cut from a
/// global parent, and so are its static and its vertical grid. Computing the
/// static or the vertical grid over the whole parent costs minutes of global
/// geography; computing them over a WIDER cut of the parent and then cutting
/// that down to the region costs seconds, and gives the same bytes on every
/// cell the region keeps when the wider cut leaves the region far enough
/// inside it. The second cut is a cull of a culled file, which this function
/// makes possible.
///
/// WHAT MAKES THE RESULT THE SAME AS CULLING THE WHOLE SPHERE. Marking reads
/// the neighbour rows of the cells it marks; every other step copies or
/// renumbers the rows of marked cells and of their edges and vertices. If no
/// marked cell lies on the parent's outermost ring, every row read has all of
/// its neighbours in this file, and a neighbour that is missing here is
/// outside the region and its rings, which is exactly what it is on the whole
/// sphere. [`refuse_cut_reaching_parent_rim`] holds that condition.
///
/// A culled file stores 0 where a neighbour was cut away, and only on its
/// outermost ring. This function refuses a 0 anywhere else (a torn file),
/// then points each 0 back at a cell that exists: a cell row at the cell
/// itself, an edge row at its other cell, a vertex row at one of its other
/// cells. Only the marking walks read the closed arrays; every variable is
/// still copied from the parent's own bytes.
#[allow(clippy::too_many_arguments)]
fn close_regional_parent(
    parent: &RawNc,
    n_cells: usize,
    max_edges: usize,
    vertex_degree: usize,
    n_edges_on_cell: &[i32],
    cells_on_cell: &mut [i32],
    cells_on_edge: &mut [i32],
    cells_on_vertex: &mut [i32],
) -> MpasResult<Option<Vec<bool>>> {
    if parent.var("bdyMaskCell").is_none() {
        return Ok(None);
    }
    let mask = parent.read_i32("bdyMaskCell")?;
    if mask.len() != n_cells {
        return Err(MpasError::Refusal(format!(
            "parent bdyMaskCell has {} values where nCells={n_cells}; the rings \
             it declares cannot be matched to its cells",
            mask.len()
        )));
    }
    if mask.iter().all(|&m| m == 0) {
        return Ok(None);
    }
    let rim: Vec<bool> = mask.iter().map(|&m| m == PARENT_OUTERMOST_RING).collect();
    if cells_on_cell.len() != n_cells * max_edges {
        return Err(MpasError::Refusal(format!(
            "parent cellsOnCell has {} values where nCells x maxEdges is {}",
            cells_on_cell.len(),
            n_cells * max_edges
        )));
    }
    for c in 0..n_cells {
        let deg = n_edges_on_cell[c].clamp(0, max_edges as i32) as usize;
        for s in 0..deg {
            let slot = c * max_edges + s;
            if cells_on_cell[slot] != 0 {
                continue;
            }
            if !rim[c] {
                return Err(MpasError::Refusal(format!(
                    "this regional parent stores no neighbour in cellsOnCell[cell={c},slot={s}] \
                     although bdyMaskCell there is {}, not its outermost ring {PARENT_OUTERMOST_RING}; \
                     a culled file loses neighbours on that ring only, so this file is torn and \
                     cutting it would mark cells by a graph that is not the mesh's",
                    mask[c]
                )));
            }
            cells_on_cell[slot] = c as i32 + 1;
        }
    }
    for pair in cells_on_edge.chunks_mut(2) {
        if pair.len() != 2 {
            break;
        }
        match (pair[0], pair[1]) {
            (0, 0) => {
                return Err(MpasError::Refusal(
                    "this regional parent has an edge with no cell on either side; \
                     the file is torn"
                        .to_string(),
                ))
            }
            (0, other) => pair[0] = other,
            (other, 0) => pair[1] = other,
            _ => {}
        }
    }
    for row in cells_on_vertex.chunks_mut(vertex_degree.max(1)) {
        let present = row.iter().copied().find(|&v| v != 0).ok_or_else(|| {
            MpasError::Refusal(
                "this regional parent has a vertex with no cell around it; the file \
                 is torn"
                    .to_string(),
            )
        })?;
        for v in row.iter_mut() {
            if *v == 0 {
                *v = present;
            }
        }
    }
    Ok(Some(rim))
}

/// Refuse a cut whose region or rings reach a culled parent's outermost ring.
///
/// THE BREAKAGE THIS PREVENTS. Beyond that ring the parent holds no cells, so
/// a ring grown there would stop where the file stops instead of where the
/// rings stop on the whole sphere, and the cut would differ from a cull of
/// the whole sphere without anything saying so. A cut that stays inside is
/// the same cut either way (see [`close_regional_parent`]).
fn refuse_cut_reaching_parent_rim(
    cell_mask: &[i32],
    rim: &[bool],
    lat: &[f64],
    lon: &[f64],
) -> MpasResult<()> {
    let reached: Vec<usize> = (0..cell_mask.len())
        .filter(|&c| cell_mask[c] != 0 && rim[c])
        .collect();
    if let Some(&c) = reached.first() {
        return Err(MpasError::Refusal(format!(
            "the region and its {} boundary rings reach this regional parent's own outermost \
             ring at {} cell(s), the first at {:.4} N {:.4} E. The parent holds no cells beyond \
             that ring, so the rings there would not be the rings a cull of the whole sphere \
             grows. Cut the parent from a wider region, or narrow this one",
            NUM_BOUNDARY_LAYERS - 1,
            reached.len(),
            lat[c].to_degrees(),
            lon[c].to_degrees()
        )));
    }
    Ok(())
}

/// Cull `parent` (grid or static, classic netCDF) to the region `shape`,
/// writing the regional file and, when asked, the METIS `graph.info`.
///
/// The parent may itself be a cull, provided the region and its rings stay
/// inside the parent's outermost ring; the result is then the same file a cull
/// of the whole sphere writes (see [`close_regional_parent`]).
pub fn cull_file(
    parent_path: &Path,
    shape: &Shape,
    out_path: &Path,
    graph_path: Option<&Path>,
) -> MpasResult<CullReceipt> {
    cull_file_with_provenance(parent_path, shape, out_path, graph_path, None)
}

/// [`cull_file_with_provenance`] with the region MARKED on another file of
/// the same mesh.
///
/// THE BREAKAGE THIS PREVENTS (hex shapes study, 2026-10-23). The mark
/// (nearest cells to the region's boundary, the great-circle cell walk
/// between them, the flood fill and the seven rings) reads latCell/lonCell,
/// and its walk breaks near-ties on them. A native MPAS static stores them
/// in binary32 while its grid stores binary64, so a static cut on its own
/// coordinates can walk a different boundary path from the grid cut: on
/// NCAR x1.163842 with a CONUS outline both cuts kept the same 4,766 cells
/// but six of them landed in different boundary rings, and
/// `--cull-provenance-grid` then refused the static ("provenance grid
/// bdyMaskCell differs"). Marking every file of the mesh on the grid's own
/// coordinates gives every cut the grid cut's cells and rings. The mark
/// parent must be the same mesh: same cell count, same neighbours, and each
/// coordinate word equal to the parent's under [`same_scaled_word`].
pub fn cull_file_marked_on(
    parent_path: &Path,
    shape: &Shape,
    out_path: &Path,
    graph_path: Option<&Path>,
    provenance_grid: Option<&Path>,
    mark_parent: Option<&Path>,
) -> MpasResult<CullReceipt> {
    cull_file_inner(parent_path, shape, out_path, graph_path, provenance_grid, mark_parent)
}

/// Cull a static or vertical artifact with provenance bound to the final
/// regional grid. The upstream build identity remains in the cull receipt.
pub fn cull_file_with_provenance(
    parent_path: &Path,
    shape: &Shape,
    out_path: &Path,
    graph_path: Option<&Path>,
    provenance_grid: Option<&Path>,
) -> MpasResult<CullReceipt> {
    cull_file_inner(parent_path, shape, out_path, graph_path, provenance_grid, None)
}

fn cull_file_inner(
    parent_path: &Path,
    shape: &Shape,
    out_path: &Path,
    graph_path: Option<&Path>,
    provenance_grid: Option<&Path>,
    mark_parent: Option<&Path>,
) -> MpasResult<CullReceipt> {
    let parent = RawNc::open(parent_path)?;

    let n_cells = parent.dim_len("nCells")?;
    let n_edges = parent.dim_len("nEdges")?;
    let n_vertices = parent.dim_len("nVertices")?;
    let max_edges = parent.dim_len("maxEdges")?;
    let vertex_degree = parent.dim_len("vertexDegree")?;

    // Refuse attribute conventions the native tool's netCDF4 reader would
    // reinterpret while this reader copies raw bytes.
    for v in &parent.vars {
        for a in &v.attrs {
            if matches!(a.name.as_str(), "scale_factor" | "add_offset") {
                return Err(MpasError::Refusal(format!(
                    "parent variable {} carries {}; the native cull decodes and \
                     re-encodes through that attribute while this culler copies \
                     raw bytes, and the two files would disagree on every value",
                    v.name, a.name
                )));
            }
        }
    }

    let mut lat_cell = parent.read_coords("latCell")?;
    let mut lon_cell = parent.read_coords("lonCell")?;
    let n_edges_on_cell = parent.read_i32("nEdgesOnCell")?;
    if let Some(path) = mark_parent {
        let mark = RawNc::open(path)?;
        if mark.dim_len("nCells")? != n_cells {
            return Err(MpasError::Refusal(format!(
                "--cull-mark-parent {} has {} cells and the parent {n_cells}; the region can only be marked on the same mesh",
                path.display(),
                mark.dim_len("nCells")?
            )));
        }
        let mark_max_edges = mark.dim_len("maxEdges")?;
        let (mark_counts, mark_neighbours) = (mark.read_i32("nEdgesOnCell")?, mark.read_i32("cellsOnCell")?);
        let parent_neighbours = parent.read_i32("cellsOnCell")?;
        let same_topology = mark_counts == n_edges_on_cell
            && (0..n_cells).all(|c| {
                let used = (n_edges_on_cell[c].max(0) as usize).min(max_edges).min(mark_max_edges);
                parent_neighbours[c * max_edges..c * max_edges + used]
                    == mark_neighbours[c * mark_max_edges..c * mark_max_edges + used]
            });
        if !same_topology {
            return Err(MpasError::Refusal(format!(
                "--cull-mark-parent {} has other neighbours than the parent; the region can only be marked on the same mesh",
                path.display()
            )));
        }
        let mut marked = Vec::with_capacity(2);
        for (field, own) in [("latCell", &lat_cell), ("lonCell", &lon_cell)] {
            let theirs = mark.read_coords(field)?;
            let narrow = parent.var(field).map(|v| v.nc_type == raw::NC_FLOAT).unwrap_or(false);
            if theirs.len() != own.len()
                || own.iter().zip(&theirs).any(|(&o, &t)| !same_scaled_word(o, t, 1.0, narrow))
            {
                return Err(MpasError::Refusal(format!(
                    "--cull-mark-parent {} has another {field} than the parent; the region can only be marked on the same mesh",
                    path.display()
                )));
            }
            marked.push(theirs);
        }
        lon_cell = marked.pop().expect("two fields");
        lat_cell = marked.pop().expect("two fields");
    }
    let mut cells_on_cell = parent.read_i32("cellsOnCell")?;
    let mut cells_on_edge = parent.read_i32("cellsOnEdge")?;
    let mut cells_on_vertex = parent.read_i32("cellsOnVertex")?;

    // A parent that is itself a cull carries its own outermost ring, whose
    // connectivity holds the 0 sentinel where a neighbour was cut away.
    // `close_regional_parent` points every such slot back at a cell that
    // exists, so the walks below read only cells this file holds, and returns
    // the parent's outermost ring so the cut can be refused if it reaches it.
    let parent_rim = close_regional_parent(
        &parent,
        n_cells,
        max_edges,
        vertex_degree,
        &n_edges_on_cell,
        &mut cells_on_cell,
        &mut cells_on_edge,
        &mut cells_on_vertex,
    )?;

    let topo = CellTopo {
        n_cells,
        max_edges,
        lat: &lat_cell,
        lon: &lon_cell,
        n_edges_on_cell: &n_edges_on_cell,
        cells_on_cell: &cells_on_cell,
    };

    let (loops, seed) = boundary_from_shape(shape)?;
    let (cell_mask, mark) = mark_region_cells(&topo, &loops, seed)?;
    if let Some(rim) = &parent_rim {
        refuse_cut_reaching_parent_rim(&cell_mask, rim, &lat_cell, &lon_cell)?;
    }

    if cell_mask.iter().filter(|&&m| m != 0).count() == n_cells {
        return Err(MpasError::Refusal(format!(
            "every one of the parent's {n_cells} cells is inside the region; a \
             cull that keeps the whole sphere is a mis-specified region, and \
             the native tool refuses it too"
        )));
    }

    let edge_mask = edge_masks_from_cells(&cell_mask, &cells_on_edge, n_edges)?;
    let vertex_mask = vertex_masks_from_cells(&cell_mask, &cells_on_vertex, n_vertices, vertex_degree)?;

    // Parent-order subset positions. The native tool selects rows through
    // indexTo*ID VALUES; on the (universal) identity numbering these are the
    // mask positions. A permuted parent numbering is refused rather than
    // silently subsetting different rows than the masks describe.
    for name in ["indexToCellID", "indexToEdgeID", "indexToVertexID"] {
        if let Some(v) = parent.var(name) {
            let ids = parent.read_i32(name)?;
            if ids.iter().enumerate().any(|(i, &id)| id != i as i32 + 1) {
                return Err(MpasError::Refusal(format!(
                    "parent {} is not the identity numbering; the native tool \
                     subsets rows through these VALUES while the masks are \
                     positional, and on a permuted parent the two select \
                     different elements",
                    v.name
                )));
            }
        }
    }

    let cell_ids: Vec<usize> = (0..n_cells).filter(|&i| cell_mask[i] != 0).collect();
    let edge_ids: Vec<usize> = (0..n_edges).filter(|&i| edge_mask[i] != 0).collect();
    let vertex_ids: Vec<usize> = (0..n_vertices).filter(|&i| vertex_mask[i] != 0).collect();

    let cell_map = renumber_map(&cell_mask);
    let edge_map = renumber_map(&edge_mask);
    let vertex_map = renumber_map(&vertex_mask);

    let native_wrap_divergence = [
        cell_mask[n_cells - 1] != 0,
        edge_mask[n_edges - 1] != 0,
        vertex_mask[n_vertices - 1] != 0,
    ];

    // ---- output schema ----------------------------------------------------
    let format = match parent.version {
        1 => NcFormat::Classic,
        2 => NcFormat::Offset64,
        5 => NcFormat::Data64,
        _ => unreachable!("RawNc::open admits only 1/2/5"),
    };

    let mut dims: Vec<NcDim> = Vec::with_capacity(parent.dims.len());
    let mut dimid_of_cells = None;
    let mut dimid_of_edges = None;
    let mut dimid_of_vertices = None;
    for (i, d) in parent.dims.iter().enumerate() {
        if d.unlimited {
            dims.push(NcDim::record(&d.name));
            continue;
        }
        let len = match d.name.as_str() {
            "nCells" => {
                dimid_of_cells = Some(i);
                cell_ids.len()
            }
            "nEdges" => {
                dimid_of_edges = Some(i);
                edge_ids.len()
            }
            "nVertices" => {
                dimid_of_vertices = Some(i);
                vertex_ids.len()
            }
            _ => d.len,
        };
        dims.push(NcDim::fixed(&d.name, len));
    }
    let d_cells = dimid_of_cells
        .ok_or_else(|| MpasError::Refusal("parent nCells is the record dimension".to_string()))?;
    let d_edges = dimid_of_edges
        .ok_or_else(|| MpasError::Refusal("parent nEdges is the record dimension".to_string()))?;
    let d_vertices = dimid_of_vertices
        .ok_or_else(|| MpasError::Refusal("parent nVertices is the record dimension".to_string()))?;

    // Global attributes: on_a_sphere then sphere_radius, parent bytes.
    let mut gattrs: Vec<NcAttr> = Vec::with_capacity(2);
    for name in ["on_a_sphere", "sphere_radius"] {
        let a = parent
            .gattrs
            .iter()
            .find(|a| a.name == name)
            .ok_or_else(|| {
                MpasError::Refusal(format!(
                    "parent has no global attribute {name}; the native cull dies \
                     on the same absence, so the region file cannot declare its \
                     sphere"
                ))
            })?;
        gattrs.push(NcAttr {
            name: a.name.clone(),
            value: attr_value(a)?,
        });
    }

    // THE COORDINATE FRAME CROSSES THE CULL, OR THE CHILD IS AMBIGUOUS.
    //
    // A cull SUBSETS its parent: every coordinate it writes is a parent byte,
    // at the parent's own width, so the child is in the parent's frame by
    // construction and inherits its declaration rather than minting one.  The
    // native MPAS-Limited-Area cull copies exactly two global attributes and
    // this reproduces that byte for byte -- a NATIVE parent declares nothing,
    // so nothing is added and the child's bytes are unchanged.  A parent this
    // generator made declares `rw_coordinate_representation`, and dropping it
    // here would hand a reader binary64 arrays under the binary32 default: a
    // storage tolerance 5.4e8 times too loose, which admits a dvEdge corrupted
    // by a metre.  The declaration is checked against the parent's actual
    // dtype first, so a parent whose attribute and arrays disagree is refused
    // by name here rather than carried forward.
    {
        use crate::staticfile::coordframe;
        let parent_says = parent
            .gattrs
            .iter()
            .find(|a| a.name == coordframe::REPRESENTATION_ATTR)
            .map(|a| match attr_value(a)? {
                rw_store::netcdf_classic::NcAttrValue::Text(t) => Ok(t),
                other => Err(MpasError::Refusal(format!(
                    "parent {} is {other:?}, not text; a frame that cannot be read is a frame                      that would be guessed",
                    coordframe::REPRESENTATION_ATTR
                ))),
            })
            .transpose()?;
        let stored_is_binary64 = parent
            .vars
            .iter()
            .find(|v| v.name == "xCell")
            .map(|v| v.nc_type == raw::NC_DOUBLE)
            .unwrap_or(false);
        let radius = parent
            .gattrs
            .iter()
            .find(|a| a.name == "sphere_radius")
            .and_then(|a| attr_value(a).ok())
            .and_then(|v| match v {
                rw_store::netcdf_classic::NcAttrValue::Doubles(d) => d.first().copied(),
                rw_store::netcdf_classic::NcAttrValue::Floats(f) => f.first().map(|&x| x as f64),
                _ => None,
            })
            .unwrap_or(crate::mesh::geom::EARTH_RADIUS_M);
        let rep = coordframe::verify_declaration(
            "cull parent",
            parent_says.as_deref(),
            stored_is_binary64,
            None,
            radius,
        )?;
        if parent_says.is_some() {
            gattrs.extend(rep.declaration_attributes(radius));
        }
    }

    let mut upstream_static_provenance = None;
    let mut provenance_grid_sha256 = None;
    if let Some(path) = provenance_grid {
        let provenance = parent.gattrs.iter().find(|a| a.name == "rw_static_provenance_json")
            .ok_or_else(|| MpasError::Refusal(
                "--cull-provenance-grid requires a static or vertical artifact with rw_static_provenance_json; a grid has no static build to identify".to_string()
            ))?;
        let source = match attr_value(provenance)? {
            NcAttrValue::Text(text) => serde_json::from_str::<serde_json::Value>(&text)
                .map_err(|e| MpasError::Refusal(format!("static provenance is not JSON: {e}")))?,
            _ => return Err(MpasError::Refusal("static provenance is not text".to_string())),
        };
        let target = RawNc::open(path)?;
        validate_provenance_dimensions(&target, [cell_ids.len(), edge_ids.len(), vertex_ids.len()])?;
        let radius_scale = stored_sphere_radius(&parent)? / stored_sphere_radius(&target)?;
        for (name, ids) in [("Cell", &cell_ids), ("Edge", &edge_ids), ("Vertex", &vertex_ids)] {
            for axis in ["lat", "lon", "x", "y", "z"] {
                let field = format!("{axis}{name}");
                let scale = if matches!(axis, "x" | "y" | "z") { radius_scale } else { 1.0 };
                let before = parent.read_coords(&field)?;
                let after = target.read_coords(&field)?;
                let narrow = parent.var(&field).map(|v| v.nc_type == raw::NC_FLOAT).unwrap_or(false);
                if ids.iter().enumerate().any(|(k, &i)| !same_scaled_word(before[i], after[k], scale, narrow)) {
                    return Err(MpasError::Refusal(format!("provenance grid {field} differs from the regional cut; its hash would identify another mesh")));
                }
            }
        }
        for (field, family, power) in [
            ("dcEdge", "Edge", 1), ("dvEdge", "Edge", 1),
            ("areaCell", "Cell", 2), ("areaTriangle", "Vertex", 2),
            ("kiteAreasOnVertex", "Vertex", 2), ("weightsOnEdge", "Edge", 0),
            ("angleEdge", "Edge", 0), ("meshDensity", "Cell", 0),
        ] {
            let (ids, before_count) = match family {
                "Cell" => (&cell_ids, n_cells), "Edge" => (&edge_ids, n_edges),
                _ => (&vertex_ids, n_vertices),
            };
            let before = parent.read_coords(field)?;
            let after = target.read_coords(field)?;
            if before.len() % before_count != 0 || after.len() != ids.len() * (before.len() / before_count) {
                return Err(MpasError::Refusal(format!("provenance grid {field} has a different shape")));
            }
            let width = before.len() / before_count;
            let scale = match power { 1 => radius_scale, 2 => radius_scale * radius_scale, _ => 1.0 };
            let narrow = parent.var(field).map(|v| v.nc_type == raw::NC_FLOAT).unwrap_or(false);
            for (k, &id) in ids.iter().enumerate() {
                for slot in 0..width {
                    if !same_scaled_word(before[id * width + slot], after[k * width + slot], scale, narrow) {
                        return Err(MpasError::Refusal(format!("provenance grid {field} differs from the regional cut; its hash would identify another metric")));
                    }
                }
            }
        }
        let same_nominal = match (parent.read_coords("nominalMinDc")?.first(), target.read_coords("nominalMinDc")?.first()) {
            (Some(&original), Some(&final_grid)) => same_scaled_word(original, final_grid, radius_scale, true),
            (None, None) => true,
            _ => false,
        };
        if !same_nominal {
            return Err(MpasError::Refusal("provenance grid nominalMinDc identifies another nominal spacing".to_string()));
        }

        for (field, family, map) in [
            ("indexToCellID", "Cell", Some(&cell_map)),
            ("indexToEdgeID", "Edge", Some(&edge_map)),
            ("indexToVertexID", "Vertex", Some(&vertex_map)),
            ("nEdgesOnCell", "Cell", None), ("nEdgesOnEdge", "Edge", None),
            ("cellsOnCell", "Cell", Some(&cell_map)),
            ("edgesOnCell", "Cell", Some(&edge_map)),
            ("verticesOnCell", "Cell", Some(&vertex_map)),
            ("cellsOnEdge", "Edge", Some(&cell_map)),
            ("verticesOnEdge", "Edge", Some(&vertex_map)),
            ("edgesOnEdge", "Edge", Some(&edge_map)),
            ("cellsOnVertex", "Vertex", Some(&cell_map)),
            ("edgesOnVertex", "Vertex", Some(&edge_map)),
        ] {
            let (ids, before_count) = match family {
                "Cell" => (&cell_ids, n_cells), "Edge" => (&edge_ids, n_edges),
                _ => (&vertex_ids, n_vertices),
            };
            let before = parent.read_i32(field)?;
            if before.len() % before_count != 0 {
                return Err(MpasError::Refusal(format!("parent {field} has an invalid row width")));
            }
            let width = before.len() / before_count;
            // PADDING IS NOT TOPOLOGY.  THE BREAKAGE THIS PREVENTS (gpuwm-hex unified-image check,
            // 2026-10-16): `mesh-plan --point ... --generate` cuts the halo's static with the cut grid
            // as its provenance grid.  The native static (rw-mpas-static/v4-native) zeroes the slots
            // past nEdgesOnCell exactly as MPAS's streams do, while a grid file repeats the last
            // neighbour there (the published fill rule), so every slot-for-slot comparison refused
            // ("cellsOnCell differs ... another topology") on a cut that was the same mesh.  The
            // active slots of each ring are compared exactly; slots past a row's count are not.
            let active: Option<Vec<i32>> = match field {
                "cellsOnCell" | "edgesOnCell" | "verticesOnCell" => Some(n_edges_on_cell.clone()),
                "edgesOnEdge" => Some(parent.read_i32("nEdgesOnEdge")?),
                _ => None,
            };
            let mut expected = Vec::with_capacity(ids.len() * width);
            for &id in ids {
                for &value in &before[id * width..(id + 1) * width] {
                    expected.push(if let Some(map) = map { remap(value, map, field)? } else { value });
                }
            }
            let actual = target.read_i32(field)?;
            let same = match &active {
                None => actual == expected,
                Some(counts) => actual.len() == expected.len()
                    && ids.iter().enumerate().all(|(k, &id)| {
                        let used = (counts[id].max(0) as usize).min(width);
                        actual[k * width..k * width + used] == expected[k * width..k * width + used]
                    }),
            };
            if !same {
                return Err(MpasError::Refusal(format!("provenance grid {field} differs from the regional cut; its hash would identify another topology")));
            }
        }
        for (field, mask, ids) in [
            ("bdyMaskCell", &cell_mask, &cell_ids),
            ("bdyMaskEdge", &edge_mask, &edge_ids),
            ("bdyMaskVertex", &vertex_mask, &vertex_ids),
        ] {
            let expected: Vec<i32> = ids.iter().map(|&i| mask[i] - 1).collect();
            if target.read_i32(field)? != expected {
                return Err(MpasError::Refusal(format!("provenance grid {field} differs from the regional cut; its boundary rings identify another mesh")));
            }
        }
        let hash = crate::sha256_file(path)?;
        let canonical = canonical_static_provenance(&source, &hash, [cell_ids.len(), edge_ids.len(), vertex_ids.len()])?;
        gattrs.push(NcAttr::text("rw_static_provenance_json", serde_json::to_string(&canonical)
            .map_err(|e| MpasError::Refusal(format!("cannot serialize regional static provenance: {e}")))?));
        upstream_static_provenance = Some(source);
        provenance_grid_sha256 = Some(hash);
    }

    // Variables: the three masks first, then the parent's variables in parent
    // order, minus any parent bdyMask* (a static parent carries stale ones).
    let mut vars: Vec<NcVarDef> = Vec::with_capacity(parent.vars.len() + 3);
    vars.push(NcVarDef::new("bdyMaskCell", NcType::Int, vec![d_cells]));
    vars.push(NcVarDef::new("bdyMaskEdge", NcType::Int, vec![d_edges]));
    vars.push(NcVarDef::new("bdyMaskVertex", NcType::Int, vec![d_vertices]));

    let copied: Vec<&RawVar> = parent
        .vars
        .iter()
        .filter(|v| !matches!(v.name.as_str(), "bdyMaskCell" | "bdyMaskEdge" | "bdyMaskVertex"))
        .collect();
    for v in &copied {
        let ty = match v.nc_type {
            raw::NC_CHAR => NcType::Char,
            raw::NC_SHORT => NcType::Short,
            raw::NC_INT => NcType::Int,
            raw::NC_FLOAT => NcType::Float,
            raw::NC_DOUBLE => NcType::Double,
            other => {
                return Err(MpasError::Refusal(format!(
                    "parent variable {} is nc_type {other}, which the classic \
                     writer does not carry; the cull cannot reproduce its bytes",
                    v.name
                )))
            }
        };
        // The native attribute rule: try units, then long_name, abandon at
        // the first absence. A variable with long_name but no units gets
        // NEITHER -- that is the tool's measured behaviour, not a choice here.
        let mut attrs: Vec<NcAttr> = Vec::new();
        if let Some(u) = v.attrs.iter().find(|a| a.name == "units") {
            attrs.push(NcAttr {
                name: "units".to_string(),
                value: attr_value(u)?,
            });
            if let Some(l) = v.attrs.iter().find(|a| a.name == "long_name") {
                attrs.push(NcAttr {
                    name: "long_name".to_string(),
                    value: attr_value(l)?,
                });
            }
        }
        vars.push(NcVarDef::new(&v.name, ty, v.dimids.clone()).with_attrs(attrs));
    }

    if out_path.exists() {
        return Err(MpasError::Refusal(format!(
            "{} already exists; a cull never overwrites silently",
            out_path.display()
        )));
    }
    let mut w = NcClassicWriter::create(
        out_path,
        format,
        dims,
        gattrs,
        vars,
        parent.numrecs,
    )
    .map_err(|e| MpasError::Refusal(format!("regional writer: {e}")))?;

    // ---- data -------------------------------------------------------------
    let masked_out = |mask: &[i32], ids: &[usize]| -> Vec<i32> {
        ids.iter().map(|&i| mask[i] - 1).collect()
    };
    w.put("bdyMaskCell", NcData::Ints(&masked_out(&cell_mask, &cell_ids)))
        .map_err(wr)?;
    w.put("bdyMaskEdge", NcData::Ints(&masked_out(&edge_mask, &edge_ids)))
        .map_err(wr)?;
    w.put(
        "bdyMaskVertex",
        NcData::Ints(&masked_out(&vertex_mask, &vertex_ids)),
    )
    .map_err(wr)?;

    // Plan every slab first, raising the copy loop's refusals in its order, then
    // copy the slabs on rayon threads (see `copy_slabs`).
    let mut plans: Vec<SlabPlan> = Vec::new();
    for v in &copied {
        // Which element family does this variable subset over? The native
        // tool tests for nCells first, then nEdges, then nVertices, at ANY
        // axis, and always slices the leading non-record axis.
        let dim_names: Vec<&str> = v.dimids.iter().map(|&d| parent.dims[d].name.as_str()).collect();
        let class = if dim_names.contains(&"nCells") {
            Some((ElemClass::Cell, &cell_ids))
        } else if dim_names.contains(&"nEdges") {
            Some((ElemClass::Edge, &edge_ids))
        } else if dim_names.contains(&"nVertices") {
            Some((ElemClass::Vertex, &vertex_ids))
        } else {
            None
        };

        let reindex_with = INDEXING_FIELDS
            .iter()
            .find(|(n, _)| *n == v.name)
            .map(|&(_, c)| match c {
                ElemClass::Cell => &cell_map,
                ElemClass::Edge => &edge_map,
                ElemClass::Vertex => &vertex_map,
            });

        let records = if v.is_record { parent.numrecs } else { 1 };
        for r in 0..records {
            let slab = parent.slab(v, r)?;
            let rows = match (class, reindex_with) {
                (None, None) => None,
                (None, Some(_)) => {
                    return Err(MpasError::Refusal(format!(
                        "variable {} is an indexing field with no element \
                         dimension; its values cannot be renumbered",
                        v.name
                    )))
                }
                (Some((cls, ids)), maybe_map) => {
                    // The subset axis is the leading non-record axis; the
                    // element dimension must BE that axis, or the native tool
                    // crashes on a shape mismatch and so does this refusal.
                    let lead_axis = if v.is_record { 1 } else { 0 };
                    let lead_dim = v.dimids.get(lead_axis).map(|&d| parent.dims[d].name.as_str());
                    let elem_dim = match cls {
                        ElemClass::Cell => "nCells",
                        ElemClass::Edge => "nEdges",
                        ElemClass::Vertex => "nVertices",
                    };
                    if lead_dim != Some(elem_dim) {
                        return Err(MpasError::Refusal(format!(
                            "variable {} carries {elem_dim} away from its leading \
                             axis ({:?}); the native tool slices the leading axis \
                             regardless and dies on the shape, so the layout is \
                             refused by name instead",
                            v.name, dim_names
                        )));
                    }
                    let n_lead = parent.dims[v.dimids[lead_axis]].len;
                    if n_lead == 0 {
                        return Err(MpasError::Refusal(format!(
                            "variable {} leading dimension is empty", v.name
                        )));
                    }
                    let row_bytes = v.slab_bytes / n_lead;
                    if maybe_map.is_some() && v.nc_type != raw::NC_INT {
                        return Err(MpasError::Refusal(format!(
                            "indexing field {} is not NC_INT", v.name
                        )));
                    }
                    Some(SlabRows {
                        ids: ids.as_slice(),
                        row_bytes,
                        map: maybe_map.map(|m| m.as_slice()),
                    })
                }
            };
            plans.push(SlabPlan { var: v, record: r, slab, rows });
        }
    }

    // The parent's digest (for the receipt) is read on its own thread while the
    // slabs are copied: the copy reads only the pages of the rows it keeps.  A
    // digest the caller declared for this parent (`declare_parent_sha256`) is
    // taken instead of reading the file again.
    let parent_digest = {
        let path = parent_path.to_path_buf();
        let declared = declared_parent_sha256(parent_path);
        std::thread::spawn(move || match declared {
            Some(digest) => Ok(digest),
            None => crate::sha256_file(&path),
        })
    };
    copy_slabs(&mut w, &plans)?;

    w.finish().map_err(wr)?;

    // ---- graph.info -------------------------------------------------------
    let mut graph_sha256 = None;
    if let Some(gp) = graph_path {
        write_graph_info(
            gp,
            &cell_ids,
            &edge_ids,
            &n_edges_on_cell,
            &cells_on_cell,
            &cells_on_edge,
            &cell_map,
            max_edges,
        )?;
        graph_sha256 = Some(crate::sha256_file(gp)?);
    }

    let parent_sha256 = parent_digest.join().map_err(|_| {
        MpasError::Refusal("the parent digest thread panicked".to_string())
    })??;

    let region_cells = cell_ids.len();
    let region_edges = edge_ids.len();
    let region_vertices = vertex_ids.len();
    let mut ring_edge_counts = [0usize; 8];
    for &i in &edge_ids {
        ring_edge_counts[(edge_mask[i] - 1) as usize] += 1;
    }
    let mut ring_vertex_counts = [0usize; 8];
    for &i in &vertex_ids {
        ring_vertex_counts[(vertex_mask[i] - 1) as usize] += 1;
    }

    Ok(CullReceipt {
        engine: concat!("rw-mpas ", env!("CARGO_PKG_VERSION"), " (rust)").to_string(),
        parent_file: parent_path.display().to_string(),
        parent_sha256,
        region: shape.clone(),
        parent_cells: n_cells,
        parent_edges: n_edges,
        parent_vertices: n_vertices,
        region_cells,
        region_edges,
        region_vertices,
        euler_v_minus_e_plus_f: region_vertices as i64 - region_edges as i64 + region_cells as i64,
        mark,
        ring_edge_counts,
        ring_vertex_counts,
        native_wrap_divergence,
        output_file: out_path.display().to_string(),
        output_bytes: std::fs::metadata(out_path)?.len(),
        output_sha256: crate::sha256_file(out_path)?,
        graph_file: graph_path.map(|p| p.display().to_string()),
        graph_sha256,
        upstream_static_provenance,
        provenance_grid_sha256,
    })
}

/// Whether a parent word is the provenance grid's word at the parent's radius.
///
/// A binary64 parent must equal `after * scale` to the bit. A binary32 parent may hold either of the
/// two exact single-rounding routes from a binary64 unit-sphere grid to a binary32 Earth-radius file:
/// `f32(after * scale)` (this crate's static builder scales in binary64 and stores once) or
/// `f32(after) * f32(scale)` in binary32 (native MPAS init_atmosphere, single precision, reads the grid
/// into real(4) and then multiplies by the radius). THE BREAKAGE THIS PREVENTS (hex shapes study,
/// 2026-10-23): `woof hex cull --parent-grid x1.163842.grid.nc --parent-static
/// x1.163842.native.static.nc` refused the static cut with "provenance grid xCell differs" on the
/// same mesh, because the native static's xCell is the second route (41,399 of 163,842 words differ
/// from the first by one binary32 unit; 0 differ from the second, and likewise for every scaled
/// field). Both routes are exact arithmetic on the same grid word, so another mesh still refuses.
fn same_scaled_word(original: f64, final_grid: f64, scale: f64, narrow: bool) -> bool {
    if narrow {
        let want = (original as f32).to_bits();
        want == ((final_grid * scale) as f32).to_bits()
            || want == ((final_grid as f32) * (scale as f32)).to_bits()
    } else {
        original.to_bits() == (final_grid * scale).to_bits()
    }
}

fn stored_sphere_radius(file: &RawNc) -> MpasResult<f64> {
    let attribute = file.gattrs.iter().find(|a| a.name == "sphere_radius")
        .ok_or_else(|| MpasError::Refusal("provenance grid has no sphere_radius".to_string()))?;
    let radius = match attr_value(attribute)? {
        NcAttrValue::Floats(values) => values.first().map(|&v| v as f64),
        NcAttrValue::Doubles(values) => values.first().copied(),
        _ => None,
    }.filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| MpasError::Refusal("provenance sphere_radius is not a positive floating value".to_string()))?;
    Ok(radius)
}

fn validate_provenance_dimensions(target: &RawNc, counts: [usize; 3]) -> MpasResult<()> {
    for (dimension, count) in [("nCells", counts[0]), ("nEdges", counts[1]), ("nVertices", counts[2])] {
        if target.dim_len(dimension)? != count {
            return Err(MpasError::Refusal(format!(
                "provenance grid has the wrong {dimension}; its hash would identify another regional mesh"
            )));
        }
    }
    Ok(())
}

fn canonical_static_provenance(
    source: &serde_json::Value,
    grid_sha256: &str,
    counts: [usize; 3],
) -> MpasResult<serde_json::Value> {
    let mut canonical = source.as_object().cloned().ok_or_else(||
        MpasError::Refusal("static provenance must be a JSON object".to_string()))?;
    // This count belongs to the working mesh, not to the retained cut. Its
    // truthful value is kept with the upstream identity in the sidecar.
    canonical.remove("gwd_variance_smoothed_cells");
    canonical.insert("schema".to_string(), serde_json::json!("rw-mpas-static/cull-v1"));
    canonical.insert("grid_sha256".to_string(), serde_json::json!(grid_sha256));
    for (key, count) in [("n_cells", counts[0]), ("n_edges", counts[1]), ("n_vertices", counts[2])] {
        canonical.insert(key.to_string(), serde_json::json!(count));
    }
    canonical.insert("upstream_build_provenance".to_string(), serde_json::json!("cull-receipt"));
    Ok(serde_json::Value::Object(canonical))
}

fn wr(e: rw_store::error::RwStoreError) -> MpasError {
    MpasError::Refusal(format!("regional writer: {e}"))
}

/// Reindex one stored value through a renumber map. Stored 0 stays 0 -- the
/// documented divergence from the native tool's numpy wrap; see the module
/// docs and [`CullReceipt::native_wrap_divergence`].
#[inline]
fn remap(old: i32, map: &[i32], name: &str) -> MpasResult<i32> {
    if old == 0 {
        return Ok(0);
    }
    if old < 0 || old as usize > map.len() {
        return Err(MpasError::Refusal(format!(
            "{name} carries index {old}, outside 1..={}; the parent's own \
             connectivity is broken and no cull of it can be right",
            map.len()
        )));
    }
    Ok(map[(old - 1) as usize])
}

/// Push one slab of raw big-endian bytes through the typed writer.
/// A parent digest declared by the caller: (canonical path, lowercase sha256).
static DECLARED_PARENT_SHA256: std::sync::Mutex<Option<(std::path::PathBuf, String)>> =
    std::sync::Mutex::new(None);

/// Declare the SHA-256 of a parent the caller already holds for this file
/// version, so a cut of that parent writes it to its receipt without reading
/// the file again.
///
/// THE COST THIS REMOVES (North America 3 km blend, 30 Nov 2026): the receipt's
/// parent digest of a 190 GB start is one SHA-256 stream, about 100 s on one
/// core, while the start's own producer had hashed the same file minutes
/// earlier.  The caller (gpuwm-hex's cull door) declares only a digest its
/// version-keyed cache holds for the file as it is now (device, inode, size,
/// mtime, ctime: `hexcore.file_digest`); the receipt's value is the same.
pub fn declare_parent_sha256(path: &Path, sha256: &str) -> MpasResult<()> {
    let digest = sha256.trim().to_ascii_lowercase();
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(MpasError::Refusal(format!(
            "--cull-parent-sha256 {sha256:?} is not a 64-digit hexadecimal SHA-256"
        )));
    }
    let canonical = path.canonicalize()?;
    *DECLARED_PARENT_SHA256.lock().unwrap_or_else(|e| e.into_inner()) = Some((canonical, digest));
    Ok(())
}

fn declared_parent_sha256(path: &Path) -> Option<String> {
    let canonical = path.canonicalize().ok()?;
    let held = DECLARED_PARENT_SHA256.lock().unwrap_or_else(|e| e.into_inner());
    held.as_ref().filter(|(p, _)| *p == canonical).map(|(_, d)| d.clone())
}

/// The rows of one parent slab a cut keeps: positions `ids` of `row_bytes`
/// each, renumbered through `map` for an indexing field.
#[derive(Clone, Copy)]
struct SlabRows<'p> {
    ids: &'p [usize],
    row_bytes: usize,
    map: Option<&'p [i32]>,
}

/// One slab of the output: a parent variable's record, whole or by rows.
struct SlabPlan<'p> {
    var: &'p RawVar,
    record: u64,
    slab: &'p [u8],
    rows: Option<SlabRows<'p>>,
}

impl SlabPlan<'_> {
    fn out_bytes(&self) -> usize {
        match &self.rows {
            None => self.slab.len(),
            Some(rows) => rows.ids.len() * rows.row_bytes,
        }
    }
}

/// Bytes of slab buffers the copy holds at once (each slab is held decoded and
/// encoded, so twice its size), unless one slab alone needs more.
/// `RW_MPAS_CULL_BUFFER_GIB` changes it.
fn cull_buffer_bytes() -> usize {
    std::env::var("RW_MPAS_CULL_BUFFER_GIB")
        .ok()
        .and_then(|text| text.trim().parse::<f64>().ok())
        .filter(|gib| *gib > 0.0)
        .map(|gib| (gib * (1u64 << 30) as f64) as usize)
        .unwrap_or(8 << 30)
}

/// Copy every planned slab into the writer, on rayon threads.
///
/// THE COST THIS REMOVES (North America 3 km blend, 13.4 M-cell parent, 190 GB
/// start, 30 Nov 2026): every variable was gathered row by row, decoded and
/// re-encoded on one thread, then written, one variable after another, while
/// the machine's other cores waited.  Here the slabs are written by
/// `NcClassicWriter::put_parallel` (each at its own offset; the file holds the
/// same bytes as `put`/`put_record` in turn) and each slab's rows are gathered
/// on rayon threads, in batches whose buffers stay within `cull_buffer_bytes`.
/// The words are the parent's: decoded from big-endian and encoded back, exactly
/// as `put_raw` did, renumbered through the same `remap`.
fn copy_slabs(w: &mut NcClassicWriter, plans: &[SlabPlan<'_>]) -> MpasResult<()> {
    #[cfg(test)]
    if SERIAL_REFERENCE.load(std::sync::atomic::Ordering::SeqCst) {
        return copy_slabs_serial(w, plans);
    }
    #[allow(unused_mut)]
    let mut budget = cull_buffer_bytes();
    #[cfg(test)]
    if TEST_BUFFER_BYTES.load(std::sync::atomic::Ordering::SeqCst) > 0 {
        budget = TEST_BUFFER_BYTES.load(std::sync::atomic::Ordering::SeqCst);
    }
    let failure: std::sync::Mutex<Option<MpasError>> = std::sync::Mutex::new(None);
    let mut start = 0;
    while start < plans.len() {
        let mut end = start;
        let mut held = 0usize;
        while end < plans.len() && (end == start || held + 2 * plans[end].out_bytes() <= budget) {
            held += 2 * plans[end].out_bytes();
            end += 1;
        }
        let batch = &plans[start..end];
        let jobs: Vec<(&str, Option<u64>)> = batch
            .iter()
            .map(|p| (p.var.name.as_str(), p.var.is_record.then_some(p.record)))
            .collect();
        let result = w.put_parallel(&jobs, |i| match gather_slab(&batch[i]) {
            Ok(owned) => Ok(NcSlab::Owned(owned)),
            Err(error) => {
                let text = error.to_string();
                failure.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(error);
                Err(rw_store::error::RwStoreError::Format(text))
            }
        });
        if let Err(error) = result {
            if let Some(first) = failure.lock().unwrap_or_else(|e| e.into_inner()).take() {
                return Err(first);
            }
            return Err(wr(error));
        }
        start = end;
    }
    Ok(())
}

/// The copy as it was before `copy_slabs`: one slab after another on one thread,
/// rows gathered as bytes and handed to `put_raw`.  Tests hold the parallel copy
/// to its bytes.
#[cfg(test)]
static SERIAL_REFERENCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// A buffer bound for tests (0: `cull_buffer_bytes`).
#[cfg(test)]
static TEST_BUFFER_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
fn copy_slabs_serial(w: &mut NcClassicWriter, plans: &[SlabPlan<'_>]) -> MpasResult<()> {
    for plan in plans {
        let out_bytes: Vec<u8> = match &plan.rows {
            None => plan.slab.to_vec(),
            Some(SlabRows { ids, row_bytes, map: None }) => {
                let mut out = Vec::with_capacity(ids.len() * row_bytes);
                for &i in ids.iter() {
                    out.extend_from_slice(&plan.slab[i * row_bytes..(i + 1) * row_bytes]);
                }
                out
            }
            Some(SlabRows { ids, row_bytes, map: Some(map) }) => {
                let mut out = Vec::with_capacity(ids.len() * row_bytes);
                for &i in ids.iter() {
                    let row = &plan.slab[i * row_bytes..(i + 1) * row_bytes];
                    for c in row.chunks_exact(4) {
                        let new = remap(i32::from_be_bytes(c.try_into().unwrap()), map, &plan.var.name)?;
                        out.extend_from_slice(&new.to_be_bytes());
                    }
                }
                out
            }
        };
        put_raw(w, plan.var, plan.record, &out_bytes)?;
    }
    Ok(())
}

/// Rows of big-endian words gathered from `slab` (all of it when `ids` is None),
/// decoded by `decode`, on rayon threads in blocks of about 64 Ki words.
fn gather_words<T, F>(slab: &[u8], rows: Option<&SlabRows<'_>>, width: usize, decode: F) -> Vec<T>
where
    T: Copy + Default + Send + Sync,
    F: Fn(&[u8]) -> T + Sync,
{
    use rayon::prelude::*;
    let (ids, row_bytes) = match rows {
        Some(rows) => (Some(rows.ids), rows.row_bytes),
        None => (None, slab.len()),
    };
    let row_words = row_bytes / width;
    let count = ids.map(|ids| ids.len()).unwrap_or(if row_bytes == 0 { 0 } else { 1 });
    let mut out = vec![T::default(); count * row_words];
    if row_words == 0 {
        return out;
    }
    let rows_per_block = ((1usize << 16) / row_words).max(1);
    out.par_chunks_mut(rows_per_block * row_words)
        .enumerate()
        .for_each(|(block, dst)| {
            let first = block * rows_per_block;
            for (k, row) in dst.chunks_mut(row_words).enumerate() {
                let i = ids.map(|ids| ids[first + k]).unwrap_or(first + k);
                let src = &slab[i * row_bytes..i * row_bytes + row_words * width];
                for (d, c) in row.iter_mut().zip(src.chunks_exact(width)) {
                    *d = decode(c);
                }
            }
        });
    out
}

/// One output slab, decoded to the writer's typed form (the words `put_raw` hands it).
fn gather_slab(plan: &SlabPlan<'_>) -> MpasResult<NcOwned> {
    use rayon::prelude::*;
    let rows = plan.rows.as_ref();
    if let Some(SlabRows { map: Some(map), ids, row_bytes }) = rows {
        let row_words = row_bytes / 4;
        let mut out = vec![0i32; ids.len() * row_words];
        if row_words > 0 {
            let rows_per_block = ((1usize << 16) / row_words).max(1);
            out.par_chunks_mut(rows_per_block * row_words)
                .enumerate()
                .try_for_each(|(block, dst)| -> MpasResult<()> {
                    let first = block * rows_per_block;
                    for (k, row) in dst.chunks_mut(row_words).enumerate() {
                        let i = ids[first + k];
                        let src = &plan.slab[i * row_bytes..(i + 1) * row_bytes];
                        for (d, c) in row.iter_mut().zip(src.chunks_exact(4)) {
                            *d = remap(i32::from_be_bytes(c.try_into().unwrap()), map, &plan.var.name)?;
                        }
                    }
                    Ok(())
                })?;
        }
        return Ok(NcOwned::Ints(out));
    }
    let slab = plan.slab;
    Ok(match plan.var.nc_type {
        raw::NC_CHAR => NcOwned::Chars(gather_words(slab, rows, 1, |c| c[0])),
        raw::NC_SHORT => NcOwned::Shorts(gather_words(slab, rows, 2, |c| i16::from_be_bytes(c.try_into().unwrap()))),
        raw::NC_INT => NcOwned::Ints(gather_words(slab, rows, 4, |c| i32::from_be_bytes(c.try_into().unwrap()))),
        raw::NC_FLOAT => NcOwned::Floats(gather_words(slab, rows, 4, |c| f32::from_be_bytes(c.try_into().unwrap()))),
        raw::NC_DOUBLE => NcOwned::Doubles(gather_words(slab, rows, 8, |c| f64::from_be_bytes(c.try_into().unwrap()))),
        other => {
            return Err(MpasError::Refusal(format!(
                "parent variable {} is nc_type {other}, which the classic \
                 writer does not carry; the cull cannot reproduce its bytes",
                plan.var.name
            )))
        }
    })
}

#[cfg(test)]
fn put_raw(
    w: &mut NcClassicWriter,
    v: &RawVar,
    record: u64,
    bytes: &[u8],
) -> MpasResult<()> {
    let res = match v.nc_type {
        raw::NC_CHAR => {
            let data = bytes.to_vec();
            if v.is_record {
                w.put_record(&v.name, record, NcData::Chars(&data))
            } else {
                w.put(&v.name, NcData::Chars(&data))
            }
        }
        raw::NC_SHORT => {
            let data: Vec<i16> = bytes
                .chunks_exact(2)
                .map(|c| i16::from_be_bytes(c.try_into().unwrap()))
                .collect();
            if v.is_record {
                w.put_record(&v.name, record, NcData::Shorts(&data))
            } else {
                w.put(&v.name, NcData::Shorts(&data))
            }
        }
        raw::NC_INT => {
            let data: Vec<i32> = bytes
                .chunks_exact(4)
                .map(|c| i32::from_be_bytes(c.try_into().unwrap()))
                .collect();
            if v.is_record {
                w.put_record(&v.name, record, NcData::Ints(&data))
            } else {
                w.put(&v.name, NcData::Ints(&data))
            }
        }
        raw::NC_FLOAT => {
            let data: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|c| f32::from_be_bytes(c.try_into().unwrap()))
                .collect();
            if v.is_record {
                w.put_record(&v.name, record, NcData::Floats(&data))
            } else {
                w.put(&v.name, NcData::Floats(&data))
            }
        }
        raw::NC_DOUBLE => {
            let data: Vec<f64> = bytes
                .chunks_exact(8)
                .map(|c| f64::from_be_bytes(c.try_into().unwrap()))
                .collect();
            if v.is_record {
                w.put_record(&v.name, record, NcData::Doubles(&data))
            } else {
                w.put(&v.name, NcData::Doubles(&data))
            }
        }
        other => {
            return Err(MpasError::Refusal(format!(
                "variable {} nc_type {other} cannot be written", v.name
            )))
        }
    };
    res.map_err(wr)
}

fn attr_value(a: &RawAttr) -> MpasResult<NcAttrValue> {
    Ok(match a.nc_type {
        raw::NC_CHAR => NcAttrValue::Text(String::from_utf8(a.value.clone()).map_err(|_| {
            MpasError::Refusal(format!(
                "attribute {} carries non-UTF-8 text; the classic writer takes a \
                 String and would alter the bytes",
                a.name
            ))
        })?),
        raw::NC_INT => NcAttrValue::Ints(
            a.value
                .chunks_exact(4)
                .map(|c| i32::from_be_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        raw::NC_FLOAT => NcAttrValue::Floats(
            a.value
                .chunks_exact(4)
                .map(|c| f32::from_be_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        raw::NC_DOUBLE => NcAttrValue::Doubles(
            a.value
                .chunks_exact(8)
                .map(|c| f64::from_be_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        other => {
            return Err(MpasError::Refusal(format!(
                "attribute {} is nc_type {other}, which the classic writer has no \
                 value variant for; its bytes cannot be reproduced",
                a.name
            )))
        }
    })
}

/// The native tool's `create_graph_file`, from the REGIONAL arrays: first
/// line `nCells nEdgesInterior`, then per cell its present neighbours, each
/// followed by one space, LF line endings.
#[allow(clippy::too_many_arguments)]
fn write_graph_info(
    path: &Path,
    cell_ids: &[usize],
    edge_ids: &[usize],
    n_edges_on_cell: &[i32],
    cells_on_cell: &[i32],
    cells_on_edge: &[i32],
    cell_map: &[i32],
    max_edges: usize,
) -> MpasResult<()> {
    let mut interior = 0usize;
    for &e in edge_ids {
        let a = remap(cells_on_edge[e * 2], cell_map, "cellsOnEdge")?;
        let b = remap(cells_on_edge[e * 2 + 1], cell_map, "cellsOnEdge")?;
        if a > 0 && b > 0 {
            interior += 1;
        }
    }
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(format!("{} {}\n", cell_ids.len(), interior).as_bytes());
    for &c in cell_ids {
        for s in 0..n_edges_on_cell[c] as usize {
            let v = remap(cells_on_cell[c * max_edges + s], cell_map, "cellsOnCell")?;
            if v > 0 {
                out.extend_from_slice(v.to_string().as_bytes());
                out.push(b' ');
            }
        }
        out.push(b'\n');
    }
    let mut f = std::fs::File::create(path)?;
    f.write_all(&out)?;
    f.flush()?;
    Ok(())
}


#[cfg(test)]
mod canonical_static_provenance_tests {
    use super::{canonical_static_provenance, validate_provenance_dimensions, RawNc};
    use rw_store::netcdf_classic::{NcClassicWriter, NcDim, NcFormat};

    #[test]
    fn a_netcdf_grid_uses_nvertices_and_rejects_a_different_element_count() {
        let path = std::env::temp_dir().join(format!("rw-mpas-provenance-dimensions-{}.nc", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut writer = NcClassicWriter::create(&path, NcFormat::Offset64,
            vec![NcDim::fixed("nCells", 10), NcDim::fixed("nEdges", 30), NcDim::fixed("nVertices", 21)],
            Vec::new(), Vec::new(), 0).unwrap();
        writer.finish().unwrap();
        let grid = RawNc::open(&path).unwrap();
        validate_provenance_dimensions(&grid, [10, 30, 21]).unwrap();
        let wrong = validate_provenance_dimensions(&grid, [10, 30, 22]).unwrap_err();
        assert!(wrong.to_string().contains("wrong nVertices"));
        std::fs::remove_file(&path).unwrap();
    }


    #[test]
    fn final_identity_is_independent_of_the_working_mesh_and_keeps_invariants() {
        let a = serde_json::json!({"schema":"old", "grid_sha256":"global",
            "n_cells":1000, "n_edges":3000, "n_vertices":2002,
            "gwd_variance_smoothed_cells":20, "engine":"rw-mpas", "nominal_dx_m":937.5});
        let mut b = a.clone();
        b["grid_sha256"] = serde_json::json!("halo");
        b["n_cells"] = serde_json::json!(100);
        b["gwd_variance_smoothed_cells"] = serde_json::json!(4);
        let out = canonical_static_provenance(&a, "final-grid", [10, 30, 21]).unwrap();
        assert_eq!(out, canonical_static_provenance(&b, "final-grid", [10, 30, 21]).unwrap());
        assert_eq!(out["grid_sha256"], "final-grid");
        assert_eq!(out["n_cells"], 10);
        assert_eq!(out["nominal_dx_m"], 937.5);
        assert!(out.get("gwd_variance_smoothed_cells").is_none());
        assert_eq!(a["gwd_variance_smoothed_cells"], 20);
    }
}

#[cfg(test)]
mod same_scaled_word_tests {
    use super::same_scaled_word;

    /// The native static's route (binary32 read, binary32 multiply) and this
    /// crate's (binary64 multiply, one store) both identify the grid word;
    /// a word one binary32 unit off both does not.
    #[test]
    fn both_single_rounding_routes_match_and_another_word_does_not() {
        let radius = 6_371_229.0f64;
        let mut native_only = 0;
        for k in 1..20_000u32 {
            let unit = (k as f64 * 0.618_033_988_749_895).fract() * 2.0 - 1.0;
            let native = ((unit as f32) * (radius as f32)) as f64;
            let builder = ((unit * radius) as f32) as f64;
            assert!(same_scaled_word(native, unit, radius, true));
            assert!(same_scaled_word(builder, unit, radius, true));
            if native.to_bits() != builder.to_bits() {
                native_only += 1;
                let off = f32::from_bits((native as f32).to_bits() + 1) as f64;
                if off.to_bits() != builder.to_bits() {
                    assert!(!same_scaled_word(off, unit, radius, true));
                }
            }
            assert!(!same_scaled_word(unit * radius * (1.0 + 1e-6), unit, radius, true));
            assert!(same_scaled_word(unit * radius, unit, radius, false));
        }
        assert!(native_only > 0, "the two routes never differed, so nothing was tested");
    }
}


#[cfg(test)]
mod parallel_copy_tests {
    //! The parallel copy writes the serial copy's bytes, on a grid parent and on
    //! a start-like parent (record variables over two records, characters,
    //! shorts, floats, doubles, renumbered connectivity), whatever the buffer.
    use super::{attr_value, cull_file, cull_file_marked_on, declare_parent_sha256, put_raw, RawNc, SERIAL_REFERENCE, TEST_BUFFER_BYTES};
    use crate::mesh::density::{MeshSpec, Shape};
    use crate::mesh::emit::{write_grid, Provenance};
    use crate::mesh::{generate, GenerateRequest, LloydOptions};
    use rw_store::netcdf_classic::{NcAttr, NcClassicWriter, NcData, NcDim, NcFormat, NcType, NcVarDef};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::Ordering;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rw_mpas_cull_parallel_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        let _ = std::fs::remove_file(&path);
        path
    }

    fn grid() -> PathBuf {
        grid_named("parent.grid.nc")
    }

    fn grid_named(name: &str) -> PathBuf {
        let request = GenerateRequest {
            spec: MeshSpec::uniform(480.0),
            target_cells: Some(2562),
            lloyd: LloydOptions { tolerance: 3e-3, max_sweeps: 200, ..Default::default() },
            sizing_samples: 20_000,
            ..Default::default()
        };
        let out = generate(&request, |_| {}).unwrap();
        let path = scratch(name);
        write_grid(&out.mesh, &path, &Provenance::default(), true).unwrap();
        path
    }

    /// The grid's variables plus start-like record variables, two records.
    fn start_like(grid: &Path) -> PathBuf {
        let g = RawNc::open(grid).unwrap();
        let (cells, edges) = (g.dim_len("nCells").unwrap(), g.dim_len("nEdges").unwrap());
        let mut dims: Vec<NcDim> = g.dims.iter().map(|d| NcDim::fixed(&d.name, d.len)).collect();
        let base = dims.len();
        dims.push(NcDim::record("Time"));
        dims.push(NcDim::fixed("nVertLevels", 5));
        dims.push(NcDim::fixed("StrLen", 64));
        let id = |name: &str| g.dims.iter().position(|d| d.name == name).unwrap();
        let gattrs: Vec<NcAttr> = g.gattrs.iter()
            .filter(|a| a.name == "on_a_sphere" || a.name == "sphere_radius")
            .map(|a| NcAttr { name: a.name.clone(), value: attr_value(a).unwrap() })
            .collect();
        let ty = |t: u32| match t { 2 => NcType::Char, 3 => NcType::Short, 4 => NcType::Int, 5 => NcType::Float, _ => NcType::Double };
        let mut vars: Vec<NcVarDef> = g.vars.iter().map(|v| NcVarDef::new(&v.name, ty(v.nc_type), v.dimids.clone())).collect();
        vars.push(NcVarDef::new("xtime", NcType::Char, vec![base, base + 2]));
        vars.push(NcVarDef::new("theta", NcType::Float, vec![base, id("nCells"), base + 1]));
        vars.push(NcVarDef::new("u", NcType::Double, vec![base, id("nEdges"), base + 1]));
        vars.push(NcVarDef::new("isltyp_s", NcType::Short, vec![id("nCells")]));
        let path = scratch("parent.start.nc");
        let mut w = NcClassicWriter::create(&path, NcFormat::Data64, dims, gattrs, vars, 2).unwrap();
        for v in &g.vars {
            put_raw(&mut w, v, 0, g.slab(v, 0).unwrap()).unwrap();
        }
        for r in 0..2u64 {
            let mut stamp = format!("2026-11-30_{:02}:00:00", 12 + r).into_bytes();
            stamp.resize(64, 0);
            w.put_record("xtime", r, NcData::Chars(&stamp)).unwrap();
            let theta: Vec<f32> = (0..cells * 5).map(|i| 290.0 + (i as f32 * 0.37 + r as f32).sin() * 9.0).collect();
            let mut theta = theta;
            theta[7] = -0.0;
            theta[11] = f32::from_bits(0x7fc0_1234);
            w.put_record("theta", r, NcData::Floats(&theta)).unwrap();
            let u: Vec<f64> = (0..edges * 5).map(|i| ((i as f64) * 0.011 - r as f64).cos() * 20.0).collect();
            w.put_record("u", r, NcData::Doubles(&u)).unwrap();
        }
        let shorts: Vec<i16> = (0..cells).map(|i| (i % 17) as i16 - 3).collect();
        w.put("isltyp_s", NcData::Shorts(&shorts)).unwrap();
        w.finish().unwrap();
        path
    }

    fn cut(parent: &Path, mark: Option<&Path>, label: &str, serial: bool, buffer: usize) -> Vec<u8> {
        SERIAL_REFERENCE.store(serial, Ordering::SeqCst);
        TEST_BUFFER_BYTES.store(buffer, Ordering::SeqCst);
        let out = scratch(&format!("{label}.nc"));
        let shape = Shape::Cap { center_deg: [40.0, -100.0], radius_km: 2500.0 };
        match mark {
            None => cull_file(parent, &shape, &out, None).unwrap(),
            Some(m) => cull_file_marked_on(parent, &shape, &out, None, None, Some(m)).unwrap(),
        };
        SERIAL_REFERENCE.store(false, Ordering::SeqCst);
        TEST_BUFFER_BYTES.store(0, Ordering::SeqCst);
        std::fs::read(&out).unwrap()
    }

    #[test]
    fn the_parallel_copy_writes_the_serial_copys_bytes() {
        let grid = grid();
        let start = start_like(&grid);
        for (parent, mark, label) in [(&grid, None, "grid"), (&start, Some(grid.as_path()), "start")] {
            let serial = cut(parent, mark, &format!("{label}-serial"), true, 0);
            let parallel = cut(parent, mark, &format!("{label}-parallel"), false, 0);
            let one_slab_at_a_time = cut(parent, mark, &format!("{label}-tiny"), false, 1);
            assert!(serial.len() > 1000, "{label}: the cut wrote almost nothing");
            assert!(serial == parallel, "{label}: the parallel copy differs from the serial copy");
            assert!(serial == one_slab_at_a_time, "{label}: a one-slab buffer changed the bytes");
        }
    }

    #[test]
    fn a_declared_parent_digest_is_written_for_that_parent_only() {
        let parent = grid_named("declared.grid.nc");
        let shape = Shape::Cap { center_deg: [10.0, 20.0], radius_km: 2000.0 };
        let real = crate::sha256_file(&parent).unwrap();
        let first = cull_file(&parent, &shape, &scratch("declared-a.nc"), None).unwrap();
        assert_eq!(first.parent_sha256, real);
        let declared = "AB".repeat(32);
        declare_parent_sha256(&parent, &declared).unwrap();
        let second = cull_file(&parent, &shape, &scratch("declared-b.nc"), None).unwrap();
        assert_eq!(second.parent_sha256, "ab".repeat(32));
        assert_eq!(second.output_sha256, first.output_sha256);
        assert!(declare_parent_sha256(&parent, "abc").is_err());
    }

    #[test]
    fn nearest_cell_terminates_on_equidistant_neighbour_tie() {
        let lat = [0.1f64, -0.1];
        let lon = [0.0f64, 0.0];
        let n_edges = [1i32, 1];
        let coc = [2i32, 1];
        let topo = crate::mesh::cull::CellTopo {
            n_cells: 2,
            max_edges: 1,
            lat: &lat,
            lon: &lon,
            n_edges_on_cell: &n_edges,
            cells_on_cell: &coc,
        };
        assert_eq!(topo.nearest_cell(0.0, 0.0), 0);
    }

    #[test]
    fn nearest_cell_keeps_the_tool_rule_on_a_tie_between_two_closer_neighbours() {
        // Cells 1 and 2 are the same distance from the target and both nearer
        // than cell 0. The tool's rule ('at least as close') takes the later
        // one, cell 2, and the walk ends there. A rule that breaks ties by the
        // lower cell id would end on cell 1 and move the regional cut.
        let lat = [1.0f64, 0.0, 0.0];
        let lon = [0.0f64, -0.1, 0.1];
        let n_edges = [2i32, 1, 1];
        let coc = [2i32, 3, 1, 0, 1, 0];
        let topo = crate::mesh::cull::CellTopo {
            n_cells: 3,
            max_edges: 2,
            lat: &lat,
            lon: &lon,
            n_edges_on_cell: &n_edges,
            cells_on_cell: &coc,
        };
        assert_eq!(topo.nearest_cell(0.0, 0.0), 2);
    }
}
