//! One forecast hour, read once from its history, held on the mesh's cells, and served per view as the work frame
//! would hold it.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use super::maps::{StoreMaps, ViewMap, OFF_POINT};
use super::KeepError;
use crate::convert::{RADAR_U_EARTH, RADAR_V_EARTH, WRF_GRAVITY, WRF_THETA_REFERENCE_K};
use crate::fieldmap::{FieldSource, Rank, CELL_LINEAR_FIELDS, FIELD_MAP, RECORD_FIELD_SET};
use crate::history::{assert_mesh_agrees, expected_levels, read_init_fields, HistoryRead, MpasFrame};
use crate::weights::OFF_MESH_FILL;

/// How the cells remap fills a grid point from the mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemapKind {
    /// The value of the cell the point falls in.
    Cell,
    /// Barycentric on the mesh's own triangles (the model-level winds, `fieldmap::CELL_LINEAR_FIELDS`).
    Linear,
}

/// The frame variables a keep asks for, by their work-frame (WRF) names: `T`, `QVAPOR`, `U`, `MPAS_REFL10CM_1KM`,
/// `RADAR_U_EARTH`, ... What a variable is made from is read with it: `HGT` reads `PHB` (the frame's terrain is
/// zgrid's ground), `RADAR_U_EARTH`/`RADAR_V_EARTH` read `U`/`V`, `REFC` reads `CUPREC` (the convective reflectivity
/// joins it before any remap).
#[derive(Debug, Clone)]
pub struct FieldSet {
    names: Option<BTreeSet<String>>,
}

impl FieldSet {
    pub fn from_names(names: &[&str]) -> FieldSet {
        let mut set: BTreeSet<String> = names.iter().map(|n| n.to_string()).collect();
        for (name, needs) in [
            ("HGT", "PHB"),
            (RADAR_U_EARTH, "U"),
            (RADAR_V_EARTH, "V"),
            ("REFC", "CUPREC"),
        ] {
            if set.contains(name) {
                set.insert(needs.to_string());
            }
        }
        FieldSet { names: Some(set) }
    }

    /// Every variable the record frame carries.
    pub fn all() -> FieldSet {
        FieldSet { names: None }
    }

    pub fn wants(&self, name: &str) -> bool {
        self.names.as_ref().map_or(true, |s| s.contains(name))
    }

    /// Whether any asked-for name is `prefix` or begins with it (a record plane's soil layers and pressure levels
    /// are read from one history variable).
    pub fn wants_prefix(&self, prefix: &str) -> bool {
        self.names.as_ref().map_or(true, |s| s.iter().any(|n| n.starts_with(prefix)))
    }
}

/// What the hour is, without hashing it a second time: the file's size and modification time, the durable mark's
/// when the forecast wrote one (and its digest when the mark carries one).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HourIdentity {
    pub path: PathBuf,
    pub bytes: u64,
    pub mtime_ns: i128,
    /// The writer's digest, when its durable mark names one.
    pub writer_sha256: Option<String>,
    /// Whether a durable mark stood beside the history and agreed with its size.
    pub durable_mark: bool,
    /// The mark's own modification time when it differs from the file's (a file touched after its mark, as the
    /// kept 25 Nov 18Z variable-mesh run's are, by about 157 s): recorded, not refused, as the store keeps it today.
    pub mark_mtime_ns: Option<i128>,
}

/// One hour, read once, on the mesh's cells.
pub struct HourSource<'m> {
    maps: &'m StoreMaps,
    frame: MpasFrame,
    identity: HourIdentity,
    pub read_seconds: f64,
}

fn mtime_ns(meta: &std::fs::Metadata) -> i128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i128)
        .unwrap_or(-1)
}

/// The history's identity (the store's `_source_key`: name, size, mtime), refused when its durable mark
/// (`<history>.durable.json`) names another size. THE BREAKAGE THIS PREVENTS: keeping a frame that is not whole (a
/// writer still appending, or a copy cut short), whose cells would be read from a half-written file.
pub fn hour_identity(history: &Path) -> Result<HourIdentity, KeepError> {
    let meta = std::fs::metadata(history)?;
    let bytes = meta.len();
    let mtime = mtime_ns(&meta);
    let mark = history.with_file_name(format!(
        "{}.durable.json",
        history.file_name().and_then(|n| n.to_str()).unwrap_or_default()
    ));
    let mut identity = HourIdentity {
        path: history.to_path_buf(),
        bytes,
        mtime_ns: mtime,
        writer_sha256: None,
        durable_mark: false,
        mark_mtime_ns: None,
    };
    if let Ok(text) = std::fs::read(&mark) {
        let doc: serde_json::Value = serde_json::from_slice(&text)?;
        let mark_bytes = doc.get("bytes").and_then(|v| v.as_u64());
        let mark_mtime = doc.get("mtime_ns").and_then(|v| v.as_i64()).map(i128::from);
        if mark_bytes != Some(bytes) {
            return Err(KeepError::Refusal(format!(
                "{} is {bytes} bytes and its durable mark says {mark_bytes:?}: the file is not the whole hour the \
                 mark made durable",
                history.display()
            )));
        }
        if mark_mtime.is_some() && mark_mtime != Some(mtime) {
            identity.mark_mtime_ns = mark_mtime;
        }
        identity.writer_sha256 = doc.get("sha256").and_then(|v| v.as_str()).map(str::to_string);
        identity.durable_mark = true;
    }
    Ok(identity)
}

impl<'m> HourSource<'m> {
    /// Read `history` once (with the run's `init`), the fields `fields` asks for, on `threads` threads.
    pub fn open(
        history: &Path,
        init: &Path,
        maps: &'m StoreMaps,
        fields: &FieldSet,
        threads: usize,
    ) -> Result<HourSource<'m>, KeepError> {
        Self::open_with(history, Some(init), maps, fields, threads)
    }

    /// [`HourSource::open`] for a run kept without an init (its history repeats zgrid).
    pub fn open_with(
        history: &Path,
        init: Option<&Path>,
        maps: &'m StoreMaps,
        fields: &FieldSet,
        threads: usize,
    ) -> Result<HourSource<'m>, KeepError> {
        let started = std::time::Instant::now();
        let identity = hour_identity(history)?;
        let pool = super::pool(threads)?;
        let frame = pool.install(|| -> Result<MpasFrame, KeepError> {
            let init_fields = match init {
                Some(path) => Some(read_init_fields(path, None)?),
                None => None,
            };
            let wanted = |name: &str| fields.wants(name);
            let wanted_plane = |prefix: &str| fields.wants_prefix(prefix);
            let read = HistoryRead {
                hash: false,
                wanted: Some(&wanted),
                wanted_plane: Some(&wanted_plane),
            };
            let frame = crate::history::read_history_with(
                history,
                init_fields.as_ref(),
                None,
                Some(&maps.mesh),
                RECORD_FIELD_SET,
                &read,
            )?;
            Ok(frame)
        })?;
        if frame.n_cells != maps.n_cells() {
            return Err(KeepError::StaleMaps(format!(
                "history {} has {} cells and the store's maps {}",
                history.display(),
                frame.n_cells,
                maps.n_cells()
            )));
        }
        assert_mesh_agrees(&frame, &maps.mesh, 1.0e-4).map_err(|e| KeepError::StaleMaps(e.to_string()))?;
        Ok(HourSource { maps, frame, identity, read_seconds: started.elapsed().as_secs_f64() })
    }

    pub fn identity(&self) -> &HourIdentity {
        &self.identity
    }

    /// The hour as read, on the cells (the converter's own frame type).
    pub fn frame(&self) -> &MpasFrame {
        &self.frame
    }

    pub fn maps(&self) -> &StoreMaps {
        self.maps
    }

    /// How a field reaches a grid point, `None` when the hour holds no such field.
    pub fn remap_kind(&self, name: &str) -> Option<RemapKind> {
        let held = self.frame.fields.contains_key(name)
            || matches!(name, "XLAT" | "XLONG")
            || (name == RADAR_U_EARTH && self.frame.fields.contains_key("U"))
            || (name == RADAR_V_EARTH && self.frame.fields.contains_key("V"))
            || FIELD_MAP.iter().any(|m| m.wrf_name == name && m.source == FieldSource::Constant);
        if !held {
            return None;
        }
        Some(if CELL_LINEAR_FIELDS.contains(&name) || matches!(name, RADAR_U_EARTH | RADAR_V_EARTH) {
            RemapKind::Linear
        } else {
            RemapKind::Cell
        })
    }

    /// A field's values on the cells as read, `[n_cells][levels]` (each cell's column contiguous, the history
    /// reader's own layout, so no copy is made); `levels` is [`HourSource::cell_levels`]. These are the values before
    /// the frame's own transforms (`T` is theta here, the frame writes theta - 300; `PHB` is zgrid, the frame writes
    /// g * zgrid).
    pub fn cell_field(&self, name: &str) -> Option<&[f32]> {
        self.frame.fields.get(name).map(|(v, _)| v.as_slice())
    }

    pub fn cell_levels(&self, name: &str) -> Option<usize> {
        self.frame.fields.get(name).map(|(_, l)| *l)
    }

    /// The variable `name` of view `view` exactly as today's work frame holds it: `(levels, ny, nx)` (the U and V
    /// rows x- and y-staggered as the frame writes them), the off-mesh fill where the frame has it.
    pub fn view_field(&self, view: usize, name: &str) -> Result<Vec<f32>, KeepError> {
        let map = self
            .maps
            .views()
            .get(view)
            .ok_or_else(|| KeepError::Refusal(format!("the store has no view {view}")))?;
        let (ny, nx) = (map.ny, map.nx);
        match name {
            "XLAT" => return Ok(map.frame_meta.xlat.clone()),
            "XLONG" => return Ok(map.frame_meta.xlong.clone()),
            RADAR_U_EARTH | RADAR_V_EARTH => {
                let source = if name == RADAR_U_EARTH { "U" } else { "V" };
                let (values, levels) = self.source(source)?;
                return Ok(gather(map, RemapKind::Linear, values, levels));
            }
            _ => {}
        }
        let mapping = FIELD_MAP.iter().find(|m| m.wrf_name == name);
        let Some(mapping) = mapping else {
            // A record plane: one surface plane, its cell's own value.
            let (values, levels) = self.source(name)?;
            if levels != 1 {
                return Err(KeepError::Refusal(format!("{name} is not a surface plane")));
            }
            return Ok(gather(map, RemapKind::Cell, values, 1));
        };
        let levels = expected_levels(mapping, &self.frame)
            .ok_or_else(|| KeepError::MissingField(format!("{name} has no level count on this hour")))?;
        let mut values = match mapping.source {
            FieldSource::Constant => {
                let points = ny * nx;
                match name {
                    "COSALPHA" => vec![1.0f32; points],
                    "SINALPHA" => vec![0.0f32; points],
                    _ => vec![0.0f32; levels * points],
                }
            }
            _ => {
                let (source, source_levels) = self.source(name)?;
                if source_levels != levels {
                    return Err(KeepError::Refusal(format!(
                        "{name} carries {source_levels} level(s); the frame declares {levels}"
                    )));
                }
                let kind = if CELL_LINEAR_FIELDS.contains(&name) { RemapKind::Linear } else { RemapKind::Cell };
                gather(map, kind, source, levels)
            }
        };
        match name {
            "T" => values.iter_mut().for_each(|v| *v -= WRF_THETA_REFERENCE_K),
            "PHB" => values.iter_mut().for_each(|v| *v *= WRF_GRAVITY),
            "HGT" => {
                // The frame's terrain is zgrid's ground when the hour holds zgrid (convert.rs, rrfs c3-lam).
                if let Some((zgrid, zl)) = self.frame.fields.get("PHB") {
                    let ground: Vec<f32> = zgrid.chunks(*zl).map(|c| c[0]).collect();
                    values = gather(map, RemapKind::Cell, &ground, 1);
                }
            }
            _ => {}
        }
        Ok(match mapping.rank {
            Rank::U3d => restagger_x(&values, levels, ny, nx),
            Rank::V3d => restagger_y(&values, levels, ny, nx),
            _ => values,
        })
    }

    fn source(&self, name: &str) -> Result<(&[f32], usize), KeepError> {
        self.frame
            .fields
            .get(name)
            .map(|(v, l)| (v.as_slice(), *l))
            .ok_or_else(|| KeepError::MissingField(format!("the hour holds no {name} (asked for, or carried by the history?)")))
    }
}

/// A cell field `(n_cells, levels)` onto a view's grid `(levels, ny, nx)`: the same arithmetic, in the same order, as
/// `NearestCellWeights::gather` and `LinearWeights::gather` with the off-mesh fill after.
pub fn gather(map: &ViewMap, kind: RemapKind, values: &[f32], levels: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let points = map.points();
    let mut out = vec![0.0f32; levels * points];
    if points == 0 {
        return out;
    }
    const BAND: usize = 16 * 1024;
    out.par_chunks_mut(points).enumerate().for_each(|(level, plane)| {
        plane.par_chunks_mut(BAND).enumerate().for_each(|(band, target)| {
            let first = band * BAND;
            for (local, slot) in target.iter_mut().enumerate() {
                let p = first + local;
                let cell = map.cell_of_point[p];
                if cell == OFF_POINT {
                    *slot = OFF_MESH_FILL;
                    continue;
                }
                *slot = match kind {
                    RemapKind::Cell => values[cell as usize * levels + level],
                    RemapKind::Linear => {
                        let cells = &map.linear.cells[p];
                        let w = &map.linear.weights[p];
                        let mut acc = 0.0f64;
                        for k in 0..3 {
                            acc += f64::from(w[k]) * f64::from(values[cells[k] as usize * levels + level]);
                        }
                        acc as f32
                    }
                };
            }
        });
    });
    out
}

/// `convert::restagger_x`: cell-centre values to x-staggered faces, the WRF `U` layout.
fn restagger_x(values: &[f32], levels: usize, ny: usize, nx: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; levels * ny * (nx + 1)];
    for level in 0..levels {
        for row in 0..ny {
            let src = &values[(level * ny + row) * nx..(level * ny + row + 1) * nx];
            let dst = &mut out[(level * ny + row) * (nx + 1)..(level * ny + row + 1) * (nx + 1)];
            dst[0] = src[0];
            for i in 1..nx {
                dst[i] = (src[i - 1] + src[i]) * 0.5;
            }
            dst[nx] = src[nx - 1];
        }
    }
    out
}

/// `convert::restagger_y`: cell-centre values to y-staggered faces, the WRF `V` layout.
fn restagger_y(values: &[f32], levels: usize, ny: usize, nx: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; levels * (ny + 1) * nx];
    for level in 0..levels {
        let src = &values[level * ny * nx..(level + 1) * ny * nx];
        let dst = &mut out[level * (ny + 1) * nx..(level + 1) * (ny + 1) * nx];
        dst[..nx].copy_from_slice(&src[..nx]);
        for row in 1..ny {
            for i in 0..nx {
                dst[row * nx + i] = (src[(row - 1) * nx + i] + src[row * nx + i]) * 0.5;
            }
        }
        dst[ny * nx..].copy_from_slice(&src[(ny - 1) * nx..ny * nx]);
    }
    out
}
