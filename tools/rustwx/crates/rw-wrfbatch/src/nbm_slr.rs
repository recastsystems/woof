//! The National Blend of Models snow-to-liquid ratio (SNOWLR) on a run's grid,
//! one plane per NBM step, for the NBM-ratio snowfall (`snow_nbm_window`).
//!
//! * **What it reads.** The row `nbm_snow_liquid_ratio` of
//!   `rustwx-models/data/guidance-fields.json`: the NBM core GRIB2 set on
//!   NOAA's public bucket, its CONUS and Alaska products, the exact index
//!   selector of the deterministic record (`SNOWLR:surface`, percentile lines
//!   excluded), its GRIB2 identity, valid range and lead schedule.
//! * **How it moves.** The engine's shared fetch tool, `rw_fetch` (idx subset
//!   by byte range: about 1.3 MB a step), found as `GPUWM_RW_FETCH`, beside
//!   this binary, or on PATH.  `RUSTWX_NBM_BASE` may instead name a local
//!   directory laid out as the bucket (`blend.YYYYMMDD/HH/core/...`), which is
//!   read in place (offline machines, tests).
//! * **How it reaches the grid.** Decoded by the shared GRIB2 reader
//!   (`rustwx_io::extract_message_field`), then put on the run's cells by the
//!   shared lattice inverse the verification lane uses
//!   (`compare::match_grids` for the seed, `verification_io::GridData` for the
//!   bilinear weights).  Nothing is extrapolated: a run cell outside NBM's
//!   grid, or beside an NBM missing value, stays missing.
//! * **Which cycle.** The newest NBM cycle at or before the run's
//!   initialization (or before now, for a start still to come: a run started
//!   from a later forecast hour of its source) whose file for the first
//!   needed step exists and carries the record, looking back
//!   `cycle_lookback_hours`.  The choice is written
//!   beside the history (`nbm-slr/choice-<grid>.json`) the first time and read
//!   by every later frame, member render and consumer, so one run never mixes
//!   cycles.
//! * **Which step.** Each saved interval takes the NBM step whose period
//!   holds the interval's end: the cycle's first lead at or after the end
//!   that carries the record.  Which leads carry it is read from the cycle
//!   itself (each lead's index), not assumed: NBM has changed it (January
//!   2025 cycles carry SNOWLR hourly to f036, then every 3 h on the clock;
//!   November 2026 cycles hourly to f048), and its 3- and 6-hourly steps
//!   fall on clock times, so they differ from cycle hour to cycle hour.  A
//!   lead found without the record is remembered beside the planes
//!   (`<plane name>.absent`), so it is asked about once.  The table's
//!   schedule only bounds the search (the last lead) and picks the first
//!   step when a cycle is chosen.
//! * **Refusals.** No coverage, no cycle with the field, a step past f264 or a
//!   failed transfer: the error names the cause and the product is not drawn.
//!   No other ratio is put in its place.  A run that ends past the cycle's
//!   last step (f264) keeps its ratio through that step: the run's index ends
//!   there, and only the intervals after it are refused (before, such a run
//!   got no NBM-ratio snowfall at all, and the refusal left the cycle's
//!   first plane behind).
//!
//! Planes are kept as little-endian f32 (row-major like `XLAT`) under
//! `nbm-slr/` beside the history, or in `GPUWM_NBM_SNOW_RATIO_DIR` when it is
//! set (one folder for every member of an ensemble; `RUSTWX_NBM_SLR_DIR` is
//! the older spelling), named `snowlr_<cycle>_<domain>_f<lead>_<grid>.f32`
//! with a JSON receipt each (URL, record digest), so the ensemble collectors
//! and the point columns read the same bytes the maps were made from.
//! [`prepare`] (the `rw_nbm_slr` binary) writes every step a run will need
//! at once, with `snowlr_index.json` (and `snowlr_index-<grid>.json`, one per
//! grid of a nested run) naming each step's period, so they can be fetched
//! while the model runs.
use std::path::{Path, PathBuf};
use std::process::Command;

use rustwx_core::LatLonGrid;
use rustwx_models::guidance::{GuidanceDomain, GuidanceField, guidance_field};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::verification_io::GridData;

/// The guidance row this module reads.
pub const FIELD: &str = "nbm_snow_liquid_ratio";
/// The folder beside a history that holds the choice and the planes.
pub const SIDECAR_DIR: &str = "nbm-slr";
/// Overrides the folder (one folder for every member of an ensemble): the
/// engine's contract name, read by the ensemble collectors, the renderer and
/// the point columns.
pub const DIR_ENV: &str = "GPUWM_NBM_SNOW_RATIO_DIR";
/// The same, under the name this module first used.
pub const DIR_ENV_OLD: &str = "RUSTWX_NBM_SLR_DIR";
/// The index [`prepare`] writes beside the planes.
pub const INDEX_FILE: &str = "snowlr_index.json";
const INDEX_SCHEMA: &str = "rw-wrfbatch.nbm-slr-index.v1";
/// A local directory laid out as the NBM bucket, read instead of fetching.
pub const BASE_ENV: &str = "RUSTWX_NBM_BASE";
/// The engine's fetch tool (`gpuwm/rustwx_fetch.py FETCH_ENV`).
pub const FETCH_ENV: &str = "GPUWM_RW_FETCH";
pub const CHOICE_SCHEMA: &str = "rw-wrfbatch.nbm-slr-choice.v1";
const PLANE_SCHEMA: &str = "rw-wrfbatch.nbm-slr-plane.v1";
/// How far past a lead without the record the cycle's next step is looked
/// for: NBM's widest step is 6 h.
pub const STEP_SEARCH_HOURS: u32 = 6;

/// The run's grid as this module needs it.
pub struct RunGrid<'a> {
    pub lat: &'a [f32],
    pub lon: &'a [f32],
    pub ny: usize,
    pub nx: usize,
}

impl<'a> RunGrid<'a> {
    pub fn of(grid: &'a LatLonGrid) -> Self {
        Self { lat: &grid.lat_deg, lon: &grid.lon_deg, ny: grid.shape.ny, nx: grid.shape.nx }
    }

    /// A short digest of the coordinates: planes are only reused on the
    /// grid they were made for.
    pub fn key(&self) -> String {
        let mut hash = Sha256::new();
        hash.update((self.ny as u64).to_le_bytes());
        hash.update((self.nx as u64).to_le_bytes());
        for value in self.lat.iter().chain(self.lon) {
            hash.update(value.to_le_bytes());
        }
        hash.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect()
    }
}

/// The cycle and domain one run's NBM ratio comes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NbmChoice {
    pub schema: String,
    /// `YYYYMMDDHH`.
    pub cycle: String,
    pub cycle_unix: i64,
    pub domain: String,
    pub domain_label: String,
    pub product: String,
    /// The run initialization the choice was made for.
    pub reference_unix: i64,
    pub grid: String,
    /// Run cells inside NBM's grid with a value, of all cells, at the step
    /// the choice was made with.
    pub covered_cells: usize,
    pub cells: usize,
    pub licence: String,
}

impl NbmChoice {
    /// What a map's title says about where its ratio came from.
    pub fn title_note(&self) -> String {
        let when = chrono::DateTime::from_timestamp(self.cycle_unix, 0)
            .map(|t| t.format("%d %b %HZ").to_string())
            .unwrap_or_else(|| self.cycle.clone());
        format!("- ratio from NBM {when} {}", self.domain_label)
    }
}

#[derive(Serialize, Deserialize)]
struct PlaneReceipt {
    schema: String,
    cycle: String,
    domain: String,
    lead: u32,
    url: String,
    record_sha256: String,
    grid: String,
    cells: usize,
    missing_cells: usize,
    min: f32,
    max: f32,
}

/// One run's NBM ratio source: its row, folder and settled choice.
pub struct NbmRun {
    row: GuidanceField,
    pub dir: PathBuf,
    grid_key: String,
    pub choice: NbmChoice,
    /// The NBM step's index for this choice, when [`prepare`] wrote one: its
    /// steps are the cycle's published leads, read from the cycle.
    index: Option<NbmIndex>,
}

/// Whole hours from the cycle to a time `seconds` after it, rounded up: the
/// first lead whose step can hold that time.
fn hours_after(seconds: i64) -> Option<u32> {
    if seconds <= 0 {
        return None;
    }
    u32::try_from((seconds + 3599) / 3600).ok()
}

/// The index of one grid's steps (`snowlr_index-<grid>.json`), beside the folder's [`INDEX_FILE`].
pub fn grid_index_path(dir: &Path, grid_key: &str) -> PathBuf {
    dir.join(format!("snowlr_index-{grid_key}.json"))
}

fn read_index(dir: &Path, choice: &NbmChoice) -> Option<NbmIndex> {
    [grid_index_path(dir, &choice.grid), dir.join(INDEX_FILE)].iter().find_map(|path| {
        let index: NbmIndex = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        (index.schema == INDEX_SCHEMA
            && index.choice.cycle == choice.cycle
            && index.choice.domain == choice.domain
            && index.choice.grid == choice.grid)
            .then_some(index)
    })
}

/// The steps of an index from the leads found to carry the record (any
/// order): every published lead from `first_hours` on, each serving the
/// intervals that end after the step before it.  The first serves from the
/// hour before `first_hours`, which is at or before the run's start.
pub fn index_steps(first_hours: u32, published: &[u32]) -> Vec<(u32, u32)> {
    let mut leads: Vec<u32> = published.iter().copied().filter(|&l| l >= first_hours).collect();
    leads.sort_unstable();
    leads.dedup();
    let mut previous = first_hours.saturating_sub(1);
    leads
        .into_iter()
        .map(|lead| {
            let step = (lead, previous);
            previous = lead;
            step
        })
        .collect()
}

fn sidecar_dir(history_dir: &Path) -> PathBuf {
    match std::env::var_os(DIR_ENV)
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os(DIR_ENV_OLD).filter(|v| !v.is_empty()))
    {
        Some(dir) => PathBuf::from(dir),
        None => history_dir.join(SIDECAR_DIR),
    }
}

fn row() -> Result<GuidanceField, String> {
    guidance_field(FIELD).ok_or_else(|| format!("guidance table has no {FIELD} row"))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let partial = path.with_extension(format!("part{}", std::process::id()));
    std::fs::write(&partial, bytes).map_err(|e| format!("write {}: {e}", partial.display()))?;
    std::fs::rename(&partial, path).map_err(|e| format!("publish {}: {e}", path.display()))
}

/// The UTC hour a cycle starts at, which picks its published steps.
fn cycle_hour(cycle_unix: i64) -> u32 {
    (cycle_unix.rem_euclid(86_400) / 3600) as u32
}

fn cycle_label(unix: i64) -> Result<(String, String, u8), String> {
    let t = chrono::DateTime::from_timestamp(unix, 0).ok_or("cycle time out of range")?;
    Ok((
        t.format("%Y%m%d%H").to_string(),
        t.format("%Y%m%d").to_string(),
        t.format("%H").to_string().parse::<u8>().map_err(|e| e.to_string())?,
    ))
}

fn file_name(hour: u8, lead: u32, domain: &GuidanceDomain) -> String {
    format!("blend.t{hour:02}z.core.f{lead:03}.{}.grib2", domain.token)
}

enum Fetched {
    Bytes { bytes: Vec<u8>, url: String },
    /// The cycle, file or record is not published (rw_fetch exit 1 or no
    /// local file): an older cycle may still carry it.
    Absent(String),
}

fn fetch_tool() -> Result<PathBuf, String> {
    if let Some(path) = std::env::var_os(FETCH_ENV).filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(path));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside = dir.join("rw_fetch");
            if beside.is_file() {
                return Ok(beside);
            }
        }
    }
    let on_path = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths).map(|dir| dir.join("rw_fetch")).find(|p| p.is_file())
    });
    on_path.ok_or_else(|| {
        format!("the shared fetch tool rw_fetch is not beside the renderer, not on PATH, and {FETCH_ENV} is unset")
    })
}

/// The deterministic record of `lead` from `cycle_unix`'s `domain` file.
fn fetch_record(
    row: &GuidanceField,
    dir: &Path,
    cycle_unix: i64,
    domain: &GuidanceDomain,
    lead: u32,
) -> Result<Fetched, String> {
    let (cycle, date, hour) = cycle_label(cycle_unix)?;
    let name = file_name(hour, lead, domain);
    if let Some(base) = std::env::var_os(BASE_ENV).filter(|v| !v.is_empty()) {
        let path = PathBuf::from(base).join(format!("blend.{date}")).join(format!("{hour:02}")).join("core").join(&name);
        return Ok(match std::fs::read(&path) {
            Ok(bytes) => Fetched::Bytes { bytes, url: path.display().to_string() },
            Err(_) => Fetched::Absent(format!("{} is not in the local NBM mirror", path.display())),
        });
    }
    let raw = dir.join("raw").join(&cycle);
    std::fs::create_dir_all(&raw).map_err(|e| format!("create {}: {e}", raw.display()))?;
    let cached = raw.join(&name);
    let url = || -> String {
        rustwx_core::CycleSpec::new(date.clone(), hour)
            .ok()
            .and_then(|spec| {
                rustwx_core::ModelRunRequest::new(rustwx_core::ModelId::Nbm, spec, lead as u16, domain.product.clone()).ok()
            })
            .and_then(|request| rustwx_models::resolve_urls(&request).ok())
            .and_then(|urls| {
                urls.into_iter()
                    .find(|u| u.source.to_string().eq_ignore_ascii_case(&row.source))
                    .map(|u| u.grib_url)
            })
            .unwrap_or_else(|| name.clone())
    };
    if cached.is_file() {
        let bytes = std::fs::read(&cached).map_err(|e| format!("read {}: {e}", cached.display()))?;
        return Ok(Fetched::Bytes { bytes, url: url() });
    }
    let tool = fetch_tool()?;
    let mut command = Command::new(&tool);
    command
        .arg("fetch")
        .args(["--model", &row.model, "--product", &domain.product, "--date", &date])
        .args(["--cycle", &hour.to_string(), "--hours", &lead.to_string(), "--source", &row.source])
        .args(["--mode", "idx-subset", "--var-pattern", &row.var_pattern]);
    for excluded in &row.exclude_forecast_contains {
        command.args(["--exclude-forecast-contains", excluded]);
    }
    let output = command
        .arg("--out")
        .arg(&raw)
        .output()
        .map_err(|e| format!("run {}: {e}", tool.display()))?;
    // Another process of this run may have published the same record first.
    if cached.is_file() {
        let bytes = std::fs::read(&cached).map_err(|e| format!("read {}: {e}", cached.display()))?;
        return Ok(Fetched::Bytes { bytes, url: url() });
    }
    let reason = String::from_utf8_lossy(&output.stderr)
        .lines()
        .filter(|line| line.starts_with("rw_fetch: "))
        .last()
        .map(|line| line.trim_start_matches("rw_fetch: ").to_string())
        .unwrap_or_else(|| format!("exit {:?}", output.status.code()));
    match output.status.code() {
        Some(1) => Ok(Fetched::Absent(format!("NBM {cycle} {name}: {reason}"))),
        _ => Err(format!("NBM {cycle} {name}: rw_fetch failed: {reason}")),
    }
}

/// The record decoded and checked, then on the run's grid.
fn regrid_record(row: &GuidanceField, bytes: &[u8], grid: &RunGrid) -> Result<(Vec<f32>, String), String> {
    let digest: String = Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
    let file = grib_core::grib2::Grib2File::from_bytes(bytes).map_err(|e| format!("NBM record does not decode: {e}"))?;
    let wanted = row.grib2;
    let message = file
        .messages
        .iter()
        .find(|m| {
            m.discipline == wanted.discipline
                && m.product.parameter_category == wanted.category
                && m.product.parameter_number == wanted.parameter
                && m.product.template == wanted.product_template
        })
        .ok_or_else(|| {
            format!(
                "the fetched NBM record is not the deterministic SNOWLR (discipline {} category {} parameter {} template {})",
                wanted.discipline, wanted.category, wanted.parameter, wanted.product_template
            )
        })?;
    let field = rustwx_io::extract_message_field(message, &row.units).map_err(|e| format!("NBM record: {e}"))?;
    let source = GridData {
        lat: field.grid.lat_deg.to_vec(),
        lon: field.grid.lon_deg.to_vec(),
        ny: field.grid.shape.ny,
        nx: field.grid.shape.nx,
        projection: None,
    };
    let [low, high] = row.valid_range;
    let values: Vec<f64> = field
        .values
        .iter()
        .map(|&v| if v.is_finite() && v >= low && v <= high { f64::from(v) } else { f64::NAN })
        .collect();
    let matched = crate::compare::match_grids(grid.lat, grid.lon, grid.ny, grid.nx, &source.lat, &source.lon, source.ny, source.nx)?;
    use rayon::prelude::*;
    let matches = &matched.source_index;
    let plane = (0..matches.len())
        .into_par_iter()
        .map(|cell| {
            let (lat, lon) = (f64::from(grid.lat[cell]), f64::from(grid.lon[cell]));
            locate(&source, matches, grid, cell, lat, lon)
                .and_then(|position| source.sample(&values, position))
                .map(|v| v as f32)
                .unwrap_or(f32::NAN)
        })
        .collect();
    Ok((plane, digest))
}

/// The fractional NBM lattice position of run cell `cell`.  The cell's own
/// match seeds the containing NBM cell; where that match is missing or one
/// point off (149 of 32,000 cells of a 3 km Kansas grid on NBM's 2.5 km
/// lattice, 5 Jan 2025, scattered, each leaving a hole in the map), the
/// points around its neighbours' matches are tried, a 5 x 5 patch each.  A
/// cell no seed places inside the lattice is outside NBM's grid.
fn locate(source: &GridData, matches: &[u32], grid: &RunGrid, cell: usize, lat: f64, lon: f64) -> Option<(f64, f64)> {
    if let Some(&own) = matches.get(cell).filter(|&&m| m != u32::MAX) {
        if let Some(position) = source.position_from_nearest(lat, lon, own as usize) {
            return Some(position);
        }
    }
    let (row, col) = (cell / grid.nx, cell % grid.nx);
    let mut seeds: Vec<usize> = Vec::new();
    for j in row.saturating_sub(1)..=(row + 1).min(grid.ny - 1) {
        for i in col.saturating_sub(1)..=(col + 1).min(grid.nx - 1) {
            let m = matches[j * grid.nx + i];
            if m != u32::MAX && !seeds.contains(&(m as usize)) {
                seeds.push(m as usize);
            }
        }
    }
    for seed in seeds {
        let (sy, sx) = ((seed / source.nx) as i64, (seed % source.nx) as i64);
        for dy in -2..=2i64 {
            for dx in -2..=2i64 {
                let (y, x) = (sy + dy, sx + dx);
                if y < 0 || x < 0 || y >= source.ny as i64 || x >= source.nx as i64 {
                    continue;
                }
                if let Some(position) = source.position_from_nearest(lat, lon, (y as usize) * source.nx + x as usize) {
                    return Some(position);
                }
            }
        }
    }
    None
}

fn read_plane(path: &Path, cells: usize) -> Option<Vec<f32>> {
    let bytes = std::fs::read(path).ok()?;
    (bytes.len() == cells * 4).then(|| {
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    })
}

pub fn plane_path(dir: &Path, choice: &NbmChoice, lead: u32) -> PathBuf {
    dir.join(format!("snowlr_{}_{}_f{lead:03}_{}.f32", choice.cycle, choice.domain, choice.grid))
}

/// The mark that a lead of the cycle does not carry the record (its text is
/// the cause), so it is asked about once per run folder.
fn absent_path(dir: &Path, choice: &NbmChoice, lead: u32) -> PathBuf {
    plane_path(dir, choice, lead).with_extension("absent")
}

fn store_plane(dir: &Path, choice: &NbmChoice, lead: u32, plane: &[f32], url: String, digest: String) -> Result<(), String> {
    let finite: Vec<f32> = plane.iter().copied().filter(|v| v.is_finite()).collect();
    let receipt = PlaneReceipt {
        schema: PLANE_SCHEMA.into(),
        cycle: choice.cycle.clone(),
        domain: choice.domain.clone(),
        lead,
        url,
        record_sha256: digest,
        grid: choice.grid.clone(),
        cells: plane.len(),
        missing_cells: plane.len() - finite.len(),
        min: finite.iter().copied().fold(f32::INFINITY, f32::min),
        max: finite.iter().copied().fold(f32::NEG_INFINITY, f32::max),
    };
    let path = plane_path(dir, choice, lead);
    let bytes: Vec<u8> = plane.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_atomic(&path, &bytes)?;
    write_atomic(&path.with_extension("json"), &serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?)
}

pub fn choice_path(dir: &Path, grid_key: &str) -> PathBuf {
    dir.join(format!("choice-{grid_key}.json"))
}

/// Is any run cell inside a domain's coarse box (`bbox` west, south, east,
/// north; east may pass 180 as a longitude above 180)?  Spares an outside
/// run two fetches per frame; the regrid decides the real coverage.
fn may_cover(domain: &GuidanceDomain, grid: &RunGrid) -> bool {
    let Some([west, south, east, north]) = domain.bbox else { return true };
    grid.lat.iter().zip(grid.lon).any(|(&lat, &lon)| {
        let lat = f64::from(lat);
        let mut lon = f64::from(lon);
        if lon < west {
            lon += 360.0;
        }
        lat >= south && lat <= north && lon >= west && lon <= east
    })
}

impl NbmRun {
    /// The run's settled choice, made now if this is the first frame to need it.
    pub fn open(history_dir: &Path, reference_unix: i64, first_valid_unix: i64, grid: &RunGrid) -> Result<Self, String> {
        Self::open_through(history_dir, reference_unix, first_valid_unix, None, grid)
    }

    /// [`NbmRun::open`] for a run whose last valid time is known: a cycle is
    /// only chosen when it already carries a step at or after that time, so
    /// a cycle NOAA is still posting (its later leads not up yet) gives way to
    /// the one before it instead of leaving the run's later hours without a
    /// ratio.
    pub fn open_through(
        history_dir: &Path,
        reference_unix: i64,
        first_valid_unix: i64,
        through_unix: Option<i64>,
        grid: &RunGrid,
    ) -> Result<Self, String> {
        let row = row()?;
        let dir = sidecar_dir(history_dir);
        std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let grid_key = grid.key();
        let path = choice_path(&dir, &grid_key);
        if let Ok(bytes) = std::fs::read(&path) {
            if let Ok(choice) = serde_json::from_slice::<NbmChoice>(&bytes) {
                if choice.schema == CHOICE_SCHEMA && choice.reference_unix == reference_unix && choice.grid == grid_key {
                    let index = read_index(&dir, &choice);
                    return Ok(Self { row, dir, grid_key, choice, index });
                }
            }
        }
        let cells = grid.ny * grid.nx;
        let domains: Vec<&GuidanceDomain> = row.domains.iter().filter(|d| may_cover(d, grid)).collect();
        if domains.is_empty() {
            return Err(format!(
                "the run's grid lies outside NBM's {} grids, the only ones NBM publishes SNOWLR for",
                row.domains.iter().map(|d| d.label.as_str()).collect::<Vec<_>>().join(" and ")
            ));
        }
        let newest = search_from(reference_unix, now_unix());
        let mut absent = Vec::new();
        for back in 0..=i64::from(row.cycle_lookback_hours) {
            let cycle_unix = newest - back * 3600;
            let hour = cycle_hour(cycle_unix);
            let lead = row.period_lead(hour, first_valid_unix - cycle_unix).ok_or_else(|| {
                format!("valid time is past NBM's last step (f{:03})", row.last_lead(hour).unwrap_or(0))
            })?;
            let mut best: Option<(usize, &GuidanceDomain, Vec<f32>, String, String)> = None;
            for domain in &domains {
                match fetch_record(&row, &dir, cycle_unix, domain, lead)? {
                    Fetched::Absent(reason) => absent.push(reason),
                    Fetched::Bytes { bytes, url } => {
                        let (plane, digest) = regrid_record(&row, &bytes, grid)?;
                        let covered = plane.iter().filter(|v| v.is_finite()).count();
                        if best.as_ref().is_none_or(|b| covered > b.0) {
                            best = Some((covered, domain, plane, url, digest));
                        }
                    }
                }
            }
            let Some((covered, domain, plane, url, digest)) = best else { continue };
            if covered == 0 {
                return Err(format!(
                    "no cell of the run's grid lies inside NBM's {} grid(s), the only ones NBM publishes SNOWLR for",
                    domains.iter().map(|d| d.label.as_str()).collect::<Vec<_>>().join(" or ")
                ));
            }
            let (cycle, _, _) = cycle_label(cycle_unix)?;
            let choice = NbmChoice {
                schema: CHOICE_SCHEMA.into(),
                cycle,
                cycle_unix,
                domain: domain.token.clone(),
                domain_label: domain.label.clone(),
                product: domain.product.clone(),
                reference_unix,
                grid: grid_key.clone(),
                covered_cells: covered,
                cells,
                licence: row.licence.clone(),
            };
            store_plane(&dir, &choice, lead, &plane, url, digest)?;
            if let Some(through) = through_unix {
                // A run longer than the cycle reaches is covered to the cycle's last step (NBM's own end).
                let last = row.last_lead(hour).unwrap_or(0);
                let end = hours_after(through - cycle_unix).unwrap_or(lead).min(last);
                if find_step(&row, &dir, &choice, end, grid)?.is_none() {
                    absent.push(format!("NBM {} has no step at or after f{end:03} yet", choice.cycle));
                    continue;
                }
            }
            write_atomic(&path, &serde_json::to_vec_pretty(&choice).map_err(|e| e.to_string())?)?;
            return Ok(Self { row, dir, grid_key, choice, index: None });
        }
        let (first, _, _) = cycle_label(newest - i64::from(row.cycle_lookback_hours) * 3600)?;
        let (last, _, _) = cycle_label(newest)?;
        Err(format!(
            "no NBM cycle from {first} to {last} carries the deterministic SNOWLR record for the run's first step (NBM publishes it from January 2023); first refusal: {}",
            absent.first().map(String::as_str).unwrap_or("none")
        ))
    }

    /// What a memo of a total built from this run's ratios is keyed by: the
    /// choice and the regrid's version (raised when the regrid changes).
    pub fn identity(&self) -> String {
        format!("\u{0}nbm-regrid-v5\u{0}{}\u{0}{}\u{0}{}", self.choice.cycle, self.choice.domain, self.grid_key)
    }

    /// The ratio plane for an interval ending at `valid_unix`.
    pub fn ratio(&self, valid_unix: i64, grid: &RunGrid) -> Result<Vec<f32>, String> {
        let cells = grid.ny * grid.nx;
        if grid.key() != self.grid_key {
            return Err("NBM ratio requested on a grid other than the run's".into());
        }
        // The NBM step's index first: its steps are the leads the cycle was
        // read to carry, so every reader takes the same step.
        if let Some(index) = &self.index {
            if let Some(step) =
                index.steps.iter().find(|s| s.period_start_unix < valid_unix && valid_unix <= s.period_end_unix)
            {
                if let Some(plane) = read_plane(&self.dir.join(&step.file), cells) {
                    return Ok(plane);
                }
            }
        }
        let hour = cycle_hour(self.choice.cycle_unix);
        let last = self.row.last_lead(hour).unwrap_or(0);
        let hours = hours_after(valid_unix - self.choice.cycle_unix)
            .filter(|&h| h <= last)
            .ok_or_else(|| format!("an interval ends past NBM {} cycle's last step (f{last:03})", self.choice.cycle))?;
        match find_step(&self.row, &self.dir, &self.choice, hours, grid)? {
            Some((_, plane)) => Ok(plane),
            None => Err(format!(
                "NBM has no ratio for this step: NBM {} carries SNOWLR at no lead from f{hours:03} to f{:03}",
                self.choice.cycle,
                (hours + STEP_SEARCH_HOURS).min(last)
            )),
        }
    }
}

/// The ratio plane of one lead of the run's cycle: read when it is stored,
/// else fetched, regridded and stored; `None` when the cycle's lead does not
/// carry the record (marked, so it is not asked again).
fn lead_plane(row: &GuidanceField, dir: &Path, choice: &NbmChoice, lead: u32, grid: &RunGrid) -> Result<Option<Vec<f32>>, String> {
    let cells = grid.ny * grid.nx;
    if let Some(plane) = read_plane(&plane_path(dir, choice, lead), cells) {
        return Ok(Some(plane));
    }
    let marker = absent_path(dir, choice, lead);
    if marker.is_file() {
        return Ok(None);
    }
    let domain = row.domain(&choice.domain).ok_or_else(|| format!("guidance row has no NBM domain {}", choice.domain))?;
    match fetch_record(row, dir, choice.cycle_unix, domain, lead)? {
        Fetched::Absent(reason) => {
            write_atomic(&marker, reason.as_bytes())?;
            Ok(None)
        }
        Fetched::Bytes { bytes, url } => {
            let (plane, digest) = regrid_record(row, &bytes, grid)?;
            store_plane(dir, choice, lead, &plane, url, digest)?;
            Ok(Some(plane))
        }
    }
}

/// The cycle's step whose period holds the hour ending `hours` after it: the
/// first lead from `hours` on that carries the record, looked for up to
/// [`STEP_SEARCH_HOURS`] past it.  `None` when no lead there carries it.
fn find_step(row: &GuidanceField, dir: &Path, choice: &NbmChoice, hours: u32, grid: &RunGrid) -> Result<Option<(u32, Vec<f32>)>, String> {
    let last = row.last_lead(cycle_hour(choice.cycle_unix)).unwrap_or(0);
    for lead in hours..=(hours + STEP_SEARCH_HOURS).min(last) {
        if let Some(plane) = lead_plane(row, dir, choice, lead, grid)? {
            return Ok(Some((lead, plane)));
        }
    }
    Ok(None)
}

/// One step in [`INDEX_FILE`]: the plane serves every interval whose end is
/// after `period_start_unix` and at or before `period_end_unix`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexStep {
    pub lead: u32,
    pub period_start_unix: i64,
    pub period_end_unix: i64,
    pub file: String,
}

/// What [`prepare`] wrote: the run's choice and every step through the
/// run's end.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NbmIndex {
    pub schema: String,
    pub choice: NbmChoice,
    pub ny: usize,
    pub nx: usize,
    pub steps: Vec<IndexStep>,
}

/// Every NBM ratio plane a run's history needs through `through_unix`, from
/// one frame of it (`frame`: the grid and the initialization), written at
/// once into the run's folder with [`INDEX_FILE`].  The renderer, the
/// ensemble collectors and the point columns then read planes and never
/// fetch.  Refuses, with the cause, exactly when the map would.
pub fn prepare(frame: &Path, through_unix: i64) -> Result<NbmIndex, String> {
    let file = wrf_core::WrfFile::open(frame).map_err(|e| format!("{}: {e}", frame.display()))?;
    let axis = crate::local_import::wrf_source_times(&file, frame)?;
    let reference = axis.reference_unix.ok_or("the frame names no run initialization time")?;
    let lat: Vec<f32> = file.xlat(0).map_err(|e| e.to_string())?.iter().map(|&v| v as f32).collect();
    let lon: Vec<f32> = file.xlong(0).map_err(|e| e.to_string())?.iter().map(|&v| v as f32).collect();
    let grid = RunGrid { lat: &lat, lon: &lon, ny: file.ny, nx: file.nx };
    let history_dir = frame.parent().unwrap_or(Path::new("."));
    let run = NbmRun::open_through(history_dir, reference, reference + 1, Some(through_unix), &grid)?;
    let cycle = run.choice.cycle_unix;
    let hour = cycle_hour(cycle);
    let last = run.row.last_lead(hour).unwrap_or(0);
    let first = hours_after(reference + 1 - cycle).unwrap_or(1);
    // A run that ends past the cycle's last step is indexed to that step: its later intervals have no NBM ratio,
    // and every reader refuses them by name (NbmRun::ratio), not the run's whole NBM-ratio snowfall.
    let end = hours_after(through_unix - cycle)
        .map(|h| h.min(last))
        .ok_or_else(|| format!("the run's last time is before NBM {} cycle", run.choice.cycle))?;
    // Every lead from the run's first hour to its last is asked for at once:
    // the ones that carry the record are the steps (each its own small
    // transfer, about 1.3 MB), the rest are marked, so the steps are what the
    // cycle published, not what a schedule expects.
    use rayon::prelude::*;
    let mut published: Vec<u32> = (first..=end)
        .into_par_iter()
        .map(|lead| lead_plane(&run.row, &run.dir, &run.choice, lead, &grid).map(|p| p.map(|_| lead)))
        .collect::<Result<Vec<_>, String>>()?
        .into_iter()
        .flatten()
        .collect();
    if !published.contains(&end) {
        // The step holding the run's last hour lies past it.
        match find_step(&run.row, &run.dir, &run.choice, end, &grid)? {
            Some((lead, _)) => published.push(lead),
            None => {
                return Err(format!(
                    "NBM has no ratio for this step: NBM {} carries SNOWLR at no lead from f{end:03} to f{:03}",
                    run.choice.cycle,
                    (end + STEP_SEARCH_HOURS).min(last)
                ));
            }
        }
    }
    let steps: Vec<IndexStep> = index_steps(first, &published)
        .into_iter()
        .map(|(lead, previous)| IndexStep {
            lead,
            period_start_unix: cycle + i64::from(previous) * 3600,
            period_end_unix: cycle + i64::from(lead) * 3600,
            file: plane_path(&run.dir, &run.choice, lead)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
        })
        .collect();
    let index = NbmIndex { schema: INDEX_SCHEMA.into(), choice: run.choice.clone(), ny: grid.ny, nx: grid.nx, steps };
    let bytes = serde_json::to_vec_pretty(&index).map_err(|e| e.to_string())?;
    // One index per grid (a nested run's domains share the folder), and the folder's own name for the last grid
    // prepared, which the ensemble collectors read (a nested run prepares its outer domain last).
    write_atomic(&grid_index_path(&run.dir, &run.choice.grid), &bytes)?;
    write_atomic(&run.dir.join(INDEX_FILE), &bytes)?;
    Ok(index)
}

/// The settled choice beside the history at `path`, for the run's `grid`.
pub fn recorded_choice(path: &Path, grid: &LatLonGrid) -> Option<NbmChoice> {
    let dir = sidecar_dir(path.parent().unwrap_or(Path::new(".")));
    let bytes = std::fs::read(choice_path(&dir, &RunGrid::of(grid).key())).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// The import note naming the run's NBM ratio source.
pub fn recorded_note(path: &Path, grid: &LatLonGrid) -> Option<String> {
    recorded_choice(path, grid).map(|choice| {
        format!(
            "ratio from NBM {} {} SNOWLR ({}), {} of {} cells covered; model SNOWNC (snow and ice, no graupel) per saved interval times the ratio of the NBM step holding its end",
            choice.cycle, choice.domain_label, choice.product, choice.covered_cells, choice.cells
        )
    })
}

/// The title note for the inputs of one render: the one choice beside them,
/// when every choice there names the same cycle and domain.
pub fn inputs_title_note(inputs: &[PathBuf]) -> Option<String> {
    let mut found: Option<NbmChoice> = None;
    for input in inputs {
        let dir = sidecar_dir(input.parent().unwrap_or(Path::new(".")));
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !(name.starts_with("choice-") && name.ends_with(".json")) {
                continue;
            }
            let Some(choice) = std::fs::read(entry.path()).ok().and_then(|b| serde_json::from_slice::<NbmChoice>(&b).ok()) else {
                continue;
            };
            match &found {
                None => found = Some(choice),
                Some(first) if first.cycle == choice.cycle && first.domain == choice.domain => {}
                Some(_) => return None,
            }
        }
    }
    found.map(|choice| choice.title_note())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_key_changes_with_coordinates() {
        let lat = [40.0f32, 40.0, 41.0, 41.0];
        let lon = [-100.0f32, -99.0, -100.0, -99.0];
        let a = RunGrid { lat: &lat, lon: &lon, ny: 2, nx: 2 }.key();
        let lon2 = [-100.0f32, -99.0, -100.0, -98.0];
        let b = RunGrid { lat: &lat, lon: &lon2, ny: 2, nx: 2 }.key();
        assert_ne!(a, b);
        assert_eq!(a.len(), 16);
    }

    #[test]
    fn coarse_boxes_send_an_outside_run_away_without_a_fetch() {
        let row = row().unwrap();
        let europe = RunGrid { lat: &[48.0, 48.0, 49.0, 49.0], lon: &[10.0, 11.0, 10.0, 11.0], ny: 2, nx: 2 };
        assert!(row.domains.iter().all(|d| !may_cover(d, &europe)));
        let kansas = RunGrid { lat: &[38.0, 38.0, 39.0, 39.0], lon: &[-95.0, -94.0, -95.0, -94.0], ny: 2, nx: 2 };
        assert!(may_cover(row.domain("co").unwrap(), &kansas));
        assert!(!may_cover(row.domain("ak").unwrap(), &kansas));
        let anchorage = RunGrid { lat: &[61.0, 61.0, 62.0, 62.0], lon: &[-150.0, -149.0, -150.0, -149.0], ny: 2, nx: 2 };
        assert!(may_cover(row.domain("ak").unwrap(), &anchorage));
        let dir = std::env::temp_dir().join(format!("nbm-slr-outside-{}", std::process::id()));
        let error = NbmRun::open(&dir, 1_736_078_400, 1_736_082_000, &europe).err().unwrap();
        assert!(error.contains("outside NBM's CONUS and Alaska grids"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_title_note_names_cycle_and_domain() {
        let choice = NbmChoice {
            schema: CHOICE_SCHEMA.into(),
            cycle: "2025010512".into(),
            cycle_unix: 1_736_078_400,
            domain: "co".into(),
            domain_label: "CONUS".into(),
            product: "core/co".into(),
            reference_unix: 1_736_078_400,
            grid: "x".into(),
            covered_cells: 1,
            cells: 1,
            licence: String::new(),
        };
        assert_eq!(choice.title_note(), "- ratio from NBM 05 Jan 12Z CONUS");
    }

    /// The breakage: steps taken from a schedule rather than the cycle. NBM's
    /// 5 Jan 2025 13Z cycle carries SNOWLR hourly to f036, then at f038, f041,
    /// f044 (3-hourly on the clock): its own leads (read from its .idx on 24
    /// Nov 2026) make the index, each step serving the hours since the one
    /// before it.
    #[test]
    fn index_steps_follow_the_published_leads() {
        let published: Vec<u32> = (1..=36).chain([38, 41, 44, 47]).collect();
        let steps = index_steps(1, &published);
        assert_eq!(steps[0], (1, 0));
        assert_eq!(steps[35], (36, 35));
        assert_eq!(&steps[36..], &[(38, 36), (41, 38), (44, 41), (47, 44)]);
        // A run starting 3 h after the cycle: the first step serves from the
        // hour before its first hour, which is at or before the run's start.
        assert_eq!(index_steps(4, &[3, 5, 4, 6]), [(4, 3), (5, 4), (6, 5)]);
    }
}

/// The hour the NBM cycle search starts from: the run's initialization, or now when that is still to come. WHAT
/// BREAKAGE THIS PREVENTS: a run started from a later forecast hour of its source in real time (a NAM-configuration
/// run from GFS 2026-11-24 00Z +60 h, made at 05:40Z on the 24th, so starting 12Z on the 26th) looked back six hours
/// of NBM cycles from its start, none of which existed yet, and refused the NBM-ratio snowfall for the whole run.
fn search_from(reference_unix: i64, now_unix: i64) -> i64 {
    let t = reference_unix.min(now_unix);
    t - t.rem_euclid(3600)
}

/// Now, unix seconds (GPUWM_NBM_NOW_UNIX overrides it, for a replay of a real-time run).
fn now_unix() -> i64 {
    std::env::var("GPUWM_NBM_NOW_UNIX").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(i64::MAX)
    })
}

#[cfg(test)]
mod search_from_tests {
    use super::search_from;

    #[test]
    fn a_start_still_to_come_searches_from_now() {
        let start = 1_795_694_400; // 2026-11-26 12:00Z
        let now = 1_795_496_400 + 40 * 60; // 2026-11-24 05:40Z
        assert_eq!(search_from(start, now), 1_795_496_400); // 2026-11-24 05Z
        // a start in the past (every hindcast, every run from an analysis) is searched from its own hour, as before
        assert_eq!(search_from(1_736_078_400 + 900, now), 1_736_078_400);
    }
}
