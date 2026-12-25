//! Where the two MODIS albedo fields of a start sit, and moving them to the
//! other place.
//!
//! `albedo12m` and `snoalb` are read from 0.05-degree pixels cut into 3 x 3
//! parts (native `config_supersample_factor`). Native lays the parts from the
//! pixel's centre towards the next pixel (mpas_geotile_manager.F:765), which
//! puts both fields a third of a pixel, 1.85 km, south-east of their place on
//! every mesh; this builder centres the parts on the pixel unless
//! `--native-subpixels` asks for native's file. Every start made before that
//! change, every published static and every MPAS-A file holds native's places.
//!
//! [`place_albedo`] reads such a file, makes both forms of the two fields on
//! the mesh the file itself carries, and writes the wanted one beside it. A
//! cell is moved only where it holds the other form's value: land ice (70 %),
//! sea ice and water cells an init has rewritten keep what they hold. It takes
//! seconds, against the minutes and the full geography of a new static.
//!
//! The centred form also leaves a missing (water) sample out of a land cell's
//! mean. Native counts it as 0.08 per cent, which made lake shores nearly black.
//!
//! A static made with a factor of 1 (the builder's default until hex 0.7.8)
//! holds a third form: whole pixels, in their place but coarse. It takes the
//! wanted form as well.
//!
//! The ten drag statistics (`var2d` to `ol4`) follow the same rule where the
//! 30-second terrain and land use are at hand: native lays their boxes 1 to 1.5
//! pixels north-east of the cell ([`crate::native_gwd::box_origin`]), and an
//! unchanged cell is one whose ten values are all the other form's.
//!
//! The published global meshes come with a ready static, so a machine that runs
//! them may hold no geography. [`make_table`] packs the two forms of one mesh
//! into a small file (land cells, 16-bit words); with it neither the two MODIS
//! archives nor the mesh is read.

use super::*;

/// What a wanted value may differ by and still be the same value: albedo is a
/// mean of hundredths of a per cent, so a thousandth is storage, not data.
const SAME_PERCENT: f32 = 1.0e-3;
/// What native leaves in a land cell without a sample: albedo in per cent, and the snow albedo. A cell with samples
/// never holds the first: a missing sample counts as 0.08 per cent there.
const NO_SAMPLE: (f32, f32) = (8.0, 0.0);
/// Native fills `albedo12m` over land ice with this (mpas_init_atm_static.F:1104-1108).
const LAND_ICE_PERCENT: f32 = 70.0;

pub struct AlbedoPlaceConfig {
    /// A static or an init: it carries the mesh, the land mask and the fields.
    pub start: PathBuf,
    pub out: PathBuf,
    /// The packed forms of this mesh, tried first.
    pub table: Option<PathBuf>,
    /// The two MODIS archives (`albedo_modis`, `maxsnowalb_modis`).
    pub geography: Option<(PathBuf, PathBuf)>,
    /// The 30-second terrain and land use (`topo_gmted2010_30s`, `landuse_30s`): given, the drag statistics are moved too.
    pub drag: Option<(PathBuf, PathBuf)>,
    pub supersample: usize,
    /// The form to write: centred, or (false) native's.
    pub centred: bool,
    pub host_memory_limit_bytes: Option<u64>,
    pub tile_workers: Option<usize>,
    pub clobber: bool,
}

/// One field, land cells only.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct AlbedoFieldPlace {
    pub land_cells: usize,
    /// Cells where the held and the wanted form are the same value: nothing to tell or move.
    pub same_in_both: usize,
    /// Cells that hold the form the start is found to hold, and those that hold the wanted one already.
    pub held_other: usize,
    pub held_wanted: usize,
    /// Of the first: cells that held only native's fill, having had no sample at all.
    pub held_no_sample: usize,
    /// Cells native fills with one value (land ice).
    pub land_ice: usize,
    /// Cells that hold another value (rewritten by the init, another source).
    pub held_neither: usize,
    pub changed: usize,
    /// Centred against native over every land cell that is not ice, in per
    /// cent of the light that falls on it.
    pub shift_rms_percent: f64,
    pub shift_p99_percent: f64,
    pub shift_max_percent: f64,
}

pub const DRAG_FIELDS: [&str; 10] = ["var2d", "con", "oa1", "oa2", "oa3", "oa4", "ol1", "ol2", "ol3", "ol4"];

/// The drag statistics of a start, moved to the wanted boxes.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct DragPlace {
    pub cells: usize,
    /// Cells whose ten values were the other form's and are now the wanted one's.
    pub changed: usize,
    /// Cells that keep another value (rewritten, another terrain or box size, a cut mesh's rim).
    pub held_neither: usize,
    /// The sub-grid terrain's standard deviation: how far the two forms are apart where either has relief, and its size.
    pub var2d_shift_rms_m: f64,
    pub var2d_rms_m: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct AlbedoPlaceReceipt {
    pub schema: String,
    pub start: String,
    pub wanted: String,
    /// `native`, `centred`, `uncut`, `both` (no cell tells them apart) or `neither`.
    pub held: String,
    /// Where the forms came from: `table` or `geography`.
    pub forms_from: String,
    /// The side file, when any cell had to change.
    pub output_path: Option<String>,
    pub sha256: Option<String>,
    pub supersample: usize,
    pub n_cells: usize,
    pub fields: BTreeMap<String, AlbedoFieldPlace>,
    /// Cells of the start's own background albedo (`sfc_albbck`) made again
    /// from the moved months at the start's date.
    pub background_changed: usize,
    /// None when the start says it holds the wanted form, carries no drag statistics, or no terrain was given.
    pub drag: Option<DragPlace>,
    pub elapsed_seconds: f64,
}

pub fn form_name(centred: bool) -> &'static str {
    if centred { SUBPIXELS_CENTRED } else { "native" }
}

fn close(a: &[f32], b: &[f32], tolerance: f32) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance)
}

/// Take the wanted form where the start holds the other. `values` words a
/// cell; `percent` turns a value into one.
///
/// THE BREAKAGE THIS PREVENTS: half of the land cells of a 1.25 km start of the RRFS suites made before 22 Dec 2026 hold
/// `no_sample`, native's fill. That is neither form, so they kept an albedo of 8 per cent and a snow albedo of 0, and
/// where they were the most the whole start was left as it was. They take the wanted value like a cell of the other form.
fn move_field(
    held: &mut [f32], other: &[f32], wanted: &[f32], landmask: &[i32], values: usize, percent: f32, no_sample: Option<f32>,
) -> (AlbedoFieldPlace, Vec<usize>) {
    let tolerance = SAME_PERCENT / percent;
    let mut tally = AlbedoFieldPlace::default();
    let mut moved = Vec::new();
    for c in 0..landmask.len() {
        if landmask[c] == 0 { continue; }
        tally.land_cells += 1;
        let at = c * values..(c + 1) * values;
        let (o, w) = (&other[at.clone()], &wanted[at.clone()]);
        let h = &mut held[at];
        if values > 1 && h.iter().all(|&v| v == LAND_ICE_PERCENT) && !close(h, o, tolerance) {
            tally.land_ice += 1;
        } else if no_sample.is_some_and(|fill| h.iter().all(|&v| v == fill)) && !close(h, w, tolerance) {
            tally.held_other += 1;
            tally.held_no_sample += 1;
            h.copy_from_slice(w);
            moved.push(c);
        } else if close(o, w, tolerance) {
            tally.same_in_both += 1;
        } else if close(h, o, tolerance) {
            tally.held_other += 1;
            h.copy_from_slice(w);
            moved.push(c);
        } else if close(h, w, tolerance) {
            tally.held_wanted += 1;
        } else {
            tally.held_neither += 1;
        }
    }
    tally.changed = moved.len();
    (tally, moved)
}

/// How far the centred form is from native's over the land that is not ice.
fn shift(tally: &mut AlbedoFieldPlace, held: &[f32], native: &[f32], centred: &[f32], landmask: &[i32], values: usize, percent: f32) {
    let mut shifts: Vec<f32> = Vec::new();
    for c in (0..landmask.len()).filter(|&c| landmask[c] != 0) {
        let at = c * values..(c + 1) * values;
        if values > 1 && held[at.clone()].iter().all(|&v| v == LAND_ICE_PERCENT) { continue; }
        shifts.extend(native[at.clone()].iter().zip(&centred[at]).map(|(a, b)| (a - b).abs() * percent));
    }
    if shifts.is_empty() { return; }
    let square: f64 = shifts.iter().map(|&v| (v as f64) * (v as f64)).sum();
    tally.shift_rms_percent = (square / shifts.len() as f64).sqrt();
    let k = ((shifts.len() as f64 * 0.99) as usize).min(shifts.len() - 1);
    tally.shift_p99_percent = *shifts.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1 as f64;
    tally.shift_max_percent = shifts.iter().fold(0f32, |a, &b| a.max(b)) as f64;
}

/// Both fields in one form: `albedo12m` (cell by month, per cent) and `snoalb` (fraction).
type Form = (Vec<f32>, Vec<f32>);

struct Places { native: Form, centred: Form }

/// Both forms (and, asked for, the uncut one) from the two MODIS archives.
struct Geography<'a> { cfg: &'a AlbedoPlaceConfig, mesh: Mesh, tree: KdTree, landmask: &'a [i32], workers: usize,
    pool: Option<rayon::ThreadPool>, cache: TileMapCache, albedo: &'a Path, snow: &'a Path }

impl<'a> Geography<'a> {
    fn open(cfg: &'a AlbedoPlaceConfig, file: &netcrust::File, landmask: &'a [i32], progress: &dyn Fn(&str)) -> MpasResult<Self> {
        let Some((albedo, snow)) = &cfg.geography else {
            return Err(MpasError::Refusal("the forms need the two MODIS albedo archives; pass --geog DIR".into()));
        };
        for path in [albedo, snow] {
            if !path.join("index").is_file() {
                return Err(MpasError::Refusal(format!(
                    "the MODIS albedo archive {} is not there; both fields are made again from it", path.display())));
            }
        }
        // The coordinates the static build used: the file declares binary64, or it is binary32.
        let coordinates = file.attribute("rw_coordinate_representation")
            .and_then(|a| a.as_string().and_then(|tag| CoordinateRepresentation::from_tag(&tag)))
            .unwrap_or_default();
        let mesh = Mesh::read_as(&cfg.start, coordinates)?;
        progress(&format!("GRID\t{}\t{}\t{}\t{}", mesh.n_cells, mesh.n_edges, mesh.n_vertices, mesh.sphere_radius));
        let footprint = dataset_footprint(albedo, cfg.supersample, 1)?;
        let resident = (mesh.n_cells * (24 * 8 + 12 + mesh.max_edges * 16 + 4 * 13 * 4)
            + mesh.n_edges * 32 + mesh.n_vertices * 32) as u64;
        // The albedo and snow archives share one tile geometry: two maps of it, one for each form.
        let plan = plan_tile_parallelism(
            "albedo-place", resident, footprint.tile_bytes, 0, 1024 * 1024 * 1024,
            resolve_tile_workers(cfg.tile_workers),
            (2 * footprint.map_bytes).min(TILE_MAP_CACHE_CAP_BYTES), cfg.host_memory_limit_bytes,
        )?;
        let pool = if plan.workers > 1 {
            Some(rayon::ThreadPoolBuilder::new().stack_size(crate::execution::BRIDGE_STACK_BYTES).num_threads(plan.workers).build()
                .map_err(|e| MpasError::Refusal(format!("cannot start albedo tile workers: {e}")))?)
        } else { None };
        Ok(Self { cfg, tree: KdTree::new(&mesh), mesh, landmask, workers: plan.workers, pool,
            cache: TileMapCache::new(plan.tile_map_cache_bytes), albedo, snow })
    }

    fn form(&self, centred: bool, factor: usize) -> MpasResult<Form> {
        let ctx = GeogContext {
            mesh: &self.mesh, tree: &self.tree, max_d2: self.mesh.max_search_distance2(),
            workers: self.workers, pool: self.pool.as_ref(), cache: &self.cache, native_subpixels: !centred,
        };
        let (months, ds) = continuous_mean(&ctx, self.albedo, factor, Some(self.landmask), MeanPolicy::Albedo)?;
        if ds.index.nz() != 12 {
            return Err(MpasError::Refusal(format!("albedo must carry 12 months, got {}", ds.index.nz())));
        }
        Ok((months, snow_albedo(&ctx, self.snow, factor, self.landmask)?.0))
    }

    fn places(&self) -> MpasResult<Places> {
        Ok(Places { native: self.form(false, self.cfg.supersample)?, centred: self.form(true, self.cfg.supersample)? })
    }
}

// The packed table: magic, header length, header JSON, then 15 planes of
// 16-bit words over the land cells in cell order, low bytes before high bytes
// so the package that carries it compresses it.
const TABLE_MAGIC: &[u8; 8] = b"RWALBPL1";
/// Quantum of the two anchor planes (native's July and native's snow albedo), in per cent: 0..85 in 16 bits.
const ANCHOR_QUANTUM: f32 = 1.3e-3;
/// Quantum of the 13 difference planes (centred less native), in per cent.
const SHIFT_QUANTUM: f32 = 1.0e-3;
const ANCHOR_MONTH: usize = 6;
/// Both quanta's rounding and the storage of the held value.
const ANCHOR_TOLERANCE: f32 = 2.0e-3;

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct AlbedoTableHeader {
    pub schema: String,
    pub n_cells: usize,
    pub land_cells: usize,
    /// SHA-256 of the land mask, one byte a cell.
    pub landmask_sha256: String,
    /// The grid the static was made from, as its provenance names it.
    pub grid_sha256: Option<String>,
    pub supersample: usize,
}

fn mask_sha(landmask: &[i32]) -> String {
    use sha2::{Digest, Sha256};
    let bytes: Vec<u8> = landmask.iter().map(|&v| v as u8).collect();
    Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn pack_table(places: &Places, landmask: &[i32], supersample: usize, grid_sha256: Option<String>) -> MpasResult<Vec<u8>> {
    let land: Vec<usize> = (0..landmask.len()).filter(|&c| landmask[c] != 0).collect();
    let header = AlbedoTableHeader { schema: "rw-mpas-albedo-places/v1".into(), n_cells: landmask.len(),
        land_cells: land.len(), landmask_sha256: mask_sha(landmask), grid_sha256, supersample };
    let mut planes: Vec<Vec<u16>> = vec![
        land.iter().map(|&c| (places.native.0[c * 12 + ANCHOR_MONTH] / ANCHOR_QUANTUM).round() as u16).collect(),
        land.iter().map(|&c| (places.native.1[c] * 100. / ANCHOR_QUANTUM).round() as u16).collect(),
        land.iter().map(|&c| ((places.centred.1[c] - places.native.1[c]) * 100. / SHIFT_QUANTUM).round() as i16 as u16).collect(),
    ];
    // Each month less the month before: neighbouring months move alike.
    let mut before = vec![0i16; land.len()];
    for month in 0..12 {
        let words: Vec<i16> = land.iter().map(|&c| {
            let k = c * 12 + month;
            ((places.centred.0[k] - places.native.0[k]) / SHIFT_QUANTUM).round() as i16
        }).collect();
        planes.push(words.iter().zip(&before).map(|(a, b)| a.wrapping_sub(*b) as u16).collect());
        before = words;
    }
    // A shift past 16 bits would come back as another number.
    let most = SHIFT_QUANTUM * i16::MAX as f32;
    if let Some(c) = land.iter().find(|&&c| (places.centred.1[c] - places.native.1[c]).abs() * 100. > most
        || (c * 12..c * 12 + 12).any(|k| (places.centred.0[k] - places.native.0[k]).abs() > most)) {
        return Err(MpasError::Refusal(format!("cell {} moves by more than {most} per cent, which the table cannot hold", c + 1)));
    }
    let text = serde_json::to_vec(&header).map_err(|e| MpasError::Refusal(e.to_string()))?;
    let mut out = TABLE_MAGIC.to_vec();
    out.extend((text.len() as u32).to_le_bytes());
    out.extend(text);
    for plane in planes {
        out.extend(plane.iter().map(|v| *v as u8));
        out.extend(plane.iter().map(|v| (*v >> 8) as u8));
    }
    Ok(out)
}

/// The two forms as the table and the start's own values give them: a cell
/// that holds the declared form's July and snow albedo holds that form, and
/// the other is its own values moved by the packed difference. A cell that
/// holds neither gets both forms from the anchors, so it matches neither.
fn unpack_table(bytes: &[u8], landmask: &[i32], held: &Form, held_centred: bool) -> MpasResult<Places> {
    let bad = |what: &str| MpasError::Refusal(format!("the albedo table {what}"));
    if bytes.len() < 12 || &bytes[..8] != TABLE_MAGIC { return Err(bad("is not one (no RWALBPL1 at its start)")); }
    let size = u32::from_le_bytes(bytes[8..12].try_into().expect("four bytes")) as usize;
    let text = bytes.get(12..12 + size).ok_or_else(|| bad("is cut short"))?;
    let header: AlbedoTableHeader = serde_json::from_slice(text).map_err(|e| bad(&format!("has no readable header: {e}")))?;
    let land: Vec<usize> = (0..landmask.len()).filter(|&c| landmask[c] != 0).collect();
    if header.n_cells != landmask.len() || header.landmask_sha256 != mask_sha(landmask) {
        return Err(bad(&format!("is for another mesh or land mask ({} cells, {} of them land)", header.n_cells, header.land_cells)));
    }
    let raw = &bytes[12 + size..];
    let n = land.len();
    if raw.len() != 15 * 2 * n { return Err(bad("holds another number of values than its header says")); }
    let word = |plane: usize, i: usize| u16::from_le_bytes([raw[plane * 2 * n + i], raw[(plane * 2 + 1) * n + i]]);
    let mut places = Places { native: held.clone(), centred: held.clone() };
    for (i, &c) in land.iter().enumerate() {
        let snow_shift = word(2, i) as i16 as f32 * SHIFT_QUANTUM / 100.;
        let mut sum = 0i16;
        let shift: [f32; 12] = std::array::from_fn(|m| { sum = sum.wrapping_add(word(3 + m, i) as i16); sum as f32 * SHIFT_QUANTUM });
        let sign = if held_centred { -1. } else { 1. };
        let (held_form, other_form) = if held_centred { (&mut places.centred, &mut places.native) }
            else { (&mut places.native, &mut places.centred) };
        let july = word(0, i) as f32 * ANCHOR_QUANTUM + if held_centred { shift[ANCHOR_MONTH] } else { 0. };
        let at = c * 12..(c + 1) * 12;
        if (held.0[c * 12 + ANCHOR_MONTH] - july).abs() > ANCHOR_TOLERANCE { held_form.0[at.clone()].fill(july); }
        for (m, k) in at.enumerate() { other_form.0[k] = held_form.0[k] + sign * shift[m]; }
        let snow = word(1, i) as f32 * ANCHOR_QUANTUM / 100. + if held_centred { snow_shift } else { 0. };
        if (held.1[c] - snow).abs() > ANCHOR_TOLERANCE / 100. { held_form.1[c] = snow; }
        other_form.1[c] = held_form.1[c] + sign * snow_shift;
    }
    Ok(places)
}

/// Pack the two forms of the start's mesh into the file a machine without the
/// geography moves the two fields with.
pub fn make_table(cfg: &AlbedoPlaceConfig, progress: &dyn Fn(&str)) -> MpasResult<AlbedoTableHeader> {
    let file = netcrust::File::open(&cfg.start)?;
    let landmask = land(&file)?;
    let places = Geography::open(cfg, &file, &landmask, progress)?.places()?;
    let grid = file.attribute("rw_static_provenance_json").and_then(|a| a.as_string().map(|s| s.to_string()))
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|v| v["grid_sha256"].as_str().map(str::to_string));
    let bytes = pack_table(&places, &landmask, cfg.supersample, grid)?;
    std::fs::write(&cfg.out, &bytes).map_err(|e| MpasError::Refusal(format!("cannot write {}: {e}", cfg.out.display())))?;
    let size = u32::from_le_bytes(bytes[8..12].try_into().expect("four bytes")) as usize;
    serde_json::from_slice(&bytes[12..12 + size]).map_err(|e| MpasError::Refusal(e.to_string()))
}

fn floats(file: &netcrust::File, name: &str, len: usize) -> MpasResult<Vec<f32>> {
    let values = file.read_array_f64(name)
        .map_err(|e| MpasError::Refusal(format!("the start has no readable {name}: {e}")))?.into_values();
    if values.len() != len {
        return Err(MpasError::Refusal(format!("the start's {name} has {} values, expected {len}", values.len())));
    }
    Ok(values.into_iter().map(|v| v as f32).collect())
}

fn land(file: &netcrust::File) -> MpasResult<Vec<i32>> {
    let values = file.read_array_f64("landmask")
        .map_err(|e| MpasError::Refusal(format!("the start has no readable landmask: {e}")))?.into_values();
    Ok(values.into_iter().map(|v| v as i32).collect())
}

/// The start's own date, from its `xtime`; none for a static's zero stamp.
fn start_date(file: &netcrust::File) -> Option<(i32, u32, u32)> {
    let text = file.read_strings("xtime").ok()?.into_iter().next()?;
    let mut parts = text.trim().get(..10)?.split('-');
    let (y, m, d) = (parts.next()?.parse().ok()?, parts.next()?.parse().ok()?, parts.next()?.parse().ok()?);
    (y > 0 && (1..=12).contains(&m) && (1..=31).contains(&d)).then_some((y, m, d))
}

/// The ten statistics with the wanted boxes in every cell that holds the other form's ten values.
fn move_drag(held: &mut [Vec<f32>], other: &[Vec<f32>], wanted: &[Vec<f32>]) -> DragPlace {
    let n = held[0].len();
    let mut tally = DragPlace { cells: n, ..Default::default() };
    let (mut apart, mut size, mut relief) = (0f64, 0f64, 0usize);
    for c in 0..n {
        let same = |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().zip(b).all(|(x, y)| (x[c] - y[c]).abs() <= 1e-5 * y[c].abs().max(1.0));
        if other[0][c] > 0. || wanted[0][c] > 0. {
            relief += 1;
            apart += f64::from(wanted[0][c] - other[0][c]).powi(2);
            size += f64::from(wanted[0][c]).powi(2);
        }
        if same(held, other) {
            if !same(other, wanted) {
                tally.changed += 1;
                for k in 0..held.len() { held[k][c] = wanted[k][c]; }
            }
        } else if !same(held, wanted) {
            tally.held_neither += 1;
        }
    }
    tally.var2d_shift_rms_m = (apart / relief.max(1) as f64).sqrt();
    tally.var2d_rms_m = (size / relief.max(1) as f64).sqrt();
    tally
}

/// Both forms of the drag statistics on the start's own mesh, and the start's values moved to the wanted one.
fn place_drag(cfg: &AlbedoPlaceConfig, file: &netcrust::File, says_centred: bool, progress: &dyn Fn(&str)) -> MpasResult<Option<(Vec<Vec<f32>>, DragPlace)>> {
    let Some((topo, landuse)) = &cfg.drag else { return Ok(None) };
    if says_centred == cfg.centred || DRAG_FIELDS.iter().any(|name| file.variable(name).is_none()) { return Ok(None); }
    let mesh = crate::native_gwd::NativeMesh::read(&cfg.start, 1.0)?;
    let n = mesh.lat.len();
    let mut held = DRAG_FIELDS.iter().map(|name| floats(file, name, n)).collect::<MpasResult<Vec<_>>>()?;
    // A start whose producer leaves the statistics at zero (RRFS-MPAS) holds none to move.
    if held[0].iter().all(|&v| v == 0.) { return Ok(None); }
    let form = |centred: bool| -> MpasResult<Vec<Vec<f32>>> {
        let native = crate::native_gwd::NativeGwdConfig {
            topo: topo.clone(), landuse: landuse.clone(), topo_shift: crate::native_gwd::NX / 2, cell_scaling: 1.0,
            recipe: Default::default(), centred, host_memory_limit_bytes: cfg.host_memory_limit_bytes,
            tile_workers: cfg.tile_workers, extra_resident_bytes: 0,
        };
        let rows = mesh.minimum_band_rows_for(native.recipe, centred)?.max(1024).min(crate::native_gwd::NY);
        let made = crate::native_gwd::compute(&native, &mesh, rows, progress)?;
        Ok([&made.var2d, &made.con].into_iter().chain(&made.oa).chain(&made.ol)
            .map(|v| v.iter().map(|&x| x as f32).collect()).collect())
    };
    let (other, wanted) = (form(!cfg.centred)?, form(cfg.centred)?);
    let tally = move_drag(&mut held, &other, &wanted);
    progress(&format!("DRAG\t{}\t{}\t{}", tally.cells, tally.changed, tally.held_neither));
    Ok(Some((held, tally)))
}

/// Read the start, make both forms, and write the wanted one beside it.
pub fn place_albedo(cfg: &AlbedoPlaceConfig, progress: &dyn Fn(&str)) -> MpasResult<AlbedoPlaceReceipt> {
    let started = Instant::now();
    if cfg.out.exists() && !cfg.clobber {
        return Err(MpasError::Refusal(format!("{} exists; pass --clobber to replace it", cfg.out.display())));
    }
    let file = netcrust::File::open(&cfg.start)?;
    let landmask = land(&file)?;
    let n_cells = landmask.len();
    let first: Form = (floats(&file, "albedo12m", n_cells * 12)?, floats(&file, "snoalb", n_cells)?);
    let said = file.attribute(SUBPIXELS_ATTR).and_then(|a| a.as_string().map(|s| s.to_string()));
    let says_centred = said.as_deref() == Some(SUBPIXELS_CENTRED);

    // Put the wanted form where the other is held, from one pair of forms. The table has no months for a cell that holds
    // only the fill (see `unpack_table`: both its forms are July in every month), but it has its snow albedo.
    let put = |other: &Form, wanted: &Form, has_months: bool| {
        let mut held = first.clone();
        let months = move_field(&mut held.0, &other.0, &wanted.0, &landmask, 12, 1.0, (cfg.centred && has_months).then_some(NO_SAMPLE.0));
        let snow = move_field(&mut held.1, &other.1, &wanted.1, &landmask, 1, 100.0, cfg.centred.then_some(NO_SAMPLE.1));
        (held, months, snow)
    };
    let most_neither = |t: &AlbedoFieldPlace| t.held_neither > t.held_other + t.held_wanted;
    let pick = |p: &Places| if cfg.centred { (p.native.clone(), p.centred.clone()) } else { (p.centred.clone(), p.native.clone()) };

    let mut from = "table";
    let mut forms = None;
    if let Some(table) = &cfg.table {
        let bytes = std::fs::read(table).map_err(|e| MpasError::Refusal(format!("cannot read {}: {e}", table.display())))?;
        match unpack_table(&bytes, &landmask, &first, says_centred) {
            Ok(places) => {
                let (other, wanted) = pick(&places);
                let done = put(&other, &wanted, false);
                let without_months = if cfg.centred { (0..n_cells).filter(|&c| landmask[c] != 0
                    && done.0.0[c * 12..][..12].iter().all(|&v| v == NO_SAMPLE.0)
                    && !close(&done.0.0[c * 12..][..12], &wanted.0[c * 12..][..12], SAME_PERCENT)).count() } else { 0 };
                if cfg.geography.is_none() || (without_months == 0 && !most_neither(&done.1.0)) {
                    forms = Some((places, wanted, done, false));
                } else if without_months > 0 {
                    progress(&format!("TABLE\tnot used\tit has no months for {without_months} land cells that never had a sample"));
                }
            }
            Err(reason) if cfg.geography.is_some() => progress(&format!("TABLE\tnot used\t{reason}")),
            Err(reason) => return Err(reason),
        }
    }
    let (places, wanted, done, uncut) = match forms {
        Some(forms) => forms,
        None => {
            from = "geography";
            let geography = Geography::open(cfg, &file, &landmask, progress)?;
            let places = geography.places()?;
            let (other, wanted) = pick(&places);
            let done = put(&other, &wanted, true);
            if most_neither(&done.1.0) {
                let uncut = geography.form(cfg.centred, 1)?;
                let again = put(&uncut, &wanted, true);
                if most_neither(&again.1.0) { (places, wanted, done, false) }
                else { (places, wanted, again, true) }
            } else { (places, wanted, done, false) }
        }
    };
    let ((albedo, snow), (mut months_tally, moved), (mut snow_tally, moved_snow)) = done;
    shift(&mut months_tally, &first.0, &places.native.0, &places.centred.0, &landmask, 12, 1.0);
    shift(&mut snow_tally, &first.1, &places.native.1, &places.centred.1, &landmask, 1, 100.0);
    let held = match (months_tally.held_other, months_tally.held_wanted) {
        _ if most_neither(&months_tally) => "neither",
        (0, 0) => "both",
        (o, w) if w > o => form_name(cfg.centred),
        _ if uncut => "uncut",
        _ => form_name(!cfg.centred),
    };
    // A field from another source keeps every cell, the few that match by chance included.
    let (moved, moved_snow, albedo, snow) = if held == "neither" { (Vec::new(), Vec::new(), first.0.clone(), first.1.clone()) }
        else { (moved, moved_snow, albedo, snow) };
    if held == "neither" { months_tally.changed = 0; snow_tally.changed = 0; }
    progress(&format!("HELD\t{held}\t{}\t{}\t{from}\t{:.2}", moved.len(), moved_snow.len(), started.elapsed().as_secs_f64()));

    // The start's background albedo is its months at its date (init_surface_companions).
    let mut background = match file.variable("sfc_albbck") {
        Some(_) if !moved.is_empty() => match start_date(&file) {
            Some(date) => Some((floats(&file, "sfc_albbck", n_cells)?, date)),
            None => None,
        },
        _ => None,
    };
    let mut background_changed = 0;
    if let Some((values, (year, month, day))) = &mut background {
        let at_date = |months: &[f32]| {
            let planes: Vec<Vec<f32>> = (0..12).map(|m| moved.iter().map(|&c| months[c * 12 + m]).collect()).collect();
            crate::init::soil::monthly_interp_to_date(&planes, *year, *month, *day)
        };
        // The months the start itself holds: a cell without a sample holds the fill, not the other form.
        let (before, wanted) = (at_date(&first.0), at_date(&wanted.0));
        for (k, &c) in moved.iter().enumerate() {
            if (values[c] - before[k] / 100.).abs() <= SAME_PERCENT / 100. {
                values[c] = wanted[k] / 100.;
                background_changed += 1;
            }
        }
    }

    let drag = place_drag(cfg, &file, says_centred, progress)?;
    let drag_changed = drag.as_ref().is_some_and(|(_, tally)| tally.changed > 0);
    let changed = !moved.is_empty() || !moved_snow.is_empty() || drag_changed;
    if changed {
        let dims = vec![NcDim::record("Time"), NcDim::fixed("nCells", n_cells), NcDim::fixed("nMonths", 12)];
        let mut vars = vec![
            NcVarDef::new("albedo12m", NcType::Float, vec![1, 2]).with_attrs(vec![NcAttr::text("units", "-"),
                NcAttr::text("long_name", "Monthly climatological background albedo")]),
            NcVarDef::new("snoalb", NcType::Float, vec![1]).with_attrs(vec![NcAttr::text("units", "-"),
                NcAttr::text("long_name", "Annual maximum snow albedo")]),
        ];
        if background.is_some() {
            vars.push(NcVarDef::new("sfc_albbck", NcType::Float, vec![0, 1]).with_attrs(vec![
                NcAttr::text("units", "unitless"), NcAttr::text("long_name", "background surface albedo")]));
        }
        if drag_changed {
            vars.extend(DRAG_FIELDS.iter().map(|name| NcVarDef::new(*name, NcType::Float, vec![1])));
        }
        let attrs = vec![
            NcAttr::text("rw_mpas_albedo_place_schema", "rw-mpas-albedo-place/v1"),
            NcAttr::text(SUBPIXELS_ATTR, form_name(cfg.centred)),
        ];
        let mut writer = NcClassicWriter::create(&cfg.out, NcFormat::Offset64, dims, attrs, vars,
            background.is_some() as u64)?;
        writer.put("albedo12m", NcData::Floats(&albedo))?;
        writer.put("snoalb", NcData::Floats(&snow))?;
        if let Some((fields, _)) = drag.as_ref().filter(|_| drag_changed) {
            for (name, values) in DRAG_FIELDS.iter().zip(fields) { writer.put(name, NcData::Floats(values))?; }
        }
        if let Some((values, _)) = &background { writer.put_record("sfc_albbck", 0, NcData::Floats(values))?; }
        writer.finish()?;
    }
    Ok(AlbedoPlaceReceipt {
        schema: "rw-mpas-albedo-place.build/v1".into(),
        start: cfg.start.display().to_string(),
        wanted: form_name(cfg.centred).into(),
        held: held.into(),
        forms_from: from.into(),
        output_path: changed.then(|| cfg.out.display().to_string()),
        sha256: if changed { Some(crate::sha256_file(&cfg.out)?) } else { None },
        supersample: cfg.supersample,
        n_cells,
        fields: BTreeMap::from([("albedo12m".to_string(), months_tally), ("snoalb".to_string(), snow_tally)]),
        background_changed,
        drag: drag.map(|(_, tally)| tally),
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// THE BREAKAGE THIS PREVENTS: a start made before the parts were centred
    /// holds both fields 1.85 km south-east of their place, and the run read
    /// them there. Every cell that holds the other form's value takes the
    /// wanted one, a cell the init has rewritten keeps its own, and the way
    /// back gives the first words again.
    #[test]
    fn a_start_takes_the_wanted_form_and_keeps_rewritten_cells() {
        let landmask = [1, 1, 0, 1, 1];
        let native: Vec<f32> = (0..5 * 12).map(|k| 15.0 + k as f32 * 0.25).collect();
        let centred: Vec<f32> = native.iter().map(|v| v + 0.5).collect();
        let mut held = native.clone();
        held[2 * 12..3 * 12].fill(8.0); // water
        held[3 * 12..4 * 12].fill(LAND_ICE_PERCENT);
        held[4 * 12] = 31.0; // rewritten by the init
        let first = held.clone();
        let (mut tally, moved) = move_field(&mut held, &native, &centred, &landmask, 12, 1.0, None);
        assert_eq!(moved, [0, 1]);
        assert_eq!((tally.land_cells, tally.held_other, tally.land_ice, tally.held_neither), (4, 2, 1, 1));
        shift(&mut tally, &first, &native, &centred, &landmask, 12, 1.0);
        assert!((tally.shift_rms_percent - 0.5).abs() < 1e-6 && (tally.shift_max_percent - 0.5).abs() < 1e-6);
        assert_eq!(held[..24], centred[..24]);
        assert_eq!(held[24..], first[24..]);
        let (_, back) = move_field(&mut held, &centred, &native, &landmask, 12, 1.0, None);
        assert_eq!(back, [0, 1]);
        assert_eq!(held, first);
    }

    /// THE BREAKAGE THIS PREVENTS: see [`move_field`]. Two of three cells hold the fill, so counted as "neither" they
    /// would also have kept the third where it was.
    #[test]
    fn a_cell_that_never_had_a_sample_takes_the_wanted_value() {
        let native: Vec<f32> = (0..3 * 12).map(|k| 15.0 + k as f32 * 0.25).collect();
        let centred: Vec<f32> = native.iter().map(|v| v + 0.5).collect();
        let mut held = native.clone();
        held[12..].fill(NO_SAMPLE.0);
        let striped = held.clone();
        let (tally, moved) = move_field(&mut held, &native, &centred, &[1; 3], 12, 1.0, Some(NO_SAMPLE.0));
        assert_eq!((moved, held), (vec![0, 1, 2], centred.clone()));
        assert_eq!((tally.held_other, tally.held_no_sample, tally.held_neither), (3, 2, 0));
        // One the init has rewritten, a single month of 8 per cent included, keeps its own.
        let mut held = striped;
        held[12] = 31.0;
        let (tally, moved) = move_field(&mut held, &native, &centred, &[1; 3], 12, 1.0, Some(NO_SAMPLE.0));
        assert_eq!((moved, tally.held_neither), (vec![0, 2], 1));
        let mut snow = vec![0.0, 0.5, 0.7];
        move_field(&mut snow, &[0.6, 0.5, 0.6], &[0.65, 0.55, 0.65], &[1; 3], 1, 100.0, Some(NO_SAMPLE.1));
        assert_eq!(snow, [0.65, 0.55, 0.7]);
    }

    /// THE BREAKAGE THIS PREVENTS: a run in exact mode on a start whose drag
    /// boxes lie around their cells read another drag than MPAS-A's, and a plain
    /// run on an older start its neighbours' terrain. A cell takes the wanted ten
    /// values only where all ten are the other form's.
    #[test]
    fn the_drag_statistics_move_cell_by_cell() {
        let other: Vec<Vec<f32>> = (0..10).map(|k| (0..5).map(|c| (k * 7 + c) as f32 * 0.5).collect()).collect();
        let wanted: Vec<Vec<f32>> = other.iter().map(|v| v.iter().enumerate().map(|(c, x)| if c == 3 { *x } else { x + 1.25 }).collect()).collect();
        let mut held = other.clone();
        held[4][1] = 9.0; // one of its ten rewritten: the cell keeps all ten
        let first = held.clone();
        let tally = move_drag(&mut held, &other, &wanted);
        assert_eq!((tally.cells, tally.changed, tally.held_neither), (5, 3, 1));
        for k in 0..10 {
            assert_eq!([held[k][0], held[k][2], held[k][4]], [wanted[k][0], wanted[k][2], wanted[k][4]]);
            assert_eq!([held[k][1], held[k][3]], [first[k][1], first[k][3]]);
        }
        move_drag(&mut held, &wanted, &other);
        assert_eq!(held, first);
    }

    /// THE BREAKAGE THIS PREVENTS: a machine that runs a published global mesh
    /// from its ready static holds no geography, so it could not put the two
    /// fields in their place. The packed table gives the same values to half a
    /// thousandth of a per cent both ways, leaves a rewritten cell alone, and is
    /// refused on another mesh.
    #[test]
    fn a_packed_table_moves_a_start_without_the_geography() {
        let n = 40;
        let landmask: Vec<i32> = (0..n).map(|c| (c % 5 != 0) as i32).collect();
        let native: Form = ((0..n * 12).map(|k| 12.0 + (k * 37 % 211) as f32 * 0.123).collect(),
            (0..n).map(|c| 0.2 + (c * 17 % 29) as f32 * 0.021).collect());
        let centred: Form = (native.0.iter().enumerate().map(|(k, v)| v + ((k * 13 % 97) as f32 - 48.0) * 0.0517).collect(),
            native.1.iter().enumerate().map(|(c, v)| v + ((c * 7 % 19) as f32 - 9.0) * 0.00311).collect());
        let places = Places { native: native.clone(), centred: centred.clone() };
        let bytes = pack_table(&places, &landmask, 3, None).unwrap();
        for (from, to, held_centred) in [(&native, &centred, false), (&centred, &native, true)] {
            let mut held = from.clone();
            held.1[7] = 0.75; // sea ice, written by the init
            let made = unpack_table(&bytes, &landmask, &held, held_centred).unwrap();
            let (other, wanted) = if held_centred { (&made.centred, &made.native) } else { (&made.native, &made.centred) };
            move_field(&mut held.0, &other.0, &wanted.0, &landmask, 12, 1.0, None);
            move_field(&mut held.1, &other.1, &wanted.1, &landmask, 1, 100.0, None);
            for c in 0..n {
                let expected = if landmask[c] == 0 { from } else { to };
                for k in c * 12..(c + 1) * 12 { assert!((held.0[k] - expected.0[k]).abs() < 6e-4, "cell {c}"); }
                let snow = if c == 7 { 0.75 } else { expected.1[c] };
                assert!((held.1[c] - snow).abs() < 6e-6, "cell {c}: {} against {snow}", held.1[c]);
            }
        }
        let mut other_mask = landmask.clone();
        other_mask[0] = 1;
        assert!(unpack_table(&bytes, &other_mask, &native, false).is_err());
    }

    /// THE BREAKAGE THIS PREVENTS: the packed table holds a cell's July and how far its months move, never the months, so
    /// a cell that held only the fill came out with its July albedo in all twelve. It keeps what it holds where there is
    /// no geography, and with a geography the months are made from that. Its snow albedo is in the table and is mended.
    #[test]
    fn a_table_gives_no_months_to_a_cell_that_never_had_a_sample() {
        let native: Form = ((0..4 * 12).map(|k| 15.0 + k as f32 * 0.25).collect(), vec![0.5, 0.55, 0.6, 0.65]);
        let centred: Form = (native.0.iter().map(|v| v + 0.5).collect(), native.1.iter().map(|v| v + 0.01).collect());
        let root = std::env::temp_dir().join(format!("rw-mpas-albedo-table-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = |name: &str| root.join(name);
        std::fs::write(path("table.bin"),
            pack_table(&Places { native: native.clone(), centred: centred.clone() }, &[1; 4], 3, None).unwrap()).unwrap();
        let mut held = native.clone();
        held.0[12..24].fill(NO_SAMPLE.0);
        held.1[1] = NO_SAMPLE.1;
        let dims = vec![NcDim::fixed("nCells", 4), NcDim::fixed("nMonths", 12)];
        let vars = vec![NcVarDef::new("landmask", NcType::Int, vec![0]), NcVarDef::new("albedo12m", NcType::Float, vec![0, 1]),
            NcVarDef::new("snoalb", NcType::Float, vec![0])];
        let mut start = NcClassicWriter::create(&path("start.nc"), NcFormat::Offset64, dims, vec![], vars, 0).unwrap();
        start.put("landmask", NcData::Ints(&[1; 4])).unwrap();
        start.put("albedo12m", NcData::Floats(&held.0)).unwrap();
        start.put("snoalb", NcData::Floats(&held.1)).unwrap();
        start.finish().unwrap();
        let mut cfg = AlbedoPlaceConfig { start: path("start.nc"), out: path("placed.nc"), table: Some(path("table.bin")),
            geography: None, drag: None, supersample: 3, centred: true, host_memory_limit_bytes: None, tile_workers: None,
            clobber: true };
        let receipt = place_albedo(&cfg, &|_| ()).unwrap();
        let placed = netcrust::File::open(path("placed.nc")).unwrap();
        let (months, snow) = (floats(&placed, "albedo12m", 48).unwrap(), floats(&placed, "snoalb", 4).unwrap());
        assert_eq!(months[12..24], [NO_SAMPLE.0; 12]);
        assert!(close(&months[..12], &centred.0[..12], 2e-3) && close(&months[24..], &centred.0[24..], 2e-3));
        assert!(close(&snow, &centred.1, 2e-5), "{snow:?}");
        assert_eq!((receipt.fields["albedo12m"].held_neither, receipt.fields["snoalb"].held_no_sample), (1, 1));
        // Where a geography is named the table is set aside; this one is not there, and is asked for.
        cfg.geography = Some((path("no-albedo"), path("no-snow")));
        let asked = place_albedo(&cfg, &|_| ()).unwrap_err().to_string();
        assert!(asked.contains("no-albedo"), "{asked}");
        std::fs::remove_dir_all(&root).unwrap();
    }
}
