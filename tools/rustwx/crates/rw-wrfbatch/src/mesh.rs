//! `mesh:` and `meshdiff:` products: an unstructured model mesh drawn CELL BY
//! CELL, straight from a history frame and its grid file.
//!
//! WHAT BREAKAGE THIS PREVENTS (gate law): a mesh forecast
//! resampled onto a lat/lon frame before it is drawn.  Every other family
//! here starts from a structured `(ny, nx)` plane, so a Voronoi mesh reaches
//! them through a regrid, and the regrid invents values between cell centres,
//! erases the mesh's own refinement, and smears a forty-cell response across
//! its neighbours.  A pair difference exists to show exactly that response.
//!
//! So this family never regrids.  It reads the history frame's own
//! `nCells`-shaped field, reads the cell boundaries out of the grid file
//! (`verticesOnCell`, `nEdgesOnCell`, `latVertex`/`lonVertex`), projects each
//! ring into the SAME projected space the panel's basemap is built in, and
//! hands the renderer one filled polygon per cell with a hairline along every
//! edge.  Basemap, chrome, colorbar and provenance label are the ones every
//! other product carries.
//!
//! ## Product grammar
//!
//! ```text
//! mesh:<field>[:colmax|:colmin|:level=K][@LO[..HI]][~log]
//! meshdiff:<field>[:colmax|:colmin|:level=K][@LO[..HI]][~log]
//! ```
//!
//! * `<field>` is a variable name in the history file, exactly as the file
//!   spells it (`qi`, `qc`, `refl10cm`, a carried tracer, ...).  Nothing in
//!   this module knows any model's variable list: a field this build has
//!   never heard of is a name in a file, not a code path.
//! * A 3-D `(nCells, nVertLevels)` field needs a level selector and is
//!   refused by name without one; `:colmax` and `:colmin` take the column
//!   extreme, `:level=K` takes one level, counted the way the model counts
//!   them (`level=1` is the first).
//! * `~log` draws `log10` of the field, with zero and negative cells taking
//!   the theme's empty fill, for quantities that span decades.
//! * `@LO[..HI]` fixes the fill's range in the field's OWN units and gives
//!   every cell below `LO` the theme's empty fill.  Absent, the ramp spans
//!   the frame's full finite range, which is right for a field whose zero
//!   means zero and wrong for one carrying a no-echo sentinel: simulated
//!   reflectivity is -95 dBZ wherever there is nothing, and a ramp from
//!   -95 to +50 spends nine tenths of its colours on empty air.  A user
//!   naming `@5` is naming a threshold, not adding a code path, so a field
//!   this build has never seen still gets a readable panel.  The two ends
//!   are separated by `..`, never a comma: `--products` is a comma-separated
//!   list and a range written with one would be read as two products.
//!
//! `meshdiff:` subtracts a reference frame cell by cell and draws the result
//! on a zero-centred diverging scale.  The reference comes from
//! `--mesh-reference PATH` the way `--minus-store-root` gives the store
//! route's `diff:` family its reference: a directory holding the other leg's
//! frames (matched by file name) or a single file when a single frame is
//! rendered.  `--mesh-labels A,B` names the two legs; the default is
//! `TREATMENT,CONTROL`.
//!
//! The grid file is `--mesh-grid FILE.nc` and is required: a history frame
//! carries cell CENTRES and no boundaries at all, so without it there are no
//! polygons to draw and the family refuses rather than falling back to the
//! regrid it exists to avoid.

use std::path::{Path, PathBuf};

// The decade shift a colorbar needs to say a number at all.  It lives in
// `rustwx-products` beside the style that carries it, because the generic
// `var:` route needs exactly the same arithmetic on exactly the same
// grounds and two copies would be two answers.  Re-exported here so this
// module's own path keeps working.
pub use rustwx_products::viewer::{display_exponent, drawn_units, scaled_units};

use rustwx_render::{
    ColorScale, CoreField2D, CoreGridShape, CoreLatLonGrid, CoreProductKey,
    MapRenderRequest, MeshCell, MeshCellsLayer, PngWriteOptions, ProductVisualMode,
    ProjectedDomain, ProjectedMapBuildOptions, RenderTheme, build_projected_map_with_options,
    map_frame_aspect_ratio_for_mode, project_geographic_points_with_options,
    project_geographic_rings_with_options,
    resolved_projection_for_options, save_png_profile_with_options,
};

/// Earth's radius in metres, for turning the grid file's unit-sphere
/// `areaCell` into a spacing a caption can carry.
const EARTH_RADIUS_M: f64 = 6_371_229.0;

/// The two product-family prefixes.
pub const PREFIX: &str = "mesh:";
pub const DIFF_PREFIX: &str = "meshdiff:";

/// How a 3-D field becomes one value per cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LevelSelect {
    /// A 2-D field: nothing to select.
    Plane,
    ColumnMax,
    ColumnMin,
    /// One level, counted from 1 the way the model counts them.
    Level(usize),
}

impl LevelSelect {
    fn label(self) -> Option<String> {
        match self {
            Self::Plane => None,
            Self::ColumnMax => Some("column maximum".to_string()),
            Self::ColumnMin => Some("column minimum".to_string()),
            Self::Level(k) => Some(format!("level {k}")),
        }
    }

    fn slug(self) -> Option<&'static str> {
        match self {
            Self::Plane => None,
            Self::ColumnMax => Some("colmax"),
            Self::ColumnMin => Some("colmin"),
            Self::Level(_) => Some("level"),
        }
    }
}

/// A parsed `mesh:` / `meshdiff:` product.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshProduct {
    /// The token as typed, for event lines.
    pub token: String,
    pub field: String,
    pub level: LevelSelect,
    pub log: bool,
    /// `@LO[..HI]`: the fill's range in the field's own units.  `LO` is also
    /// the mask: a cell below it takes the theme's empty fill.  On a
    /// difference `@R` is the bar's reach either side of zero, and nothing
    /// is masked ([`MeshProduct::reach`]).
    pub range: Option<(f64, Option<f64>)>,
    /// True for `meshdiff:`.
    pub difference: bool,
}

impl MeshProduct {
    /// The reach a `meshdiff:` token names for its bar, in the field's own
    /// units: `@R` draws -R to R, so every frame and every lead of a set can
    /// share one bar.  A floor means nothing on a signed field, so `@-R..R`
    /// is the same ask.
    pub fn reach(&self) -> Option<f64> {
        let (lo, hi) = self.range.filter(|_| self.difference)?;
        Some(lo.abs().max(hi.map_or(0.0, f64::abs)))
    }

    /// `mesh_qi_colmax` / `meshdiff_qi_colmax`: the product half of the
    /// output filename, request-safe and stable across runs.
    pub fn slug(&self) -> String {
        let head = if self.difference { "meshdiff" } else { "mesh" };
        let mut slug = format!("{head}_{}", safe_component(&self.field));
        if let LevelSelect::Level(k) = self.level {
            slug.push_str(&format!("_level{k}"));
        } else if let Some(tag) = self.level.slug() {
            slug.push('_');
            slug.push_str(tag);
        }
        if self.log {
            slug.push_str("_log");
        }
        if let Some((lo, hi)) = self.range {
            slug.push_str(&format!("_from{}", safe_component(&format!("{lo}"))));
            if let Some(hi) = hi {
                slug.push_str(&format!("_to{}", safe_component(&format!("{hi}"))));
            }
        }
        slug
    }

    /// The panel headline: what was drawn, and how the column was reduced.
    pub fn title(&self, units: &str, labels: (&str, &str)) -> String {
        let mut title = self.field.clone();
        if let Some(reduction) = self.level.label() {
            title.push_str(": ");
            title.push_str(&reduction);
        }
        if self.log {
            title = format!("log10 {title}");
        }
        if self.difference {
            title.push_str(&format!(", {} minus {}", labels.0, labels.1));
        }
        if !units.trim().is_empty() {
            title.push_str(&format!(" [{}]", units.trim()));
        }
        title
    }
}

fn safe_component(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut last_underscore = false;
    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_underscore = false;
        } else if !last_underscore {
            out.push('_');
            last_underscore = true;
        }
    }
    out.trim_matches('_').to_string()
}

/// Split a `--products` value into the rest of the spec and the mesh
/// products.  Group keywords carry no mesh products; a comma-separated list
/// may mix families.
pub fn split_product_spec(spec: &str) -> Result<(String, Vec<MeshProduct>), String> {
    let trimmed = spec.trim();
    if trimmed.eq_ignore_ascii_case("all")
        || ["direct", "derived", "heavy", "windowed"]
            .iter()
            .any(|group| trimmed.eq_ignore_ascii_case(group))
    {
        return Ok((trimmed.to_string(), Vec::new()));
    }
    let mut rest = Vec::new();
    let mut mesh = Vec::new();
    for token in trimmed.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        if token.starts_with(PREFIX) || token.starts_with(DIFF_PREFIX) {
            mesh.push(parse_mesh_product(token)?);
        } else {
            rest.push(token.to_string());
        }
    }
    Ok((rest.join(","), mesh))
}

/// Parse one `mesh:` / `meshdiff:` token.
pub fn parse_mesh_product(token: &str) -> Result<MeshProduct, String> {
    let (difference, body) = match token.strip_prefix(DIFF_PREFIX) {
        Some(body) => (true, body),
        None => (
            false,
            token
                .strip_prefix(PREFIX)
                .ok_or_else(|| format!("'{token}' is not a mesh: or meshdiff: product"))?,
        ),
    };
    let (body, log) = match body.strip_suffix("~log") {
        Some(head) => (head, true),
        None => (body, false),
    };
    let (body, range) = match body.split_once('@') {
        None => (body, None),
        Some((head, tail)) => {
            let mut bounds = tail.split("..").map(str::trim);
            let lo_text = bounds.next().unwrap_or("");
            let lo: f64 = lo_text.parse().map_err(|_| {
                format!("'{token}': range floor '{lo_text}' is not a number")
            })?;
            let hi = match bounds.next() {
                None | Some("") => None,
                Some(text) => {
                    let hi: f64 = text.parse().map_err(|_| {
                        format!("'{token}': range top '{text}' is not a number")
                    })?;
                    if hi <= lo {
                        return Err(format!(
                            "'{token}': range top {hi} is not above its floor {lo}"
                        ));
                    }
                    Some(hi)
                }
            };
            if bounds.next().is_some() {
                return Err(format!(
                    "'{token}': a range is @LO or @LO..HI, not three values"
                ));
            }
            if difference && lo.abs().max(hi.map_or(0.0, f64::abs)) == 0.0 {
                return Err(format!(
                    "'{token}': a difference's range is its reach either side of zero, above 0"
                ));
            }
            (head, Some((lo, hi)))
        }
    };
    let mut parts = body.split(':');
    let field = parts
        .next()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| {
            format!("'{token}': name a history variable after the prefix, e.g. mesh:qi:colmax")
        })?
        .to_string();
    if field.contains(char::is_whitespace) || field.chars().any(char::is_control) {
        return Err(format!("'{token}': '{field}' is not a variable name"));
    }
    let mut level = LevelSelect::Plane;
    for modifier in parts {
        let modifier = modifier.trim();
        level = match modifier {
            "colmax" => LevelSelect::ColumnMax,
            "colmin" => LevelSelect::ColumnMin,
            other => match other.strip_prefix("level=") {
                Some(index) => {
                    let index: usize = index.parse().map_err(|_| {
                        format!("'{token}': level '{index}' is not a whole number")
                    })?;
                    if index == 0 {
                        return Err(format!(
                            "'{token}': levels are counted from 1, the way the model counts them"
                        ));
                    }
                    LevelSelect::Level(index)
                }
                None => {
                    return Err(format!(
                        "'{token}': '{other}' is not a mesh modifier; the modifiers are \
                         colmax, colmin and level=K"
                    ));
                }
            },
        };
    }
    Ok(MeshProduct {
        token: token.to_string(),
        field,
        level,
        log,
        range,
        difference,
    })
}

/// The cell geometry of one mesh, read from a grid file.
pub struct MeshGeometry {
    pub n_cells: usize,
    /// Cell centres, degrees.
    pub lat_cell_deg: Vec<f32>,
    pub lon_cell_deg: Vec<f32>,
    /// One boundary ring per cell, `(lat, lon)` in degrees. The map's
    /// projector splits rings at its actual cut before drawing them.
    pub rings_deg: Vec<Vec<(f64, f64)>>,
    /// Which cell each ring belongs to.
    pub ring_cell: Vec<usize>,
    /// `bdyMaskCell` when the file carries one: non-zero marks a regional
    /// mesh's relaxation ring.
    pub boundary_mask: Option<Vec<i32>>,
    /// Cell-centre spacing in km, smallest and largest, from `areaCell`.
    pub spacing_km: (f64, f64),
    /// The mesh's own `nominalMinDc` stamp in km, when the file carries one.
    /// Preferred for the headline spacing: it is the number the mesh
    /// registry pairs a grid file to its static file on, so it is the
    /// number the mesh is KNOWN by, while the areaCell minimum is whatever
    /// the finest cell happened to come out at.
    pub nominal_min_dc_km: Option<f64>,
}

impl MeshGeometry {
    /// `3.75 km limited-area hex mesh` / `0.94-60.0 km global hex mesh`:
    /// derived from the file, never from a case name.
    pub fn description(&self) -> String {
        let (area_min, max) = self.spacing_km;
        let min = self.nominal_min_dc_km.unwrap_or(area_min);
        // Each end carries its OWN unit.  A variable-resolution global mesh
        // runs from sub-kilometre to a hundred kilometres, and one unit for
        // both ends printed the coarse end as 124805 m.
        // Both ends in one unit state it once ("3.75-7.13 km"); a mesh that
        // runs from sub-kilometre to a hundred kilometres needs both.
        let spacing = match (spacing_label(min), spacing_label(max)) {
            (low, _) if max <= min * 1.2 => low,
            (low, high) => match (low.rsplit_once(' '), high.rsplit_once(' ')) {
                (Some((low_value, low_unit)), Some((_, high_unit)))
                    if low_unit == high_unit =>
                {
                    format!("{low_value}-{high}")
                }
                _ => format!("{low}-{high}"),
            },
        };
        let extent = match self.boundary_mask.as_ref() {
            Some(mask) if mask.iter().any(|value| *value != 0) => "limited-area",
            _ => "global",
        };
        format!("{spacing} {extent} hex mesh")
    }

    /// `d01-3.75km`: the domain token in the output filename, the shape the
    /// render layout already places by.
    pub fn domain_slug(&self) -> String {
        let min = self.nominal_min_dc_km.unwrap_or(self.spacing_km.0);
        let token = if min >= 1.0 {
            format!("{}km", spacing_number(min, false))
        } else {
            format!("{}m", spacing_number(min, true))
        };
        format!("d01-{token}")
    }

    pub fn bounds(&self) -> (f64, f64, f64, f64) {
        let mut west = f64::INFINITY;
        let mut east = f64::NEG_INFINITY;
        let mut south = f64::INFINITY;
        let mut north = f64::NEG_INFINITY;
        for ring in &self.rings_deg {
            for &(lat, lon) in ring {
                west = west.min(lon);
                east = east.max(lon);
                south = south.min(lat);
                north = north.max(lat);
            }
        }
        if !west.is_finite() {
            return (-180.0, 180.0, -90.0, 90.0);
        }
        (west, east, south.max(-90.0), north.min(90.0))
    }
}

/// `3.75` / `938`: a spacing number without its unit, trailing zeros gone.
fn spacing_number(km: f64, metres: bool) -> String {
    if metres {
        return format!("{:.0}", km * 1000.0);
    }
    let text = format!("{km:.2}");
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// `938 m` / `3.75 km` / `125 km`: a spacing with the unit that suits it.
fn spacing_label(km: f64) -> String {
    if km < 1.0 {
        format!("{} m", spacing_number(km, true))
    } else if km >= 100.0 {
        format!("{:.0} km", km)
    } else {
        format!("{} km", spacing_number(km, false))
    }
}

fn read_indices(file: &netcrust::File, name: &str) -> Result<Vec<f64>, String> {
    file.read_f64(name)
        .map_err(|err| format!("{name}: {err}"))
}

/// Read the cell boundaries out of an MPAS-shaped grid file.
pub fn read_mesh_geometry(path: &Path) -> Result<MeshGeometry, String> {
    let file = netcrust::File::open(path)
        .map_err(|err| format!("{} is not a netCDF file this reader can open: {err}", path.display()))?;
    let n_cells = file
        .dimension("nCells")
        .ok_or_else(|| {
            format!(
                "{} has no nCells dimension, so it is not the grid file for a mesh forecast",
                path.display()
            )
        })?
        .len();
    let max_edges = file
        .dimension("maxEdges")
        .ok_or_else(|| format!("{} has no maxEdges dimension", path.display()))?
        .len();

    let lat_cell = read_indices(&file, "latCell")?;
    let lon_cell = read_indices(&file, "lonCell")?;
    let lat_vertex = read_indices(&file, "latVertex")?;
    let lon_vertex = read_indices(&file, "lonVertex")?;
    let n_edges_on_cell = read_indices(&file, "nEdgesOnCell")?;
    let vertices_on_cell = read_indices(&file, "verticesOnCell")?;
    if lat_cell.len() != n_cells || lon_cell.len() != n_cells {
        return Err(format!(
            "{}: latCell/lonCell carry {}/{} values for {n_cells} cells",
            path.display(),
            lat_cell.len(),
            lon_cell.len()
        ));
    }
    if vertices_on_cell.len() != n_cells * max_edges {
        return Err(format!(
            "{}: verticesOnCell carries {} values, not {n_cells} x {max_edges}",
            path.display(),
            vertices_on_cell.len()
        ));
    }
    let boundary_mask = file
        .read_f64("bdyMaskCell")
        .ok()
        .filter(|values| values.len() == n_cells)
        .map(|values| values.iter().map(|value| *value as i32).collect::<Vec<_>>());

    // areaCell is a unit-sphere area on every published mesh (the file's
    // sphere_radius says which); the cell-centre spacing of a hexagon of
    // area A is sqrt(2A/sqrt(3)).
    let sphere_radius = file
        .attribute("sphere_radius")
        .and_then(|attribute| attribute.as_f64())
        .filter(|radius| radius.is_finite() && *radius > 0.0)
        .unwrap_or(1.0);
    let spacing_km = match file.read_f64("areaCell") {
        Ok(areas) if areas.len() == n_cells => {
            let scale = if sphere_radius > 1.5 {
                1.0
            } else {
                EARTH_RADIUS_M * EARTH_RADIUS_M
            };
            let mut min = f64::INFINITY;
            let mut max = f64::NEG_INFINITY;
            for area in &areas {
                let metres = (2.0 * area * scale / 3.0_f64.sqrt()).max(0.0).sqrt();
                if metres.is_finite() && metres > 0.0 {
                    min = min.min(metres / 1000.0);
                    max = max.max(metres / 1000.0);
                }
            }
            if min.is_finite() { (min, max) } else { (0.0, 0.0) }
        }
        _ => (0.0, 0.0),
    };

    let to_deg = |radians: f64| radians.to_degrees();
    let lat_cell_deg: Vec<f32> = lat_cell.iter().map(|v| to_deg(*v) as f32).collect();
    let lon_cell_deg: Vec<f32> = lon_cell
        .iter()
        .map(|v| normalize_longitude(to_deg(*v)) as f32)
        .collect();

    let nominal_min_dc_km = file
        .read_f64("nominalMinDc")
        .ok()
        .and_then(|values| values.first().copied())
        .filter(|value| value.is_finite() && *value > 0.0)
        .map(|value| {
            let unit = value / sphere_radius;
            unit * EARTH_RADIUS_M / 1000.0
        });

    let mut rings_deg = Vec::with_capacity(n_cells);
    let mut ring_cell: Vec<usize> = Vec::with_capacity(n_cells);
    for cell in 0..n_cells {
        let count = (n_edges_on_cell.get(cell).copied().unwrap_or(0.0) as usize).min(max_edges);
        let centre_lon = f64::from(lon_cell_deg[cell]);
        let mut ring = Vec::with_capacity(count);
        for slot in 0..count {
            // MPAS connectivity is 1-based and 0 marks an absent neighbour.
            let raw = vertices_on_cell[cell * max_edges + slot];
            if raw < 1.0 {
                continue;
            }
            let index = raw as usize - 1;
            if index >= lat_vertex.len() {
                continue;
            }
            let lat = to_deg(lat_vertex[index]);
            // Unwrap toward the cell's own centre: a cell that straddles the
            // date line otherwise draws a ring across the entire map, which
            // is a bar of colour through every other cell it crosses.
            let lon = unwrap_longitude(to_deg(lon_vertex[index]), centre_lon);
            ring.push((lat, lon));
        }
        rings_deg.push(ring);
        ring_cell.push(cell);
    }

    Ok(MeshGeometry {
        n_cells,
        lat_cell_deg,
        lon_cell_deg,
        rings_deg,
        ring_cell,
        boundary_mask,
        spacing_km,
        nominal_min_dc_km,
    })
}

fn normalize_longitude(value: f64) -> f64 {
    let mut lon = value % 360.0;
    if lon > 180.0 {
        lon -= 360.0;
    }
    if lon < -180.0 {
        lon += 360.0;
    }
    lon
}

fn unwrap_longitude(value: f64, reference: f64) -> f64 {
    let mut lon = normalize_longitude(value);
    while lon - reference > 180.0 {
        lon -= 360.0;
    }
    while reference - lon > 180.0 {
        lon += 360.0;
    }
    lon
}

/// One history frame's values for one product, plus what the file called
/// them.
pub struct MeshField {
    pub values: Vec<f64>,
    pub units: String,
    pub valid_label: String,
}

/// Read one `nCells`-shaped field and reduce it to one value per cell.
pub fn read_mesh_field(
    path: &Path,
    product: &MeshProduct,
    n_cells: usize,
) -> Result<MeshField, String> {
    let file = netcrust::File::open(path)
        .map_err(|err| format!("{}: {err}", path.display()))?;
    let variable = file.variable(&product.field).ok_or_else(|| {
        format!(
            "{} has no variable '{}'; a mesh: product names a variable in the history file \
             exactly as the file spells it",
            path.display(),
            product.field
        )
    })?;
    let has_time = variable
        .dimensions()
        .first()
        .map(|d| d.name() == "Time")
        .unwrap_or(false);
    let shape: Vec<usize> = variable.shape();
    let array = file
        .read_array_f64(&product.field)
        .map_err(|err| format!("{}: {}: {err}", path.display(), product.field))?;
    let all = array.into_values();
    let trailing: usize = if has_time {
        shape[1..].iter().product()
    } else {
        shape.iter().product()
    };
    if all.len() < trailing || trailing == 0 {
        return Err(format!(
            "{}: {} read back {} value(s) for a {trailing}-value record",
            path.display(),
            product.field,
            all.len()
        ));
    }
    let slice = &all[all.len() - trailing..];
    if slice.len() % n_cells != 0 {
        return Err(format!(
            "{}: {} has {} value(s), not a whole number of levels over {n_cells} cells; the \
             grid file and the history frame describe different meshes",
            path.display(),
            product.field,
            slice.len()
        ));
    }
    let levels = slice.len() / n_cells;
    let values = match (levels, product.level) {
        (1, LevelSelect::Level(1)) | (1, LevelSelect::Plane) => slice.to_vec(),
        (1, LevelSelect::ColumnMax) | (1, LevelSelect::ColumnMin) => slice.to_vec(),
        (1, LevelSelect::Level(k)) => {
            return Err(format!(
                "'{}': {} carries one level; level {k} is past it",
                product.token, product.field
            ));
        }
        (_, LevelSelect::Plane) => {
            return Err(format!(
                "'{}': {} carries {levels} levels; add :colmax, :colmin or :level=K",
                product.token, product.field
            ));
        }
        (_, LevelSelect::ColumnMax) => (0..n_cells)
            .map(|cell| {
                let column = &slice[cell * levels..(cell + 1) * levels];
                column.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            })
            .collect(),
        (_, LevelSelect::ColumnMin) => (0..n_cells)
            .map(|cell| {
                let column = &slice[cell * levels..(cell + 1) * levels];
                column.iter().copied().fold(f64::INFINITY, f64::min)
            })
            .collect(),
        (_, LevelSelect::Level(k)) => {
            if k > levels {
                return Err(format!(
                    "'{}': level {k} is past the {levels} levels {} carries",
                    product.token, product.field
                ));
            }
            (0..n_cells).map(|cell| slice[cell * levels + (k - 1)]).collect()
        }
    };
    let units = variable
        .attribute("units")
        .and_then(|attribute| attribute.as_string().map(str::to_string))
        .unwrap_or_default();
    let valid_label = read_valid_label(&file, path);
    Ok(MeshField {
        values,
        units,
        valid_label,
    })
}

/// The frame's valid time: the file's own `xtime` when it has one, else the
/// stamp in its name.  Never invented -- an unreadable time is reported as
/// unreadable rather than stamped with the clock.
fn read_valid_label(file: &netcrust::File, path: &Path) -> String {
    if let Ok(times) = file.read_strings("xtime") {
        if let Some(stamp) = times.first().map(|value| value.trim().to_string()) {
            if stamp.len() >= 19 {
                return stamp[..19].to_string();
            }
        }
    }
    stamp_from_name(path).unwrap_or_else(|| "unreadable".to_string())
}

/// `YYYY-MM-DD_HH.MM.SS`, `:` or `T` separators, anywhere in the name.
pub fn stamp_from_name(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let chars: Vec<char> = name.chars().collect();
    if chars.len() < 19 {
        return None;
    }
    for start in 0..=chars.len() - 19 {
        let window: String = chars[start..start + 19].iter().collect();
        let b: Vec<char> = window.chars().collect();
        let digit = |i: usize| b[i].is_ascii_digit();
        let ok = (0..4).all(digit)
            && b[4] == '-'
            && digit(5)
            && digit(6)
            && b[7] == '-'
            && digit(8)
            && digit(9)
            && matches!(b[10], '_' | 'T')
            && digit(11)
            && digit(12)
            && matches!(b[13], '.' | ':')
            && digit(14)
            && digit(15)
            && matches!(b[16], '.' | ':')
            && digit(17)
            && digit(18);
        if ok {
            return Some(window);
        }
    }
    None
}

/// `2026-08-12 09:00Z` from a `2026-08-12_09.00.00` stamp.
pub fn caption_time(stamp: &str) -> String {
    if stamp.len() < 16 {
        return stamp.to_string();
    }
    let bytes: Vec<char> = stamp.chars().collect();
    format!(
        "{} {}:{}Z",
        bytes[..10].iter().collect::<String>(),
        bytes[11..13].iter().collect::<String>(),
        bytes[14..16].iter().collect::<String>()
    )
}

/// Everything one render pass needs that is not the product itself.
pub struct MeshRenderConfig<'a> {
    pub inputs: &'a [PathBuf],
    pub out_dir: &'a Path,
    pub grid: &'a MeshGeometry,
    /// A directory of the other leg's frames, or a single file.
    pub reference: Option<&'a Path>,
    pub labels: (String, String),
    /// The canvas in pixels, or `rw_wrfbatch::panel::PLANNED` for both: a canvas planned from the mesh's own
    /// projected shape (or the requested window's), as every other map of a run is.
    pub width: u32,
    pub height: u32,
    pub source_label: String,
    pub theme: &'a RenderTheme,
    /// Ordinal frame index across the inputs, or all.
    pub frame: Option<usize>,
    /// `--mesh-bounds W,E,S,N`: the frame to draw, when the caller wants a
    /// window rather than the whole mesh.  Cells outside it are clipped by
    /// the map rectangle, so the mesh is never re-read for a zoom.
    pub bounds: Option<(f64, f64, f64, f64)>,
    /// Extra caption fields the caller set; the mesh row and the valid time
    /// are filled from the mesh and the frame when they are absent.
    pub footer: rustwx_render::FooterFields,
}

/// One product on one frame: the slug and where it went, or why not.
pub struct MeshOutcome {
    pub slug: String,
    pub result: Result<PathBuf, String>,
    pub render_ms: u128,
    pub cells: usize,
}

/// Resolve the reference frame for `input`.
fn reference_for(reference: &Path, input: &Path, single: bool) -> Result<PathBuf, String> {
    if reference.is_dir() {
        let name = input
            .file_name()
            .ok_or_else(|| format!("{} has no file name", input.display()))?;
        let candidate = reference.join(name);
        if candidate.is_file() {
            return Ok(candidate);
        }
        // The two legs may name their frames differently; fall back to the
        // one file in the directory carrying the same timestamp.
        if let Some(stamp) = stamp_from_name(input) {
            if let Ok(entries) = std::fs::read_dir(reference) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_file() && stamp_from_name(&path).as_deref() == Some(stamp.as_str()) {
                        return Ok(path);
                    }
                }
            }
        }
        return Err(format!(
            "--mesh-reference {} holds no frame matching {}",
            reference.display(),
            input.display()
        ));
    }
    if !single {
        return Err(format!(
            "--mesh-reference {} is one file but several frames are being rendered; point it at \
             the other leg's frame DIRECTORY",
            reference.display()
        ));
    }
    Ok(reference.to_path_buf())
}

/// Render every mesh product over every selected frame.
pub fn render_mesh_products(
    products: &[MeshProduct],
    config: &MeshRenderConfig<'_>,
    mut emit: impl FnMut(MeshOutcome),
) -> Result<(usize, usize), String> {
    if products.iter().any(|product| product.difference) && config.reference.is_none() {
        return Err(
            "meshdiff: products need the other leg: --mesh-reference DIR (or FILE for one frame)"
                .to_string(),
        );
    }
    let frames: Vec<&PathBuf> = match config.frame {
        None => config.inputs.iter().collect(),
        Some(index) => vec![config.inputs.get(index).ok_or_else(|| {
            format!(
                "--frames {index} out of range; the inputs hold {} frame(s)",
                config.inputs.len()
            )
        })?],
    };
    if frames.is_empty() {
        return Err("no history frames were given for the mesh: family".to_string());
    }
    std::fs::create_dir_all(config.out_dir)
        .map_err(|err| format!("create {}: {err}", config.out_dir.display()))?;

    let bounds = config.bounds.unwrap_or_else(|| config.grid.bounds());
    let (width, height) = mesh_canvas(config, bounds)?;
    let target_ratio = map_frame_aspect_ratio_for_mode(
        ProductVisualMode::FilledMeteorology,
        width,
        height,
        true,
        true,
    );
    let map_options = ProjectedMapBuildOptions::from_bounds(bounds, target_ratio);
    let projected = build_projected_map_with_options(
        &config.grid.lat_cell_deg,
        &config.grid.lon_cell_deg,
        &map_options,
    )
    .map_err(|err| format!("project the mesh: {err}"))?;

    // Split at the SAME projection cut as the basemap. Normalizing each
    // vertex independently reconnects opposite map edges across its interior.
    let pieces = project_geographic_rings_with_options(
        &config.grid.lat_cell_deg,
        &config.grid.lon_cell_deg,
        &map_options,
        &config.grid.rings_deg,
    )
    .map_err(|err| format!("project the mesh cells: {err}"))?;
    let mut flat: Vec<(f64, f64)> = Vec::new();
    let mut ring_starts: Vec<(usize, usize, usize)> = Vec::with_capacity(pieces.len());
    for (ring_index, ring) in pieces {
        ring_starts.push((flat.len(), ring.len(), config.grid.ring_cell[ring_index]));
        flat.extend(ring);
    }
    let projected_points = flat;
    let resolved = resolved_projection_for_options(
        &config.grid.lat_cell_deg,
        &config.grid.lon_cell_deg,
        &map_options.domain,
    )
    .map_err(|err| format!("resolve the mesh projection: {err}"))?;

    // The renderer pairs `projected_domain` with the FIELD's shape, and this
    // family's field is a 2x2 placeholder the raster never draws.  So the
    // domain is the frame's four corners through the same projector the
    // cells went through -- the extent, which is what the map is actually
    // drawn in, still comes from the full-mesh build above.
    let corner_points = [
        (bounds.2, bounds.0),
        (bounds.2, bounds.1),
        (bounds.3, bounds.0),
        (bounds.3, bounds.1),
    ];
    let corners = project_geographic_points_with_options(
        &config.grid.lat_cell_deg,
        &config.grid.lon_cell_deg,
        &map_options,
        &corner_points,
    )
    .map_err(|err| format!("project the frame corners: {err}"))?;
    let placeholder_domain = ProjectedDomain {
        x: corners.iter().map(|(x, _)| *x).collect(),
        y: corners.iter().map(|(_, y)| *y).collect(),
        extent: projected.extent.clone(),
    };

    let single = frames.len() == 1;
    let mut rendered = 0usize;
    let mut failed = 0usize;

    for input in frames {
        for product in products {
            let started = std::time::Instant::now();
            let slug = product.slug();
            let outcome = (|| -> Result<PathBuf, String> {
                let field = read_mesh_field(input, product, config.grid.n_cells)?;
                let mut values = field.values;
                if product.difference {
                    let reference = reference_for(
                        config.reference.expect("checked above"),
                        input,
                        single,
                    )?;
                    let other = read_mesh_field(&reference, product, config.grid.n_cells)?;
                    for (value, minus) in values.iter_mut().zip(other.values.iter()) {
                        *value -= *minus;
                    }
                }
                if product.log {
                    for value in values.iter_mut() {
                        *value = if value.is_finite() && *value > 0.0 {
                            value.log10()
                        } else {
                            f64::NAN
                        };
                    }
                }
                render_one(
                    product,
                    config,
                    &values,
                    &field.units,
                    &field.valid_label,
                    &projected_points,
                    &ring_starts,
                    &projected,
                    &placeholder_domain,
                    &resolved,
                    bounds,
                    (width, height),
                    &slug,
                )
            })();
            match &outcome {
                Ok(_) => rendered += 1,
                Err(_) => failed += 1,
            }
            emit(MeshOutcome {
                slug,
                result: outcome,
                render_ms: started.elapsed().as_millis(),
                cells: config.grid.n_cells,
            });
        }
    }
    Ok((rendered, failed))
}

/// The pass's canvas: the asked pixels, or one planned from the drawn window's projected shape and registered, so
/// every panel of the pass is laid out on it.
fn mesh_canvas(config: &MeshRenderConfig<'_>, bounds: (f64, f64, f64, f64)) -> Result<(u32, u32), String> {
    use rw_wrfbatch::panel::PLANNED;
    if (config.width, config.height) != (PLANNED, PLANNED) {
        return Ok((config.width, config.height));
    }
    let mut domain = ProjectedMapBuildOptions::from_bounds(bounds, 1.0).domain;
    domain.fit_to_target_aspect = false;
    let drawn = rustwx_render::build_projected_domain(
        &config.grid.lat_cell_deg,
        &config.grid.lon_cell_deg,
        &domain,
    )
    .map_err(|err| format!("plan the mesh canvas: {err}"))?;
    let aspect = (drawn.extent.x_max - drawn.extent.x_min) / (drawn.extent.y_max - drawn.extent.y_min);
    let (class, scale) = match rustwx_render::layout_mode() {
        rustwx_render::LayoutMode::Auto { class, scale } => (class, scale),
        rustwx_render::LayoutMode::Fixed => (rustwx_render::SizeClass::Standard, 1.0),
    };
    let plan = rustwx_render::LayoutTable::builtin().plan_map(aspect, class, scale);
    rustwx_render::register_canvas_plan(plan);
    Ok((plan.canvas_w, plan.canvas_h))
}

#[allow(clippy::too_many_arguments)]
fn render_one(
    product: &MeshProduct,
    config: &MeshRenderConfig<'_>,
    values: &[f64],
    units: &str,
    valid_label: &str,
    projected_points: &[(f64, f64)],
    ring_starts: &[(usize, usize, usize)],
    projected: &rustwx_render::ProjectedMap,
    placeholder_domain: &ProjectedDomain,
    resolved: &rustwx_render::georeference::ResolvedProjection,
    bounds: (f64, f64, f64, f64),
    (width, height): (u32, u32),
    slug: &str,
) -> Result<PathBuf, String> {
    let boundary = config.grid.boundary_mask.as_deref();
    // The range is read from the cells the map shows.  With --mesh-bounds it
    // was the whole mesh's: a storm on the other side of the globe set the
    // bar of a map that did not show it.
    let extent = &placeholder_domain.extent;
    let on_map = |ring: &[(f64, f64)]| {
        let (mut x, mut y) = ((f64::MAX, f64::MIN), (f64::MAX, f64::MIN));
        for &(px, py) in ring.iter().filter(|(px, py)| px.is_finite() && py.is_finite()) {
            x = (x.0.min(px), x.1.max(px));
            y = (y.0.min(py), y.1.max(py));
        }
        x.1 > extent.x_min && x.0 < extent.x_max && y.1 > extent.y_min && y.0 < extent.y_max
    };
    let mut finite_min = f64::INFINITY;
    let mut finite_max = f64::NEG_INFINITY;
    let mut cells = Vec::with_capacity(ring_starts.len());
    for &(start, count, index) in ring_starts {
        let ring: Vec<(f64, f64)> = projected_points[start..start + count].to_vec();
        // A regional mesh's outer relaxation ring is not a forecast: it is
        // the lateral boundary being blended in.  Drawing its values as if
        // they were the model's answer is the one thing a limited-area panel
        // must not do, so those cells take the empty fill and stay visible as
        // the mesh they are.
        let on_boundary = boundary
            .map(|mask| mask.get(index).copied().unwrap_or(0) != 0)
            .unwrap_or(false);
        let value = values.get(index).copied().filter(|value| value.is_finite());
        if let Some(value) = value {
            if !on_boundary && on_map(&ring) {
                finite_min = finite_min.min(value);
                finite_max = finite_max.max(value);
            }
        }
        cells.push(MeshCell {
            ring,
            value: if on_boundary { None } else { value },
        });
    }
    if !finite_min.is_finite() || !finite_max.is_finite() {
        return Err(format!(
            "'{}': every cell of {} on this map is masked or not finite on this frame",
            product.token, product.field
        ));
    }

    // The band this panel is drawn on: the named range clamps first, in
    // the field's own units, and only then is the decade taken, so one
    // exponent covers the cells, the levels and the legend.
    let band = panel_band(product, units, finite_min, finite_max);

    // The named range's floor is also the mask, so a cell below it shows
    // the mesh rather than the ramp's bottom colour.  It is applied in the
    // field's units, before the decade moves anything.
    if let Some(floor) = band.mask_below {
        for cell in cells.iter_mut() {
            if let Some(value) = cell.value {
                if value < floor {
                    cell.value = None;
                }
            }
        }
    }
    if band.factor != 1.0 {
        for cell in cells.iter_mut() {
            cell.value = cell.value.map(|value| value * band.factor);
        }
    }
    let drawn = (finite_min * band.factor, finite_max * band.factor);
    let finite_min = band.display_min;
    let finite_max = band.display_max;
    let display_units = band.display_units.clone();

    let category = mesh_category_style(product, &band);
    let mut legend = category.as_ref().map(|style| style.colormap_options);
    let scale = if product.difference {
        let values: Vec<f32> = cells.iter().filter(|cell| on_map(&cell.ring))
            .filter_map(|cell| cell.value).map(|value| value as f32).collect();
        let named_reach = product.reach().map(|reach| reach * band.factor);
        mesh_difference_scale(&product.field, &display_units, &values, named_reach)?
    } else if let Some(style) = category.as_ref() {
        style.scale.clone()
    } else {
        // The PRESCALED entry: this route has already moved its own decade,
        // and the entry that takes a decade off the range it is handed
        // would take a second one off a clamped range.
        let style = rustwx_products::viewer::generic_style_for_prescaled_store_variable(
            &product.field,
            &display_units,
            Some((finite_min as f32, finite_max as f32)),
        );
        // The bar is drawn from the fill's own table, as the `var:` route
        // draws this same ramp.
        legend = Some(style.colormap_options);
        style.scale
    };
    let past_ends = past_ends(&scale, drawn, category.is_some());

    // The renderer's raster pass needs a structured field; the mesh carries
    // every value, so the placeholder is a 2x2 of NaN at the frame's corners.
    // NaN maps to transparent, so nothing of it reaches a pixel.
    let placeholder_grid = CoreLatLonGrid::new(
        CoreGridShape::new(2, 2).map_err(|err| format!("placeholder grid: {err}"))?,
        vec![
            bounds.2 as f32,
            bounds.2 as f32,
            bounds.3 as f32,
            bounds.3 as f32,
        ],
        vec![
            bounds.0 as f32,
            bounds.1 as f32,
            bounds.0 as f32,
            bounds.1 as f32,
        ],
    )
    .map_err(|err| format!("placeholder grid: {err}"))?;
    let field = CoreField2D::new(
        CoreProductKey::named(slug.to_string()),
        display_units.clone(),
        placeholder_grid,
        vec![f32::NAN; 4],
    )
    .map_err(|err| format!("placeholder field: {err}"))?;

    let labels = (config.labels.0.as_str(), config.labels.1.as_str());
    let mut request = MapRenderRequest::from_core_field(field, scale);
    request.width = width;
    request.height = height;
    request.visual_mode = ProductVisualMode::FilledMeteorology;
    request.title = Some(product.title(&display_units, labels));
    request.cbar_tick_step = None;
    if let Some(options) = legend {
        request.legend = options.legend;
        request.render_density = options.render_density;
    }
    let mut caption = format!("valid {}", caption_time(valid_label));
    if product.difference {
        // As every other difference map says it: what the bar's pointed end
        // stands for is a number, not "more".
        caption.push_str(&format!(
            "   max abs diff {} {display_units}",
            rustwx_render::difference::magnitude_label(drawn.0.abs().max(drawn.1.abs())),
        ));
    }
    request.subtitle_left = Some(caption.trim_end().to_string());
    request.subtitle_right = Some(
        config
            .theme
            .source_label
            .clone()
            .unwrap_or_else(|| format!("source: {}", config.source_label)),
    );
    request.mesh_cells = Some(MeshCellsLayer {
        listed: product.difference,
        past_ends,
        ..MeshCellsLayer::new(cells)
    });
    // The domain frame is derived from the RASTER, and this family's raster
    // is a placeholder; a frame drawn from it would outline nothing.  The
    // mesh's own edges are its outline.
    request.domain_frame = None;
    request.projected_domain = Some(placeholder_domain.clone());
    request.projected_lines = projected.lines.clone();
    request.projected_polygons = projected.polygons.clone();
    request.projected_place_labels.extend(projected.labels.iter().cloned());
    request.resolved_projection = Some(resolved.clone());
    request.geographic_bounds = Some(bounds);

    let mut footer = config.footer.clone();
    if footer.product_title.is_none() {
        footer.product_title = request.title.clone();
    }
    if footer.valid_time.is_none() {
        footer.valid_time = Some(caption_time(valid_label));
    }
    if footer.mesh_or_grid.is_none() {
        footer.mesh_or_grid = Some(config.grid.description());
    }
    if product.difference && footer.leg.is_none() {
        footer.leg = Some(format!("{} minus {}", labels.0, labels.1));
    }
    rustwx_render::set_footer_fields(footer);

    let (date, hour, stamp) = filename_stamp(valid_label);
    let name = format!(
        "rustwx_wrf_{date}_{hour}z_f000_{}_{}_valid_{stamp}.png",
        config.grid.domain_slug(),
        slug
    );
    let output = config.out_dir.join(name);
    save_png_profile_with_options(&request, &output, &PngWriteOptions::default())
        .map_err(|err| format!("render {}: {err}", output.display()))?;
    Ok(output)
}

/// Whether the map shows a value past the scale's low end and past its high
/// end: `drawn` is the smallest and the largest value on the map.  A category
/// plane has no ends to lie past.
fn past_ends(scale: &ColorScale, drawn: (f64, f64), category: bool) -> [bool; 2] {
    let levels = scale.resolved_discrete().levels;
    let (Some(&lo), Some(&hi)) = (levels.first(), levels.last()) else {
        return [false; 2];
    };
    // The levels of a ramp went through f32; a value on the end is not past it.
    let slack = (hi - lo).abs() * 1.0e-6;
    let masked = scale.resolved_discrete().mask_below.is_some();
    if category {
        return [false; 2];
    }
    [!masked && drawn.0 < lo - slack, drawn.1 > hi + slack]
}

/// The category legend for a panel that draws a plane of category codes as
/// its own codes: one band per code, labelled with the code, coloured
/// exactly as its cells are.  `None` for a difference, a logarithm, a
/// plane moved onto a decade, and any field that is not a code plane.  The
/// cells are whole polygons on this route already, so only the legend was
/// at stake: a vegetation plane was drawn against a nine-band continuous
/// bar whose bands matched no code.
fn mesh_category_style(
    product: &MeshProduct,
    band: &MeshBand,
) -> Option<rustwx_products::viewer::StoreVariableStyle> {
    if product.difference || product.log || band.factor != 1.0 {
        return None;
    }
    rustwx_products::viewer::category_style_for_store_variable(
        &product.field,
        &band.display_units,
        Some((band.display_min as f32, band.display_max as f32)),
    )
}

/// One mesh panel's band: the decade its legend speaks in, the bounds its
/// levels are cut on, and the field-unit floor below which a cell takes the
/// empty fill.
#[derive(Debug, Clone, PartialEq)]
struct MeshBand {
    /// Power of a thousand the display values carry; 0 means unscaled.
    exponent: i32,
    /// Multiply a field-unit value by this to get a display value.
    factor: f64,
    /// The units with that decade stated in them.
    display_units: String,
    /// The levels' bounds, in display units.
    display_min: f64,
    display_max: f64,
    /// Field-unit floor below which a cell is dropped, when the token
    /// named a range.
    mask_below: Option<f64>,
}

/// A panel's band from its token and the smallest and largest value the map
/// shows.  A difference's named range is its reach either side of zero, and
/// hides nothing.
fn panel_band(product: &MeshProduct, units: &str, finite_min: f64, finite_max: f64) -> MeshBand {
    match product.reach() {
        Some(reach) => MeshBand {
            mask_below: None,
            ..mesh_band(units, finite_min, finite_max, Some((-reach, Some(reach))))
        },
        None => mesh_band(units, finite_min, finite_max, product.range),
    }
}

/// Settle a panel's range and then its decade, in that order.
///
/// WHAT BREAKAGE THIS PREVENTS (gate law): levels cut on one
/// decade colouring cells that sit on another.  A `@LO[..HI]` range is in
/// the FIELD's units, and the decade used to be taken off the raw data
/// before the clamp was applied, so a mixing ratio clamped three decades
/// below its own peak had its legend stating the data's decade while its
/// levels were cut on the range's: the fill sat a thousand-fold off its own
/// bar.  Taking the decade off the CLAMPED bounds fixes both halves at
/// once, because the bar then states the decade the levels were actually
/// cut on, and a narrow low band gets ticks that read as numbers rather
/// than the row of `0` this family's remedy exists to prevent.
fn mesh_band(
    units: &str,
    finite_min: f64,
    finite_max: f64,
    range: Option<(f64, Option<f64>)>,
) -> MeshBand {
    let (lo, hi, mask_below) = match range {
        Some((lo, hi)) => {
            let top = match hi {
                Some(hi) => hi,
                None => {
                    let observed = finite_max.max(lo);
                    if observed > lo {
                        observed
                    } else {
                        // Every cell sits at or below the floor and no
                        // ceiling was named.  Ordered levels still have to
                        // exist, and the nudge is RELATIVE or it is a
                        // different nudge on every decade.
                        let nudge = if lo == 0.0 { 1.0 } else { lo.abs() * 1.0e-6 };
                        lo + nudge
                    }
                }
            };
            (lo, top, Some(lo))
        }
        None => (finite_min, finite_max, None),
    };
    // A mass mixing ratio is drawn in grams per kilogram and a pressure in
    // hectopascals, keyed on the file's units attribute, before the decade
    // is taken: the section route speaks g kg-1 and this route spoke
    // kg kg-1 of the same air.
    let (units_factor, units) = match drawn_units(units) {
        Some((factor, units)) => (factor, units),
        None => (1.0, units),
    };
    let (lo, hi) = (lo * units_factor, hi * units_factor);
    let exponent = display_exponent(lo.abs().max(hi.abs()));
    let factor = 10f64.powi(-exponent) * units_factor;
    MeshBand {
        exponent,
        factor,
        display_units: scaled_units(units, exponent),
        display_min: lo * factor / units_factor,
        display_max: hi * factor / units_factor,
        mask_below,
    }
}

/// The colour bar of a mesh difference: the one every other difference map
/// has (`rustwx-render/data/difference.json`), so it is fitted to the 99th
/// percentile of the cells' differences rather than to the largest one, the
/// band on each side of zero is neutral, and both sides read alike.  A range
/// named in the product (`@LO..HI`) sets the bar's reach instead.
///
/// `values` and `named_reach` are in the units the bar is labelled in.
pub fn mesh_difference_scale(
    field: &str,
    units: &str,
    values: &[f32],
    named_reach: Option<f64>,
) -> Result<ColorScale, String> {
    use rustwx_render::difference::{DifferenceTable, difference_scale, half_range};
    let table = DifferenceTable::active().map_err(|err| err.to_string())?;
    let reach = match named_reach {
        Some(reach) => reach,
        None => half_range(table, field, units, values).0,
    };
    Ok(ColorScale::Discrete(difference_scale(table, reach)))
}

/// `(YYYYMMDD, HH, YYYYMMDD_HHMMSS)` from a valid-time label, for the output
/// filename the render layout places by.  A label that could not be read
/// keeps its own text rather than being stamped with an invented time.
fn filename_stamp(valid_label: &str) -> (String, String, String) {
    let digits: String = valid_label.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.len() < 14 {
        let safe = safe_component(valid_label);
        return (safe.clone(), "00".to_string(), safe);
    }
    (
        digits[..8].to_string(),
        digits[8..10].to_string(),
        format!("{}_{}", &digits[..8], &digits[8..14]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_code_plane_drawn_as_its_codes_takes_the_category_legend() {
        let band = mesh_band("", 1.0, 17.0, None);
        let plain = parse_mesh_product("mesh:ivgtyp").expect("parses");
        let style = mesh_category_style(&plain, &band).expect("a vegetation plane is codes");
        assert_eq!(style.legend_mode, rustwx_render::LegendMode::Categories);
        assert_eq!(style.colormap_options.legend.mode, rustwx_render::LegendMode::Categories);
        // A difference, a logarithm and a field that is not a code plane
        // keep their own scales.
        for token in ["meshdiff:ivgtyp", "mesh:ivgtyp~log", "mesh:qi"] {
            let product = parse_mesh_product(token).expect("parses");
            assert!(mesh_category_style(&product, &band).is_none(), "{token}");
        }
        // A range that does not start on a whole code is not a code band.
        let ranged = mesh_band("", 1.0, 17.0, Some((2.5, None)));
        assert!(mesh_category_style(&plain, &ranged).is_none());
    }

    #[test]
    fn the_grammar_parses_fields_reductions_levels_and_the_log_modifier() {
        let plain = parse_mesh_product("mesh:qi").expect("parses");
        assert_eq!(plain.field, "qi");
        assert_eq!(plain.level, LevelSelect::Plane);
        assert!(!plain.difference);
        assert!(!plain.log);
        assert_eq!(plain.slug(), "mesh_qi");

        let colmax = parse_mesh_product("mesh:qi:colmax").expect("parses");
        assert_eq!(colmax.level, LevelSelect::ColumnMax);
        assert_eq!(colmax.slug(), "mesh_qi_colmax");

        let ranged = parse_mesh_product("mesh:refl10cm:colmax@5..60").expect("parses");
        assert_eq!(ranged.range, Some((5.0, Some(60.0))));
        assert_eq!(ranged.slug(), "mesh_refl10cm_colmax_from5_to60");
        let floor = parse_mesh_product("mesh:refl10cm:colmax@5").expect("parses");
        assert_eq!(floor.range, Some((5.0, None)));
        let err = parse_mesh_product("mesh:refl10cm@60..5").expect_err("inverted");
        assert!(err.contains("not above its floor"), "{err}");
        // A comma would be read as the --products separator, so the range
        // never uses one and a token carrying one is refused by name.
        let err = parse_mesh_product("mesh:refl10cm@5,60").expect_err("comma");
        assert!(err.contains("not a number"), "{err}");

        let level = parse_mesh_product("meshdiff:qcloud:level=12~log").expect("parses");
        assert!(level.difference);
        assert!(level.log);
        assert_eq!(level.level, LevelSelect::Level(12));
        assert_eq!(level.slug(), "meshdiff_qcloud_level12_log");
        assert_eq!(
            level.title("kg kg-1", ("TREATMENT", "CONTROL")),
            "log10 qcloud: level 12, TREATMENT minus CONTROL [kg kg-1]"
        );
    }

    #[test]
    fn a_bad_modifier_and_a_zero_level_are_refused_by_name() {
        let err = parse_mesh_product("mesh:qi:colavg").expect_err("unknown modifier");
        assert!(err.contains("colavg"), "{err}");
        assert!(err.contains("colmax"), "{err}");
        let err = parse_mesh_product("mesh:qi:level=0").expect_err("zero level");
        assert!(err.contains("counted from 1"), "{err}");
        let err = parse_mesh_product("var:qi").expect_err("not this family");
        assert!(err.contains("mesh:"), "{err}");
    }

    #[test]
    fn the_spec_splitter_keeps_the_other_families_intact() {
        let (rest, mesh) = split_product_spec(
            "composite_reflectivity,mesh:qi:colmax,var:wrf_qice_colmax,meshdiff:qc:colmax",
        )
        .expect("splits");
        assert_eq!(rest, "composite_reflectivity,var:wrf_qice_colmax");
        assert_eq!(mesh.len(), 2);
        assert!(mesh[1].difference);
        let (rest, mesh) = split_product_spec("all").expect("splits");
        assert_eq!(rest, "all");
        assert!(mesh.is_empty());
    }

    #[test]
    fn longitudes_unwrap_toward_their_own_cell_instead_of_crossing_the_map() {
        assert_eq!(unwrap_longitude(-179.0, 179.0), 181.0);
        assert_eq!(unwrap_longitude(179.0, -179.0), -181.0);
        assert_eq!(unwrap_longitude(10.0, 12.0), 10.0);
        assert_eq!(normalize_longitude(190.0), -170.0);
    }

    /// The bar of 1,000 small rain differences and one large one: fitted to the small ones, neutral at zero, the same
    /// on both sides. Before, the one large cell set the reach, and the bar was pale blue just below zero and near
    /// white just above it.
    #[test]
    fn a_mesh_difference_has_the_bar_every_difference_map_has() {
        let mut values: Vec<f32> = (0..1000).map(|cell| if cell % 2 == 0 { 0.9 } else { -0.9 }).collect();
        values.push(-20.4);
        let ColorScale::Discrete(scale) = mesh_difference_scale("rainnc", "mm", &values, None).unwrap() else {
            panic!("a discrete scale");
        };
        assert_eq!((scale.levels[0], scale.levels[5], scale.levels[10]), (-1.0, 0.0, 1.0));
        for style in [rustwx_render::StaticPlotStyle::OperationalFast, rustwx_render::StaticPlotStyle::Default] {
            let cmap = rustwx_render::build_colormap(
                &ColorScale::Discrete(scale.clone()),
                rustwx_render::ColormapBuildOptions {
                    render_density: style.render_density(Default::default()),
                    legend: Default::default(),
                },
            );
            let neutral = rustwx_render::Rgba::new(247, 247, 247);
            assert_eq!(cmap.map(0.0), neutral);
            let reach = |sign: f64| (1..=1000).take_while(|part| cmap.map(sign * 1.0e-3 * f64::from(*part)) == neutral).count();
            assert!(reach(1.0) > 50 && reach(1.0).abs_diff(reach(-1.0)) <= 1, "{} {}", reach(-1.0), reach(1.0));
            let bar = cmap.legend_colors_for_display();
            assert_eq!((bar.len(), bar[4], bar[5]), (10, neutral, neutral));
        }
        // A named range is the reach asked for.
        let ColorScale::Discrete(named) = mesh_difference_scale("rainnc", "mm", &values, Some(20.0)).unwrap() else {
            panic!("a discrete scale");
        };
        assert_eq!((named.levels[0], named.levels[10]), (-20.0, 20.0));
        // ... and not the next round number above it.
        let ColorScale::Discrete(named) = mesh_difference_scale("mslp", "hPa", &values, Some(1.5)).unwrap() else {
            panic!("a discrete scale");
        };
        assert_eq!((named.levels[0], named.levels[10]), (-1.5, 1.5));
    }

    #[test]
    fn tiny_and_huge_ranges_move_onto_a_decade_the_colorbar_can_print() {
        // A hydrometeor mixing ratio: every tick printed 0 before this.
        assert_eq!(display_exponent(8.3e-4), -6);
        assert!((8.3e-4 * 10f64.powi(6) - 830.0).abs() < 1.0e-9);
        assert_eq!(scaled_units("kg kg^{-1}", -6), "1e-6 kg kg^{-1}");
        // Reflectivity and a cloud-water bank are already readable.
        assert_eq!(display_exponent(45.0), 0);
        assert_eq!(display_exponent(2.0), 0);
        assert_eq!(scaled_units("dBZ", 0), "dBZ");
        assert_eq!(display_exponent(0.83), 0);
        assert_eq!(display_exponent(5_640.0), 0);
        // A big one moves the other way.
        assert_eq!(display_exponent(4.2e7), 6);
        assert_eq!(display_exponent(0.0), 0);
        assert_eq!(scaled_units("", -3), "1e-3");
    }

    #[test]
    fn a_named_range_and_the_decade_settle_in_that_order() {
        // The measurement this pins is arithmetic, not a card run: a
        // condensate frame whose peak is three decades above the band the
        // token asks for.  The decade used to be taken off the peak and the
        // clamp applied afterwards, so the legend stated the peak's decade
        // while the levels were cut on the band's.
        // In grams per kilogram the band is 1e-4 to 1e-3, a decade below
        // one, so it reads 0.1 to 1 against 1e-3 g kg-1.
        let band = mesh_band("kg kg-1", 2.0e-8, 4.0e-3, Some((1.0e-7, Some(1.0e-6))));
        assert_eq!(band.exponent, -3, "the decade is the CLAMPED band's");
        assert_eq!(band.display_units, "1e-3 g kg-1");
        assert_eq!(band.mask_below, Some(1.0e-7));
        assert!((band.display_min - 0.1).abs() < 1.0e-12, "{}", band.display_min);
        assert!((band.display_max - 1.0).abs() < 1.0e-12, "{}", band.display_max);

        // And the levels the panel is drawn with bracket the cells it
        // colours: one cell inside the band, scaled by the same factor.
        let style = rustwx_products::viewer::generic_style_for_prescaled_store_variable(
            "qi",
            &band.display_units,
            Some((band.display_min as f32, band.display_max as f32)),
        );
        assert_eq!(
            style.convert,
            rustwx_products::viewer::UnitConvert::None,
            "the prescaled entry may never take a second decade"
        );
        let ColorScale::Discrete(scale) = style.scale else {
            panic!("a discrete scale");
        };
        let cell = 5.0e-7 * band.factor;
        let lowest = *scale.levels.first().expect("levels");
        let highest = *scale.levels.last().expect("levels");
        assert!(
            lowest <= cell && cell <= highest,
            "a cell inside the band fell outside its own levels: {cell} not in {lowest}..{highest}"
        );
        // The style is asked for the band in f32, as the panel asks for
        // it, so the tolerance is the f32 round trip and not zero.
        assert!(
            (lowest - 0.1).abs() < 1.0e-6 && (highest - 1.0).abs() < 1.0e-6,
            "{lowest}..{highest} is not the band 0.1..1.0"
        );
    }

    #[test]
    fn a_difference_range_reaches_both_ways_and_hides_nothing() {
        let product = parse_mesh_product("meshdiff:mslp@1.5").expect("parses");
        assert_eq!(product.reach(), Some(1.5));
        let band = panel_band(&product, "hPa", -2.6, 0.4);
        assert_eq!((band.display_units.as_str(), band.exponent, band.mask_below), ("hPa", 0, None));
        assert_eq!((band.display_min, band.display_max), (-1.5, 1.5));
        let scale = mesh_difference_scale("mslp", &band.display_units, &[], Some(band.display_max)).unwrap();
        assert_eq!(past_ends(&scale, (-2.6, 0.4), false), [true, false]);
        assert_eq!(past_ends(&scale, (-1.5, 1.5), false), [false, false]);
        // The same field in pascals is the same map.
        let pascals = panel_band(&parse_mesh_product("meshdiff:mslp@150").expect("parses"), "Pa", -260.0, 40.0);
        assert_eq!(pascals.display_units, "hPa");
        assert!((pascals.display_max - 1.5).abs() < 1.0e-12 && (pascals.factor - 0.01).abs() < 1.0e-12);
        // No range named: hectopascals still, with ticks to 1 and not to 1000.
        let free = panel_band(&parse_mesh_product("meshdiff:mslp").expect("parses"), "hPa", -0.83, 0.2);
        assert_eq!((free.display_units.as_str(), free.exponent, free.display_min), ("hPa", 0, -0.83));
        assert_eq!(parse_mesh_product("meshdiff:x@-3..3").expect("parses").reach(), Some(3.0));
        assert_eq!(parse_mesh_product("mesh:x@3").expect("parses").reach(), None);
        let err = parse_mesh_product("meshdiff:x@0").expect_err("no reach");
        assert!(err.contains("above 0"), "{err}");
    }

    #[test]
    fn an_unranged_panel_keeps_the_decade_of_its_own_data() {
        // 4e-3 kg kg-1 is 4 g kg-1: grams first, and then no decade.
        let band = mesh_band("kg kg-1", 2.0e-8, 4.0e-3, None);
        assert_eq!(band.exponent, 0);
        assert_eq!(band.display_units, "g kg-1");
        assert_eq!(band.mask_below, None);
        assert!((band.display_max - 4.0).abs() < 1.0e-9, "{}", band.display_max);
        assert!((band.factor - 1000.0).abs() < 1.0e-9, "{}", band.factor);
        // Any other units keep the decade remedy as it was.
        let smoke = mesh_band("kg m-3", 2.0e-8, 4.0e-3, None);
        assert_eq!(smoke.exponent, -3);
        assert_eq!(smoke.display_units, "1e-3 kg m-3");

        // A floor with no ceiling takes the observed maximum as its top,
        // and a floor no cell reaches still gets ordered levels on a nudge
        // that is relative, so it is the same nudge on every decade.
        let floor_only = mesh_band("kg kg-1", 2.0e-8, 4.0e-3, Some((1.0e-7, None)));
        assert!((floor_only.display_max - 4.0).abs() < 1.0e-9);
        assert_eq!(floor_only.exponent, 0);
        let starved = mesh_band("kg kg-1", 0.0, 1.0e-9, Some((1.0e-7, None)));
        assert!(
            starved.display_max > starved.display_min,
            "{starved:?} has no levels to cut"
        );
        let zero_floor = mesh_band("m", 0.0, 0.0, Some((0.0, None)));
        assert!(zero_floor.display_max > zero_floor.display_min, "{zero_floor:?}");
    }

    #[test]
    fn a_timestamp_is_read_from_a_frame_name_and_spelled_for_a_caption() {
        let stamp = stamp_from_name(Path::new("cuda-history.2026-08-12_09.00.00.nc"))
            .expect("a stamp");
        assert_eq!(stamp, "2026-08-12_09.00.00");
        assert_eq!(caption_time(&stamp), "2026-08-12 09:00Z");
        assert!(stamp_from_name(Path::new("history.nc")).is_none());
        assert_eq!(
            filename_stamp("2026-08-12_09.00.00"),
            (
                "20260812".to_string(),
                "09".to_string(),
                "20260812_090000".to_string()
            )
        );
        assert_eq!(
            filename_stamp("unreadable"),
            (
                "unreadable".to_string(),
                "00".to_string(),
                "unreadable".to_string()
            )
        );
    }
}
