use crate::RustwxRenderError;
use crate::color::Rgba;
use crate::colormap::LeveledColormap;
use crate::presentation::{LineworkRole, PolygonRole};
use crate::request::{
    Color, ColorScale, DiscreteColorScale, ExtendMode, Field2D, ProjectedDomain,
    ProjectedLineOverlay, ProjectedPolygonFill,
};
use rustwx_contour::{
    ContourEngine, ContourLevels, ExtendMode as ContourExtendMode, GridShape as ContourGridShape,
    LevelBin, LevelBins, LevelBound, Point2, Polygon, ProjectedGrid as ContourProjectedGrid,
    ScalarField2D,
};
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectedContourLineStyle {
    pub color: Color,
    pub width: u32,
}

impl Default for ProjectedContourLineStyle {
    fn default() -> Self {
        Self {
            color: Color::BLACK,
            width: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ProjectedContourGeometry {
    pub fills: Vec<ProjectedPolygonFill>,
    pub lines: Vec<ProjectedLineOverlay>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ProjectedContourGeometryTiming {
    pub projected_points_ms: u128,
    pub scalar_field_ms: u128,
    pub fill_topology_ms: u128,
    pub fill_geometry_ms: u128,
    pub line_topology_ms: u128,
    pub line_geometry_ms: u128,
    pub total_ms: u128,
}

pub fn build_projected_contour_geometry(
    field: &Field2D,
    projected_domain: &ProjectedDomain,
    scale: &ColorScale,
    line_levels: &[f64],
    line_style: ProjectedContourLineStyle,
) -> Result<ProjectedContourGeometry, RustwxRenderError> {
    build_projected_contour_geometry_profile(
        field,
        projected_domain,
        scale,
        line_levels,
        line_style,
    )
    .map(|(geometry, _)| geometry)
}

pub fn build_projected_contour_geometry_profile(
    field: &Field2D,
    projected_domain: &ProjectedDomain,
    scale: &ColorScale,
    line_levels: &[f64],
    line_style: ProjectedContourLineStyle,
) -> Result<(ProjectedContourGeometry, ProjectedContourGeometryTiming), RustwxRenderError> {
    let pieces = seam_free_pieces(field, projected_domain);
    if pieces.is_empty() {
        return build_whole_geometry(field, projected_domain, scale, line_levels, line_style);
    }
    let mut geometry = ProjectedContourGeometry::default();
    let mut timing = ProjectedContourGeometryTiming::default();
    for (field, domain) in &pieces {
        let (part, spent) = build_whole_geometry(field, domain, scale, line_levels, line_style)?;
        geometry.fills.extend(part.fills);
        geometry.lines.extend(part.lines);
        timing.projected_points_ms += spent.projected_points_ms;
        timing.scalar_field_ms += spent.scalar_field_ms;
        timing.fill_topology_ms += spent.fill_topology_ms;
        timing.fill_geometry_ms += spent.fill_geometry_ms;
        timing.line_topology_ms += spent.line_topology_ms;
        timing.line_geometry_ms += spent.line_geometry_ms;
        timing.total_ms += spent.total_ms;
    }
    Ok((geometry, timing))
}

/// The grid cut where neighbouring columns lie on opposite edges of the map, as pieces whose every cell is drawn where
/// it is; empty where no two neighbours do, and the grid is drawn as it stands.  A grid that goes round the Earth is
/// one piece: its columns from the map's left edge to its right, with a column on each edge itself.
///
/// THE BREAKAGE THIS PREVENTS (hex whole-globe freezing-level map, 20 Dec 2026): the cell between a grid's 180 W
/// column, which a map about 0 draws at its right edge, and the next one, at its left, was a strip across the whole
/// map.  The ground colour "no 0 C level above the ground" filled every row whose seam cell had no level: all of the
/// map north of 55 N and south of 62 S, the British Isles and the Norwegian Sea included.
fn seam_free_pieces(field: &Field2D, domain: &ProjectedDomain) -> Vec<(Field2D, ProjectedDomain)> {
    let (nx, ny) = (field.grid.shape.nx, field.grid.shape.ny);
    let cells = nx * ny;
    if nx < 4 || ny < 2 || domain.x.len() != cells || domain.y.len() != cells || field.values.len() != cells {
        return Vec::new();
    }
    let (lo, hi) = domain
        .x
        .iter()
        .filter(|x| x.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
    let width = hi - lo;
    if !(width > 0.0) {
        return Vec::new();
    }
    // Column `i` and the one after it are on opposite edges in some row.
    let cuts: Vec<usize> = (0..nx - 1)
        .filter(|&i| (0..ny).any(|j| (domain.x[j * nx + i + 1] - domain.x[j * nx + i]).abs() > 0.5 * width))
        .collect();
    let piece = |columns: Vec<Column>| {
        let mut x = Vec::with_capacity(columns.len() * ny);
        let mut y = Vec::with_capacity(columns.len() * ny);
        let mut values = Vec::with_capacity(columns.len() * ny);
        let mut lat = Vec::with_capacity(columns.len() * ny);
        let mut lon = Vec::with_capacity(columns.len() * ny);
        for j in 0..ny {
            for column in &columns {
                let (k, next) = (j * nx + column.i, j * nx + column.beside);
                lat.push(field.grid.lat_deg[k]);
                lon.push(field.grid.lon_deg[k]);
                // An edge column stands `out` of a column's width outside its neighbour, and holds the value there.
                let step = domain.x[k] - domain.x[j * nx + column.inside];
                x.push(domain.x[k] + column.out * step);
                y.push(domain.y[k]);
                let (here, there) = (field.values[k], field.values[next]);
                values.push(if column.out == 0.0 { here } else { here + column.out as f32 * (there - here) });
            }
        }
        let shape = crate::GridShape::new(columns.len(), ny).ok()?;
        let grid = crate::LatLonGrid::new(shape, lat, lon).ok()?;
        let field = Field2D { product: field.product.clone(), units: field.units.clone(), grid, values };
        Some((field, ProjectedDomain { x, y, extent: domain.extent.clone() }))
    };
    let own = |i: usize| Column { i, inside: i, beside: i, out: 0.0 };
    let round = crate::extrema::GridPlaces::new(&field.grid.lat_deg, &field.grid.lon_deg, nx, ny).is_some_and(|p| p.wraps);
    match cuts.as_slice() {
        [] => Vec::new(),
        [cut] if round => {
            let (first, last) = (cut + 1, *cut);
            // The edge is where the map's own middle, x = 0, puts it: as far right as left.  In the row at the
            // equator, as a share of a column's width there.
            let j = (0..ny)
                .min_by(|a, b| field.grid.lat_deg[a * nx].abs().total_cmp(&field.grid.lat_deg[b * nx].abs()))
                .unwrap_or(ny / 2);
            let at = |i: usize| domain.x[j * nx + i % nx];
            let step = at(first + 1) - at(first);
            let right = ((-at(first) - at(last) + step) * 0.5 / step).clamp(0.0, 1.0);
            let right = if (lo + hi).abs() < 0.05 * width { right } else { 0.5 };
            let mut columns = vec![Column { i: first, inside: (first + 1) % nx, beside: last, out: 1.0 - right }];
            columns.extend((0..nx).map(|k| own((first + k) % nx)));
            columns.push(Column { i: last, inside: (last + nx - 1) % nx, beside: first, out: right });
            // A grid column on the edge itself is one of the two already.
            if columns[0].out < 1e-6 {
                columns.remove(0);
            }
            if columns.last().is_some_and(|c| c.out < 1e-6) {
                columns.pop();
            }
            piece(columns).into_iter().collect()
        }
        _ => {
            let mut ends = cuts.iter().map(|cut| cut + 1).collect::<Vec<_>>();
            ends.push(nx);
            let mut start = 0;
            let mut pieces = Vec::new();
            for end in ends {
                if end - start >= 2 {
                    pieces.extend(piece((start..end).map(own).collect()));
                }
                start = end;
            }
            pieces
        }
    }
}

/// One column of a piece: grid column `i`, or, `out` of a column's width beyond it, the map's edge between it and
/// column `beside`; `inside` is its neighbour on the map.
struct Column {
    i: usize,
    inside: usize,
    beside: usize,
    out: f64,
}

fn build_whole_geometry(
    field: &Field2D,
    projected_domain: &ProjectedDomain,
    scale: &ColorScale,
    line_levels: &[f64],
    line_style: ProjectedContourLineStyle,
) -> Result<(ProjectedContourGeometry, ProjectedContourGeometryTiming), RustwxRenderError> {
    let total_start = Instant::now();
    let expected = field.grid.shape.len();
    if projected_domain.x.len() != expected {
        return Err(RustwxRenderError::LayerShapeMismatch {
            layer: "projected_contour_fill_x",
            expected,
            actual: projected_domain.x.len(),
        });
    }
    if projected_domain.y.len() != expected {
        return Err(RustwxRenderError::LayerShapeMismatch {
            layer: "projected_contour_fill_y",
            expected,
            actual: projected_domain.y.len(),
        });
    }

    let projected_points_start = Instant::now();
    let shape = ContourGridShape::new(field.grid.shape.nx, field.grid.shape.ny)
        .map_err(|err| RustwxRenderError::ContourTopology(err.to_string()))?;
    let points = projected_domain
        .x
        .iter()
        .zip(&projected_domain.y)
        .map(|(&x, &y)| Point2::new(x, y))
        .collect::<Vec<_>>();
    let grid = ContourProjectedGrid::new(shape, points)
        .map_err(|err| RustwxRenderError::ContourTopology(err.to_string()))?;
    let projected_points_ms = projected_points_start.elapsed().as_millis();
    let scalar_field_start = Instant::now();
    let values = field
        .values
        .iter()
        .map(|&value| value as f64)
        .collect::<Vec<_>>();
    let scalar = ScalarField2D::new(grid, values)
        .map_err(|err| RustwxRenderError::ContourTopology(err.to_string()))?;
    let scalar_field_ms = scalar_field_start.elapsed().as_millis();
    let discrete = scale.resolved_discrete();
    let leveled = leveled_colormap(&discrete);
    let bins = LevelBins::with_extend(
        discrete.levels.clone(),
        contour_extend_mode(discrete.extend),
    )
    .map_err(|err| RustwxRenderError::ContourTopology(err.to_string()))?;

    let engine = ContourEngine::new();
    let fill_topology_start = Instant::now();
    let fill_topology = engine.extract_filled_bands(&scalar, &bins);
    let fill_topology_ms = fill_topology_start.elapsed().as_millis();
    let fill_geometry_start = Instant::now();
    let fills = fill_topology
        .polygons
        .iter()
        .filter_map(|band| {
            let bin = fill_topology.bin(band.bin_index)?;
            if bin_is_masked(bin, discrete.mask_below) {
                return None;
            }
            let color = color_for_bin(&leveled, bin);
            let rings = polygon_to_rings(&band.polygon);
            if rings.is_empty() {
                return None;
            }
            Some(ProjectedPolygonFill {
                rings,
                color,
                role: PolygonRole::Generic,
            })
        })
        .collect();
    let fill_geometry_ms = fill_geometry_start.elapsed().as_millis();

    let mut lines = Vec::new();
    let mut line_topology_ms = 0;
    let mut line_geometry_ms = 0;
    if !line_levels.is_empty() {
        let line_topology_start = Instant::now();
        let levels = ContourLevels::new(line_levels.to_vec())
            .map_err(|err| RustwxRenderError::ContourTopology(err.to_string()))?;
        let topology = engine.extract_isolines(&scalar, &levels);
        line_topology_ms = line_topology_start.elapsed().as_millis();
        let line_geometry_start = Instant::now();
        for layer in topology.layers {
            let _ = layer.level;
            for segment in layer.segments {
                lines.push(ProjectedLineOverlay {
                    points: vec![
                        (segment.geometry.start.x, segment.geometry.start.y),
                        (segment.geometry.end.x, segment.geometry.end.y),
                    ],
                    color: line_style.color,
                    width: line_style.width.max(1),
                    role: LineworkRole::Generic,
                });
            }
        }
        line_geometry_ms = line_geometry_start.elapsed().as_millis();
    }

    Ok((
        ProjectedContourGeometry { fills, lines },
        ProjectedContourGeometryTiming {
            projected_points_ms,
            scalar_field_ms,
            fill_topology_ms,
            fill_geometry_ms,
            line_topology_ms,
            line_geometry_ms,
            total_ms: total_start.elapsed().as_millis(),
        },
    ))
}

fn contour_extend_mode(mode: ExtendMode) -> ContourExtendMode {
    match mode {
        ExtendMode::Neither => ContourExtendMode::None,
        ExtendMode::Min => ContourExtendMode::Below,
        ExtendMode::Max => ContourExtendMode::Above,
        ExtendMode::Both => ContourExtendMode::Both,
    }
}

fn leveled_colormap(scale: &DiscreteColorScale) -> LeveledColormap {
    let palette = scale
        .colors
        .iter()
        .copied()
        .map(Rgba::from)
        .collect::<Vec<_>>();
    LeveledColormap::from_palette(
        &palette,
        &scale.levels,
        scale.extend.into(),
        scale.mask_below,
    )
}

fn color_for_bin(scale: &LeveledColormap, bin: &LevelBin) -> Color {
    match (bin.lower, bin.upper) {
        (LevelBound::NegInfinity, _) => scale
            .under_color
            .unwrap_or_else(|| scale.colors.first().copied().unwrap_or(Rgba::TRANSPARENT))
            .into(),
        (_, LevelBound::PosInfinity) => scale
            .over_color
            .unwrap_or_else(|| scale.colors.last().copied().unwrap_or(Rgba::TRANSPARENT))
            .into(),
        (LevelBound::Finite(lower), LevelBound::Finite(_)) => {
            let sample_value = match bin.upper {
                LevelBound::Finite(upper) if upper > lower => (lower + upper) * 0.5,
                _ => lower,
            };
            scale.map(sample_value).into()
        }
        _ => Rgba::TRANSPARENT.into(),
    }
}

fn bin_is_masked(bin: &LevelBin, mask_below: Option<f64>) -> bool {
    let Some(mask_below) = mask_below else {
        return false;
    };
    match bin.upper {
        LevelBound::NegInfinity => true,
        LevelBound::Finite(upper) => upper <= mask_below,
        LevelBound::PosInfinity => false,
    }
}

fn polygon_to_rings(polygon: &Polygon) -> Vec<Vec<(f64, f64)>> {
    let mut rings = Vec::with_capacity(1 + polygon.holes.len());
    let exterior = ring_to_points(&polygon.exterior.vertices);
    if exterior.len() >= 3 {
        rings.push(exterior);
    }
    for hole in &polygon.holes {
        let ring = ring_to_points(&hole.vertices);
        if ring.len() >= 3 {
            rings.push(ring);
        }
    }
    rings
}

fn ring_to_points(vertices: &[Point2]) -> Vec<(f64, f64)> {
    vertices
        .iter()
        .filter(|point| point.x.is_finite() && point.y.is_finite())
        .map(|point| (point.x, point.y))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Field2D, GridShape, LatLonGrid, ProductKey, ProjectedExtent};

    fn sample_field() -> Field2D {
        let grid = LatLonGrid::new(
            GridShape::new(3, 3).unwrap(),
            vec![35.0, 35.0, 35.0, 36.0, 36.0, 36.0, 37.0, 37.0, 37.0],
            vec![
                -99.0, -98.0, -97.0, -99.0, -98.0, -97.0, -99.0, -98.0, -97.0,
            ],
        )
        .unwrap();
        Field2D::new(
            ProductKey::named("stp_fixed"),
            "dimensionless",
            grid,
            vec![0.0, 0.5, 1.5, 0.5, 2.0, 3.5, 1.0, 3.0, 6.0],
        )
        .unwrap()
    }

    fn sample_domain() -> ProjectedDomain {
        ProjectedDomain {
            x: vec![-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
            y: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            extent: ProjectedExtent {
                x_min: -1.0,
                x_max: 1.0,
                y_min: 0.0,
                y_max: 2.0,
            },
        }
    }

    #[test]
    fn projected_contour_geometry_builds_fill_polygons_and_lines() {
        let geometry = build_projected_contour_geometry(
            &sample_field(),
            &sample_domain(),
            &ColorScale::Weather(crate::weather::WeatherPreset::Stp),
            &[1.0, 3.0, 5.0],
            ProjectedContourLineStyle {
                color: Color::BLACK,
                width: 2,
            },
        )
        .unwrap();

        assert!(!geometry.fills.is_empty());
        assert!(!geometry.lines.is_empty());
    }

    /// THE DEFECT: on a globe drawn about 0 the grid's 180 W column is at the right edge and the next at the left, and
    /// the cell between them was a strip across the whole map.
    #[test]
    fn a_globes_seam_cell_is_not_a_strip_across_the_map() {
        for (first_lon, middle) in [(-180.0f32, 0.0f32), (-180.0, 140.0), (-179.0, 33.0), (0.0, 0.0)] {
            let (nx, ny) = (180usize, 91usize);
            let lat: Vec<f32> = (0..nx * ny).map(|k| -90.0 + 2.0 * (k / nx) as f32).collect();
            let lon: Vec<f32> = (0..nx * ny).map(|k| first_lon + 2.0 * (k % nx) as f32).collect();
            // plate carree about `middle`; a longitude on the edge itself is at the right, as the map's projection has it
            let x: Vec<f64> = lon
                .iter()
                .map(|lon| {
                    let d = f64::from((lon - middle + 180.0).rem_euclid(360.0) - 180.0);
                    if d <= -180.0 { 180.0 } else { d }
                })
                .collect();
            let y: Vec<f64> = lat.iter().map(|lat| f64::from(*lat)).collect();
            // a band of ground colour about the seam alone, 20 degrees each way, north of 50 N
            let values: Vec<f32> = x.iter().zip(&lat).map(|(x, lat)| if *lat > 50.0 && x.abs() > 160.0 { 1.0 } else { -1.0 }).collect();
            let grid = LatLonGrid::new(GridShape::new(nx, ny).unwrap(), lat, lon).unwrap();
            let field = Field2D::new(ProductKey::named("mask"), "1", grid, values).unwrap();
            let domain = ProjectedDomain { x, y, extent: ProjectedExtent { x_min: -180.0, x_max: 180.0, y_min: -90.0, y_max: 90.0 } };
            let scale = ColorScale::Discrete(DiscreteColorScale {
                levels: vec![0.0, 2.0],
                colors: vec![Color::BLACK],
                extend: ExtendMode::Neither,
                mask_below: None,
            });
            let geometry = build_projected_contour_geometry(&field, &domain, &scale, &[], ProjectedContourLineStyle::default()).unwrap();
            assert!(!geometry.fills.is_empty());
            let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
            for fill in &geometry.fills {
                for ring in &fill.rings {
                    let (lo, hi) = ring.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(p.0), hi.max(p.0)));
                    assert!(hi - lo < 45.0, "{first_lon} about {middle}: a fill from {lo} to {hi}");
                    (left, right) = (left.min(lo), right.max(hi));
                }
            }
            // and the colour reaches both edges of the map
            assert!((left + 180.0).abs() < 1e-3 && (right - 180.0).abs() < 1e-3, "{first_lon} about {middle}: {left} {right}");
        }
    }
}
