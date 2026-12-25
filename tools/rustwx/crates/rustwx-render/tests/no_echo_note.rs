//! A radar map with values and no echo says so. It used to say "No values to plot", which reads like a failed render,
//! on the first forecast of a dry day (24 Dec 2026).

use rustwx_render::{
    Color, ColorScale, DiscreteColorScale, EmptyNote, ExtendMode, Field2D, GridShape, LatLonGrid, MapRenderRequest, ProductKey,
    MeshCell, MeshCellsLayer, ProjectedDomain, ProjectedExtent, render_image,
};

fn request(units: &str, mask_below: Option<f64>, value: f32) -> MapRenderRequest {
    let shape = GridShape::new(60, 40).expect("grid shape");
    let lat = (0..shape.ny).flat_map(|j| std::iter::repeat_n(34.0 + 0.05 * j as f32, shape.nx)).collect();
    let lon = (0..shape.ny).flat_map(|_| (0..shape.nx).map(|i| -99.0 + 0.05 * i as f32)).collect();
    let grid = LatLonGrid::new(shape, lat, lon).expect("grid");
    let field = Field2D::new(ProductKey::named("composite_reflectivity"), units, grid, vec![value; shape.len()])
        .expect("field");
    let scale = DiscreteColorScale {
        levels: vec![10.0, 20.0, 30.0, 40.0],
        colors: vec![Color::rgba(0, 0, 255, 255), Color::rgba(0, 255, 0, 255), Color::rgba(255, 0, 0, 255)],
        extend: ExtendMode::Max,
        mask_below,
    };
    let mut request = MapRenderRequest::new(field, ColorScale::Discrete(scale));
    request.projected_domain = Some(ProjectedDomain {
        x: (0..shape.ny).flat_map(|_| (0..shape.nx).map(|i| i as f64)).collect(),
        y: (0..shape.ny).flat_map(|j| std::iter::repeat_n(j as f64, shape.nx)).collect(),
        extent: ProjectedExtent { x_min: 0.0, x_max: 59.0, y_min: 0.0, y_max: 39.0 },
    });
    request
}

fn drawn(request: &MapRenderRequest, note: Option<&str>) -> Vec<u8> {
    let mut request = request.clone();
    if let Some(note) = note {
        request.empty_note = Some(EmptyNote::Always(note.to_string()));
    }
    render_image(&request).expect("render").as_raw().to_vec()
}

const NO_ECHO: &str = "No echo of 10 dBZ or more";
/// The words of a map whose field has no value, and of a field that stays under its first class.
const NO_VALUE: &str = "This field has no value anywhere on this map";
const UNDER: &str = "Under 10 in everywhere on this map";

#[test]
fn a_dry_radar_map_says_that_there_is_no_echo() {
    let dry = request("dBZ", Some(10.0), -35.0);
    assert_eq!(drawn(&dry, None), drawn(&dry, Some(NO_ECHO)));
    assert_ne!(drawn(&dry, None), drawn(&dry, Some(NO_VALUE)));
    // A door that gives its own reason keeps it.
    assert_ne!(drawn(&dry, Some("0 %: in none of the 5 members")), drawn(&dry, None));
}

#[test]
fn missing_radar_and_other_fields_keep_their_own_words() {
    for (units, floor, value, words) in [("dBZ", Some(10.0), f32::NAN, NO_VALUE), ("in", Some(10.0), 0.0, UNDER)] {
        let map = request(units, floor, value);
        assert_eq!(drawn(&map, None), drawn(&map, Some(words)), "{units} {value}");
    }
}

/// A hex map: the values sit on the cells, the grid under them holds none.
#[test]
fn a_dry_mesh_map_says_it_too() {
    let mesh = |value: Option<f64>| {
        let ring = vec![(5.0, 5.0), (50.0, 5.0), (50.0, 35.0), (5.0, 35.0)];
        let mut map = request("dBZ", Some(10.0), f32::NAN);
        map.mesh_cells = Some(MeshCellsLayer { cells: vec![MeshCell { ring, value }], ..Default::default() });
        map
    };
    let dry = mesh(Some(-35.0));
    assert_eq!(drawn(&dry, None), drawn(&dry, Some(NO_ECHO)));
    assert_ne!(drawn(&dry, None), drawn(&dry, Some(NO_VALUE)));
    let missing = mesh(None);
    assert_eq!(drawn(&missing, None), drawn(&missing, Some(NO_VALUE)));
    let wet = mesh(Some(30.0));
    assert_eq!(drawn(&wet, None), drawn(&wet, Some(NO_ECHO)));
}

#[test]
fn a_map_with_an_echo_carries_no_note() {
    let wet = request("dBZ", Some(10.0), 25.0);
    assert_eq!(drawn(&wet, None), drawn(&wet, Some(NO_ECHO)));
}
