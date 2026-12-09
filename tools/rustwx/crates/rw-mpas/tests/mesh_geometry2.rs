//! Geometry version 2, end to end, on a small graded globe.
//!
//! Each test names the defect it holds the door shut on. All of them were
//! measured first on the 96-to-3 km globe with a 1,000 km core (2026-11-18):
//! version 1 wrote 1,080 obtuse triangles, 14,627 cells that are not hexagons
//! and a 25 % jump between neighbours; the first cut of version 2 still wrote
//! 33 obtuse triangles; the finished version writes none.

use rw_mpas::mesh::density::{MeshSpec, Region, Shape, TransitionField};
use rw_mpas::mesh::{GenerateRequest, Generated, Geometry, generate};

/// A 60 km core of 1,500 km on a 480 km globe, with the doors' halving rings
/// (120 and 240 km, each three transition widths outside the one before).
fn small_zoom_globe() -> MeshSpec {
    let cap = |radius_km: f64, spacing_km: f64| Region {
        shape: Shape::Cap { center_deg: [38.0, -92.0], radius_km },
        spacing_km,
        transition: TransitionField::Km(18.0 * spacing_km),
    };
    MeshSpec {
        background_km: 480.0,
        regions: vec![cap(1500.0 + 3240.0 + 6480.0, 240.0), cap(1500.0 + 3240.0, 120.0), cap(1500.0, 60.0)],
        name: None,
    }
}

fn request(geometry: Geometry) -> GenerateRequest {
    GenerateRequest {
        spec: small_zoom_globe(),
        geometry,
        sizing_samples: 50_000,
        ..Default::default()
    }
}

fn build(req: &GenerateRequest) -> Generated {
    generate(req, |_| {}).unwrap_or_else(|e| panic!("generate refused: {e}"))
}

fn non_hexagons(g: &Generated) -> usize {
    (0..g.mesh.n_cells).filter(|&i| g.mesh.n_edges_on_cell[i] != 6).count()
}

/// THE DEFECT: obtuse triangles. Version 2 hands out a mesh with none, and its
/// worst angle is under the finish's flag.
#[test]
fn geometry_2_writes_no_obtuse_triangle() {
    let g = build(&request(Geometry::V2));
    let w = &g.receipt.mesh.well_centredness;
    eprintln!(
        "geometry 2: {} cells, {} not hexagons, {} obtuse, worst angle {:.2}",
        g.mesh.n_cells,
        non_hexagons(&g),
        w.obtuse_triangles,
        w.max_delaunay_angle_deg
    );
    assert_eq!(w.obtuse_triangles, 0);
    assert!(w.max_delaunay_angle_deg <= 87.05, "worst angle {:.3}", w.max_delaunay_angle_deg);
    let fin = g.receipt.finishing.as_ref().expect("geometry 2 records its finishing stage");
    let acute = fin.acute.as_ref().expect("the acute finish ran");
    assert_eq!(acute.after.obtuse_triangles, 0);
    // The finish is local: it moves a small share of the cells.
    assert!(acute.cells_moved * 10 < g.mesh.n_cells, "{} of {} cells moved", acute.cells_moved, g.mesh.n_cells);
    // And it holds the shortest edge to its floor.
    assert!(
        acute.smallest_edge_over_spacing_after >= acute.edge_floor * 0.999,
        "smallest edge {:.4} of the spacing asked, floor {:.2}",
        acute.smallest_edge_over_spacing_after,
        acute.edge_floor
    );
}

/// THE GATE: with the finish turned off the same request still has obtuse
/// triangles, and version 2 refuses to hand the mesh out, in words that say
/// what is wrong and that nothing was written.
#[test]
fn geometry_2_refuses_a_mesh_with_an_obtuse_triangle() {
    // A mesh relaxed for a couple of sweeps a level only: rough on purpose,
    // so the gate has something to refuse.
    let mut req = request(Geometry::V2);
    req.multigrid.base_sweeps = 2;
    req.multigrid.min_sweeps = 1;
    req.multigrid.level_work = 1;
    req.v2_acute_finish = false;
    match generate(&req, |_| {}) {
        Ok(g) => {
            // A relaxation that happened to leave none is not a failure of the
            // gate; it just did not exercise it. Say so loudly.
            assert_eq!(g.receipt.mesh.well_centredness.obtuse_triangles, 0);
            panic!("the unfinished mesh had no obtuse triangle, so this test did not reach the gate; pick a request that does");
        }
        Err(e) => {
            let text = e.to_string();
            assert!(text.contains("obtuse triangle"), "{text}");
            assert!(text.contains("Nothing was written"), "{text}");
        }
    }
    // The same mesh is handed out for measuring when asked.
    req.v2_report_obtuse = true;
    let g = build(&req);
    let rough = g.receipt.mesh.well_centredness.obtuse_triangles;
    assert!(rough > 0);
    // And the finish alone closes every one of them: the same rough mesh,
    // finish on, gate on.
    req.v2_report_obtuse = false;
    req.v2_acute_finish = true;
    let g = build(&req);
    eprintln!(
        "rough mesh: {rough} obtuse triangles without the finish, {} with it (worst angle {:.2})",
        g.receipt.mesh.well_centredness.obtuse_triangles,
        g.receipt.mesh.well_centredness.max_delaunay_angle_deg
    );
    assert_eq!(g.receipt.mesh.well_centredness.obtuse_triangles, 0);
}

/// THE DEFECT: thousands of cells that are not hexagons. Version 2 has a
/// fraction of version 1's on the same request.
#[test]
fn geometry_2_has_far_fewer_cells_that_are_not_hexagons() {
    let v1 = build(&request(Geometry::V1));
    let v2 = build(&request(Geometry::V2));
    let (n1, n2) = (non_hexagons(&v1), non_hexagons(&v2));
    eprintln!(
        "version 1: {} cells, {} not hexagons, {} obtuse; version 2: {} cells, {} not hexagons",
        v1.mesh.n_cells,
        n1,
        v1.receipt.mesh.well_centredness.obtuse_triangles,
        v2.mesh.n_cells,
        n2
    );
    assert!(n2 * 2 < n1, "version 2 has {n2} against version 1's {n1}");
}

/// SAME SPEC, SAME BYTES: the cell centres do not depend on how many threads
/// built them.
#[test]
fn geometry_2_is_the_same_mesh_on_two_and_on_all_threads() {
    let all = build(&request(Geometry::V2));
    let two = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("a two-thread pool")
        .install(|| build(&request(Geometry::V2)));
    assert_eq!(all.mesh.n_cells, two.mesh.n_cells);
    assert!(all.mesh.cell_xyz == two.mesh.cell_xyz, "cell centres differ between thread counts");
    assert!(all.mesh.cells_on_cell == two.mesh.cells_on_cell, "neighbour lists differ between thread counts");
}

/// THE DEFAULT DOES NOT MOVE: a request that does not name a geometry is
/// version 1, and its receipt carries no version-2 block.
#[test]
fn the_default_geometry_is_version_1_and_says_nothing_new() {
    let req = GenerateRequest { spec: small_zoom_globe(), sizing_samples: 50_000, ..Default::default() };
    assert_eq!(req.geometry, Geometry::V1);
    let g = build(&req);
    assert!(g.receipt.finishing.is_none());
    let text = serde_json::to_string(&g.receipt).expect("receipt to JSON");
    assert!(!text.contains("\"finishing\""), "a version-1 receipt grew a finishing block");
    assert!(!text.contains("acute"), "a version-1 receipt names the acute finish");
}

/// `--ramp-onset` END TO END (it had been measured on the 96-to-3 km globe,
/// 558,850 columns against 537,346, and never tested): the bend costs cells,
/// the mesh still has no obtuse triangle, and the edge floor still holds.
#[test]
fn the_ramp_onset_builds_a_larger_mesh_with_no_obtuse_triangle() {
    let corner = build(&request(Geometry::V2));
    let mut req = request(Geometry::V2);
    req.ramp.onset_widths = 1.0;
    let bend = build(&req);
    let w = &bend.receipt.mesh.well_centredness;
    eprintln!(
        "onset 0: {} cells, {} not hexagons; onset 1: {} cells, {} not hexagons, {} obtuse, worst angle {:.2}",
        corner.mesh.n_cells,
        non_hexagons(&corner),
        bend.mesh.n_cells,
        non_hexagons(&bend),
        w.obtuse_triangles,
        w.max_delaunay_angle_deg
    );
    assert_eq!(w.obtuse_triangles, 0);
    assert!(bend.mesh.n_cells > corner.mesh.n_cells, "{} against {}", bend.mesh.n_cells, corner.mesh.n_cells);
    let acute = bend.receipt.finishing.as_ref().and_then(|f| f.acute.as_ref()).expect("the acute finish ran");
    assert!(acute.smallest_edge_over_spacing_after >= acute.edge_floor * 0.999);
}

/// THE DEFECT: a door planned its cards from a count taken under version 1's
/// steps, and version 2 then built 8 to 130 % more (495,496 planned against
/// 537,346 built on the full globe; 40,814 against 93,777 on its card twin,
/// which the door then refused to run). The count a dry run prints for
/// geometry 2 is taken under the ramp it will build, with the same options,
/// and the mesh built has that many cells.
#[test]
fn the_sizing_count_is_the_count_geometry_2_builds() {
    use rw_mpas::mesh::multigrid::predicted;
    use rw_mpas::mesh::ramp::{RampField, RampOptions};
    let spec = small_zoom_globe();
    for onset in [0.0, 1.0] {
        let ramp = RampOptions { onset_widths: onset, ..RampOptions::default() };
        let planned = predicted(&RampField::from_spec_with(&spec, ramp), 200_000);
        let mut req = request(Geometry::V2);
        req.ramp = ramp;
        req.sizing_samples = 200_000;
        let built = build(&req).mesh.n_cells;
        eprintln!("onset {onset}: {planned} planned, {built} built");
        let off = (built as f64 / planned as f64 - 1.0).abs();
        assert!(off < 0.02, "onset {onset}: planned {planned}, built {built}");
    }
    // And it is not version 1's count: the ladder's field on the same spec
    // (the fine zone ending short of its line) asks for fewer cells.
    let v1 = spec.predicted_cells(200_000);
    let v2 = predicted(&RampField::from_spec(&spec), 200_000) as f64;
    eprintln!("version 1 field: {v1:.0} cells; version 2 field: {v2:.0}");
    assert!(v2 > v1 * 1.02, "version 2 {v2:.0} against version 1 {v1:.0}");
}
