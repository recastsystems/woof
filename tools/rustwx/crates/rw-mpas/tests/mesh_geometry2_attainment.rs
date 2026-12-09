//! Geometry 2's `region_attainment`: read on the ramp the mesh is built under.
//!
//! THE DEFECT (mesh-studio fold, 2026-11-29): under `--geometry 2` the build
//! receipt read each region's attainment off version 1's `tanh` blend, which
//! the build never uses. The studio's 2.25 / 3 / 3 km request was built to
//! medians of 2.246 / 3.006 / 2.986 km inside its three polygons, and the
//! receipt said 3.071 / 3.894 / 3.966 km, every region flagged unmet against
//! its 5 % tolerance. A caller refusing on the row refused good meshes. The
//! dry run under geometry 2 did not print the row at all.

use rw_mpas::mesh::density::{MeshSpec, Region, Shape, TransitionField};
use rw_mpas::mesh::ramp::{RampField, RampOptions};
use rw_mpas::mesh::{GenerateRequest, Geometry, generate};

/// The studio's exported design, as `rw_mpas_mesh --spec` reads it: three
/// polygons at 2.25, 3 and 3 km under 350 km transitions on a 24 km globe.
fn studio_spec() -> MeshSpec {
    MeshSpec::from_json(include_str!("mesh_geometry2_attainment/mesh_studio_active.json")).expect("the studio spec parses")
}

/// The words the studio's build ran with: `--geometry 2 --rings keep`.
fn rings_kept() -> RampOptions {
    RampOptions { replace_ladder_rings: false, ..RampOptions::default() }
}

/// On the real spec, the row read on the ramp says what the built grid
/// delivered: every region met. Read on version 1's blend it says what the
/// defective receipt said, to the metre.
#[test]
fn the_studio_spec_is_met_on_the_ramp_and_was_reported_unmet_on_the_steps() {
    let spec = studio_spec();
    let ramp = spec.region_attainment_under(200_000, |s| RampField::from_spec_with(s, rings_kept()));
    let steps = spec.region_attainment(200_000);
    // What the built grid delivered inside each polygon (fold record, from
    // areaCell): the receipt must read within 2 % of it.
    let built_median_km = [2.246, 3.006, 2.986];
    // The defective build receipt's own rows (`active-receipt.json`).
    let defective_km = [3.0709433793950485, 3.8944540607149563, 3.966124873125625];
    assert_eq!(ramp.len(), 3);
    for (i, row) in ramp.iter().enumerate() {
        eprintln!(
            "region {i}: asked {} km, ramp reads {:.4} km ({:.4}), steps read {:.4} km ({:.4}), built median {} km",
            row.requested_spacing_km,
            row.attained_spacing_km,
            row.attained_over_requested,
            steps[i].attained_spacing_km,
            steps[i].attained_over_requested,
            built_median_km[i]
        );
        assert!(
            row.attained_over_requested <= 1.0 + row.tolerance,
            "region {i}: the ramp reads {:.4} of the request, outside its tolerance",
            row.attained_over_requested
        );
        assert!(
            (row.attained_spacing_km / built_median_km[i] - 1.0).abs() < 0.02,
            "region {i}: the row says {:.4} km and the built grid delivered {} km",
            row.attained_spacing_km,
            built_median_km[i]
        );
        assert!(row.widest_transition_km.is_some(), "region {i}: the ramp meets it, so some width does");
        // The defect, held as a number: version 1's blend at the same point.
        assert!((steps[i].attained_spacing_km - defective_km[i]).abs() < 1e-9, "region {i}: {}", steps[i].attained_spacing_km);
        assert!(steps[i].attained_over_requested > 1.0 + steps[i].tolerance);
        // Same deepest point both ways: only the field read there changed.
        assert_eq!(row.interior_depth_km, steps[i].interior_depth_km);
    }
}

/// A 60 km circle of 1,500 km under a 1,500 km transition on a 480 km globe:
/// small enough to build in a test, and narrow enough against its own `tanh`
/// that version 1's blend reads 67 km at its centre.
fn narrow_cap() -> MeshSpec {
    MeshSpec {
        background_km: 480.0,
        regions: vec![Region {
            shape: Shape::Cap { center_deg: [38.0, -92.0], radius_km: 1500.0 },
            spacing_km: 60.0,
            transition: TransitionField::Km(1500.0),
        }],
        name: None,
    }
}

/// THROUGH `generate`: the geometry-2 receipt's row is the ramp's row, and it
/// agrees with the median spacing the built cells inside the region have.
/// On the old code the receipt carried version 1's 67 km and this fails.
#[test]
fn the_geometry_2_receipt_reads_the_ramp_it_built() {
    let spec = narrow_cap();
    let req = GenerateRequest { spec: spec.clone(), geometry: Geometry::V2, sizing_samples: 50_000, ..Default::default() };
    let g = generate(&req, |_| {}).unwrap_or_else(|e| panic!("generate refused: {e}"));
    let row = &g.receipt.region_attainment[0];

    let delivered = g.mesh.spacing_m();
    let mut inside: Vec<f64> = (0..g.mesh.n_cells)
        .filter(|&i| spec.regions[0].shape.signed_distance(g.mesh.cell_xyz[i]) < 0.0)
        .map(|i| delivered[i] / 1000.0)
        .collect();
    inside.sort_by(f64::total_cmp);
    let median = inside[inside.len() / 2];
    let steps = spec.region_attainment(50_000);
    eprintln!(
        "{} cells, {} inside; median {median:.3} km; receipt {:.3} km; version 1's blend {:.3} km",
        g.mesh.n_cells,
        inside.len(),
        row.attained_spacing_km,
        steps[0].attained_spacing_km
    );
    assert!(row.attained_over_requested <= 1.0 + row.tolerance, "the receipt reads {:.4}", row.attained_over_requested);
    assert!((row.attained_spacing_km / median - 1.0).abs() < 0.03, "receipt {} km against a built median of {median} km", row.attained_spacing_km);
    assert!(steps[0].attained_over_requested > 1.0 + steps[0].tolerance, "this cap no longer exercises the defect");
    let ramp = spec.region_attainment_under(200_000, |s| RampField::from_spec_with(s, req.ramp));
    assert_eq!(serde_json::to_string(&g.receipt.region_attainment).unwrap(), serde_json::to_string(&ramp).unwrap());
}

/// THE DEFAULT DOES NOT MOVE: a geometry-1 receipt carries exactly the row
/// it always did, read on the steps. (On the doors' halving rings: version 1
/// refuses `narrow_cap`'s 14 % per cell gradient.)
#[test]
fn the_geometry_1_receipt_row_is_the_steps_row() {
    let cap = |radius_km: f64, spacing_km: f64| Region {
        shape: Shape::Cap { center_deg: [38.0, -92.0], radius_km },
        spacing_km,
        transition: TransitionField::Km(18.0 * spacing_km),
    };
    let spec = MeshSpec {
        background_km: 480.0,
        regions: vec![cap(1500.0 + 3240.0 + 6480.0, 240.0), cap(1500.0 + 3240.0, 120.0), cap(1500.0, 60.0)],
        name: None,
    };
    let req = GenerateRequest { spec: spec.clone(), sizing_samples: 50_000, ..Default::default() };
    assert_eq!(req.geometry, Geometry::V1);
    let g = generate(&req, |_| {}).unwrap_or_else(|e| panic!("generate refused: {e}"));
    assert_eq!(
        serde_json::to_string(&g.receipt.region_attainment).unwrap(),
        serde_json::to_string(&g.spec.region_attainment(200_000)).unwrap()
    );
}
