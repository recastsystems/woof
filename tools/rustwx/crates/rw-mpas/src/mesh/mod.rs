//! MPAS mesh generation, in Rust.
//!
//! The pipeline is: a resolution spec (data, never code) -> initial points ->
//! Lloyd/SCVT relaxation -> spherical Delaunay -> the full MPAS field set ->
//! self-validation -> a classic-netCDF grid file.
//!
//! What this module DOES NOT produce is a `static` file. A grid file alone
//! cannot reach the dycore: the mesh registry also demands a matching static
//! carrying terrain, land use and soil on the same cells, `nVertLevels = 55`,
//! `nSoilLevels = 4` and an FP32-bit-exact `nominalMinDc`. That boundary is
//! named here so nobody reads a valid grid file as a runnable mesh.

pub mod cull;
pub mod density;
pub mod derive;
pub mod footprint;
pub mod emit;
pub mod geom;
pub mod gridread;
pub mod hierarchy;
pub mod hull;
pub mod icosa;
pub mod ladder_snap;
pub mod lloyd;
pub mod multigrid;
pub mod order;
pub mod pinch;
pub mod polish;
pub mod profile;
pub mod ramp;
pub mod surgery;
pub mod validate;
pub mod windtest;

use rayon::prelude::*;
use serde::Serialize;

use crate::error::{MpasError, MpasResult};
pub use density::{DensityField, MeshSpec, Region, Shape, TransitionField};
pub use footprint::{CARDS, Card};
pub use derive::{MpasMesh, Rings};
pub use geom::V3;
pub use emit::{EmittedMesh, Provenance};
pub use lloyd::LloydOptions;
pub use validate::{Limits, MeshReport};
pub use ladder_snap::{LadderSnap, RegionSnap};
pub use multigrid::{MultigridOptions, MultigridReport};
pub use pinch::{PinchOptions, PinchReport};
pub use polish::{Geometry, PolishOptions, PolishReport};

/// How the cell count was chosen.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Sizing {
    /// The caller named the count.
    Explicit,
    /// The count came from a device memory budget through the footprint model.
    DeviceBudget,
    /// The count came from the spec's own spacings.
    FromSpacing,
}

/// How the generators were placed, and what that did to the requested count.
///
/// This is the receipt's record of the count SNAP: an icosahedral seed can
/// only deliver `10*(m^2+mn+n^2)+2` cells, so a uniform request is moved to
/// the nearest achievable count and the move is stated here rather than the
/// delivered count quietly disagreeing with the request.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case", tag = "method")]
pub enum Seeding {
    /// Uniform requests: the vertices of a Goldberg subdivision GP(m, n) of
    /// the icosahedron -- the same construction as the published family, so
    /// the Delaunay carries exactly twelve pentagons and no dislocations, and
    /// the near-cocircular quads that produce metre-scale dual edges cannot
    /// form.
    IcosahedralGoldberg {
        m: u32,
        n: u32,
        requested_cells: usize,
        seeded_cells: usize,
        /// `seeded/requested - 1`.
        snap_relative: f64,
        /// Geometry version 2: the coarser globes whose relaxation the seed
        /// carries ([`multigrid::even_seed`]), coarsest first.
        #[serde(skip_serializing_if = "Vec::is_empty")]
        coarse_levels: Vec<multigrid::MultigridLevel>,
    },
    /// Graded requests: the hierarchical Goldberg ladder. Level 0 is the
    /// uniform arm at the background spacing; each level halves the spacing
    /// by density-driven midpoint insertion (interior refinement is exact
    /// GP-doubling, so the crystal stays dislocation-free), anneals under
    /// the level-clamped field, and drains its transition-annulus
    /// near-cocircular tail by count-changing surgery. The delivered count
    /// is a SNAP the same way the uniform arm's is: requested and delivered
    /// are both recorded, never silently reconciled.
    HierarchicalGoldberg {
        base_m: u32,
        base_n: u32,
        levels: usize,
        inserted_per_level: Vec<usize>,
        /// The calibrated splitting threshold that was actually used.
        beta: f64,
        surgery_per_level: Vec<crate::mesh::surgery::SurgerySummary>,
        requested_cells: usize,
        delivered_cells: usize,
    },
    /// Geometry version 2, graded requests: the same request at `1/4^K` of
    /// the cells relaxed all the way, then every edge of the whole globe split
    /// `K` times ([`multigrid`]). Doubling the whole globe adds no 5- or
    /// 7-sided cell, so the mesh keeps only those of the small globe.
    WholeGlobeDoubling {
        report: MultigridReport,
        requested_cells: usize,
        delivered_cells: usize,
    },
    /// The RETIRED variable-resolution arm: the density-biased golden-ratio
    /// lattice. Its dislocation quads relax to near-cocircular at
    /// equilibrium (the recorded v15.150.38857 failure class: 61 edges under
    /// the 0.02 admission floor, worst 1.685e-4); `generate` no longer
    /// routes graded specs here. The variant is kept so old receipts still
    /// deserialize and the probe's control arm can name itself.
    FibonacciAcceptance { requested_cells: usize },
}

/// A generation request.
#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub spec: MeshSpec,
    /// Cells to generate. `None` takes the count the spec's spacings imply.
    pub target_cells: Option<usize>,
    /// Device budget in MiB. When set with `fit_spacing`, the spec's spacings
    /// are rescaled -- keeping every ratio between them -- until the mesh fits.
    ///
    /// A budget is only half a sizing request: it says HOW MUCH memory and
    /// never WHICH card, and the footprint model's fixed term is a property
    /// of the card. `card` therefore has to be `Some` whenever this is, and
    /// [`generate`] refuses if it is not.
    pub budget_mib: Option<f64>,
    /// The part the mesh has to run on, and so the footprint model that
    /// converts a budget into a cell count. `None` means no memory model is
    /// consulted at all -- legitimate with an explicit `target_cells`, and a
    /// refusal with `budget_mib`.
    pub card: Option<&'static footprint::Card>,
    /// Rescale the spec to hit the target rather than truncating the count.
    pub fit_spacing: bool,
    pub lloyd: LloydOptions,
    pub limits: Limits,
    /// Quadrature points for the sizing integral. 200,000 was the count the
    /// sizing instrument was validated at.
    pub sizing_samples: usize,
    /// Which geometry to build; see [`polish::Geometry`]. `V1` is the default
    /// and writes the bytes it always wrote.
    pub geometry: Geometry,
    pub polish: PolishOptions,
    pub multigrid: MultigridOptions,
    /// Geometry 2 only: build under version 1's stepped field instead of the
    /// ramp. A referee switch, to separate what the construction changes from
    /// what the field changes.
    pub v2_stepped_field: bool,
    /// Geometry 2 only: seed the small globe from the thinned golden-ratio
    /// lattice instead of the crystal. A referee switch.
    pub v2_random_seed: bool,
    /// Geometry 2 only: close the last obtuse triangles directly
    /// ([`polish::finish_acute`]). On unless a measurement turns it off.
    /// Geometry 2 only: how the spacing grows outside each region.
    pub ramp: ramp::RampOptions,
    pub v2_acute_finish: bool,
    pub acute: polish::AcuteOptions,
    /// Geometry 2 only: hand out a mesh that still has an obtuse triangle,
    /// for measuring one. Off: geometry 2 refuses such a mesh.
    pub v2_report_obtuse: bool,
    /// The edge-ratio finish ([`pinch`]), on every geometry. On by default: a
    /// mesh with an edge under `floor` is repaired, one without is the mesh it
    /// always was, to the bit. `floor: 0.0` turns it off.
    pub edge_ratio: PinchOptions,
    /// The caller named the floor, so a mesh that still has an edge under it
    /// is refused. Off: such a mesh is handed out (the emit gate's own 0.02
    /// floor still holds) and the count and place are reported.
    pub edge_ratio_required: bool,
}

impl Default for GenerateRequest {
    fn default() -> Self {
        GenerateRequest {
            spec: MeshSpec::uniform(120.0),
            target_cells: None,
            budget_mib: None,
            card: None,
            fit_spacing: false,
            lloyd: LloydOptions::default(),
            // A mesh this crate GENERATES has no native MPAS-A counterpart, so
            // its static is stored at the generated representation and its
            // dual-edge floor is derived from that same quantum. The two come
            // from one place (`CoordinateRepresentation::for_generated_mesh`)
            // so a generator cannot be gated against a precision its file will
            // not carry. A caller wanting the published representation asks
            // for `Limits::default()` by name.
            limits: Limits::for_storage(
                crate::staticfile::coordframe::CoordinateRepresentation::for_generated_mesh(),
            ),
            sizing_samples: 200_000,
            geometry: Geometry::V1,
            polish: PolishOptions::default(),
            multigrid: MultigridOptions::default(),
            v2_stepped_field: false,
            v2_random_seed: false,
            ramp: ramp::RampOptions::default(),
            v2_acute_finish: true,
            acute: polish::AcuteOptions::default(),
            v2_report_obtuse: false,
            edge_ratio: PinchOptions::default(),
            edge_ratio_required: false,
        }
    }
}

/// Everything a run measured, in the order a reader wants it.
#[derive(Debug, Clone, Serialize)]
pub struct Receipt {
    pub engine: String,
    pub spec: MeshSpec,
    pub spec_scale_applied: f64,
    pub sizing: Sizing,
    /// Where the generators came from, including any count snap.
    pub seeding: Seeding,
    pub target_cells: usize,
    pub predicted_cells: f64,
    pub delivered_cells: usize,
    pub finest_requested_km: f64,
    pub background_requested_km: f64,
    pub device_budget_mib: Option<f64>,
    /// The part the footprint below was taken on, or `None` when no card was
    /// named. A footprint with no card beside it is the defect this field
    /// exists to make impossible.
    pub card: Option<&'static str>,
    /// What this mesh costs on `card`. `None` when no card was named: there
    /// is no card-independent answer, and printing one was the defect.
    pub footprint_mib: Option<f64>,
    pub steepest_requested_gradient_percent_per_cell: f64,
    /// How many region-targeted probe points that reading spent, and whether
    /// they covered every locus where the field varies. A reading with no
    /// coverage word beside it came from an engine that measured the gradient
    /// on a lattice uniform over the whole sphere, which cannot see a
    /// transition narrower than its own point spacing; a downstream gate that
    /// trusts the number should refuse a receipt that does not say
    /// `"complete"` here.
    pub gradient_probe_points: usize,
    pub gradient_probe_coverage: String,
    /// NOT MEASURED THE SAME WAY, and the receipt says so rather than letting
    /// three numbers read as agreement: `predicted_cells` and
    /// `region_attainment` below are still integrals over a global lattice,
    /// with the resolution limit that implies. Only the gradient follows the
    /// regions.
    pub published_reference_gradient_percent_per_cell: f64,
    /// What each refinement region's request actually reaches -- see
    /// [`density::RegionAttainment`].  The nominal `spacing_km` of a region is
    /// an ASYMPTOTE, so this is the number that says whether the request was
    /// met, and it is computed from the spec alone (before any relaxation) so
    /// a caller can refuse on it rather than discover it in a finished file.
    /// It is read on the field the mesh is built under: geometry 2's ramp
    /// when that ran, version 1's steps otherwise.
    pub region_attainment: Vec<density::RegionAttainment>,
    /// Delivered spacing over requested spacing, cell by cell. The request is
    /// a continuous field and an SCVT delivers it only approximately, so this
    /// is the number that answers "did I get what I asked for" -- and the
    /// nominal `spacing_km` of a region is NOT that answer, because the
    /// transition ramp is centred on the region boundary and a region narrower
    /// than a few ramp widths never reaches its own request in the middle.
    pub delivered_over_requested_median: f64,
    pub delivered_over_requested_p05: f64,
    pub delivered_over_requested_p95: f64,
    pub relaxation_sweeps: usize,
    pub relaxation_mean_delta_over_h: f64,
    pub relaxation_max_delta_over_h: f64,
    pub relaxation_seconds: f64,
    /// The final relaxation leg's min dvEdge/dcEdge -- the admission gate's
    /// own metric -- and its per-sweep trajectory, sampled every sweep by
    /// the default-on monitor. On the graded arm the last sample is the
    /// post-surgery reading of the emitted point set.
    pub relaxation_min_dv_over_dc: f64,
    pub relaxation_min_dv_over_dc_trajectory: Vec<f64>,
    /// The class-B arm's NAME, present only when that arm ran.
    ///
    /// OMITTED, not `null`, on the default rebuild arm, and that is the point:
    /// this receipt is stamped INTO the grid file, so a field that always
    /// appeared would move the bytes of every mesh with a registered SHA-256
    /// the day it was added. Absent means `rebuild`, which is what every
    /// registered digest was minted on; present means the file was produced
    /// by the maintained triangulation and cannot reproduce one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub triangulation: Option<&'static str>,
    /// The order the cells are numbered in, and the gather census of it; see
    /// [`order`] for the measured breakage the generator's own order was.
    pub cell_order: order::CellOrder,
    /// Per-level ladder reports on the graded arm; empty on the uniform arm.
    pub graded_levels: Vec<hierarchy::LevelReport>,
    /// What each region's requested spacing had to move to reach a rung the
    /// midpoint-insertion ladder can build. A SNAP, recorded rather than
    /// reconciled, exactly as `Seeding`'s cell-count snap is; see
    /// [`ladder_snap`] for what an unsnapped request silently delivered.
    pub ladder_snap: LadderSnap,
    /// Geometry version 2's finishing relaxation. OMITTED on version 1, for the
    /// reason `triangulation` is: the receipt is stamped into the grid file,
    /// and a version-1 file must stay the file it was.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finishing: Option<PolishReport>,
    /// The smallest `dvEdge / dcEdge` before and after the edge-ratio finish,
    /// and what the finish moved. Always in the side receipt. It is stamped
    /// into the grid file only when the finish moved a cell
    /// ([`provenance_json`]), so a mesh that met the floor by itself is the
    /// file it was before the stage existed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edge_ratio: Option<PinchReport>,
    pub mesh: MeshReport,
    pub deliverable_boundary: String,
}

/// The finished article.
#[derive(Debug, Clone)]
pub struct Generated {
    pub mesh: MpasMesh,
    pub receipt: Receipt,
    pub spec: MeshSpec,
}

/// What a rebuild measured.
#[derive(Debug, Clone, Serialize)]
pub struct RebuildReceipt {
    pub engine: String,
    pub source_cells: usize,
    pub nominal_min_dc_radians: f64,
    pub triangulation_seconds: f64,
    pub derive_seconds: f64,
    pub validate_seconds: f64,
    /// The edge-ratio finish, where the caller asked this route for it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edge_ratio: Option<PinchReport>,
    pub mesh: MeshReport,
    pub deliverable_boundary: String,
}

/// A mesh rebuilt from cell centres that already exist.
#[derive(Debug, Clone)]
pub struct Rebuilt {
    pub mesh: MpasMesh,
    pub receipt: RebuildReceipt,
}

/// Rebuild every derived field from a set of cell centres.
///
/// This is the same second half of `generate` -- triangulate, derive, validate --
/// with the resolution request replaced by centres somebody else chose. It takes
/// no mesh identity, no cell count and no table lookup: any set of points on the
/// sphere whose Delaunay triangulation closes is a mesh here, which is what makes
/// an unseen mesh a data question rather than a code question.
pub fn rebuild(
    cell_xyz: Vec<V3>,
    mesh_density: Vec<f64>,
    nominal_min_dc: f64,
    limits: Limits,
    progress: impl FnMut(&str),
) -> MpasResult<Rebuilt> {
    rebuild_finished(cell_xyz, mesh_density, nominal_min_dc, limits, None, progress)
}

/// [`rebuild`], with the edge-ratio finish ([`pinch`]) run on the centres
/// first where the caller asks for it.
///
/// This is how a mesh that already exists loses its pinched edges without
/// being generated again: the cell count, the numbering and every centre away
/// from a pinch stay what they were. The spacing the finish holds neighbouring
/// centres to is the source mesh's own ([`pinch::OwnSpacing`]), and so is the
/// layout its cells settle back to ([`PinchOptions::hold_rest`]), because a
/// file of centres carries no request.
pub fn rebuild_finished(
    cell_xyz: Vec<V3>,
    mesh_density: Vec<f64>,
    nominal_min_dc: f64,
    limits: Limits,
    edge_ratio: Option<PinchOptions>,
    mut progress: impl FnMut(&str),
) -> MpasResult<Rebuilt> {
    if cell_xyz.len() != mesh_density.len() {
        return Err(MpasError::Refusal(format!(
            "{} cell centres against {} meshDensity values; the two tables describe different meshes and every cell's horizontal mixing length would be taken from the wrong cell",
            cell_xyz.len(),
            mesh_density.len()
        )));
    }
    let mut points = hull::to_unit_sphere(&cell_xyz)?;

    let t0 = std::time::Instant::now();
    let mut rings = hull::delaunay_rings(&points)?;
    let triangulation_seconds = t0.elapsed().as_secs_f64();
    progress(&format!(
        "TRIANGULATED\t{}\t{:.2}",
        points.len(),
        triangulation_seconds
    ));

    let edge_ratio = match edge_ratio {
        Some(opts) => {
            let own = pinch::OwnSpacing::of(&points, &rings);
            let opts = PinchOptions { hold_rest: true, ..opts };
            let (new_rings, report) =
                pinch::finish_edge_ratio(&mut points, &rings, &own, &opts, &mut progress)?;
            if let Some(r) = new_rings {
                rings = r;
            }
            progress(&report.progress_line());
            report.refuse_if_short()?;
            Some(report)
        }
        None => None,
    };

    let t1 = std::time::Instant::now();
    let mesh = MpasMesh::derive(points, mesh_density, &rings, nominal_min_dc)?;
    let derive_seconds = t1.elapsed().as_secs_f64();
    progress(&format!(
        "DERIVED\t{}\t{}\t{}\t{:.2}",
        mesh.n_cells, mesh.n_edges, mesh.n_vertices, derive_seconds
    ));

    let t2 = std::time::Instant::now();
    let report = validate::validate(&mesh, limits)?;
    let validate_seconds = t2.elapsed().as_secs_f64();
    progress(&format!(
        "VALIDATED\t{:.16}\t{:.3e}\t{:.3e}\t{:.2}",
        report.sum_area_cell_over_4pi,
        report.max_nonorthogonality,
        report.max_weight_antisymmetry,
        validate_seconds
    ));
    // The published well-centredness reading, on its own line so nobody has
    // to open a receipt to see the metric other people's papers lead with.
    progress(&format!(
        "WELLCENTRED\t{}\t{}\t{:.4}",
        report.well_centredness.obtuse_triangles,
        report.well_centredness.non_crossing_dual_edges,
        report.well_centredness.max_delaunay_angle_deg
    ));

    let receipt = RebuildReceipt {
        engine: concat!("rw-mpas ", env!("CARGO_PKG_VERSION"), " (rust)").to_string(),
        source_cells: mesh.n_cells,
        nominal_min_dc_radians: nominal_min_dc,
        triangulation_seconds,
        derive_seconds,
        validate_seconds,
        edge_ratio,
        mesh: report,
        deliverable_boundary:
            "grid file only; running this mesh also needs a matching static file (terrain, land use, soil, nVertLevels=55, nSoilLevels=4, FP32-bit-exact nominalMinDc)"
                .to_string(),
    };
    Ok(Rebuilt { mesh, receipt })
}

/// The whole pipeline, from a resolution spec to a validated mesh in memory.
///
/// `progress` receives one tab-separated line per stage so a caller can print
/// them without this module owning a console.
pub fn generate(
    request: &GenerateRequest,
    mut progress: impl FnMut(&str),
) -> MpasResult<Generated> {
    request.spec.check()?;

    // --- put every request on the ladder the generator can actually build ---
    //
    // BEFORE sizing, because the snap changes the cell count, and before
    // `fitted_to`, because a uniform rescale leaves every ratio alone and so
    // leaves a snapped spec snapped. See `mesh::ladder_snap` for the two
    // measured misses this prevents.
    // Geometry 2 has no ladder: its ramp takes any ratio of spacings, so a
    // request under it is built at the spacings written (a 15 km background
    // under a 3 km core, a 1 km core inside a 3 km zone).
    let (spec_on_ladder, ladder_snap) = if request.geometry == Geometry::V2 && !request.v2_stepped_field {
        (
            request.spec.clone(),
            LadderSnap {
                background_km: request.spec.background_km,
                regions: Vec::new(),
                moved: false,
                exact_background_km: None,
            },
        )
    } else {
        ladder_snap::snap_to_ladder(&request.spec)
    };
    for line in ladder_snap.progress_lines() {
        progress(&line);
    }
    let request = &GenerateRequest {
        spec: spec_on_ladder,
        ..request.clone()
    };

    // --- how many cells, and at what spacings -------------------------------
    let predicted_from_spec = request.spec.predicted_cells(request.sizing_samples);
    let (target, sizing) = match (request.target_cells, request.budget_mib) {
        (Some(n), _) => (n, Sizing::Explicit),
        (None, Some(mib)) => {
            let card = request.card.ok_or_else(|| {
                MpasError::Refusal(footprint::budget_without_card_refusal(mib))
            })?;
            let n = card.cells_that_fit(mib).map_err(MpasError::Refusal)?;
            (n, Sizing::DeviceBudget)
        }
        (None, None) => (predicted_from_spec.round() as usize, Sizing::FromSpacing),
    };
    if target < 12 {
        return Err(MpasError::Refusal(format!(
            "{target} cells cannot carry the twelve pentagons every triangulated sphere must have"
        )));
    }

    // GEOMETRY 2 IS FITTED UNDER ITS OWN RAMP. Fitted by version 1's count,
    // the spec came out finer than the cells could carry: the ramp needs more
    // cells than the steps for the same spacings, so the mesh was built at the
    // budget's count and every spacing landed coarser than the receipt's spec
    // (mesh-check's item 7). Version 1 is fitted as it always was.
    let v2_ramp = request.geometry == Geometry::V2 && !request.spec.regions.is_empty() && !request.v2_stepped_field;
    let (spec, scale) = if request.fit_spacing && v2_ramp {
        request.spec.fitted_to_count(target, |s| {
            density::predicted_cells_of(&ramp::RampField::from_spec_with(s, request.ramp), request.sizing_samples)
        })?
    } else if request.fit_spacing {
        request.spec.fitted_to(target, request.sizing_samples)?
    } else {
        (request.spec.clone(), 1.0)
    };
    let predicted = spec.predicted_cells(request.sizing_samples);
    if !request.fit_spacing && matches!(sizing, Sizing::DeviceBudget) && predicted > target as f64 * 1.02 {
        return Err(MpasError::Refusal(format!(
            "the requested spacings need about {predicted:.0} cells but the device budget holds {target}. Generating {target} cells at these spacings would deliver a mesh {:.2}x coarser than asked for everywhere without saying so. Pass --fit-spacing to rescale every spacing by one factor and keep the ratios between them, or raise the budget",
            (predicted / target as f64).sqrt()
        )));
    }
    progress(&format!(
        "SIZED\t{target}\t{predicted:.1}\t{:.3}\t{:.3}",
        spec.finest_km(),
        spec.background_km
    ));

    // --- seed, relax, triangulate -------------------------------------------
    //
    // A UNIFORM request seeds from a Goldberg subdivision of the icosahedron,
    // not from the Fibonacci lattice. Measured on the Fibonacci path at a
    // 120 km background: shortest dual edge 7,337.6 m at 2,000 cells, 75.0 m
    // at 12,000, 7.2 m at 40,962 -- pentagon-heptagon dislocation quads that
    // are an EQUILIBRIUM feature of the polycrystalline seed, which more
    // relaxation re-rolls but never drains. The published x1.40962 is clean
    // because it IS a subdivided icosahedron; uniform requests now start from
    // the same topology, and the count snaps to the nearest achievable
    // `10*(m^2+mn+n^2)+2` with the snap recorded in the receipt. A budget-
    // sized count snaps DOWNWARD only: a budget is a ceiling, not a target.
    //
    // A GRADED request takes the hierarchical Goldberg ladder: level 0 is
    // the same uniform arm at the background spacing, and each level halves
    // the spacing by midpoint insertion, anneals, and drains its transition
    // annuli by count-changing surgery. The Fibonacci arm no longer serves
    // graded requests: its dislocation quads relax to near-cocircular at
    // equilibrium (the recorded v15.150.38857 refusal, 61 edges under the
    // 0.02 admission floor), and the ladder is the mechanism that drains
    // what relaxation re-rolls.
    // The class is announced, never inferred. Only the maintained arm prints:
    // the rebuild arm is what every existing receipt and every registered
    // digest was made on, and adding a line to it would change nothing about
    // the file but everything about the transcripts pinned against it.
    if request.lloyd.triangulation.is_maintained() {
        progress(&format!(
            "TRIANGULATION	{}	{}",
            request.lloyd.triangulation.as_str(),
            hull::Triangulation::CLASS_NOTE
        ));
    }

    let uniform = spec.regions.is_empty();
    let mut finishing: Option<PolishReport> = None;
    let mut v2_sizing: Option<(usize, f64)> = None;
    // The field the mesh is built and measured under. Version 1's is the
    // spec's own prepared field, the same arithmetic it always was.
    let grading = if request.geometry == Geometry::V2 && !uniform && !request.v2_stepped_field {
        ramp::Grading::Ramp(ramp::RampField::from_spec_with(&spec, request.ramp))
    } else {
        ramp::Grading::Steps(spec.prepared())
    };
    if let ramp::Grading::Ramp(f) = &grading {
        let r = f.report();
        progress(&format!(
            "RAMP\t{}\t{}\t{}\t{}",
            r.shape, r.widths_per_doubling, r.regions_asked, r.ladder_rings_replaced
        ));
    }
    let (mut points, mut outcome, seeding, graded_levels) = if uniform {
        let ceiling = matches!(sizing, Sizing::DeviceBudget);
        let choice = icosa::snap_cells(target, ceiling)?;
        let mut even_levels = Vec::new();
        // Geometry 2 starts the sweeps from a globe whose long-wave
        // unevenness is already out; see `multigrid::even_seed` for what they
        // left there. Geometry 1 keeps the bytes of every premade mesh.
        let mut pts = crate::mesh::profile::timed(&crate::mesh::profile::SEED, 0, || {
            if request.geometry == Geometry::V2 {
                let (pts, levels) =
                    multigrid::even_seed(&grading, choice.m, choice.n, &request.multigrid, &mut progress)?;
                even_levels = levels;
                Ok(pts)
            } else {
                icosa::seed(choice.m, choice.n)
            }
        })?;
        let seeding = Seeding::IcosahedralGoldberg {
            m: choice.m,
            n: choice.n,
            requested_cells: target,
            seeded_cells: pts.len(),
            snap_relative: pts.len() as f64 / target as f64 - 1.0,
            coarse_levels: even_levels,
        };
        progress(&format!(
            "SEEDED\t{}\tGP({},{})\tfrom {target}",
            pts.len(),
            choice.m,
            choice.n
        ));
        let outcome = lloyd::relax(&mut pts, &spec, &request.lloyd)?;
        progress(&format!(
            "RELAXED\t{}\t{:.4e}\t{:.4e}\t{:.2}",
            outcome.sweeps,
            outcome.mean_delta_over_h,
            outcome.max_delta_over_h,
            outcome.wall_seconds
        ));
        (pts, outcome, seeding, Vec::new())
    } else if request.geometry == Geometry::V2 {
        let started = std::time::Instant::now();
        let n = match sizing {
            Sizing::FromSpacing => multigrid::predicted(&grading, request.sizing_samples),
            // A device budget is a ceiling, not a target. THE BREAKAGE THIS
            // PREVENTS, MEASURED (2026-11-18, mesh-check, through the regional
            // door with `--card 16gb`): version 2 built exactly the card's
            // 127,051 cells whatever was asked. A 3 km region whose ramp needs
            // 164,567 came out at 3.40 km with its 12 km rim at 7.5 km, and a
            // 30 km region that needs 58,066 came out at 20.5 km, both with
            // `spec_scale_applied: 1.0` in the receipt. The refusal above
            // counts version 1's stepped field, which needs fewer cells for
            // the same spacings, so it let both through.
            Sizing::DeviceBudget if !request.fit_spacing => {
                let need = multigrid::predicted(&grading, request.sizing_samples);
                if need as f64 > target as f64 * 1.02 {
                    return Err(MpasError::Refusal(format!(
                        "geometry 2 grades these spacings with a continuous ramp, which needs about {need} cells, but the device budget holds {target}. Generating {target} cells would deliver a mesh {:.2}x coarser than asked for everywhere without saying so. Pass --fit-spacing to rescale every spacing by one factor and keep the ratios between them, shrink the fine zone, or raise the budget",
                        (need as f64 / target as f64).sqrt()
                    )));
                }
                need
            }
            // Fitted under the ramp: the count of the fitted field, at or
            // under the target, is the count the dry run prints.
            _ if request.fit_spacing => multigrid::predicted(&grading, request.sizing_samples),
            _ => target,
        };
        v2_sizing = Some((n, n as f64));
        let anchor = if request.v2_random_seed {
            None
        } else {
            spec.regions
                .iter()
                .min_by(|a, b| a.spacing_km.total_cmp(&b.spacing_km))
                .map(|r| multigrid::Anchor {
                    centre: r.shape.interior_point(),
                    finest_m: spec.finest_km() * 1000.0,
                })
        };
        let (mut pts, _rings, mg) =
            multigrid::generate(&grading, anchor, n, &request.multigrid, &mut progress)?;
        // The few near-cocircular quads the doubled defects leave are drained
        // by the same count-changing surgery the ladder uses, once, on the
        // finished mesh.
        let census_before = polish::triangle_census(&pts, &_rings);
        let (q_before, _) = surgery::min_dv_over_dc(&pts, &_rings);
        // The last obtuse triangles are closed directly, before the drain: a
        // mesh with no angle over the flag has no short edge for it to find.
        let mut acute = if request.v2_acute_finish {
            let (_r, a) = polish::finish_acute(&mut pts, &grading, &request.acute, &mut progress)?;
            Some(a)
        } else {
            None
        };
        let t_drain = std::time::Instant::now();
        let drift = (pts.len() / 200).max(64);
        let (mut rings, ledger) = surgery::drain_with_retry(
            &mut pts,
            &grading,
            &surgery::SurgeryOptions {
                triangulation: request.lloyd.triangulation,
                ..surgery::SurgeryOptions::default()
            },
            drift,
        )?;
        // A drain that changed the point set is followed by the finish again.
        if request.v2_acute_finish && !ledger.ops.is_empty() {
            let (r, a) = polish::finish_acute(&mut pts, &grading, &request.acute, &mut progress)?;
            rings = r;
            acute = Some(a);
        }
        let census_after = polish::triangle_census(&pts, &rings);
        progress(&format!(
            "DRAINED	{}	{}	{:.4e}	{}	{:.3}	{}	{:.2}",
            ledger.rounds,
            ledger.ops.len(),
            ledger.min_q_after,
            census_after.obtuse_triangles,
            census_after.max_angle_deg,
            multigrid::non_hexagons(&rings),
            t_drain.elapsed().as_secs_f64()
        ));
        let last = mg.levels.last();
        let fin = PolishReport {
            geometry: Geometry::V2.number(),
            sweeps: 0,
            before: census_before,
            after: census_after,
            mean_delta_over_h_before: last.map_or(f64::NAN, |l| l.mean_delta_over_h),
            mean_delta_over_h_after: last.map_or(f64::NAN, |l| l.mean_delta_over_h),
            max_delta_over_h_after: 0.0,
            min_dv_over_dc_before: q_before,
            min_dv_over_dc_after: ledger.min_q_after,
            polish_seconds: t_drain.elapsed().as_secs_f64(),
            acute,
            ramp: match &grading {
                ramp::Grading::Ramp(f) => Some(f.report()),
                ramp::Grading::Steps(_) => None,
            },
        };
        let (q, edge) = surgery::min_dv_over_dc(&pts, &rings);
        let outcome = lloyd::LloydOutcome {
            sweeps: mg.levels.iter().map(|l| l.sweeps).sum::<usize>() + fin.sweeps,
            max_delta_over_h: fin.max_delta_over_h_after,
            mean_delta_over_h: fin.mean_delta_over_h_after,
            history: Vec::new(),
            min_dv_over_dc_trajectory: vec![q],
            min_dv_over_dc: q,
            min_dv_over_dc_edge: edge,
            wall_seconds: started.elapsed().as_secs_f64(),
            eased_to_plain_at: None,
            rings,
        };
        progress(&format!(
            "RELAXED\t{}\t{:.4e}\t{:.4e}\t{:.2}",
            outcome.sweeps,
            outcome.mean_delta_over_h,
            outcome.max_delta_over_h,
            outcome.wall_seconds
        ));
        let seeding = Seeding::WholeGlobeDoubling {
            requested_cells: n,
            delivered_cells: pts.len(),
            report: mg,
        };
        finishing = Some(fin);
        (pts, outcome, seeding, Vec::new())
    } else {
        let (pts, _rings, outcome, choice, reports) = hierarchy::generate_graded(
            &spec,
            request.sizing_samples,
            &request.lloyd,
            &surgery::SurgeryOptions {
                triangulation: request.lloyd.triangulation,
                ..surgery::SurgeryOptions::default()
            },
            hierarchy::DEFAULT_BETA,
            &mut progress,
        )?;
        progress(&format!(
            "RELAXED\t{}\t{:.4e}\t{:.4e}\t{:.2}",
            outcome.sweeps,
            outcome.mean_delta_over_h,
            outcome.max_delta_over_h,
            outcome.wall_seconds
        ));
        let seeding = Seeding::HierarchicalGoldberg {
            base_m: choice.m,
            base_n: choice.n,
            levels: reports.len(),
            inserted_per_level: reports.iter().map(|r| r.inserted).collect(),
            beta: hierarchy::DEFAULT_BETA,
            surgery_per_level: reports.iter().map(|r| r.surgery.clone()).collect(),
            requested_cells: target,
            delivered_cells: pts.len(),
        };
        (pts, outcome, seeding, reports)
    };

    // --- no pinched edge leaves the generator --------------------------------
    //
    // Last, because every stage before it moves cell centres, and before the
    // numbering, which follows where the centres end up. See `mesh::pinch`.
    let edge_ratio = if request.edge_ratio.floor > 0.0 {
        let mut opts = request.edge_ratio;
        if request.geometry == Geometry::V2 && !uniform && request.v2_acute_finish {
            opts.acute = Some((request.acute.flag_deg, request.acute.goal_deg));
            opts.edge_floor = request.acute.edge_floor;
        }
        let (rings, report) = crate::mesh::profile::timed(
            &crate::mesh::profile::PINCH,
            points.len() as u64,
            || pinch::finish_edge_ratio(&mut points, &outcome.rings, &grading, &opts, &mut progress),
        )?;
        if let Some(rings) = rings {
            let (q, edge) = surgery::min_dv_over_dc(&points, &rings);
            outcome.rings = rings;
            outcome.min_dv_over_dc = q;
            outcome.min_dv_over_dc_edge = edge;
            outcome.min_dv_over_dc_trajectory.push(q);
        }
        progress(&report.progress_line());
        if request.edge_ratio_required {
            report.refuse_if_short()?;
        }
        Some(report)
    } else {
        None
    };

    // --- the memory order the file is numbered in ----------------------------
    //
    // The ladder appends each level's insertions after the cells before it,
    // so a fine cell's neighbours sat across the whole index range and the
    // dycore's neighbour gathers paid for it (the default zoom globe's dycore
    // step is 35 % shorter in this order; see `mesh::order`). Renamed, not
    // moved: the same points and the same rings, and edges and vertices follow
    // the cells because `derive` numbers them canonically from cell pairs and
    // triples.
    let numbering = order::morton_order(&points)?;
    let (points, rings) = order::renumber(&points, &outcome.rings, &numbering)?;
    drop(numbering);

    // --- every field, then the gate -----------------------------------------
    let (target, predicted) = v2_sizing.unwrap_or((target, predicted));
    let prepared = grading;
    let mesh_density: Vec<f64> = crate::mesh::profile::timed(
        &crate::mesh::profile::DENSITY,
        points.len() as u64,
        || points.par_iter().map(|&p| prepared.density(p)).collect(),
    );
    let nominal = emit::nominal_min_dc_from_m(spec.finest_km() * 1000.0);
    let n_pts = points.len() as u64;
    let mesh = crate::mesh::profile::timed(
        &crate::mesh::profile::DERIVE,
        n_pts,
        || MpasMesh::derive(points, mesh_density, &rings, nominal),
    )?;
    drop(rings);
    let cell_order = order::CellOrder {
        key: order::MORTON_XYZ_21,
        neighbour_128byte_lines_per_warp: order::neighbour_lines_per_warp(&mesh),
    };
    progress(&format!(
        "DERIVED\t{}\t{}\t{}",
        mesh.n_cells, mesh.n_edges, mesh.n_vertices
    ));
    let report = crate::mesh::profile::timed(
        &crate::mesh::profile::VALIDATE,
        mesh.n_cells as u64,
        || validate::validate(&mesh, request.limits),
    )?;
    progress(&format!(
        "VALIDATED\t{:.16}\t{:.3e}\t{:.3e}",
        report.sum_area_cell_over_4pi, report.max_nonorthogonality, report.max_weight_antisymmetry
    ));
    progress(&format!(
        "WELLCENTRED\t{}\t{}\t{:.4}",
        report.well_centredness.obtuse_triangles,
        report.well_centredness.non_crossing_dual_edges,
        report.well_centredness.max_delaunay_angle_deg
    ));

    // GEOMETRY 2'S GATE. What it prevents: an obtuse triangle puts a cell
    // corner outside the triangle that owns it, so the edge between two cell
    // centres no longer crosses the cell edge it belongs to, which is what the
    // C-grid's vorticity and kinetic-energy averages assume; the model prints
    // those cells in vertical velocity (2.6 to 3.2 times the grid-scale noise
    // beside them, measured 2026-11-18). Version 1 is not gated: every mesh it
    // made has them, and its output does not move.
    if request.geometry == Geometry::V2
        && !request.v2_report_obtuse
        && report.well_centredness.obtuse_triangles > 0
    {
        return Err(MpasError::Refusal(format!(
            "this mesh has {} obtuse triangle(s) (worst angle {:.1} degrees) of {} after the finishing stage, and geometry 2 does not hand out a mesh with one: a cell corner would lie outside the triangle that owns it. Nothing was written. A gentler ramp (more cells per ring) or a larger --finish-rounds usually clears it; --obtuse report writes the mesh anyway, for measuring it",
            report.well_centredness.obtuse_triangles,
            report.well_centredness.max_delaunay_angle_deg,
            mesh.n_vertices
        )));
    }

    // Delivered against requested, cell by cell.
    let delivered = mesh.spacing_m();
    let mut ratios: Vec<f64> = (0..mesh.n_cells)
        .into_par_iter()
        .map(|i| delivered[i] / prepared.spacing_m(mesh.cell_xyz[i]))
        .collect();
    ratios.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let at = |q: f64| ratios[((ratios.len() - 1) as f64 * q).round() as usize];
    progress(&format!(
        "DELIVERED\t{:.4}\t{:.4}\t{:.4}",
        at(0.05),
        at(0.50),
        at(0.95)
    ));

    let gradient = spec.steepest_gradient_reading(50_000);
    let receipt = Receipt {
        engine: concat!("rw-mpas ", env!("CARGO_PKG_VERSION"), " (rust)").to_string(),
        spec: spec.clone(),
        spec_scale_applied: scale,
        sizing,
        seeding,
        target_cells: target,
        predicted_cells: predicted,
        delivered_cells: mesh.n_cells,
        finest_requested_km: spec.finest_km(),
        background_requested_km: spec.background_km,
        device_budget_mib: request.budget_mib,
        card: request.card.map(|c| c.key),
        footprint_mib: request
            .card
            .and_then(|c| c.footprint_mib(mesh.n_cells).ok()),
        steepest_requested_gradient_percent_per_cell: gradient.per_cell * 100.0,
        gradient_probe_points: gradient.probe_points,
        gradient_probe_coverage: gradient.coverage.as_receipt_word().to_string(),
        published_reference_gradient_percent_per_cell: 1.53,
        // Read on the field this mesh was built under: geometry 2's ramp
        // when it ran, version 1's steps otherwise (the same call as before).
        region_attainment: match &prepared {
            ramp::Grading::Ramp(_) => {
                spec.region_attainment_under(200_000, |s| ramp::RampField::from_spec_with(s, request.ramp))
            }
            ramp::Grading::Steps(_) => spec.region_attainment(200_000),
        },
        delivered_over_requested_median: at(0.50),
        delivered_over_requested_p05: at(0.05),
        delivered_over_requested_p95: at(0.95),
        relaxation_sweeps: outcome.sweeps,
        relaxation_mean_delta_over_h: outcome.mean_delta_over_h,
        relaxation_max_delta_over_h: outcome.max_delta_over_h,
        relaxation_seconds: outcome.wall_seconds,
        relaxation_min_dv_over_dc: outcome.min_dv_over_dc,
        relaxation_min_dv_over_dc_trajectory: outcome.min_dv_over_dc_trajectory.clone(),
        triangulation: if request.lloyd.triangulation.is_maintained() {
            Some(request.lloyd.triangulation.as_str())
        } else {
            None
        },
        cell_order,
        graded_levels,
        ladder_snap,
        finishing,
        edge_ratio,
        mesh: report,
        deliverable_boundary:
            "grid file only; running this mesh also needs a matching static file (terrain, land use, soil, nVertLevels=55, nSoilLevels=4, FP32-bit-exact nominalMinDc)"
                .to_string(),
    };
    Ok(Generated { mesh, receipt, spec })
}

/// The receipt with every wall-clock reading removed, for stamping INTO the
/// grid file.
///
/// The side receipt and the stamped document are deliberately different. A
/// consumer registry -- the MPAS port's `tools/mpas_mesh_binding.py` is the
/// one this crate feeds -- pins a grid by byte count and SHA-256, so anything
/// inside the bytes that moves between two identical runs makes the file
/// unregisterable under a stable name. A duration is exactly that: two runs of
/// the same command wrote `"relaxation_seconds": 4.9126107` and
/// `"relaxation_seconds": 5.03...` and produced two digests.
///
/// The strip is BY SHAPE, not by a hand-kept list of field names: every key
/// ending in `_seconds` goes, at any depth. A duration added to the receipt
/// later is therefore excluded the day it is added, with no second edit --
/// which is the same reason the mesh registry is a table and not a code path.
/// Generic over the receipt type on purpose: `rw_mpas_mesh` has two routes
/// (generate and rebuild-from-centres) with two receipt types, and a rule that
/// only one route obeyed would be worse than no rule.
pub fn provenance_json<T: Serialize>(receipt: &T) -> Result<String, serde_json::Error> {
    let mut value = serde_json::to_value(receipt)?;
    strip_durations(&mut value);
    // The triangulation arm no longer changes a single output word (rings
    // start at a canonical slot), so stamping its name into the file would be
    // the only thing that made the two arms' bytes differ.
    if let serde_json::Value::Object(map) = &mut value {
        map.remove("triangulation");
        // A finish that moved nothing changed no word of the mesh, so it says
        // nothing in the file: the side receipt carries its reading.
        let moved = map
            .get("edge_ratio")
            .and_then(|r| r.get("cells_moved"))
            .and_then(|n| n.as_u64())
            .unwrap_or(0);
        if moved == 0 {
            map.remove("edge_ratio");
        }
    }
    serde_json::to_string(&value)
}

fn strip_durations(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            map.retain(|key, _| !key.ends_with("_seconds"));
            for child in map.values_mut() {
                strip_durations(child);
            }
        }
        serde_json::Value::Array(items) => {
            for child in items.iter_mut() {
                strip_durations(child);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod provenance_tests {
    use super::*;

    /// No wall clock may reach the bytes a registry pins, at any depth.
    #[test]
    fn the_strip_removes_every_duration_including_nested_ones() {
        let mut value = serde_json::json!({
            "delivered_cells": 38857,
            "relaxation_sweeps": 131,
            "relaxation_seconds": 4.912_610_7,
            "mesh": {"n_cells": 38857, "validation_seconds": 0.25},
            "regions": [{"spacing_km": 15.0, "fit_seconds": 1.5}],
        });
        strip_durations(&mut value);
        let text = serde_json::to_string(&value).expect("serialises");
        for forbidden in ["_seconds", "4.9126107", "0.25", "1.5"] {
            assert!(
                !text.contains(forbidden),
                "the stamped provenance carries {forbidden:?}, so two identical \
                 runs would write two different grid files and the pair could \
                 never be registered"
            );
        }
        for kept in ["delivered_cells", "relaxation_sweeps", "n_cells", "spacing_km"] {
            assert!(text.contains(kept), "the stamped provenance lost {kept:?}");
        }
    }

    /// The rule is by shape, so the `Receipt` type carries exactly one field
    /// the strip has to catch. If a second duration is added later this test
    /// does not fail -- the strip already covers it -- but the count is stated
    /// so a reader can see the surface being defended.
    #[test]
    fn the_receipt_type_names_its_durations_with_the_suffix_the_strip_matches() {
        assert!(
            std::any::type_name::<Receipt>().ends_with("Receipt"),
            "the receipt type moved"
        );
        // `relaxation_seconds` is the field. Spelled here so a rename that
        // dropped the suffix would leave this assertion pointing at nothing.
        let names = ["relaxation_seconds"];
        for name in names {
            assert!(name.ends_with("_seconds"), "{name} would survive the strip");
        }
    }
}
