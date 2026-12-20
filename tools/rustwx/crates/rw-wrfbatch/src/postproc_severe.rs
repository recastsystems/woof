//! Severe / thermodynamic diagnostics for POST-PROCESSED WRF, via wrf-core's
//! `met` kernels.
//!
//! Post-processed climate wrfout files (NCAR CONUS-I/II, GDEX d612005) carry
//! derived `TK` / `Z` / `P` / `QVAPOR` + staggered winds but NOT the raw
//! `T` / `PB` / `PH` / `PHB` planes `wrf_core::WrfFile` needs, so the heavy
//! getvar diagnostics can never run on them. Both import paths short-circuit
//! to [`crate::local_import::try_postprocessed_wrf`]'s shared reader, which —
//! before this module — produced only the isobaric sounding volumes and five
//! synthesized surface fields: a GDEX "future" file imported with zero severe
//! parameters. This module rebuilds the severe suite from the model-level
//! column state the reader already holds, using the same `wrf_core::met`
//! kernels the heavy path's diagnostics are built on (NOT sharprs).
//!
//! Every field is emitted under an `approx_`-prefixed store slug. These
//! diagnostics cannot be scientifically identical to the raw-wrfout getvar
//! products because their source archives omit the inputs listed below; the
//! namespace makes that limitation visible instead of silently presenting an
//! approximation as the authoritative wrf-core diagnostic.
//!
//! Documented approximations vs the heavy raw-wrfout path (all inputs the
//! post-processed files simply do not carry):
//! - Surface parcel state (`psfc`/`t2`/`q2`) is the lowest model level — the
//!   files ship no PSFC/T2/Q2. Same approximation as the synthesized 2 m/10 m
//!   surface fields in `local_import`.
//! - Height AGL uses the lowest model level's geopotential height as the
//!   terrain proxy (no HGT variable); the lowest half-level sits ~25 m above
//!   ground on CONUS-II, so layer depths are accurate to that offset.
//! - Winds are rotated to earth-relative components with WRF's
//!   SINALPHA/COSALPHA, but have no true 10 m prepend. The lowest model level
//!   stands in for it. If rotation metadata is unavailable, all kinematic and
//!   wind-dependent composite products are withheld.
//! - `scp` feeds 0-3 km SRH and 0-6 km bulk shear in place of the
//!   effective-layer SRH/EBWD the heavy path computes (the ~375-line
//!   effective-layer machinery is private to wrf-core's `diag` module).
//! - `stp` is the simple fixed-layer `met::composite::compute_stp` flavor
//!   (no LCL/shear clamp thresholds of the heavy `stp_fixed`).
//! - `ehi_0_1km` matches the heavy default: SBCAPE x 0-1 km SRH /
//!   160000 -- emitted under the depth-explicit family name so the
//!   `approx_` suffix names exactly the raw-wrfout diagnostic family
//!   it approximates.
//!
//! Memory discipline (docs/wrf-import-large-grids.md): this module allocates
//! NO full-3D arrays — it borrows the reader's existing buffers (converted in
//! place by the caller) and produces only `ny*nx` 2-D planes. The kernels'
//! rayon parallelism runs in a private pool whose workers drop to
//! below-normal priority, matching the import-worker rule for the owner's
//! machine.

use wrf_core::met::composite as met;

pub(crate) const APPROX_SEVERE_SLUGS: [&str; 16] = [
    "approx_sbcape",
    "approx_sbcin",
    "approx_mlcape",
    "approx_mlcin",
    "approx_mucape",
    "approx_mucin",
    "approx_lcl",
    "approx_lfc",
    "approx_el",
    "approx_srh_0_1km",
    "approx_srh_0_3km",
    "approx_bulk_shear_0_1km",
    "approx_bulk_shear_0_6km",
    "approx_stp",
    "approx_scp",
    "approx_ehi_0_1km",
];

/// Model-level column state for one post-processed hour. All 3-D slices are
/// `[nz * cells]` level-major (index `level * cells + cell`, level 0 nearest
/// the ground); 2-D slices are `[cells]`. Units are exactly what
/// `try_postprocessed_wrf_shared` holds after its in-place conversions.
pub(crate) struct SevereInputs<'a> {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// Full pressure, Pa.
    pub pressure_pa: &'a [f64],
    /// Full pressure, hPa (the reader already keeps this for iso interp).
    pub pressure_hpa: &'a [f64],
    /// Temperature, degrees C (converted in place from TK by the caller).
    pub temperature_c: &'a [f64],
    /// Water-vapor mixing ratio, kg/kg.
    pub qvapor: &'a [f64],
    /// Height above ground, m (converted in place from MSL by the caller;
    /// terrain proxy = lowest model level).
    pub height_agl_m: &'a [f64],
    /// Destaggered, earth-relative mass-point winds, m/s.
    pub u_ms: &'a [f64],
    pub v_ms: &'a [f64],
    /// Surface parcel state synthesized from the lowest model level:
    /// pressure Pa, temperature K, mixing ratio kg/kg.
    pub psfc_pa: &'a [f64],
    pub t2_k: &'a [f64],
    pub q2_kgkg: &'a [f64],
}

/// One computed 2-D severe field on the full model grid. `name` is explicitly
/// prefixed with `approx_`; `units` matches the corresponding wrf-core product.
pub(crate) struct SevereField {
    pub name: &'static str,
    pub units: &'static str,
    pub values: Vec<f32>,
}

impl SevereInputs<'_> {
    /// Shape check: every 3-D slice `nz*cells`, every 2-D slice `cells`.
    fn shapes_ok(&self, cells: usize) -> bool {
        let n3 = self.nz.checked_mul(cells);
        let Some(n3) = n3 else { return false };
        [
            self.pressure_pa.len(),
            self.pressure_hpa.len(),
            self.temperature_c.len(),
            self.qvapor.len(),
            self.height_agl_m.len(),
            self.u_ms.len(),
            self.v_ms.len(),
        ]
        .iter()
        .all(|len| *len == n3)
            && [self.psfc_pa.len(), self.t2_k.len(), self.q2_kgkg.len()]
                .iter()
                .all(|len| *len == cells)
    }
}

/// Compute the severe suite for one post-processed hour: SB/ML/MU CAPE + CIN,
/// LCL/LFC/EL heights, 0-1/0-3 km SRH, 0-1/0-6 km bulk shear, and the
/// STP/SCP/EHI composites. Returns one full-grid plane per slug (16 fields),
/// or empty on a degenerate grid (< 5 levels, zero cells, shape mismatch).
///
/// `progress` receives one line per kernel stage — on a CONUS-II grid each
/// parcel-lift pass is legitimately tens of seconds, and the dock shows the
/// latest line while the import runs.
pub(crate) fn compute(
    inputs: &SevereInputs<'_>,
    include_kinematics: bool,
    progress: &mut dyn FnMut(String),
) -> Vec<SevereField> {
    let (nx, ny, nz) = (inputs.nx, inputs.ny, inputs.nz);
    let Some(cells) = nx.checked_mul(ny) else {
        return Vec::new();
    };
    if cells == 0 || nz < 5 || !inputs.shapes_ok(cells) {
        return Vec::new();
    }
    let started = std::time::Instant::now();

    // Private rayon pool: the met kernels parallelize over columns with the
    // GLOBAL pool, whose workers run at normal priority. A parcel lift per
    // column over ~2M columns is exactly the all-core memory-bandwidth load
    // the import-priority rule exists for, so run every kernel inside a pool
    // whose workers drop themselves to below-normal priority first. If the
    // pool can't be built, fall back to the global pool rather than skip.
    let pool = rustwx_render::threads::pool_builder()
        .thread_name(|index| format!("postproc-severe-{index}"))
        .start_handler(|_| crate::wrf_process::lower_import_thread_priority())
        .build()
        .ok();

    let mut stage = |what: &str| {
        progress(format!("severe suite [{:.0?}]: {what}", started.elapsed()));
    };

    // Thermodynamics: one parcel-lift pass per parcel type. LCL/LFC/EL come from
    // the "sb" pass, matching the heavy path's `lcl`/`lfc`/`el` default parcel;
    // the EL is that of the layer the CAPE, CIN and LFC come from.
    stage("surface-based CAPE/CIN/LCL/LFC/EL");
    let (sbcape, sbcin, lcl, lfc, el) = in_pool(&pool, || {
        met::compute_cape_cin_el(
            inputs.pressure_pa,
            inputs.temperature_c,
            inputs.qvapor,
            inputs.height_agl_m,
            inputs.psfc_pa,
            inputs.t2_k,
            inputs.q2_kgkg,
            inputs.nx,
            inputs.ny,
            inputs.nz,
            "sb",
        )
    });
    stage("mixed-layer CAPE/CIN");
    let (mlcape, mlcin, _, ml_lfc) = in_pool(&pool, || cape_cin(inputs, "ml"));
    stage("most-unstable CAPE/CIN");
    let (mucape, mucin, _, mu_lfc) = in_pool(&pool, || cape_cin(inputs, "mu"));
    // CIN is the work needed to lift the parcel to its LFC: missing where the parcel has none.
    let missing_without_lfc = |values: Vec<f64>, lfc: &[f64]| -> Vec<f64> {
        values.into_iter().zip(lfc).map(|(v, &l)| if l.is_nan() { f64::NAN } else { v }).collect()
    };
    let sbcin = missing_without_lfc(sbcin, &lfc);
    let mlcin = missing_without_lfc(mlcin, &ml_lfc);
    let mucin = missing_without_lfc(mucin, &mu_lfc);
    // The EL is missing where the parcel has no LFC, as CIN is.
    let el = missing_without_lfc(el, &lfc);

    if !include_kinematics {
        stage("wind rotation unavailable; omitting kinematic/composite products");
        return [
            ("approx_sbcape", "J/kg", sbcape),
            ("approx_sbcin", "J/kg", sbcin),
            ("approx_mlcape", "J/kg", mlcape),
            ("approx_mlcin", "J/kg", mlcin),
            ("approx_mucape", "J/kg", mucape),
            ("approx_mucin", "J/kg", mucin),
            ("approx_lcl", "m", lcl),
            ("approx_lfc", "m", lfc),
            ("approx_el", "m", el),
        ]
        .into_iter()
        .map(|(name, units, values)| SevereField {
            name,
            units,
            values: clean_plane(values),
        })
        .collect();
    }

    // Kinematics use earth-relative winds. Scalar magnitudes are theoretically
    // invariant under a valid per-column rotation, but missing/malformed
    // rotation metadata is an unknown orientation and therefore does not earn
    // canonical kinematic output.
    stage("storm-relative helicity 0-1 km / 0-3 km");
    let (srh1, srh3) = in_pool(&pool, || srh_pair(inputs));
    stage("bulk shear 0-1 km / 0-6 km");
    let (shear1, shear6) = in_pool(&pool, || shear_pair(inputs));

    // Composites from the 2-D ingredients (cheap, no pool needed).
    // stp: fixed-layer SBCAPE/LCL/SRH1/BWD6. scp: MUCAPE with 0-3 km SRH +
    // 0-6 km shear standing in for effective SRH/EBWD (approximation, see
    // module docs). ehi: SBCAPE x 0-1 km SRH (heavy-path default depth).
    stage("composites STP/SCP/EHI");
    let stp = met::compute_stp(&sbcape, &lcl, &srh1, &shear6);
    let scp = met::compute_scp(&mucape, &srh3, &shear6);
    let ehi = met::compute_ehi(&sbcape, &srh1);

    stage("done");
    [
        ("approx_sbcape", "J/kg", sbcape),
        ("approx_sbcin", "J/kg", sbcin),
        ("approx_mlcape", "J/kg", mlcape),
        ("approx_mlcin", "J/kg", mlcin),
        ("approx_mucape", "J/kg", mucape),
        ("approx_mucin", "J/kg", mucin),
        ("approx_lcl", "m", lcl),
        ("approx_lfc", "m", lfc),
        ("approx_el", "m", el),
        ("approx_srh_0_1km", "m2/s2", srh1),
        ("approx_srh_0_3km", "m2/s2", srh3),
        ("approx_bulk_shear_0_1km", "m/s", shear1),
        ("approx_bulk_shear_0_6km", "m/s", shear6),
        ("approx_stp", "dimensionless", stp),
        ("approx_scp", "dimensionless", scp),
        ("approx_ehi_0_1km", "dimensionless", ehi),
    ]
    .into_iter()
    .map(|(name, units, values)| SevereField {
        name,
        units,
        values: clean_plane(values),
    })
    .collect()
}

/// Run a kernel inside the below-normal-priority pool when it exists, or on
/// the global pool as a fallback (the kernels parallelize internally either
/// way — this only chooses which workers they run on).
fn in_pool<R: Send>(pool: &Option<rayon::ThreadPool>, f: impl FnOnce() -> R + Send) -> R {
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// One `met::compute_cape_cin` pass over the grid for the given parcel type.
fn cape_cin(
    inputs: &SevereInputs<'_>,
    parcel_type: &str,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    met::compute_cape_cin(
        inputs.pressure_pa,
        inputs.temperature_c,
        inputs.qvapor,
        inputs.height_agl_m,
        inputs.psfc_pa,
        inputs.t2_k,
        inputs.q2_kgkg,
        inputs.nx,
        inputs.ny,
        inputs.nz,
        parcel_type,
    )
}

fn srh_pair(inputs: &SevereInputs<'_>) -> (Vec<f64>, Vec<f64>) {
    let srh1 = met::compute_srh_with_pressure(
        inputs.u_ms,
        inputs.v_ms,
        inputs.height_agl_m,
        inputs.pressure_hpa,
        inputs.nx,
        inputs.ny,
        inputs.nz,
        1000.0,
    );
    let srh3 = met::compute_srh_with_pressure(
        inputs.u_ms,
        inputs.v_ms,
        inputs.height_agl_m,
        inputs.pressure_hpa,
        inputs.nx,
        inputs.ny,
        inputs.nz,
        3000.0,
    );
    (srh1, srh3)
}

fn shear_pair(inputs: &SevereInputs<'_>) -> (Vec<f64>, Vec<f64>) {
    let shear1 = met::compute_shear(
        inputs.u_ms,
        inputs.v_ms,
        inputs.height_agl_m,
        inputs.nx,
        inputs.ny,
        inputs.nz,
        0.0,
        1000.0,
    );
    let shear6 = met::compute_shear(
        inputs.u_ms,
        inputs.v_ms,
        inputs.height_agl_m,
        inputs.nx,
        inputs.ny,
        inputs.nz,
        0.0,
        6000.0,
    );
    (shear1, shear6)
}

/// Narrow a kernel plane to the store's f32 with the same sentinel handling
/// as the heavy path's `wrf_process::clean_values` (non-finite, |v| >= 1e30,
/// and <= -9998 fill values all become NaN).
fn clean_plane(values: Vec<f64>) -> Vec<f32> {
    values
        .into_iter()
        .map(|value| {
            if !value.is_finite() || value.abs() >= 1.0e30 || value <= -9998.0 {
                f32::NAN
            } else {
                value as f32
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Replicate one hand-built sounding across a small grid, level-major,
    /// returning every slice `compute` needs. Column entries are
    /// (p_hpa, h_agl_m, t_c, td_c, u_ms, v_ms), surface first.
    struct ColumnGrid {
        nx: usize,
        ny: usize,
        nz: usize,
        p_pa: Vec<f64>,
        p_hpa: Vec<f64>,
        t_c: Vec<f64>,
        qv: Vec<f64>,
        h_agl: Vec<f64>,
        u: Vec<f64>,
        v: Vec<f64>,
        psfc: Vec<f64>,
        t2: Vec<f64>,
        q2: Vec<f64>,
    }

    /// Mixing ratio (kg/kg) from dewpoint (C) and pressure (hPa) — inverse of
    /// `met::dewpoint_from_q`, so the kernels see the intended dewpoints.
    fn q_from_dewpoint(td_c: f64, p_hpa: f64) -> f64 {
        let e = 6.112 * ((17.67 * td_c) / (243.5 + td_c)).exp();
        0.622 * e / (p_hpa - e)
    }

    fn grid_from_column(
        nx: usize,
        ny: usize,
        column: &[(f64, f64, f64, f64, f64, f64)],
    ) -> ColumnGrid {
        let cells = nx * ny;
        let nz = column.len();
        let mut grid = ColumnGrid {
            nx,
            ny,
            nz,
            p_pa: vec![0.0; nz * cells],
            p_hpa: vec![0.0; nz * cells],
            t_c: vec![0.0; nz * cells],
            qv: vec![0.0; nz * cells],
            h_agl: vec![0.0; nz * cells],
            u: vec![0.0; nz * cells],
            v: vec![0.0; nz * cells],
            psfc: vec![0.0; cells],
            t2: vec![0.0; cells],
            q2: vec![0.0; cells],
        };
        for (k, &(p_hpa, h, t_c, td_c, u, v)) in column.iter().enumerate() {
            let q = q_from_dewpoint(td_c, p_hpa);
            for cell in 0..cells {
                let idx = k * cells + cell;
                grid.p_pa[idx] = p_hpa * 100.0;
                grid.p_hpa[idx] = p_hpa;
                grid.t_c[idx] = t_c;
                grid.qv[idx] = q;
                grid.h_agl[idx] = h;
                grid.u[idx] = u;
                grid.v[idx] = v;
            }
        }
        let (p0, _, t0, td0, _, _) = column[0];
        for cell in 0..cells {
            grid.psfc[cell] = p0 * 100.0;
            grid.t2[cell] = t0 + 273.15;
            grid.q2[cell] = q_from_dewpoint(td0, p0);
        }
        grid
    }

    fn inputs(grid: &ColumnGrid) -> SevereInputs<'_> {
        SevereInputs {
            nx: grid.nx,
            ny: grid.ny,
            nz: grid.nz,
            pressure_pa: &grid.p_pa,
            pressure_hpa: &grid.p_hpa,
            temperature_c: &grid.t_c,
            qvapor: &grid.qv,
            height_agl_m: &grid.h_agl,
            u_ms: &grid.u,
            v_ms: &grid.v,
            psfc_pa: &grid.psfc,
            t2_k: &grid.t2,
            q2_kgkg: &grid.q2,
        }
    }

    fn field<'a>(fields: &'a [SevereField], slug: &str) -> &'a SevereField {
        fields
            .iter()
            .find(|field| field.name == slug)
            .unwrap_or_else(|| panic!("missing field {slug}"))
    }

    fn first_finite(fields: &[SevereField], slug: &str) -> f32 {
        field(fields, slug)
            .values
            .iter()
            .copied()
            .find(|value| value.is_finite())
            .unwrap_or_else(|| panic!("field {slug} entirely NaN"))
    }

    /// A classic unstable, veering, strongly-sheared supercell sounding must
    /// yield positive CAPE (SB and MU), negative-or-zero CIN, positive
    /// right-mover SRH, deep-layer shear, an EL above the LCL, and finite
    /// positive composites — proving the full column -> wrf-core met kernel
    /// -> slug chain end to end.
    #[test]
    fn supercell_column_produces_positive_severe_suite() {
        // (p hPa, h m AGL, T C, Td C, u m/s, v m/s), surface first. Winds
        // veer surface -> 6 km with ~35 m/s of deep shear. The isothermal
        // stratosphere above 200 hPa gives the parcel's buoyant layer a real
        // top (its EL) below the top of the column.
        let column = [
            (1000.0, 0.0, 30.0, 23.0, -2.0, 2.0),
            (925.0, 700.0, 24.0, 20.0, 0.0, 8.0),
            (850.0, 1400.0, 20.0, 17.0, 4.0, 14.0),
            (700.0, 3100.0, 9.0, 4.0, 12.0, 18.0),
            (500.0, 5800.0, -8.0, -18.0, 24.0, 14.0),
            (400.0, 7500.0, -20.0, -32.0, 30.0, 8.0),
            (300.0, 9600.0, -38.0, -50.0, 34.0, 2.0),
            (250.0, 10800.0, -48.0, -62.0, 36.0, 0.0),
            (200.0, 12300.0, -55.0, -70.0, 34.0, -4.0),
            (150.0, 14100.0, -58.0, -78.0, 30.0, -6.0),
            (100.0, 16500.0, -58.0, -82.0, 26.0, -8.0),
        ];
        let grid = grid_from_column(3, 3, &column);
        let fields = compute(&inputs(&grid), true, &mut |_| {});
        assert_eq!(fields.len(), 16, "one plane per emitted slug");
        for field in &fields {
            assert_eq!(
                field.values.len(),
                9,
                "{}: plane must cover the full grid",
                field.name
            );
        }

        let sbcape = first_finite(&fields, "approx_sbcape");
        assert!(sbcape > 500.0, "unstable column: SBCAPE {sbcape}");
        let mucape = first_finite(&fields, "approx_mucape");
        assert!(mucape > 500.0, "unstable column: MUCAPE {mucape}");
        let sbcin = first_finite(&fields, "approx_sbcin");
        assert!(sbcin <= 0.0, "CIN must be <= 0, got {sbcin}");
        let mlcin = first_finite(&fields, "approx_mlcin");
        assert!(mlcin <= 0.0, "ML CIN must be <= 0, got {mlcin}");

        let lcl = first_finite(&fields, "approx_lcl");
        assert!(
            (100.0..4000.0).contains(&lcl),
            "warm moist surface: LCL {lcl} m"
        );
        let el = first_finite(&fields, "approx_el");
        assert!(el > lcl, "EL {el} m must sit above the LCL {lcl} m");

        let srh1 = first_finite(&fields, "approx_srh_0_1km");
        assert!(srh1 > 0.0, "veering low-level winds: 0-1 km SRH {srh1}");
        let srh3 = first_finite(&fields, "approx_srh_0_3km");
        assert!(srh3 > srh1, "0-3 km SRH {srh3} should exceed 0-1 km {srh1}");
        let shear6 = first_finite(&fields, "approx_bulk_shear_0_6km");
        assert!(shear6 > 15.0, "deep shear {shear6} m/s");
        let shear1 = first_finite(&fields, "approx_bulk_shear_0_1km");
        assert!(
            shear1 > 0.0 && shear1 < shear6,
            "0-1 km shear {shear1} vs 0-6 km {shear6}"
        );

        for slug in ["approx_stp", "approx_scp", "approx_ehi_0_1km"] {
            let value = first_finite(&fields, slug);
            assert!(
                value > 0.0,
                "significant-severe environment: {slug} {value}"
            );
        }
    }

    /// A bone-dry stable column must produce zero CAPE/CIN (the kernel's
    /// no-instability convention) and zero composites — no spurious severe
    /// signal over stable air.
    #[test]
    fn stable_column_produces_zero_cape_and_composites() {
        // Isothermal-ish, very dry, calm: nothing to lift.
        let column = [
            (1000.0, 0.0, 5.0, -25.0, 1.0, 1.0),
            (925.0, 700.0, 6.0, -26.0, 1.0, 1.0),
            (850.0, 1400.0, 7.0, -28.0, 2.0, 1.0),
            (700.0, 3100.0, 4.0, -32.0, 2.0, 2.0),
            (500.0, 5800.0, -10.0, -40.0, 3.0, 2.0),
            (300.0, 9600.0, -40.0, -60.0, 4.0, 2.0),
        ];
        let grid = grid_from_column(2, 2, &column);
        let fields = compute(&inputs(&grid), true, &mut |_| {});
        assert_eq!(fields.len(), 16);
        for slug in [
            "approx_sbcape",
            "approx_mlcape",
            "approx_mucape",
            "approx_stp",
            "approx_scp",
            "approx_ehi_0_1km",
        ] {
            let value = first_finite(&fields, slug);
            assert_eq!(value, 0.0, "{slug} must be zero for a stable column");
        }
        // No LFC: the EL is missing, as CIN is (it was 0 m).
        for slug in ["approx_el", "approx_lfc", "approx_sbcin"] {
            assert!(field(&fields, slug).values.iter().all(|v| v.is_nan()), "{slug} must be missing without an LFC");
        }
    }

    /// The EL is the dominant buoyant layer's, the layer the CAPE, CIN and LFC come from. A shallow cloud under a warm,
    /// dry layer, with a thin buoyant layer near 300 hPa: the shallow layer holds the most positive area, so the EL is
    /// its top (about 1.6 km), not the thin layer's top near 10 km that the EL map used to show.
    #[test]
    fn the_el_is_the_dominant_layers_not_the_topmost() {
        let p: [f64; 20] = [1010.0, 1000.0, 975.0, 950.0, 925.0, 900.0, 875.0, 850.0, 825.0, 800.0, 750.0, 700.0, 650.0, 600.0, 550.0, 500.0, 400.0, 300.0, 200.0, 100.0];
        let t: [f64; 20] = [26.0, 25.2, 23.4, 21.8, 20.2, 18.6, 17.0, 15.4, 20.0, 21.0, 19.0, 16.0, 13.0, 9.5, 5.5, 1.0, -8.0, -28.0, -42.0, -58.0];
        let td: [f64; 20] = [24.0, 23.5, 22.5, 21.3, 19.9, 18.4, 16.8, 15.2, 0.0, -5.0, -10.0, -14.0, -18.0, -22.0, -26.0, -30.0, -40.0, -50.0, -70.0, -85.0];
        let column: Vec<(f64, f64, f64, f64, f64, f64)> = (0..p.len())
            .map(|k| (p[k], 8400.0 * (p[0] / p[k]).ln(), t[k], td[k], 0.0, 5.0 + k as f64))
            .collect();
        let grid = grid_from_column(2, 2, &column);
        let fields = compute(&inputs(&grid), true, &mut |_| {});
        let lfc = first_finite(&fields, "approx_lfc");
        let el = first_finite(&fields, "approx_el");
        let cin = first_finite(&fields, "approx_sbcin");
        eprintln!("LFC {lfc:.0} m, EL {el:.0} m, CIN {cin:.1} J/kg");
        assert!(lfc < 1000.0, "the shallow layer's LFC, got {lfc} m");
        assert!(el > lfc && el < 3000.0, "the shallow layer's EL, got {el} m (LFC {lfc} m)");
    }

    #[test]
    fn missing_wind_rotation_emits_thermodynamics_only() {
        let column = [
            (1000.0, 0.0, 30.0, 23.0, -2.0, 2.0),
            (925.0, 700.0, 24.0, 20.0, 0.0, 8.0),
            (850.0, 1400.0, 20.0, 17.0, 4.0, 14.0),
            (700.0, 3100.0, 9.0, 4.0, 12.0, 18.0),
            (500.0, 5800.0, -8.0, -18.0, 24.0, 14.0),
            (300.0, 9600.0, -38.0, -50.0, 34.0, 2.0),
        ];
        let grid = grid_from_column(2, 2, &column);
        let fields = compute(&inputs(&grid), false, &mut |_| {});
        assert_eq!(fields.len(), 9);
        assert!(fields.iter().all(|field| !matches!(
            field.name,
            "approx_srh_0_1km"
                | "approx_srh_0_3km"
                | "approx_bulk_shear_0_1km"
                | "approx_bulk_shear_0_6km"
                | "approx_stp"
                | "approx_scp"
                | "approx_ehi_0_1km"
        )));
    }

    /// Degenerate inputs (too few levels) yield no fields rather than
    /// panicking or emitting garbage planes.
    #[test]
    fn thin_grid_yields_no_fields() {
        let column = [
            (1000.0, 0.0, 20.0, 15.0, 0.0, 0.0),
            (850.0, 1400.0, 12.0, 8.0, 0.0, 0.0),
        ];
        let grid = grid_from_column(2, 2, &column);
        assert!(compute(&inputs(&grid), true, &mut |_| {}).is_empty());
    }

    /// Every emitted slug must carry the approximation namespace, while its
    /// suffix names a real raw-wrfout diagnostic family. This prevents an
    /// approximate result from masquerading as the authoritative product.
    #[test]
    fn emitted_slugs_are_namespaced_raw_diagnostic_families() {
        let column = [
            (1000.0, 0.0, 30.0, 23.0, -2.0, 2.0),
            (925.0, 700.0, 24.0, 20.0, 0.0, 8.0),
            (850.0, 1400.0, 20.0, 17.0, 4.0, 14.0),
            (700.0, 3100.0, 9.0, 4.0, 12.0, 18.0),
            (500.0, 5800.0, -8.0, -18.0, 24.0, 14.0),
            (300.0, 9600.0, -38.0, -50.0, 34.0, 2.0),
        ];
        let grid = grid_from_column(2, 2, &column);
        let fields = compute(&inputs(&grid), true, &mut |_| {});
        assert_eq!(fields.len(), 16);
        for field in &fields {
            let base = field
                .name
                .strip_prefix("approx_")
                .unwrap_or_else(|| panic!("{}: missing approximation prefix", field.name));
            assert_eq!(
                crate::wrf_process::wrf_product_slug(base),
                Some(base),
                "{}: suffix is not a raw-wrfout diagnostic family",
                field.name
            );
        }
    }
}
