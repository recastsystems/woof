use super::*;

/// Assert two f64 slices are bit-identical, NaN-aware.
fn assert_bits_eq(label: &str, left: &[f64], right: &[f64]) {
    assert_eq!(left.len(), right.len(), "{label}: length mismatch");
    for (i, (l, r)) in left.iter().zip(right.iter()).enumerate() {
        assert_eq!(
            l.to_bits(),
            r.to_bits(),
            "{label}[{i}]: left={l} right={r} differ in bit representation"
        );
    }
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1.0e-9,
        "expected {expected}, got {actual}"
    );
}

fn assert_vec_close(left: &[f64], right: &[f64]) {
    assert_eq!(left.len(), right.len(), "vector lengths differed");
    for (lhs, rhs) in left.iter().zip(right.iter()) {
        assert_close(*lhs, *rhs);
    }
}

#[test]
fn fixed_stp_matches_operational_lcl_and_shear_gates() {
    assert_close(stp_fixed(1500.0, 500.0, 150.0, 20.0, -20.0).unwrap(), 1.0);
    assert_close(stp_fixed(1500.0, 1000.0, 150.0, 12.0, -20.0).unwrap(), 0.0);
    assert_close(stp_fixed(1500.0, 1000.0, 150.0, 40.0, -20.0).unwrap(), 1.5);
}

#[test]
fn effective_stp_applies_cin_and_ebwd_limits() {
    assert_close(effective_stp_value(1500.0, -50.0, 1000.0, 150.0, 10.0), 0.0);
    assert_close(effective_stp_value(1500.0, -50.0, 1000.0, 150.0, 20.0), 1.0);
    assert_close(
        effective_stp_value(1500.0, -250.0, 1000.0, 150.0, 20.0),
        0.0,
    );
    assert_close(effective_stp_value(1500.0, -50.0, 1000.0, 150.0, 40.0), 1.5);
}

#[test]
fn effective_scp_uses_ebwd_thresholds() {
    assert_close(scp_effective_value(3000.0, 150.0, 8.0), 0.0);
    assert_close(scp_effective_value(3000.0, 150.0, 20.0), 9.0);
    assert_close(scp_effective_value(3000.0, 150.0, 30.0), 9.0);
}

#[test]
fn tornadic_beta_matches_wrf_rust_formula_cases() {
    let outputs = compute_tornadic_beta(TornadicBetaInputs {
        grid: GridShape::new(3, 1).unwrap(),
        srh_1km_m2s2: &[200.0, 160.0, 200.0],
        mlcape_jkg: &[1000.0, 1600.0, 1000.0],
        mlcape_03km_jkg: &[100.0, 50.0, 100.0],
        shear_6km_ms: &[20.0, 20.0, 10.0],
        ml_lcl_m: &[1000.0, 1000.0, 1000.0],
        mlcin_jkg: &[-50.0, -50.0, -50.0],
        sbcin_jkg: &[-50.0, -50.0, -50.0],
    })
    .unwrap();

    assert_vec_close(&outputs.tehi, &[0.625, 1.6, 0.0]);

    let outputs = compute_tornadic_beta(TornadicBetaInputs {
        grid: GridShape::new(3, 1).unwrap(),
        srh_1km_m2s2: &[100.0, 100.0, -100.0],
        mlcape_jkg: &[2500.0, 1500.0, 2500.0],
        mlcape_03km_jkg: &[100.0, 200.0, 100.0],
        shear_6km_ms: &[20.0, 35.0, 20.0],
        ml_lcl_m: &[1000.0, 1000.0, 1000.0],
        mlcin_jkg: &[-50.0, -50.0, -50.0],
        sbcin_jkg: &[-50.0, -50.0, -50.0],
    })
    .unwrap();

    assert_vec_close(&outputs.tts, &[1.9230769230769231, 3.4615384615384617, 0.0]);
}

#[test]
fn vtp_mod_matches_wrf_rust_formula_cases() {
    let vtp = compute_vtp_mod(VtpModInputs {
        grid: GridShape::new(5, 1).unwrap(),
        mlcape_jkg: &[1700.0, 1700.0, 1700.0, 1700.0, 1700.0],
        effective_srh_m2s2: &[250.0, 250.0, 250.0, 250.0, 250.0],
        effective_bulk_wind_difference_ms: &[30.0, 20.0, 45.0, 30.0, 30.0],
        ml_lcl_m: &[1000.0, 1000.0, 1000.0, 1750.0, 1000.0],
        mlcin_jkg: &[-100.0, -50.0, -50.0, -50.0, -200.0],
        mlcape_03km_jkg: &[50.0, 50.0, 50.0, 50.0, 50.0],
        lapse_rate_700_500_cpkm: &[6.5, 6.5, 6.5, 6.5, 6.5],
    })
    .unwrap();

    assert_vec_close(&vtp, &[2.0 / 3.0, 0.0, 1.5, 0.0, 0.0]);
}

#[test]
fn effective_severe_bundle_matches_component_formulas() {
    let outputs = compute_effective_severe(EffectiveSevereInputs {
        grid: GridShape::new(4, 1).unwrap(),
        mlcape_jkg: &[1500.0, 1500.0, 1500.0, 1500.0],
        mlcin_jkg: &[-50.0, -50.0, -250.0, -50.0],
        ml_lcl_m: &[1000.0, 1000.0, 1000.0, 1000.0],
        mucape_jkg: &[3000.0, 3000.0, 3000.0, 3000.0],
        effective_srh_m2s2: &[150.0, 150.0, 150.0, 150.0],
        effective_bulk_wind_difference_ms: &[8.0, 20.0, 20.0, 40.0],
    })
    .unwrap();

    assert_eq!(outputs.stp_effective, vec![0.0, 1.0, 0.0, 1.5]);
    assert_eq!(outputs.scp_effective, vec![0.0, 9.0, 9.0, 9.0]);
}

#[test]
fn scp_ehi_bundle_matches_component_formulas() {
    let outputs = compute_scp_ehi(ScpEhiInputs {
        grid: GridShape::new(3, 1).unwrap(),
        scp_cape_jkg: &[3000.0, 3000.0, 3000.0],
        scp_srh_m2s2: &[150.0, 150.0, 150.0],
        scp_bulk_wind_difference_ms: &[8.0, 20.0, 30.0],
        ehi_cape_jkg: &[2000.0, 1600.0, 800.0],
        ehi_srh_m2s2: &[200.0, 100.0, 50.0],
    })
    .unwrap();

    assert_eq!(outputs.scp, vec![0.0, 9.0, 9.0]);
    assert_eq!(outputs.ehi, vec![2.5, 1.0, 0.25]);
}

#[test]
fn ship_matches_local_proxy_formula_and_low_cape_scaling() {
    assert_close(ship_value(2000.0, 20.0, -15.0, 7.0, 10.0), 1.0);
    assert_close(
        ship_value(1000.0, 20.0, -15.0, 7.0, 10.0),
        0.38461538461538464,
    );
    assert_close(ship_value(2000.0, 20.0, 5.0, 7.0, 10.0), 0.0);
}

#[test]
fn bri_uses_brn_shear_and_zeroes_degenerate_denominator() {
    assert_close(bri_value(2000.0, 20.0), 10.0);
    assert_close(bri_value(500.0, 30.0), 1.1111111111111112);
    assert_close(bri_value(1000.0, 0.1), 0.0);
}

#[test]
fn supported_severe_fields_reuse_fixed_and_proxy_component_math() {
    let grid = GridShape::new(1, 1).unwrap();
    let volume = EcapeVolumeInputs {
        pressure_pa: &[95_000.0, 90_000.0, 85_000.0, 70_000.0, 50_000.0, 30_000.0],
        temperature_c: &[26.0, 22.0, 18.0, 8.0, -10.0, -38.0],
        qvapor_kgkg: &[0.016, 0.013, 0.010, 0.005, 0.0015, 0.0003],
        height_agl_m: &[150.0, 800.0, 1500.0, 3000.0, 5600.0, 9200.0],
        u_ms: &[6.0, 9.0, 12.0, 18.0, 26.0, 33.0],
        v_ms: &[2.0, 5.0, 8.0, 13.0, 20.0, 28.0],
        nz: 6,
    };
    let surface = SurfaceInputs {
        psfc_pa: &[100_000.0],
        t2_k: &[303.15],
        q2_kgkg: &[0.018],
        u10_ms: &[5.0],
        v10_ms: &[1.5],
    };

    let supported = compute_supported_severe_fields(grid, volume, surface).unwrap();
    let sb = compute_cape_cin(grid, volume, surface, "sb", None).unwrap();
    let ml = compute_cape_cin(grid, volume, surface, "ml", None).unwrap();
    let ml_03km = compute_cape_cin(grid, volume, surface, "ml", Some(3000.0)).unwrap();
    let mu = compute_cape_cin(grid, volume, surface, "mu", None).unwrap();
    let wind = WindGridInputs {
        shape: VolumeShape::new(grid, volume.nz).unwrap(),
        u_3d_ms: volume.u_ms,
        v_3d_ms: volume.v_ms,
        height_agl_3d_m: volume.height_agl_m,
    };
    let srh_01km = compute_srh(wind, 1000.0).unwrap();
    let srh_03km = compute_srh(wind, 3000.0).unwrap();
    let shear_06km = compute_shear(wind, 0.0, 6000.0).unwrap();
    let stp_fixed = compute_stp_fixed(FixedStpInputs {
        grid,
        sbcape_jkg: &sb.cape_jkg,
        sbcin_jkg: &sb.cin_jkg,
        lcl_m: &sb.lcl_m,
        srh_1km_m2s2: &srh_01km,
        shear_6km_ms: &shear_06km,
    })
    .unwrap();
    let proxy = compute_scp_ehi(ScpEhiInputs {
        grid,
        scp_cape_jkg: &mu.cape_jkg,
        scp_srh_m2s2: &srh_03km,
        scp_bulk_wind_difference_ms: &shear_06km,
        ehi_cape_jkg: &sb.cape_jkg,
        ehi_srh_m2s2: &srh_01km,
    })
    .unwrap();
    let beta = compute_tornadic_beta(TornadicBetaInputs {
        grid,
        srh_1km_m2s2: &srh_01km,
        mlcape_jkg: &ml.cape_jkg,
        mlcape_03km_jkg: &ml_03km.cape_jkg,
        shear_6km_ms: &shear_06km,
        ml_lcl_m: &ml.lcl_m,
        mlcin_jkg: &ml.cin_jkg,
        sbcin_jkg: &sb.cin_jkg,
    })
    .unwrap();
    let effective_layer = compute_effective_layer_diagnostics(grid, volume, surface, None).unwrap();
    let lapse_rate_700_500 = lapse_rate_700_500_for_supported(grid, volume).unwrap();
    let vtp_mod = compute_vtp_mod(VtpModInputs {
        grid,
        mlcape_jkg: &ml.cape_jkg,
        effective_srh_m2s2: &effective_layer.effective_srh_m2s2,
        effective_bulk_wind_difference_ms: &effective_layer.effective_bulk_wind_difference_ms,
        ml_lcl_m: &ml.lcl_m,
        mlcin_jkg: &ml.cin_jkg,
        mlcape_03km_jkg: &ml_03km.cape_jkg,
        lapse_rate_700_500_cpkm: &lapse_rate_700_500,
    })
    .unwrap();

    assert_eq!(supported.sbcape_jkg, sb.cape_jkg);
    assert_eq!(supported.mlcin_jkg, ml.cin_jkg);
    assert_eq!(supported.mucape_jkg, mu.cape_jkg);
    assert_eq!(supported.srh_01km_m2s2, srh_01km);
    assert_eq!(supported.srh_03km_m2s2, srh_03km);
    assert_eq!(supported.shear_06km_ms, shear_06km);
    assert_eq!(supported.stp_fixed, stp_fixed);
    assert_eq!(supported.scp_mu_03km_06km_proxy, proxy.scp);
    assert_eq!(supported.ehi_sb_01km_proxy, proxy.ehi);
    assert_eq!(supported.tehi, beta.tehi);
    assert_eq!(supported.tts, beta.tts);
    assert_eq!(supported.vtp_mod, vtp_mod);
}

#[test]
fn cape_cin_levels_match_broadcast_pressure_path() {
    let grid = GridShape::new(2, 1).unwrap();
    let pressure_levels_pa = [95_000.0, 85_000.0, 70_000.0, 50_000.0];
    let volume_levels = EcapeVolumeInputs {
        pressure_pa: &pressure_levels_pa,
        temperature_c: &[26.0, 24.0, 18.0, 16.0, 8.0, 6.0, -10.0, -12.0],
        qvapor_kgkg: &[0.016, 0.015, 0.010, 0.009, 0.004, 0.0038, 0.0012, 0.0011],
        height_agl_m: &[150.0, 200.0, 1400.0, 1500.0, 3000.0, 3200.0, 5600.0, 5800.0],
        u_ms: &[6.0, 8.0, 12.0, 14.0, 20.0, 22.0, 28.0, 30.0],
        v_ms: &[2.0, 3.0, 8.0, 9.0, 13.0, 14.0, 20.0, 21.0],
        nz: 4,
    };
    let pressure_broadcast = [
        95_000.0, 95_000.0, 85_000.0, 85_000.0, 70_000.0, 70_000.0, 50_000.0, 50_000.0,
    ];
    let volume_broadcast = EcapeVolumeInputs {
        pressure_pa: &pressure_broadcast,
        ..volume_levels
    };
    let surface = SurfaceInputs {
        psfc_pa: &[100_000.0, 99_500.0],
        t2_k: &[303.15, 301.15],
        q2_kgkg: &[0.018, 0.017],
        u10_ms: &[5.0, 6.0],
        v10_ms: &[1.5, 2.0],
    };

    let levels = compute_cape_cin(grid, volume_levels, surface, "sb", None).unwrap();
    let broadcast = compute_cape_cin(grid, volume_broadcast, surface, "sb", None).unwrap();

    assert_vec_close(&levels.cape_jkg, &broadcast.cape_jkg);
    assert_vec_close(&levels.cin_jkg, &broadcast.cin_jkg);
    assert_vec_close(&levels.lcl_m, &broadcast.lcl_m);
    assert_vec_close(&levels.lfc_m, &broadcast.lfc_m);
}

#[test]
fn supported_severe_fields_levels_match_broadcast_pressure_path() {
    let grid = GridShape::new(2, 1).unwrap();
    let pressure_levels_pa = [95_000.0, 85_000.0, 70_000.0, 50_000.0];
    let volume_levels = EcapeVolumeInputs {
        pressure_pa: &pressure_levels_pa,
        temperature_c: &[26.0, 24.0, 18.0, 16.0, 8.0, 6.0, -10.0, -12.0],
        qvapor_kgkg: &[0.016, 0.015, 0.010, 0.009, 0.004, 0.0038, 0.0012, 0.0011],
        height_agl_m: &[150.0, 200.0, 1400.0, 1500.0, 3000.0, 3200.0, 5600.0, 5800.0],
        u_ms: &[6.0, 8.0, 12.0, 14.0, 20.0, 22.0, 28.0, 30.0],
        v_ms: &[2.0, 3.0, 8.0, 9.0, 13.0, 14.0, 20.0, 21.0],
        nz: 4,
    };
    let pressure_broadcast = [
        95_000.0, 95_000.0, 85_000.0, 85_000.0, 70_000.0, 70_000.0, 50_000.0, 50_000.0,
    ];
    let volume_broadcast = EcapeVolumeInputs {
        pressure_pa: &pressure_broadcast,
        ..volume_levels
    };
    let surface = SurfaceInputs {
        psfc_pa: &[100_000.0, 99_500.0],
        t2_k: &[303.15, 301.15],
        q2_kgkg: &[0.018, 0.017],
        u10_ms: &[5.0, 6.0],
        v10_ms: &[1.5, 2.0],
    };

    let levels = compute_supported_severe_fields(grid, volume_levels, surface).unwrap();
    let broadcast = compute_supported_severe_fields(grid, volume_broadcast, surface).unwrap();

    assert_vec_close(&levels.sbcape_jkg, &broadcast.sbcape_jkg);
    assert_vec_close(&levels.mlcin_jkg, &broadcast.mlcin_jkg);
    assert_vec_close(&levels.mucape_jkg, &broadcast.mucape_jkg);
    assert_vec_close(&levels.srh_01km_m2s2, &broadcast.srh_01km_m2s2);
    assert_vec_close(&levels.srh_03km_m2s2, &broadcast.srh_03km_m2s2);
    assert_vec_close(&levels.shear_06km_ms, &broadcast.shear_06km_ms);
    assert_vec_close(&levels.stp_fixed, &broadcast.stp_fixed);
    assert_vec_close(
        &levels.scp_mu_03km_06km_proxy,
        &broadcast.scp_mu_03km_06km_proxy,
    );
    assert_vec_close(&levels.ehi_sb_01km_proxy, &broadcast.ehi_sb_01km_proxy);
    assert_vec_close(&levels.tehi, &broadcast.tehi);
    assert_vec_close(&levels.tts, &broadcast.tts);
    assert_vec_close(&levels.vtp_mod, &broadcast.vtp_mod);
}

#[test]
fn fused_wind_diagnostics_bundle_matches_individual_wrappers() {
    let grid = GridShape::new(1, 1).unwrap();
    let wind = WindGridInputs {
        shape: VolumeShape::new(grid, 3).unwrap(),
        u_3d_ms: &[0.0, 10.0, 20.0],
        v_3d_ms: &[0.0, 0.0, 0.0],
        height_agl_3d_m: &[0.0, 3000.0, 6000.0],
    };

    let fused = compute_wind_diagnostics_bundle(wind).unwrap();
    assert_eq!(fused.srh_01km_m2s2, compute_srh(wind, 1000.0).unwrap());
    assert_eq!(fused.srh_03km_m2s2, compute_srh(wind, 3000.0).unwrap());
    assert_eq!(
        fused.shear_06km_ms,
        compute_shear(wind, 0.0, 6000.0).unwrap()
    );
}

/// Verify that `compute_cape_cin_triplet` is bit-identical to three separate
/// `compute_cape_cin` calls for all 12 output planes (sb/ml/mu × cape/cin/lcl/lfc),
/// exercised on a 7×5 grid with 9 pressure levels in both descending and
/// ascending level orderings.  Also asserts that sb/ml/mu differ somewhere,
/// guarding against a degenerate all-equal test.
#[test]
fn cape_cin_triplet_bit_identical_to_single_parcel_paths() {
    // Grid: 7 columns × 5 rows = 35 columns.
    let grid = GridShape::new(7, 5).unwrap();
    let n2d = grid.len(); // 35
    let nz: usize = 9;

    // Pressure levels (Pa) in descending order (surface-to-top).
    // Chosen so that for some columns psfc > level[0] (below-ground levels).
    let pressure_levels_desc_pa: [f64; 9] = [
        97_500.0, 92_500.0, 87_500.0, 82_500.0, 75_000.0, 65_000.0, 50_000.0, 40_000.0, 30_000.0,
    ];

    // psfc spread ~955–1005 hPa so that some columns have below-ground levels.
    // psfc[ij] cycles across 35 columns spanning 955–1005 hPa.
    let psfc_pa: Vec<f64> = (0..n2d)
        .map(|ij| 95_500.0 + (ij as f64) * (50_000.0 / (n2d as f64 - 1.0)))
        .collect();

    // 2-metre fields: mild variation across columns.
    let t2_k: Vec<f64> = (0..n2d).map(|ij| 295.0 + (ij as f64) * 0.3).collect();
    let q2_kgkg: Vec<f64> = (0..n2d).map(|ij| 0.010 + (ij as f64) * 0.0003).collect();
    let u10_ms: Vec<f64> = vec![5.0; n2d];
    let v10_ms: Vec<f64> = vec![2.0; n2d];

    // 3-D fields, level-major layout: index = k * n2d + ij.
    // Temperature decreases with altitude; moisture falls off; height grows.
    let mut temperature_c = vec![0.0f64; nz * n2d];
    let mut qvapor_kgkg = vec![0.0f64; nz * n2d];
    let mut height_agl_m = vec![0.0f64; nz * n2d];
    let mut u_ms = vec![0.0f64; nz * n2d];
    let mut v_ms = vec![0.0f64; nz * n2d];

    // Approximate heights for the pressure levels using hypsometric spacing.
    let approx_heights_m: [f64; 9] = [
        250.0, 750.0, 1300.0, 1900.0, 2800.0, 4000.0, 5600.0, 7200.0, 9500.0,
    ];

    for k in 0..nz {
        for ij in 0..n2d {
            let idx = k * n2d + ij;
            let col_frac = ij as f64 / (n2d as f64 - 1.0);
            // Surface temperature varies 18–28 °C; lapse ~6 °C/km.
            let t_sfc = 18.0 + col_frac * 10.0;
            let lapse = 6.0e-3 + col_frac * 1.5e-3; // 6–7.5 °C/km
            temperature_c[idx] = t_sfc - lapse * approx_heights_m[k];
            // Moisture: surface mixing ratio 8–16 g/kg, halves at mid-levels.
            let q_sfc = 0.008 + col_frac * 0.008;
            qvapor_kgkg[idx] = q_sfc * (-approx_heights_m[k] / 4500.0).exp();
            height_agl_m[idx] = approx_heights_m[k];
            u_ms[idx] = 5.0 + (k as f64) * 2.5 + col_frac * 3.0;
            v_ms[idx] = 1.0 + (k as f64) * 1.5;
        }
    }

    let surface = SurfaceInputs {
        psfc_pa: &psfc_pa,
        t2_k: &t2_k,
        q2_kgkg: &q2_kgkg,
        u10_ms: &u10_ms,
        v10_ms: &v10_ms,
    };

    // --- Helper: run triplet + three individual calls and compare all 12 planes ---
    let check_ordering = |label: &str, pressure_pa: &[f64]| {
        let volume = EcapeVolumeInputs {
            pressure_pa,
            temperature_c: &temperature_c,
            qvapor_kgkg: &qvapor_kgkg,
            height_agl_m: &height_agl_m,
            u_ms: &u_ms,
            v_ms: &v_ms,
            nz,
        };

        let triplet = compute_cape_cin_triplet(grid, volume, surface, None).unwrap();
        let sb = compute_cape_cin(grid, volume, surface, "sb", None).unwrap();
        let ml = compute_cape_cin(grid, volume, surface, "ml", None).unwrap();
        let mu = compute_cape_cin(grid, volume, surface, "mu", None).unwrap();

        // SB planes
        assert_bits_eq(
            &format!("{label}/sb.cape"),
            &triplet.sb.cape_jkg,
            &sb.cape_jkg,
        );
        assert_bits_eq(&format!("{label}/sb.cin"), &triplet.sb.cin_jkg, &sb.cin_jkg);
        assert_bits_eq(&format!("{label}/sb.lcl"), &triplet.sb.lcl_m, &sb.lcl_m);
        assert_bits_eq(&format!("{label}/sb.lfc"), &triplet.sb.lfc_m, &sb.lfc_m);
        // ML planes
        assert_bits_eq(
            &format!("{label}/ml.cape"),
            &triplet.ml.cape_jkg,
            &ml.cape_jkg,
        );
        assert_bits_eq(&format!("{label}/ml.cin"), &triplet.ml.cin_jkg, &ml.cin_jkg);
        assert_bits_eq(&format!("{label}/ml.lcl"), &triplet.ml.lcl_m, &ml.lcl_m);
        assert_bits_eq(&format!("{label}/ml.lfc"), &triplet.ml.lfc_m, &ml.lfc_m);
        // MU planes
        assert_bits_eq(
            &format!("{label}/mu.cape"),
            &triplet.mu.cape_jkg,
            &mu.cape_jkg,
        );
        assert_bits_eq(&format!("{label}/mu.cin"), &triplet.mu.cin_jkg, &mu.cin_jkg);
        assert_bits_eq(&format!("{label}/mu.lcl"), &triplet.mu.lcl_m, &mu.lcl_m);
        assert_bits_eq(&format!("{label}/mu.lfc"), &triplet.mu.lfc_m, &mu.lfc_m);

        // Return triplet for the non-degeneracy check
        triplet
    };

    // Descending pressure (surface-first): the normal NWP layout.
    let triplet_desc = check_ordering("descending", &pressure_levels_desc_pa);

    // Ascending pressure (top-first): the reversed layout the code must handle.
    let mut pressure_levels_asc_pa = pressure_levels_desc_pa;
    pressure_levels_asc_pa.reverse();
    check_ordering("ascending", &pressure_levels_asc_pa);

    // Non-degeneracy: sb, ml, and mu CAPE must differ somewhere across the grid,
    // proving the test exercises distinct parcel computations.
    let sb_cape = &triplet_desc.sb.cape_jkg;
    let ml_cape = &triplet_desc.ml.cape_jkg;
    let mu_cape = &triplet_desc.mu.cape_jkg;

    let sb_differs_from_ml = sb_cape.iter().zip(ml_cape.iter()).any(|(s, m)| s != m);
    let sb_differs_from_mu = sb_cape.iter().zip(mu_cape.iter()).any(|(s, m)| s != m);
    assert!(
        sb_differs_from_ml,
        "sb and ml CAPE are identical everywhere — test may be degenerate"
    );
    assert!(
        sb_differs_from_mu,
        "sb and mu CAPE are identical everywhere — test may be degenerate"
    );
}

// --- known answers for the map calculations the mutation list named (20 Dec 2026 list, item 412) ---
// Each expected value below is worked by hand from the profile, not taken from the code under test:
// tools/battery/mutation_survivors.txt carried 38 survivors in interp_scalar_at_height, 24 in
// interp_at_pressure, 19 in lapse_rate_700_500_column, 17 in srh_segment and 13 in srh_between_heights.

#[test]
fn height_interpolation_known_answers() {
    let heights = [0.0, 100.0, 300.0, 600.0];
    let values = [10.0, 20.0, 40.0, 10.0];
    for (target, want) in [(0.0, 10.0), (50.0, 15.0), (100.0, 20.0), (200.0, 30.0), (450.0, 25.0), (600.0, 10.0)] {
        assert_close(interp_scalar_at_height(&heights, &values, target).unwrap(), want);
    }
    for target in [-1.0, 600.5, f64::NAN, f64::INFINITY] {
        assert!(interp_scalar_at_height(&heights, &values, target).is_none(), "{target}");
    }
    assert!(interp_scalar_at_height(&heights, &values[..3], 50.0).is_none());
    assert!(interp_scalar_at_height(&[], &[], 0.0).is_none());
    // Past a repeated height the interpolation runs from the upper of the two levels (5), not the lower (1).
    assert_close(interp_scalar_at_height(&[0.0, 100.0, 100.0, 200.0], &[0.0, 1.0, 5.0, 7.0], 150.0).unwrap(), 6.0);
    let (u, v) = interp_wind_at_height(&heights, &values, &[0.0, 2.0, 6.0, 0.0], 200.0).unwrap();
    assert_close(u, 30.0);
    assert_close(v, 4.0);
}

#[test]
fn pressure_interpolation_known_answers_both_orders() {
    let p = [1000.0, 850.0, 700.0, 500.0];
    let x = [0.0, 15.0, 30.0, 50.0];
    for (target, want) in [(1000.0, 0.0), (925.0, 7.5), (775.0, 22.5), (600.0, 40.0), (500.0, 50.0)] {
        assert_close(interp_at_pressure(&p, &x, target).unwrap(), want);
        let (rp, rx): (Vec<f64>, Vec<f64>) = (p.iter().rev().copied().collect(), x.iter().rev().copied().collect());
        assert_close(interp_at_pressure(&rp, &rx, target).unwrap(), want);
    }
    for target in [1000.5, 499.0] {
        assert!(interp_at_pressure(&p, &x, target).is_none(), "{target}");
    }
    assert!(interp_at_pressure(&p, &x[..3], 600.0).is_none());
}

/// A quarter circle of radius `r` turned in `n` equal steps from 0 to 3 km, storm motion at its centre.
fn quarter_circle_hodograph(r: f64, n: usize, veering: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let sign = if veering { -1.0 } else { 1.0 };
    let step = std::f64::consts::FRAC_PI_2 / n as f64;
    let heights = (0..=n).map(|k| 3000.0 * k as f64 / n as f64).collect();
    let u = (0..=n).map(|k| r * (sign * step * k as f64).cos()).collect();
    let v = (0..=n).map(|k| r * (sign * step * k as f64).sin()).collect();
    (heights, u, v)
}

#[test]
fn helicity_known_answers_on_a_circular_hodograph() {
    // Each segment between points a quarter-turn/n apart on a circle of radius r about the storm motion adds
    // r^2 sin(step) (twice the triangle it sweeps), positive when the wind veers with height.
    let (r, n) = (20.0, 12usize);
    let segment = r * r * (std::f64::consts::FRAC_PI_2 / n as f64).sin();
    let (h, u, v) = quarter_circle_hodograph(r, n, true);
    assert_close(srh_segment(u[0], v[0], u[1], v[1], 0.0, 0.0), segment);
    assert_close(srh_between_heights(&h, &u, &v, 0.0, 3000.0, 0.0, 0.0), n as f64 * segment);
    assert_close(srh_between_heights(&h, &u, &v, 0.0, 1000.0, 0.0, 0.0), 4.0 * segment);
    // Top halfway between the 1000 m and 1250 m levels: the last piece ends at the chord's midpoint, half a segment.
    assert_close(srh_between_heights(&h, &u, &v, 0.0, 1125.0, 0.0, 0.0), 4.5 * segment);
    // Bottom above the ground: the layer starts at the 500 m level.
    assert_close(srh_between_heights(&h, &u, &v, 500.0, 1500.0, 0.0, 0.0), 4.0 * segment);
    // Backing winds give the same magnitude with the other sign.
    let (h, u, v) = quarter_circle_hodograph(r, n, false);
    assert_close(srh_between_heights(&h, &u, &v, 0.0, 3000.0, 0.0, 0.0), -(n as f64) * segment);
    // A uniform wind has no helicity whatever the storm motion.
    let flat = vec![10.0; h.len()];
    assert_close(srh_between_heights(&h, &flat, &flat, 0.0, 3000.0, 3.0, -4.0), 0.0);
    // Storm motion moved off the centre: segment k adds (r1 x r0) about the new point, worked here directly.
    let (h, u, v) = quarter_circle_hodograph(r, n, true);
    let (cu, cv) = (5.0, -2.0);
    let mut want = 0.0;
    for k in 0..n {
        let (x0, y0, x1, y1) = (u[k] - cu, v[k] - cv, u[k + 1] - cu, v[k + 1] - cv);
        want += x1 * y0 - x0 * y1;
    }
    assert_close(srh_between_heights(&h, &u, &v, 0.0, 3000.0, cu, cv), want);
    assert!(srh_between_heights(&h, &u, &v, -10.0, 3000.0, 0.0, 0.0).is_nan());
}

/// One column, levels every 40 hPa from 1000 hPa up, 400 m apart (so 700 and 500 hPa fall between levels and
/// 600 hPa, 4 km, is one), nearly dry so virtual temperature is temperature.
fn lapse_column(temperature_at: impl Fn(f64) -> f64, levels: usize, top_first: bool) -> Vec<f64> {
    let p_pa: Vec<f64> = (0..levels).map(|k| (1000.0 - 40.0 * k as f64) * 100.0).collect();
    let z: Vec<f64> = (0..levels).map(|k| 400.0 * k as f64).collect();
    let t: Vec<f64> = z.iter().map(|z| temperature_at(*z)).collect();
    let q = vec![1.0e-9; levels];
    let wind = vec![0.0; levels];
    let order = |x: &[f64]| -> Vec<f64> { if top_first { x.iter().rev().copied().collect() } else { x.to_vec() } };
    let (p_pa, t, z) = (order(&p_pa), order(&t), order(&z));
    let volume = EcapeVolumeInputs {
        pressure_pa: &p_pa, temperature_c: &t, qvapor_kgkg: &q, height_agl_m: &z, u_ms: &wind, v_ms: &wind,
        nz: levels,
    };
    vec![lapse_rate_700_500_column(volume, 1, 0, None)]
}

#[test]
fn lapse_rate_700_500_known_answers() {
    // 9 K/km below 4 km (600 hPa) and 5 K/km above it: 700 hPa is 3 km (-7 C), 500 hPa is 5 km (-21 C),
    // so the layer cools 14 K over 2 km: 7.0 K/km.
    let two_layer = |z: f64| if z <= 4000.0 { 20.0 - 9.0 * z / 1000.0 } else { -16.0 - 5.0 * (z - 4000.0) / 1000.0 };
    for top_first in [false, true] {
        let got = lapse_column(two_layer, 16, top_first)[0];
        assert!((got - 7.0).abs() < 1.0e-3, "top_first={top_first}: {got}");
    }
    // An isothermal layer has no lapse; an inversion has a negative one.
    assert!(lapse_column(|_| -10.0, 16, false)[0].abs() < 1.0e-3);
    let inversion = lapse_column(|z| -20.0 + 2.0 * z / 1000.0, 16, false)[0];
    assert!((inversion + 2.0).abs() < 1.0e-3, "{inversion}");
    // A column whose top is under 500 hPa (thirteen levels reach 520 hPa) has no 700-500 lapse rate.
    assert!(lapse_column(two_layer, 13, false)[0].is_nan());
}

#[test]
fn effective_layer_column_known_answers() {
    // Two grid columns; column 1 is the one read.  Levels arrive top first, with one below the ground (dropped),
    // one with a NaN temperature (dropped), one within 1 m and 0.1 hPa of the surface row (merged into it) and
    // one so moist its dewpoint would pass its temperature (held at the temperature).
    let n2d = 2;
    let levels: [(f64, f64, f64, f64, f64, f64); 6] = [
        // (pressure Pa, temperature C, q kg/kg, height m AGL, u, v)
        (50000.0, -20.0, 1.0e-4, 5600.0, 30.0, 10.0),
        (70000.0, 2.0, 2.0e-3, 3000.0, 20.0, 5.0),
        (85000.0, f64::NAN, 8.0e-3, 1500.0, 12.0, 4.0),
        (92500.0, 18.0, 0.05, 700.0, 8.0, 3.0),
        (99995.0, 24.0, 1.2e-2, 0.5, 99.0, 99.0),
        (101000.0, 25.0, 1.2e-2, -10.0, 5.0, 2.0),
    ];
    let nz = levels.len();
    let mut fields = vec![vec![0.0; nz * n2d]; 6];
    for (k, row) in levels.iter().enumerate() {
        for (f, value) in [row.0, row.1, row.2, row.3, row.4, row.5].into_iter().enumerate() {
            fields[f][k * n2d] = -999.0; // column 0: never read
            fields[f][k * n2d + 1] = value;
        }
    }
    let volume = EcapeVolumeInputs {
        pressure_pa: &fields[0], temperature_c: &fields[1], qvapor_kgkg: &fields[2], height_agl_m: &fields[3],
        u_ms: &fields[4], v_ms: &fields[5], nz,
    };
    let surface = SurfaceInputs {
        psfc_pa: &[0.0, 100000.0], t2_k: &[0.0, 300.15], q2_kgkg: &[0.0, 1.0e-2], u10_ms: &[0.0, 4.0],
        v10_ms: &[0.0, 1.0],
    };
    let column = build_effective_layer_column(volume, surface, n2d, 1, None);
    // Surface first (1000 hPa, 27 C, 0 m, 4/1 m/s), then 925, 700 and 500 hPa by height.
    assert_vec_close(&column.height_agl_m, &[0.0, 700.0, 3000.0, 5600.0]);
    assert_vec_close(&column.pressure_hpa, &[1000.0, 925.0, 700.0, 500.0]);
    assert_vec_close(&column.temperature_c, &[27.0, 18.0, 2.0, -20.0]);
    assert_vec_close(&column.u_ms, &[4.0, 8.0, 20.0, 30.0]);
    assert_vec_close(&column.v_ms, &[1.0, 3.0, 5.0, 10.0]);
    // Dewpoints from the vapour pressure e = q p / (0.622 + q), inverted from Bolton's formula, and never above T.
    let td = |q: f64, p: f64| {
        let e: f64 = q * p / (0.622 + q);
        let ln = (e / 6.112).ln();
        243.5 * ln / (17.67 - ln)
    };
    let want = [td(1.0e-2, 1000.0), 18.0, td(2.0e-3, 700.0), td(1.0e-4, 500.0)];
    assert!(td(0.05, 925.0) > 18.0, "the 925 hPa level must be supersaturated for this check");
    for (got, want) in column.dewpoint_c.iter().zip(want) {
        assert!((got - want).abs() < 1.0e-9, "{got} vs {want}");
    }
    // Levels given surface first read the same.
    let flipped: Vec<Vec<f64>> = fields.iter().map(|f| {
        let mut out = vec![0.0; f.len()];
        for k in 0..nz {
            for ij in 0..n2d {
                out[(nz - 1 - k) * n2d + ij] = f[k * n2d + ij];
            }
        }
        out
    }).collect();
    let volume = EcapeVolumeInputs {
        pressure_pa: &flipped[0], temperature_c: &flipped[1], qvapor_kgkg: &flipped[2], height_agl_m: &flipped[3],
        u_ms: &flipped[4], v_ms: &flipped[5], nz,
    };
    let again = build_effective_layer_column(volume, surface, n2d, 1, None);
    assert_bits_eq("height", &again.height_agl_m, &column.height_agl_m);
    assert_bits_eq("dewpoint", &again.dewpoint_c, &column.dewpoint_c);
    // Pressure levels given once for the whole grid (hPa) are taken as they are.
    let levels_hpa: Vec<f64> = levels.iter().map(|row| row.0 / 100.0).collect();
    let volume = EcapeVolumeInputs {
        pressure_pa: &fields[0], temperature_c: &fields[1], qvapor_kgkg: &fields[2], height_agl_m: &fields[3],
        u_ms: &fields[4], v_ms: &fields[5], nz,
    };
    let on_levels = build_effective_layer_column(volume, surface, n2d, 1, Some(&levels_hpa));
    assert_bits_eq("pressure on levels", &on_levels.pressure_hpa, &column.pressure_hpa);
}

/// An independent parcel; nothing in it comes from wrf-core, wx-math or metrust. Bolton's (1980) vapour pressure
/// (eq 10) and LCL temperature (eq 15); dry ascent at constant mixing ratio to the LCL, then the pseudo-adiabat
/// dT/dp = (Rd T + Lv rs) / (p (cp + Lv^2 rs eps / (Rd T^2))) by RK4 every 0.25 hPa; buoyancy
/// g (Tv_parcel - Tv_env) / Tv_env on 40 points a layer (the environment linear in ln p and in height between
/// levels), the trapezoid in height; CAPE the largest positive area, CIN the negative area under it.
mod independent_parcel {
    const RD: f64 = 287.04749;
    const CP: f64 = 1004.6662;
    const G: f64 = 9.80665;
    const EPS: f64 = 0.6219569;
    const LV: f64 = 2.50084e6;
    const K0: f64 = 273.15;

    fn vapour_pressure_hpa(t_c: f64) -> f64 {
        6.112 * (17.67 * t_c / (t_c + 243.5)).exp()
    }

    fn mixing_ratio(p_hpa: f64, td_c: f64) -> f64 {
        let e = vapour_pressure_hpa(td_c);
        EPS * e / (p_hpa - e)
    }

    fn virtual_k(t_k: f64, r: f64) -> f64 {
        t_k * (1.0 + r / EPS) / (1.0 + r)
    }

    fn lapse(p_hpa: f64, t_k: f64) -> f64 {
        let rs = mixing_ratio(p_hpa, t_k - K0);
        (RD * t_k + LV * rs) / (p_hpa * (CP + LV * LV * rs * EPS / (RD * t_k * t_k)))
    }

    fn pseudo_adiabat(p0: f64, t0_k: f64, p1: f64) -> f64 {
        let steps = ((p1 - p0).abs() / 0.25).ceil().max(1.0) as usize;
        let h = (p1 - p0) / steps as f64;
        let (mut p, mut t) = (p0, t0_k);
        for _ in 0..steps {
            let k1 = h * lapse(p, t);
            let k2 = h * lapse(p + h / 2.0, t + k1 / 2.0);
            let k3 = h * lapse(p + h / 2.0, t + k2 / 2.0);
            let k4 = h * lapse(p + h, t + k3);
            t += (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
            p += h;
        }
        t
    }

    /// Heights (m above the first level) by the hypsometric equation with each layer's mean virtual temperature.
    pub fn heights(p: &[f64], t: &[f64], td: &[f64]) -> Vec<f64> {
        let tv = |k: usize| virtual_k(t[k] + K0, mixing_ratio(p[k], td[k]));
        let mut z = vec![0.0];
        for k in 0..p.len() - 1 {
            z.push(z[k] + RD / G * 0.5 * (tv(k) + tv(k + 1)) * (p[k] / p[k + 1]).ln());
        }
        z
    }

    /// (CAPE, CIN) J/kg of the parcel of level `start`.
    pub fn cape_cin(p: &[f64], t: &[f64], td: &[f64], z: &[f64], start: usize) -> (f64, f64) {
        const POINTS: usize = 40;
        let (p0, t0, td0) = (p[start], t[start] + K0, td[start] + K0);
        let r0 = mixing_ratio(p0, td[start]);
        let t_lcl = 56.0 + 1.0 / (1.0 / (td0 - 56.0) + (t0 / td0).ln() / 800.0);
        let p_lcl = p0 * (t_lcl / t0).powf(CP / RD);
        let (mut moist_p, mut moist_t) = (p_lcl, t_lcl);
        let (mut height, mut buoyancy) = (Vec::new(), Vec::new());
        let last = p.len() - 1;
        for k in start..last {
            let points = if k + 1 == last { POINTS + 1 } else { POINTS };
            for j in 0..points {
                let f = j as f64 / POINTS as f64;
                let pp = (p[k].ln() + f * (p[k + 1].ln() - p[k].ln())).exp();
                let te = t[k] + f * (t[k + 1] - t[k]);
                let tde = td[k] + f * (td[k + 1] - td[k]);
                let (tp, rp) = if pp >= p_lcl {
                    (t0 * (pp / p0).powf(RD / CP), r0)
                } else {
                    moist_t = pseudo_adiabat(moist_p, moist_t, pp);
                    moist_p = pp;
                    (moist_t, mixing_ratio(pp, moist_t - K0))
                };
                let tv_env = virtual_k(te + K0, mixing_ratio(pp, tde));
                height.push(z[k] + f * (z[k + 1] - z[k]));
                buoyancy.push(G * (virtual_k(tp, rp) - tv_env) / tv_env);
            }
        }
        let areas: Vec<f64> =
            (0..height.len() - 1).map(|i| 0.5 * (buoyancy[i] + buoyancy[i + 1]) * (height[i + 1] - height[i])).collect();
        let (mut best, mut best_start, mut run, mut run_start) = (0.0, None, 0.0, 0);
        for (i, area) in areas.iter().enumerate() {
            if *area > 0.0 {
                if run == 0.0 {
                    run_start = i;
                }
                run += area;
                if run > best {
                    best = run;
                    best_start = Some(run_start);
                }
            } else {
                run = 0.0;
            }
        }
        let cin = best_start.map_or(0.0, |s| areas[..s].iter().filter(|a| **a < 0.0).sum());
        (best, cin)
    }
}

/// A night column for the effective inflow layer, bottom first (hPa, C, C): a cool moist surface (17.5 C / 17 C at
/// 980 hPa) under a warm moist layer from 965 to 850 hPa, dry above.
fn effective_inflow_column() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    (
        vec![980.0, 965.0, 950.0, 925.0, 900.0, 875.0, 850.0, 800.0, 750.0, 700.0, 650.0, 600.0, 550.0, 500.0, 450.0,
            400.0, 350.0, 300.0, 250.0, 200.0, 150.0],
        vec![17.5, 23.0, 23.5, 22.5, 21.0, 19.0, 17.0, 14.0, 10.5, 6.5, 2.0, -3.0, -8.5, -14.5, -21.0, -28.5, -37.0,
            -46.0, -54.0, -57.0, -58.0],
        vec![17.0, 20.0, 20.0, 19.5, 18.5, 17.0, 15.0, -4.0, -8.0, -12.0, -17.0, -22.0, -28.0, -34.0, -40.0, -47.0,
            -54.0, -62.0, -70.0, -77.0, -82.0],
    )
}

fn effective_inflow_layer_column(u: &[f64], v: &[f64]) -> EffectiveLayerColumn {
    let (pressure_hpa, temperature_c, dewpoint_c) = effective_inflow_column();
    let height_agl_m = independent_parcel::heights(&pressure_hpa, &temperature_c, &dewpoint_c);
    EffectiveLayerColumn { pressure_hpa, temperature_c, dewpoint_c, height_agl_m, u_ms: u.to_vec(), v_ms: v.to_vec() }
}

/// Known answers for the effective inflow layer. The independent parcel puts it at 965 to 850 hPa: the surface
/// parcel has CAPE but over 400 J/kg of CIN, each parcel from 965 to 850 hPa over 3,000 J/kg of CAPE and under
/// 100 of CIN, and those from 800 hPa up none. In a wind that keeps one direction, Bunkers' right mover is the mean
/// wind less 7.5 m/s across the shear, so the helicity of the layer is 7.5 times the speed gained across it; in a
/// veering wind the bulk difference is the length of the wind change across the layer, and the column mirrored
/// south of the equator reads the same helicity. With no latitude, or on the equator, the column is northern. A layer
/// with no depth, or a column of two levels, has none.
#[test]
fn effective_layer_for_column_known_answers() {
    let (p, t, td) = effective_inflow_column();
    let z = independent_parcel::heights(&p, &t, &td);
    let parcels: Vec<(f64, f64)> = (0..9).map(|start| independent_parcel::cape_cin(&p, &t, &td, &z, start)).collect();
    assert!(parcels[0].0 > 500.0 && parcels[0].1 < -400.0, "surface parcel {:?}", parcels[0]);
    for (start, (cape, cin)) in parcels.iter().enumerate().take(7).skip(1) {
        assert!(*cape > 3000.0 && *cin > -100.0, "parcel from {} hPa: {cape} {cin}", p[start]);
    }
    for (start, (cape, _)) in parcels.iter().enumerate().skip(7) {
        assert!(*cape < 10.0, "parcel from {} hPa: {cape}", p[start]);
    }
    let (bottom, top) = (z[1], z[6]);

    let n = p.len();
    let u_line: Vec<f64> = (0..n).map(|k| [2.0, 6.0, 9.0, 12.0, 14.0, 16.0, 18.0].get(k).copied().unwrap_or(2.0 * k as f64 + 6.0)).collect();
    let line = effective_layer_for_column(&effective_inflow_layer_column(&u_line, &vec![0.0; n]), Some(35.0));
    assert_eq!(line.effective_inflow_bottom_m, bottom);
    assert_eq!(line.effective_inflow_top_m, top);
    assert!((line.effective_srh_m2s2 - 7.5 * (18.0 - 6.0)).abs() < 1.0e-9, "{}", line.effective_srh_m2s2);
    assert!((line.effective_bulk_wind_difference_ms - 12.0).abs() < 1.0e-12, "{}", line.effective_bulk_wind_difference_ms);

    let u_veer: Vec<f64> = (0..n).map(|k| [2.0, 4.0, 8.0, 12.0, 15.0, 17.0, 19.0].get(k).copied().unwrap_or(2.0 * k as f64 + 7.0)).collect();
    let v_veer: Vec<f64> = (0..n).map(|k| [6.0, 11.0, 14.0, 15.0, 13.0, 9.0, 5.0].get(k).copied().unwrap_or(3.0 - 0.5 * k as f64)).collect();
    let veer = effective_inflow_layer_column(&u_veer, &v_veer);
    let north = effective_layer_for_column(&veer, Some(35.0));
    assert_eq!((north.effective_inflow_bottom_m, north.effective_inflow_top_m), (bottom, top));
    assert!((north.effective_bulk_wind_difference_ms - 261.0_f64.sqrt()).abs() < 1.0e-12, "{}", north.effective_bulk_wind_difference_ms);
    assert!(north.effective_srh_m2s2 > 50.0, "{}", north.effective_srh_m2s2);
    let v_mirror: Vec<f64> = v_veer.iter().map(|v| -v).collect();
    let south = effective_layer_for_column(&effective_inflow_layer_column(&u_veer, &v_mirror), Some(-35.0));
    assert!((south.effective_srh_m2s2 - north.effective_srh_m2s2).abs() < 1.0e-9, "{} vs {}", south.effective_srh_m2s2, north.effective_srh_m2s2);
    assert_eq!(south.effective_bulk_wind_difference_ms, north.effective_bulk_wind_difference_ms);
    for lat in [None, Some(0.0), Some(f64::NAN)] {
        assert_eq!(effective_layer_for_column(&veer, lat).effective_srh_m2s2, north.effective_srh_m2s2, "{lat:?}");
    }
    let same_south = effective_layer_for_column(&veer, Some(-35.0)).effective_srh_m2s2;
    assert!((same_south - north.effective_srh_m2s2).abs() > 20.0, "{same_south} vs {}", north.effective_srh_m2s2);

    // A layer whose top stands no higher than its bottom (850 hPa given 965 hPa's height) has no depth and no values.
    let mut flat = veer.clone();
    flat.height_agl_m[6] = flat.height_agl_m[1];
    let none = effective_layer_for_column(&flat, Some(35.0));
    assert!(none.effective_srh_m2s2.is_nan() && none.effective_bulk_wind_difference_ms.is_nan(), "{none:?}");
    // A column of two levels has no layer.
    let mut short = veer.clone();
    for field in [&mut short.pressure_hpa, &mut short.temperature_c, &mut short.dewpoint_c, &mut short.height_agl_m, &mut short.u_ms, &mut short.v_ms] {
        field.truncate(2);
    }
    assert!(effective_layer_for_column(&short, Some(35.0)).effective_inflow_bottom_m.is_nan());
}
