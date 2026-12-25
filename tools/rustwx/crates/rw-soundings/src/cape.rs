//! The four instability planes of the surface section (sbcape_jkg, sbcin_jkg, mlcape_jkg, mucape_jkg) in one pass
//! over the columns: the numbers the workspace's wrf-core (vendor/crates-io/wrf-core) gives through `getvar` for
//! sbcape, sbcin, mlcape and mucape (`met::composite::compute_cape_cin`, then `met::thermo::cape_cin_lfc_el_core` with
//! the surface, 100 hPa mixed-layer and 300 hPa most-unstable parcels and no top: the CAPE and CIN of the parcel's
//! dominant positive layer), value for value.
//!
//! Each column is prepared once and all three parcels are lifted through it by wrf-core's own routine
//! (`met::thermo::surface_mixed_unstable`), the parcel every map, sounding and GRIB2 file lifts.
//!
//! THE BREAKAGE THIS PREVENTS: the column store of a 12 km CONUS frame spent about 3.5 s of its 10 s (24 threads)
//! in wrf-core's four CAPE calls (woof-nam 0.3.3's measurement, 15 Dec 2026), and every engine that stores columns
//! (ArWen, hex, woof-nam) pays it on every frame.
//! `tests::fused_planes_are_wrf_cores` holds all four planes to wrf-core's bit for bit on columns that take every
//! branch; `tests::real_frame_planes_are_wrf_cores` does the same on a real history frame (RW_COLUMNS_WRFOUT).
use rayon::prelude::*;
use wrf_core::met::composite::dewpoint_from_q;
use wrf_core::met::thermo::{surface_mixed_unstable, ZEROCNK};

/// The four planes, one value per grid column (J/kg).
pub struct Instability {
    pub sbcape: Vec<f64>,
    pub sbcin: Vec<f64>,
    pub mlcape: Vec<f64>,
    pub mucape: Vec<f64>,
}

/// Columns one task takes (each column is tens of microseconds, so a task is a few milliseconds).
const COLUMNS_PER_TASK: usize = 128;

/// The planes of every column, on the caller's rayon pool. Inputs as wrf-core's `compute_cape_fields` reads them:
/// pressure (Pa), temperature (C) and water vapour mixing ratio (kg/kg), [nz][ny][nx]; surface pressure (Pa), 2 m
/// temperature (K) and 2 m mixing ratio (kg/kg), [ny][nx].
#[allow(clippy::too_many_arguments)]
pub fn planes(
    p_pa: &[f64],
    t_c: &[f64],
    qv: &[f64],
    h_agl: &[f64],
    psfc: &[f64],
    t2: &[f64],
    q2: &[f64],
    nxy: usize,
    nz: usize,
) -> Result<Instability, String> {
    for (name, len, want) in [
        ("pressure", p_pa.len(), nz * nxy),
        ("height above ground", h_agl.len(), nz * nxy),
        ("temperature", t_c.len(), nz * nxy),
        ("QVAPOR", qv.len(), nz * nxy),
        ("PSFC", psfc.len(), nxy),
        ("T2", t2.len(), nxy),
        ("Q2", q2.len(), nxy),
    ] {
        if len != want {
            return Err(format!("instability: {name} holds {len} values, expected {want}"));
        }
    }
    let mut out = vec![[0.0f64; 4]; nxy];
    out.par_chunks_mut(COLUMNS_PER_TASK).enumerate().for_each(|(c, chunk)| {
        let new = || Vec::with_capacity(nz);
        let (mut p, mut t, mut td, mut h): (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) = (new(), new(), new(), new());
        for (r, o) in chunk.iter_mut().enumerate() {
            let ij = c * COLUMNS_PER_TASK + r;
            // compute_cape_cin's column: hPa, the dewpoint from q at that pressure; surface first.
            for v in [&mut p, &mut t, &mut td, &mut h] {
                v.clear();
            }
            for idx in (0..nz).map(|k| k * nxy + ij) {
                let ph = p_pa[idx] / 100.0;
                p.push(ph);
                t.push(t_c[idx]);
                td.push(dewpoint_from_q(qv[idx], ph));
                h.push(h_agl[idx]);
            }
            if nz > 1 && p[0] < p[nz - 1] {
                for v in [&mut p, &mut t, &mut td, &mut h] {
                    v.reverse();
                }
            }
            let ps = psfc[ij] / 100.0;
            let [sb, ml, mu] = surface_mixed_unstable(&p, &t, &td, &h, ps, t2[ij] - ZEROCNK, dewpoint_from_q(q2[ij], ps));
            // getvar("sbcin") is NaN where the parcel has no LFC (wrf-core diag::cape::cin_plane).
            *o = [sb.0, if sb.2.is_nan() { f64::NAN } else { sb.1 }, ml.0, mu.0];
        }
    });
    let take = |k: usize| -> Vec<f64> { out.par_iter().with_min_len(crate::CELLS_PER_TASK).map(|v| v[k]).collect() };
    Ok(Instability { sbcape: take(0), sbcin: take(1), mlcape: take(2), mucape: take(3) })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator (no new dependency).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    /// Columns of many kinds: warm and moist (deep CAPE, often reaching the top), cold and dry (none), capped, two
    /// positive layers split by a warm nose, an elevated most-unstable parcel, a column stored top first
    /// (compute_cape_cin's reversal), a column whose pressure rises somewhere (wrf-core's own scan), NaN and negative
    /// moisture. (The core's unit guesses, a surface pressure above 2000 hPa or a 2 m temperature above 423 K, turn
    /// the profile into nonsense on which wrf-core's own integration can run for hours, so they are not exercised.)
    fn grid(nx: usize, nz: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut r = Lcg(seed);
        let (mut p, mut t, mut q) = (vec![0.0; nz * nx], vec![0.0; nz * nx], vec![0.0; nz * nx]);
        let (mut ps, mut t2, mut q2) = (vec![0.0; nx], vec![0.0; nx], vec![0.0; nx]);
        for ij in 0..nx {
            let kind = ij % 12;
            let sfc = 1013.0 - 250.0 * r.next() - if kind == 3 { 300.0 } else { 0.0 };
            let top = 50.0 + 100.0 * r.next();
            let t0 = match kind {
                0 | 1 | 2 | 11 => 22.0 + 12.0 * r.next(),
                4 => -25.0 + 10.0 * r.next(),
                _ => -5.0 + 35.0 * r.next(),
            };
            let lapse = 5.0 + 4.0 * r.next();
            let rh0 = 0.3 + 0.7 * r.next();
            for k in 0..nz {
                let f = k as f64 / (nz - 1) as f64;
                let pr = sfc - 2.0 - (sfc - top) * f.powf(1.3);
                let z_km = 7.29 * (sfc / pr).ln();
                let mut tc = t0 - lapse * z_km + if kind == 5 && (0.08..0.2).contains(&f) { 9.0 } else { 0.0 };
                if (kind == 6 || kind == 11) && (0.3..0.4).contains(&f) {
                    tc += if kind == 6 { -6.0 } else { 7.0 };
                }
                tc = tc.max(-75.0 + 5.0 * r.next());
                let es = 6.112 * (17.67 * tc / (tc + 243.5)).exp();
                let rh = (rh0 * (1.0 - 0.8 * f) + 0.05 * r.next()).min(1.0);
                let qq = 0.622 * rh * es / (pr - rh * es).max(1.0);
                p[k * nx + ij] = pr * 100.0;
                t[k * nx + ij] = tc;
                q[k * nx + ij] = if kind == 7 && k == 2 { -1.0e-4 } else { qq };
            }
            ps[ij] = sfc * 100.0;
            t2[ij] = t0 + 273.15 + 1.5 * r.next();
            q2[ij] = q[ij] * (1.0 + 0.2 * r.next());
            match kind {
                8 => {
                    for a in [&mut p, &mut t, &mut q] {
                        let col: Vec<f64> = (0..nz).map(|k| a[k * nx + ij]).collect();
                        for k in 0..nz {
                            a[k * nx + ij] = col[nz - 1 - k];
                        }
                    }
                }
                9 => p[(nz / 2) * nx + ij] = p[(nz / 2 - 2) * nx + ij] + 50.0,
                10 => t[(nz / 3) * nx + ij] = f64::NAN,
                _ => {}
            }
        }
        (p, t, q, ps, t2, q2)
    }

    #[allow(clippy::too_many_arguments)]
    fn wrf_core_planes(p: &[f64], t: &[f64], q: &[f64], h: &[f64], ps: &[f64], t2: &[f64], q2: &[f64], nx: usize, nz: usize) -> [Vec<f64>; 4] {
        use wrf_core::met::composite::compute_cape_cin;
        let (sbcape, cin, _, lfc) = compute_cape_cin(p, t, q, h, ps, t2, q2, nx, 1, nz, "sb");
        // getvar("sbcin")'s mask (diag::cape::cin_plane): NaN where the parcel has no LFC height.
        let sbcin = cin.iter().zip(&lfc).map(|(c, l)| if l.is_nan() { f64::NAN } else { *c }).collect();
        let (mlcape, _, _, _) = compute_cape_cin(p, t, q, h, ps, t2, q2, nx, 1, nz, "ml");
        let (mucape, _, _, _) = compute_cape_cin(p, t, q, h, ps, t2, q2, nx, 1, nz, "mu");
        [sbcape, sbcin, mlcape, mucape]
    }

    fn differing(a: &[f64], b: &[f64]) -> usize {
        a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
    }

    /// Every plane, every column, bit for bit wrf-core's (fails on any change of arithmetic or order).
    #[test]
    fn fused_planes_are_wrf_cores() {
        for (nx, nz, seed) in [(2400, 50, 1u64), (1200, 35, 7), (600, 65, 42)] {
            let (p, t, q, ps, t2, q2) = grid(nx, nz, seed);
            let h: Vec<f64> = (0..nz * nx).map(|i| (i / nx) as f64 * 250.0).collect();
            let want = wrf_core_planes(&p, &t, &q, &h, &ps, &t2, &q2, nx, nz);
            let got = planes(&p, &t, &q, &h, &ps, &t2, &q2, nx, nz).unwrap();
            for (name, w, g) in [("sbcape", &want[0], &got.sbcape), ("sbcin", &want[1], &got.sbcin), ("mlcape", &want[2], &got.mlcape), ("mucape", &want[3], &got.mucape)] {
                assert_eq!(differing(w, g), 0, "{name}: {} of {nx} columns differ (nz {nz})", differing(w, g));
            }
            // The columns are not all trivial: CAPE, CIN and an elevated most-unstable parcel are each met.
            assert!(got.sbcape.iter().filter(|v| **v > 100.0).count() > nx / 10, "too few unstable columns");
            assert!(got.sbcin.iter().filter(|v| **v < -1.0).count() > nx / 20, "too few capped columns");
            assert!(got.sbcin.iter().any(|v| v.is_nan()), "no column without an LFC");
            assert!(got.mucape.iter().zip(&got.sbcape).filter(|(a, b)| a.to_bits() != b.to_bits()).count() > nx / 20);
        }
    }

    /// The four planes of a real history frame (`RW_COLUMNS_WRFOUT`, time 0) against wrf-core's getvar, bit for bit.
    #[test]
    fn real_frame_planes_are_wrf_cores() {
        let Ok(path) = std::env::var("RW_COLUMNS_WRFOUT") else { return };
        let f = wrf_core::WrfFile::open(std::path::Path::new(&path)).unwrap();
        let opts = wrf_core::ComputeOpts::default();
        let get = |name: &str| wrf_core::getvar(&f, name, Some(0), &opts).unwrap().data;
        let want = [get("sbcape"), get("sbcin"), get("mlcape"), get("mucape")];
        let got = planes(
            &f.full_pressure(0).unwrap(),
            &f.temperature_c(0).unwrap(),
            &f.qvapor(0).unwrap(),
            &f.height_agl(0).unwrap(),
            &f.psfc(0).unwrap(),
            &f.t2(0).unwrap(),
            &f.q2(0).unwrap(),
            f.nx * f.ny,
            f.nz,
        )
        .unwrap();
        for (name, w, g) in [("sbcape", &want[0], &got.sbcape), ("sbcin", &want[1], &got.sbcin), ("mlcape", &want[2], &got.mlcape), ("mucape", &want[3], &got.mucape)] {
            assert_eq!(differing(w, g), 0, "{name} differs in {} columns", differing(w, g));
        }
    }
}
