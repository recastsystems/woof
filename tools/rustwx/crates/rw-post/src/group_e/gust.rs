//
// WOOF post-processor: the 10 m wind gust as one plane, for every product that shows a gust.
//
// The GRIB2 export, the map renderer (rw-wrfbatch `push_gust_10m`) and the any-point column store (rw-soundings)
// all take their gust from here, and the ensemble kernel (gpuwm/ensemble/gust.py) is its CUDA twin. The formula is
// `column::gust`, the lower of two (`GustMethod::Lower`): the mixed-layer TKE gust (Brasseur, Mon. Wea. Rev. 129 (2001)
// 5-25), with the turbulence the history carries, else the surface layer's (`surface_energy`); and the surface-layer
// similarity gust, the 10 m wind and 7.71 times the surface layer's turbulent wind (ECMWF IFS Part IV). A gust needs a
// fast wind above that can come down, and turbulence at the ground that lets it through.
//
// Airports within the run, reports with a gust and the run's 10 m wind within 1.5 m/s of the airport's, mean absolute
// error in m/s (24 Dec 2026; the turbulence gust with the scheme's own energy, for YSU and hex the surface layer's):
//
//   day, scheme, spacing                  reports   turbulence   similarity   the lower
//   25 May 2024 19-00Z, MYNN, 3 km            178         1.52         2.91        1.40
//   25 May 2024 19-00Z, MYJ, 3 km             173         1.63         2.83        1.53
//   25 May 2024 19-00Z, YSU, 3 km             186         1.79         2.93        1.59
//   25 May 2024 19-00Z, BouLac, 3 km          181         1.32         2.56        1.29
//   10 Dec 2025 16, 18Z, MYNN, 3 km           167         4.59         2.33        2.30
//   26 May 2026, YSU, 3 km Iowa                26         1.93         2.27        1.93
//   26 May 2026, YSU, 12 km south-east        261         1.57         1.82        1.55
//   26 May 2026, YSU, 12 km middle west       183         1.73         2.29        1.73
//   28 Jul 2026 15-18Z, MYNN, 3 km             34         1.10         2.61        1.10
//   29 Oct 2026 19-21Z, MYNN, 2.25 km          70         2.09         2.05        1.57
//   11 Dec 2026 13-18Z, MYNN, 3 km            221         1.63         2.19        1.57
//   19 Dec 2026 06-18Z, MYNN, 3 km            116         1.45         1.73        1.46
//   22 Dec 2026 22-01Z, MYNN, 3 km            773         2.81         1.63        1.62
//   22 Dec 2026 22-01Z, YSU, 3 km             358         2.81         1.82        1.80
//   21 May 2024 13-18Z, hex, 3 km             131         3.61         2.39        2.45
//   15 Jul 2024 22-02Z, hex, 3 km              31         2.48         2.10        2.36
//
// On the two hex days (storms, few reports near the run's wind) the similarity gust alone was nearer, by 0.06 and 0.26;
// at the airports without a gust it was farther there too (0.89 m/s too much against 0.43 on 15 Jul).
//
// THE BREAKAGE THE SIMILARITY HALF PREVENTS: in a windy, well-mixed layer the turbulence gust is the wind of the layer's
// top. On 10 Dec 2025 it drew 15 m/s at 336 of 433 reports where 56 had it (the lower: 179); on 22 Dec 2026 at 523 of
// 3972 where 200 had it (the lower: 199). THE BREAKAGE THE TURBULENCE HALF PREVENTS: on a quiet afternoon the similarity
// gust is 2 m/s too much: on 11 Dec 2026 it drew 15 m/s at 82 of 2439 reports where 10 had it (the lower: 46).
//
// THE BREAKAGE THIS PREVENTS: until 3.0.20 the map mixed the wind at the top of the boundary layer straight down.
// On a calm summer night that top sits in the low-level jet: over 98 one-minute ASOS sites (15-16 Jul 2024, 3 km)
// the map averaged 18.7 kt at 03-06Z where the stations' own peaks averaged 11.6, while the file of the same frame
// said something else. A parcel now comes down only where the turbulence can carry it against the stability.

use super::column::{self, Column, EPS, GustMethod, Surface};

/// One frame's inputs: volumes are [nz][cells], lowest level first; heights are above ground.
#[derive(Clone, Copy, Debug)]
pub struct GustInputs<'a> {
    pub cells: usize,
    pub nz: usize,
    pub theta_v: &'a [f32],
    pub height_agl: &'a [f32],
    pub u: &'a [f32],
    pub v: &'a [f32],
    /// Turbulent kinetic energy per unit mass (m2 s-2); see [`choose_tke`].
    pub tke: Option<&'a [f32]>,
    pub psfc: &'a [f32],
    pub u10: &'a [f32],
    pub v10: &'a [f32],
    pub ust: Option<&'a [f32]>,
    pub t2: Option<&'a [f32]>,
    pub q2: Option<&'a [f32]>,
    pub hfx: Option<&'a [f32]>,
    pub qfx: Option<&'a [f32]>,
    pub lh: Option<&'a [f32]>,
}

/// Virtual potential temperature of a level from its potential temperature (K) and mixing ratio (kg/kg).
#[inline]
#[must_use]
pub fn theta_v(theta: f64, qv: f64) -> f32 {
    let r = qv.max(0.0);
    (theta * (1.0 + r / EPS) / (1.0 + r)) as f32
}

/// Whether a scheme has written this turbulence volume: it holds two different positive values. Before its first call
/// every scheme's carrier holds one start value in every cell (zero for MYNN, 0.0001 to 0.2 m2 s-2 for the others).
///
/// THE BREAKAGE THIS PREVENTS (23 Dec 2026): a start value above zero was taken for measured turbulence, so the first
/// frame of a BouLac, GBM or UW run drew its 10 m wind as the gust, and a Shin-Hong run (which never writes TKE_PBL) did
/// so in every frame.
#[must_use]
pub fn written(volume: &[f32]) -> bool {
    let mut positive = volume.iter().copied().filter(|x| *x > 0.0);
    positive.next().is_some_and(|first| positive.any(|x| x != first))
}

/// The turbulence a frame really carries, on mass levels, and its name. MYNN evolves QKE and leaves the separate
/// TKE_PBL carrier at zero, so a TKE_PBL that is zero everywhere is not a measurement of calm air: QKE / 2 is read
/// first, then TKE_PBL (the layer mean when it is on the full levels), and a carrier its scheme has not [`written`] is
/// passed over. `read` returns a variable's values, or `None` when the history has no such variable.
pub fn choose_tke(
    cells: usize,
    nz: usize,
    mut read: impl FnMut(&'static str) -> Result<Option<Vec<f32>>, String>,
) -> Result<Option<(Vec<f32>, &'static str)>, String> {
    if let Some(mut q) = read("QKE")? {
        if q.len() == cells * nz && written(&q) {
            q.iter_mut().for_each(|x| *x *= 0.5);
            return Ok(Some((q, "QKE / 2")));
        }
    }
    let Some(tke) = read("TKE_PBL")? else { return Ok(None) };
    if !written(&tke) {
        return Ok(None);
    }
    if tke.len() == cells * nz {
        return Ok(Some((tke, "TKE_PBL")));
    }
    if tke.len() != cells * (nz + 1) {
        return Err(format!("TKE_PBL has {} values, the grid needs {} or {}", tke.len(), cells * nz, cells * (nz + 1)));
    }
    // WRF writes TKE_PBL on the full (w) levels; each layer takes the mean of its two interfaces.
    let layers = (0..cells * nz).map(|i| 0.5 * (tke[i] + tke[i + cells])).collect();
    Ok(Some((layers, "TKE_PBL (layer mean of the full levels)")))
}

/// Turbulence energy of the neutral surface layer over the friction velocity squared.
pub const E_SHEAR: f64 = 3.75;
/// What a manifest says the turbulence is when it is [`surface_energy`]'s.
pub const SURFACE_ENERGY: &str = "the surface layer's energy from UST, HFX and QFX or LH";

/// One time's surface planes, each `cells` long.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceFluxes<'a> {
    pub psfc: &'a [f32],
    pub t2: &'a [f32],
    pub q2: &'a [f32],
    pub ust: &'a [f32],
    pub hfx: &'a [f32],
    pub qfx: Option<&'a [f32]>,
    pub lh: Option<&'a [f32]>,
}

/// The turbulence energy (m2 s-2, [nz][cells]) of the surface layer at `height(k, cell)` metres above ground, for a frame
/// whose scheme carries none: 3.75 u*^2 + (k z g wthv / thv)^(2/3) (Mailhot and Benoit, J. Atmos. Sci. 39 (1982)
/// 2249-2266, without their part from the boundary-layer top). `None` without a moisture flux.
///
/// THE BREAKAGE THIS PREVENTS (23 Dec 2026): such a frame got the similarity gust, another formula. On the same MYNN
/// and MYJ frames that one differs from the turbulence gust by 1.5 to 3.2 m/s (root mean square) and gave 15 m/s over
/// 25 % of a warm afternoon's map for 2 %; with this energy the difference is 0.1 to 0.6. So YSU members beside MYNN members, and
/// the first frame beside the next one, showed a gust that was only the formula's.
#[must_use]
pub fn surface_energy(cells: usize, nz: usize, height: impl Fn(usize, usize) -> f64, s: &SurfaceFluxes<'_>) -> Option<Vec<f32>> {
    use super::column::{CP, G, KARMAN, KAPPA, LV, P0, RD};
    let (moisture, per) = s.qfx.map(|q| (q, 1.0)).or(s.lh.map(|l| (l, LV)))?;
    let mut out = vec![0f32; cells * nz];
    for c in 0..cells {
        let at = |a: &[f32]| f64::from(a[c]);
        let r = if at(s.q2) < 0.0 { 0.0 } else { at(s.q2) };
        let (vf, c61) = ((1.0 + r / EPS) / (1.0 + r), 1.0 / EPS - 1.0);
        let th = at(s.t2) / (at(s.psfc) / P0).powf(KAPPA);
        let rho = at(s.psfc) / (RD * at(s.t2) * vf);
        let wthv = at(s.hfx) / (rho * CP) * (1.0 + c61 * (r / (1.0 + r))) + c61 * th * at(moisture) / (rho * per);
        let shear = E_SHEAR * at(s.ust) * at(s.ust);
        for k in 0..nz {
            let z = height(k, c);
            let lift = if wthv > 0.0 && z > 0.0 { (KARMAN * z * G * wthv / (th * vf)).cbrt() } else { 0.0 };
            // A flux that is not a number leaves the column without a gust.
            out[k * cells + c] = if wthv.is_nan() { f32::NAN } else { (shear + lift * lift) as f32 };
        }
    }
    Some(out)
}

/// The method of a product that names none, from what its frame can make: the turbulence gust, the similarity gust (its
/// fluxes and 2 m moisture), and the lower of the two where both can be made.
#[must_use]
pub fn preferred(turbulence: bool, fluxes: bool) -> GustMethod {
    match (turbulence, fluxes) {
        (true, true) => GustMethod::Lower,
        (true, false) => GustMethod::MixedLayerTke,
        (false, _) => GustMethod::Similarity,
    }
}

/// The gust plane (m/s) and the method that ran. `None` for the method takes the lower of the two, with the frame's own
/// turbulence or else the surface layer's; the turbulence gust alone where the frame has turbulence and no fluxes.
pub fn plane(i: &GustInputs<'_>, method: Option<GustMethod>) -> Result<(Vec<f32>, GustMethod), String> {
    use rayon::prelude::*;
    let volume = i.cells * i.nz;
    for (name, v) in [("theta_v", Some(i.theta_v)), ("height", Some(i.height_agl)), ("U", Some(i.u)), ("V", Some(i.v)), ("TKE", i.tke)] {
        if v.is_some_and(|v| v.len() != volume) {
            return Err(format!("gust: {name} does not hold {volume} values"));
        }
    }
    for (name, v) in [("PSFC", Some(i.psfc)), ("U10", Some(i.u10)), ("V10", Some(i.v10)), ("UST", i.ust), ("T2", i.t2),
        ("Q2", i.q2), ("HFX", i.hfx), ("QFX", i.qfx), ("LH", i.lh)] {
        if v.is_some_and(|v| v.len() != i.cells) {
            return Err(format!("gust: {name} does not hold {} values", i.cells));
        }
    }
    let made = match (method, i.tke, i.ust, i.t2, i.q2, i.hfx) {
        (None, None, Some(ust), Some(t2), Some(q2), Some(hfx)) => surface_energy(i.cells, i.nz,
            |k, c| f64::from(i.height_agl[k * i.cells + c]), &SurfaceFluxes { psfc: i.psfc, t2, q2, ust, hfx, qfx: i.qfx, lh: i.lh }),
        _ => None,
    };
    let tke = made.as_deref().or(i.tke);
    let fluxes = i.q2.is_some() && i.hfx.is_some() && (i.qfx.is_some() || i.lh.is_some());
    let method = method.unwrap_or(preferred(tke.is_some(), fluxes));
    let missing: Vec<&str> = match method {
        GustMethod::MixedLayerTke | GustMethod::Lower => [("QKE or TKE_PBL", tke.is_none()), ("UST", i.ust.is_none()), ("T2", i.t2.is_none())].to_vec(),
        GustMethod::Similarity => [("UST", i.ust.is_none()), ("T2", i.t2.is_none()), ("Q2", i.q2.is_none()),
            ("HFX", i.hfx.is_none()), ("QFX or LH", i.qfx.is_none() && i.lh.is_none())].to_vec(),
    }
    .into_iter()
    .filter_map(|(n, absent)| absent.then_some(n))
    .collect();
    if !missing.is_empty() {
        return Err(format!("the frame carries no {}", missing.join(", ")));
    }
    let at = |a: Option<&[f32]>, c: usize| a.map(|x| x[c]);
    let out = (0..i.cells)
        .into_par_iter()
        .with_min_len(256)
        .map(|c| {
            if made.as_ref().is_some_and(|e| e[c].is_nan()) {
                return f32::NAN;
            }
            let gather = |a: &[f32]| (0..i.nz).map(|k| a[k * i.cells + c]).collect::<Vec<f32>>();
            let col = Column { theta_v: gather(i.theta_v), z: gather(i.height_agl), u: gather(i.u), v: gather(i.v), tke: tke.map(gather), ..Column::default() };
            let s = Surface { hgt: 0.0, psfc: i.psfc[c], u10: i.u10[c], v10: i.v10[c], ust: at(i.ust, c), t2: at(i.t2, c),
                q2: at(i.q2, c), hfx: at(i.hfx, c), qfx: at(i.qfx, c), lh: at(i.lh, c), ..Surface::default() };
            column::gust_only(&col, &s, method)
        })
        .collect();
    Ok((out, method))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A calm night: 2 m/s at 10 m, a 20 m/s low-level jet at 300 m, 8 K of inversion below it and almost no
    /// turbulence. The old map formula gave 17 m/s here; the parcel cannot come down, so the gust is the 10 m wind.
    #[test]
    fn a_low_level_jet_over_a_stable_night_does_not_reach_the_ground() {
        let z = [20.0f32, 80.0, 180.0, 300.0, 500.0, 900.0];
        let th = [297.0f32, 299.0, 302.0, 305.0, 306.0, 309.0];
        let u = [3.0f32, 7.0, 14.0, 20.0, 16.0, 12.0];
        let zero = [0.0f32; 6];
        let run = |th: &[f32], tke: &[f32], ust: f32, hfx, method| {
            plane(&GustInputs { cells: 1, nz: 6, theta_v: th, height_agl: &z, u: &u, v: &zero, tke: Some(tke),
                psfc: &[98_000.0], u10: &[2.0], v10: &[0.0], ust: Some(&[ust]), t2: Some(&[293.0]), q2: Some(&[0.0]),
                hfx, qfx: None, lh: Some(&[0.0]) }, method).unwrap()
        };
        let cold: Option<&[f32]> = Some(&[-20.0]);
        let (night, method) = run(&th, &[0.05; 6], 0.1, cold, None);
        assert_eq!(method, GustMethod::Lower);
        assert!(night[0] < 4.0, "calm night gust {}", night[0]);
        // The same winds in a well-mixed afternoon layer do come down.
        let mixed = [297.0, 296.9, 296.9, 296.9, 296.9, 303.0];
        let (day, _) = run(&mixed, &[2.0; 6], 0.1, cold, Some(GustMethod::MixedLayerTke));
        assert!(day[0] >= 20.0, "mixed-layer gust {}", day[0]);
        // Without the fluxes there is no second gust to be lower than; with them a weak friction lets little through.
        assert_eq!(run(&mixed, &[2.0; 6], 0.1, None, None), (day.clone(), GustMethod::MixedLayerTke));
        let (through, _) = run(&mixed, &[2.0; 6], 0.1, cold, None);
        assert!((through[0] - 2.771).abs() < 1e-4, "10 m wind and 7.71 u*: {}", through[0]);
        assert_eq!(run(&mixed, &[2.0; 6], 2.4, cold, None).0, day);
    }

    /// A YSU frame has no turbulence of its own: with the surface layer's the same mixed afternoon can bring the same wind
    /// down, as far as the ground's own turbulence lets it, and the calm night keeps its 10 m wind.
    #[test]
    fn a_frame_without_turbulence_gets_the_surface_layers() {
        let z = [20.0f32, 80.0, 180.0, 300.0, 500.0, 900.0];
        let u = [3.0f32, 7.0, 14.0, 20.0, 16.0, 12.0];
        let zero = [0.0f32; 6];
        let run = |th: &[f32], ust: f32, hfx: f32, method| {
            plane(&GustInputs { cells: 1, nz: 6, theta_v: th, height_agl: &z, u: &u, v: &zero, tke: None,
                psfc: &[98_000.0], u10: &[2.0], v10: &[0.0], ust: Some(&[ust]), t2: Some(&[296.0]), q2: Some(&[0.0]),
                hfx: Some(&[hfx]), qfx: None, lh: Some(&[0.0]) }, method).unwrap()
        };
        let mixed = [297.0f32, 296.9, 296.9, 296.9, 296.9, 303.0];
        let (day, method) = run(&mixed, 1.5, 300.0, None);
        assert!(method == GustMethod::Lower && day[0] > 13.0 && day[0] < 20.0, "{day:?}");
        assert_eq!(run(&mixed, 2.4, 300.0, None).0, [20.0]);
        let (night, _) = run(&[297.0, 299.0, 302.0, 305.0, 306.0, 309.0], 0.1, -20.0, None);
        assert!(night[0] < 4.0, "calm night gust {}", night[0]);
        let (named, method) = run(&mixed, 0.4, 300.0, Some(GustMethod::Similarity));
        assert!(method == GustMethod::Similarity && named[0] < 15.0);
        assert_eq!(run(&mixed, 0.4, 300.0, None).0, named);
        // 3.75 u*^2, and at 80 m under 300 W m-2 the free convection part beside it.
        let s = SurfaceFluxes { psfc: &[98_000.0], t2: &[296.0], q2: &[0.0], ust: &[0.4], hfx: &[300.0], qfx: None, lh: Some(&[0.0]) };
        let e = surface_energy(1, 2, |k, _| [0.0, 80.0][k], &s).unwrap();
        assert!((e[0] - 0.6).abs() < 1e-6 && (e[1] - 0.6 - 0.417).abs() < 0.01, "{e:?}");
        assert!(surface_energy(1, 2, |_, _| 1.0, &SurfaceFluxes { lh: None, ..s }).is_none());
    }

    /// MYNN histories hold a TKE_PBL that is zero everywhere beside the QKE the scheme evolves.
    #[test]
    fn a_dead_tke_carrier_is_passed_over_for_qke() {
        let read = |tke: Vec<f32>, qke: Option<Vec<f32>>| choose_tke(2, 2, move |n| Ok(if n == "QKE" { qke.clone() } else { Some(tke.clone()) })).unwrap();
        let (v, name) = read(vec![0.0; 6], Some(vec![2.0, 4.0, 6.0, 8.0])).unwrap();
        assert_eq!((v, name), (vec![1.0, 2.0, 3.0, 4.0], "QKE / 2"));
        assert!(read(vec![0.0; 6], None).is_none(), "zero everywhere is no turbulence carrier");
        // One start value on the layers under the writer's zero top face: Shin-Hong in every frame, BouLac, GBM and UW in
        // the first.
        assert!(read(vec![0.005, 0.005, 0.005, 0.005, 0.0, 0.0], None).is_none(), "a start value is no turbulence");
        assert_eq!(read(vec![1.0, 1.0, 3.0, 3.0, 5.0, 5.0], None).unwrap().0, vec![2.0, 2.0, 4.0, 4.0]);
    }
}
