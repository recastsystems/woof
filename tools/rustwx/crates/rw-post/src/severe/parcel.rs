//
// The parcels and the CAPE/CIN/LCL fields (CPU reference, f64).
//
// The ascent, CAPE and CIN are the maps' and the soundings' (sharppy.rs), so a cell reads the same on all three.
// - Surface-based: the 2 m temperature and dewpoint at the ground.
// - Mixed layer: mean potential temperature and mixing ratio of the lowest 100 hPa by mass, brought to the ground.
// - Most unstable: every hPa of the lowest 300 hPa, the parcel warmest when brought moist to 1000 hPa; its CAPE is
//   never below the surface parcel's.
// - Best of six 30 hPa layer means in the lowest 180 hPa: the one of highest theta-e (D13).
// - No LFC: CAPE 0, CIN missing (NaN): CIN is the work needed to reach an LFC the parcel does not have.
// LCL heights: Bolton, Mon. Wea. Rev. 108 (1980) eq. 21; p_lcl = p0 (T_lcl/T0)^(cp/Rd).

use crate::math as m;

use super::sharppy::{Sounding, parcel_dewpoint};
use super::thermo::*;

/// One column in f64, mass levels bottom to top, interfaces ground to top.
#[derive(Clone, Debug, Default)]
pub struct Column {
    pub p: Vec<f64>,
    pub tk: Vec<f64>,
    pub r: Vec<f64>,
    pub p_int: Vec<f64>,
    pub z_int: Vec<f64>,
    pub zsfc: f64,
    pub psfc: f64,
    pub t2: f64,
    pub q2: f64,
    pub p2: f64,
}

impl Column {
    #[inline]
    fn nz(&self) -> usize {
        self.p.len()
    }

    /// Pressure-weighted mean theta and mixing ratio over the pressure layer
    /// [p_top, p_bot], each mass level standing for its own model layer
    /// between interfaces.
    fn layer_mean(&self, p_top: f64, p_bot: f64) -> (f64, f64) {
        let (mut w, mut sth, mut sr) = (0.0, 0.0, 0.0);
        for k in 0..self.nz() {
            let lo = self.p_int[k].min(p_bot);
            let hi = self.p_int[k + 1].max(p_top);
            let overlap = lo - hi;
            if overlap > 0.0 {
                w += overlap;
                sth += overlap * theta(self.tk[k], self.p[k]);
                sr += overlap * self.r[k].max(0.0);
            }
        }
        if w > 0.0 { (sth / w, sr / w) } else { (f64::NAN, f64::NAN) }
    }
}

/// LCL temperature and pressure of a parcel; a supersaturated start is
/// saturated where it stands.
#[inline]
pub fn lcl(p_o: f64, t_o: f64, r_o: f64) -> (f64, f64) {
    let t_l = lcl_temperature(t_o, r_o, p_o);
    if t_l >= t_o { (t_o, p_o) } else { (t_l, p_o * m::pow(t_l / t_o, 1.0 / KAPPA)) }
}

/// Height above ground of a parcel's LCL, interpolating interface height
/// linearly in ln p.  0 when the LCL is at or below the start; missing when
/// it lies above the model top, and for a parcel with no vapour (a dry
/// parcel never condenses, so it has no LCL).
pub fn lcl_height_agl(col: &Column, p_o: f64, t_o: f64, r_o: f64) -> f64 {
    if !(p_o.is_finite() && t_o.is_finite() && r_o > 0.0) {
        return f64::NAN;
    }
    let (_, p_lcl) = lcl(p_o, t_o, r_o);
    if p_lcl >= p_o || p_lcl >= col.p_int[0] {
        return 0.0;
    }
    let nz = col.nz();
    if p_lcl < col.p_int[nz] {
        return f64::NAN;
    }
    for k in 0..nz {
        let (pa, pb) = (col.p_int[k], col.p_int[k + 1]);
        if p_lcl <= pa && p_lcl > pb {
            let w = m::ln(pa / p_lcl) / m::ln(pa / pb);
            let z = col.z_int[k] + (col.z_int[k + 1] - col.z_int[k]) * w;
            return (z - col.zsfc).max(0.0);
        }
    }
    // p_lcl equals the top interface pressure exactly.
    (col.z_int[nz] - col.zsfc).max(0.0)
}

/// Parcel results for one column: [sbcape, sbcin, mlcape, mlcin, mucape,
/// mucin, cape_best180, cin_best180, lcl_height, sb_lcl_height].
pub fn parcels(col: &Column) -> [f64; 10] {
    let mut out = [f64::NAN; 10];
    let snd = Sounding::new(col);
    if snd.n < 2 {
        return out;
    }
    let (c, n) = snd.lift(snd.ground());
    out[0] = c;
    out[1] = n;
    out[9] = lcl_height_agl(col, col.p2, col.t2, col.q2);

    let (c, n) = snd.lift(snd.mixed_layer());
    out[2] = c;
    out[3] = n;

    // Most unstable: kept only when its CAPE is above the surface parcel's, so MUCAPE is never below SBCAPE.
    (out[4], out[5]) = (out[0], out[1]);
    let (c, n) = snd.lift(snd.most_unstable());
    if c > out[4] {
        out[4] = c;
        out[5] = n;
    }

    let pg = col.p_int[0];
    // Best of six 30 hPa layers in the lowest 180 hPa; layer 0 also gives
    // the lcl_height parcel.
    let mut best = (f64::NEG_INFINITY, 0.0, 0.0, 0.0);
    for i in 0..6 {
        let p_bot = pg - 3000.0 * i as f64;
        let (th, r) = col.layer_mean(p_bot - 3000.0, p_bot);
        let pm = p_bot - 1500.0;
        let t = temperature_from_theta(th, pm);
        let te = theta_e_parcel(t, pm, r.max(R_FLOOR));
        if i == 0 {
            out[8] = lcl_height_agl(col, col.psfc, temperature_from_theta(th, col.psfc), r);
        }
        if te > best.0 {
            best = (te, pm, t, r);
        }
    }
    if best.0.is_finite() {
        let (p, t) = (best.1 / 100.0, best.2 - 273.15);
        let (c, n) = snd.lift((p, t, parcel_dewpoint(best.3, p, t)));
        out[6] = c;
        out[7] = n;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::sharppy::environment_against_parcel;
    use super::*;

    /// A thin buoyant layer just above the LCL, a 3 K cap from 900 to 800 hPa, then a deep buoyant layer: the deep
    /// layer is dominant, so CAPE is its area alone and CIN is everything negative below ITS LFC, the cap included
    /// (Rd x 3 K x ln(900/800) is about -100 J/kg). The first-LFC rule gave a CIN of a few J/kg here.
    #[test]
    fn cin_counts_the_cap_under_the_dominant_layer() {
        let d = |p: f64| {
            if p > 960.0 {
                0.2
            } else if p > 905.0 {
                -0.3
            } else if p > 795.0 {
                3.0
            } else if p > 300.0 {
                -4.0
            } else {
                6.0
            }
        };
        let col = environment_against_parcel(d);
        let [cape, cin, ..] = parcels(&col);
        assert!(cape > 1000.0, "the deep layer's CAPE, got {cape}");
        assert!(cin < -90.0 && cin > -160.0, "CIN includes the cap, got {cin}");
    }

    /// A shallow cloud: free just above the LCL, stopped at 850 hPa by a warm layer, far colder than its surroundings
    /// to the top. CIN is the few J/kg below the LFC, not the stable air above the EL.
    #[test]
    fn shallow_cloud_cin_is_below_its_lfc() {
        let [cape, cin, ..] = parcels(&environment_against_parcel(|p| if p > 960.0 { 0.2 } else if p > 850.0 { -0.5 } else { 8.0 }));
        assert!(cape > 1.0 && cape < 100.0, "shallow CAPE, got {cape}");
        assert!(cin <= 0.0 && cin > -20.0, "CIN below the LFC only, got {cin}");
    }

    /// No positively buoyant layer: no LFC, so CAPE 0 and CIN missing (it was 0).
    #[test]
    fn no_lfc_gives_cin_missing() {
        let [cape, cin, ..] = parcels(&environment_against_parcel(|_| 2.0));
        assert_eq!(cape, 0.0);
        assert!(cin.is_nan(), "CIN without an LFC, got {cin}");
    }

    /// A warm, moist shelter parcel over a cooler lowest level (an afternoon surface layer): the most unstable parcel
    /// is the surface one. An elevated moist layer over a cool surface still wins.
    #[test]
    fn most_unstable_cape_is_never_below_surface_cape() {
        let mut col = environment_against_parcel(|p| if p > 905.0 { 0.2 } else if p > 300.0 { -3.0 } else { 6.0 });
        let out = parcels(&col);
        assert!(out[0] > 500.0, "the case needs surface CAPE, got {}", out[0]);
        assert_eq!((out[4], out[5]), (out[0], out[1]), "MU is the surface parcel here");
        // 880 hPa: a warmer, wetter layer than the surface's.
        (col.tk[12], col.r[12]) = (295.0, 0.018);
        let out = parcels(&col);
        assert!(out[4] > out[0], "MU {} against SB {}", out[4], out[0]);
    }

    /// The mixed layer is the lowest 100 hPa by mass: a moist skin 5 hPa deep weighs a twentieth of it, however many
    /// levels the model puts there.
    #[test]
    fn the_mixed_layer_weighs_by_mass() {
        let mut col = environment_against_parcel(|_| 1.0);
        let dry = 0.006;
        col.r.iter_mut().for_each(|r| *r = dry);
        // Ten extra levels in the lowest 5 hPa hold the ground's 17 g/kg.
        for k in 0..10 {
            let p = col.psfc - 50.0 * (k + 1) as f64;
            col.p.insert(k, p);
            col.tk.insert(k, col.t2);
            col.r.insert(k, col.q2);
        }
        col.p.retain(|p| *p < col.psfc - 0.0);
        super::super::sharppy::heights(&mut col);
        let snd = Sounding::new(&col);
        let (p, t, td) = snd.mixed_layer();
        let r = 1000.0 * rsat(td + 273.15, p * 100.0);
        assert!(t < 30.0 && r > 6.0 && r < 7.4, "mean mixing ratio {r} g/kg: the skin's share is about a twentieth of 11");
    }
}
