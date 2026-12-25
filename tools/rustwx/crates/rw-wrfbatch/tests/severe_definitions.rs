//! The severe-weather maps of a frame whose column is known, against their published definitions.
mod column_fixture;

use column_fixture::{Frame, G, RD, folder, planes};

/// A warm, moist layer under a lid, 2 m vapour 15 g/kg: about -100 J/kg of surface CIN.
fn capped(z: f64) -> f64 {
    match z {
        z if z < 1000.0 => 301.5 - 0.0090 * z,
        z if z < 1400.0 => 292.5 + 0.0080 * (z - 1000.0),
        z if z < 11_500.0 => 295.7 - 0.0076 * (z - 1400.0),
        _ => 218.94,
    }
}

fn moist(z: f64) -> f64 {
    if z < 1000.0 { 0.0150 } else { 0.0150 * (-(z - 1000.0) / 1500.0).exp() }
}

/// A wind that turns and strengthens with height above the ground, 55 % of its 100 m value at 10 m.
fn turning(h: f64) -> (f64, f64) {
    let near = if h < 100.0 { 0.55 + 0.45 * (h.max(10.0) / 10.0).ln() / 10f64.ln() } else { 1.0 };
    let u = 2.0 + 22.0 * (1.0 - (-h / 2500.0).exp()) + 0.0012 * h;
    let v = 9.0 + 8.0 * (h / 1000.0) * (-h / 1500.0).exp();
    (near * u, near * v)
}

fn storm_frame(south_lat: f64, wind: &dyn Fn(f64, f64) -> (f64, f64)) -> Frame<'_> {
    Frame { south_lat, west_lon: -98.0, sea_level_pa: 101_300.0, terrain: &|_, _| 0.0, temperature: &capped, vapour: &moist, wind }
}

fn maps(tag: &str, frame: &Frame<'_>, names: &[&str]) -> std::collections::BTreeMap<String, f64> {
    let dir = folder(tag);
    let path = frame.write(&dir);
    let planes = planes(&path, names);
    std::fs::remove_dir_all(&dir).unwrap();
    // Every column is the same one: the middle cell stands for all.
    planes.into_iter().map(|(name, values)| (name, f64::from(values[3 * column_fixture::NX + 3]))).collect()
}

fn close(what: &str, got: f64, want: f64, within: f64) {
    assert!((got - want).abs() <= within, "{what}: {got}, by its definition {want} (allowed {within})");
}

/// 0-6 and 0-1 km bulk shear are the wind at the top less the 10 m wind (Storm Prediction Center: "surface through 6
/// km"). THE BREAKAGE THIS PREVENTS: the maps started from the lowest model level, tens of metres up, while the ensemble
/// maps, the soundings and the GRIB2 file started from 10 m.
#[test]
fn bulk_shear_starts_from_the_10_m_wind() {
    let wind = |_: f64, h: f64| turning(h);
    let got = maps("shear", &storm_frame(35.0, &wind), &["bulk_shear_0_6km", "bulk_shear_0_1km"]);
    let low = turning(10.0);
    for (name, top) in [("bulk_shear_0_6km", 6000.0), ("bulk_shear_0_1km", 1000.0)] {
        let high = turning(top);
        close(name, got[name], (high.0 - low.0).hypot(high.1 - low.1), 0.05);
    }
}

/// The storm motion is Bunkers et al. (2000): the 0-6 km mean wind by height, 7.5 m/s to the right of the shear between
/// the 0-0.5 and 5.5-6 km means. THE BREAKAGE THIS PREVENTS: the maps weighted the mean by pressure and the ensemble maps
/// and the GRIB2 file by height, so one run's 0-1 km helicity read 228 on one and 207 m2/s2 on the other.
#[test]
fn storm_motion_and_helicity_are_bunkers_2000() {
    let wind = |_: f64, h: f64| turning(h);
    let got = maps("motion", &storm_frame(35.0, &wind), &["core:bunkers_rm", "srh_0_1km", "srh_0_3km"]);
    let mean = |low: usize, high: usize| {
        let sum = (low..high).map(|z| turning(z as f64 + 0.5)).fold((0.0, 0.0), |s, w| (s.0 + w.0, s.1 + w.1));
        (sum.0 / (high - low) as f64, sum.1 / (high - low) as f64)
    };
    let (all, foot, head) = (mean(0, 6000), mean(0, 500), mean(5500, 6000));
    let shear = (head.0 - foot.0, head.1 - foot.1);
    let size = shear.0.hypot(shear.1);
    let storm = (all.0 + 7.5 * shear.1 / size, all.1 - 7.5 * shear.0 / size);
    close("storm motion u", got["core:bunkers_rm"], storm.0, 0.05);
    close("storm motion v", got["core:bunkers_rm:v"], storm.1, 0.05);
    for (name, top) in [("srh_0_1km", 1000), ("srh_0_3km", 3000)] {
        let helicity: f64 = (10..top)
            .map(|z| {
                let (a, b) = (turning(z as f64), turning(z as f64 + 1.0));
                (b.0 - storm.0) * (a.1 - storm.1) - (a.0 - storm.0) * (b.1 - storm.1)
            })
            .sum();
        close(name, got[name], helicity, 1.5);
    }
}

/// The fixed-layer significant tornado parameter carries the surface parcel's CIN (Storm Prediction Center: (200 +
/// sbCIN) / 150, 1 above -50 and 0 below -200 J/kg). THE BREAKAGE THIS PREVENTS: the map left the term out, and read a
/// capped place too high; the ensemble maps and the GRIB2 file carried it.
#[test]
fn stp_counts_the_cap() {
    let names = ["stp_fixed", "sbcape", "sbcin", "lcl", "srh_0_1km", "bulk_shear_0_6km"];
    let wind = |_: f64, h: f64| turning(h);
    let mirrored = |_: f64, h: f64| (turning(h).0, -turning(h).1);
    for (hemisphere, got) in [
        ("north", maps("stp", &storm_frame(35.0, &wind), &names)),
        ("south", maps("stp-south", &storm_frame(-35.0, &mirrored), &names)),
    ] {
        let cin = got["sbcin"];
        assert!((-180.0..-70.0).contains(&cin), "{hemisphere}: the column is meant to be capped, CIN {cin}");
        let lcl = ((2000.0 - got["lcl"]) / 1000.0).clamp(0.0, 1.0);
        let shear = got["bulk_shear_0_6km"];
        let shear = if shear < 12.5 { 0.0 } else { shear.min(30.0) / 20.0 };
        let stp = got["sbcape"] / 1500.0 * lcl * (got["srh_0_1km"] / 150.0) * shear * (200.0 + cin) / 150.0;
        assert!(stp > 0.3, "{hemisphere}: {got:?}");
        close(hemisphere, got["stp_fixed"], stp, 2.0e-3 * stp);
    }
}

/// The significant hail parameter is the Storm Prediction Center's: the most unstable parcel's mixing ratio (11 to 13.6
/// g/kg), shear 7 to 27 m/s, 500 hPa temperature no warmer than -5.5 C, over 42,000,000, less where MUCAPE is under
/// 1300 J/kg, the lapse rate under 5.8 C/km or the freezing level under 2400 m. THE BREAKAGE THIS PREVENTS: the map took
/// the 500 hPa mixing ratio, about 1 g/kg, and read a tenth of the parameter everywhere.
#[test]
fn hail_parameter_takes_the_parcels_moisture() {
    let wind = |_: f64, h: f64| turning(h);
    let got = maps("ship", &storm_frame(35.0, &wind),
        &["core:ship", "mucape", "core:lapse_rate_700_500", "temperature_500hpa", "bulk_shear_0_6km", "isotherm_height_0c"]);
    // The most unstable parcel is in the 15 g/kg layer, over the 13.6 g/kg limit.
    let mut ship = got["mucape"] * 13.6 * got["core:lapse_rate_700_500"] * (273.15 - got["temperature_500hpa"]).max(5.5)
        * got["bulk_shear_0_6km"].clamp(7.0, 27.0) / 42.0e6;
    assert!(got["mucape"] > 1300.0 && got["core:lapse_rate_700_500"] > 5.8 && got["isotherm_height_0c"] > 2400.0, "{got:?}");
    assert!(ship > 0.5, "{got:?}");
    ship = ship.max(0.0);
    close("ship", got["core:ship"], ship, 0.01 * ship);
}

/// The wet bulb of air at a pressure above 1000 hPa. THE BREAKAGE THIS PREVENTS: every such place, most lowland and the
/// whole sea, showed the wet bulb the air would have at 1000 hPa, up to 1.2 C too cold at 1030 hPa.
#[test]
fn wet_bulb_above_1000_hpa_is_taken_at_its_own_pressure() {
    let temperature = |z: f64| 293.15 - 0.0065 * z.min(11_000.0);
    let vapour = |z: f64| 0.008 * (-z / 2500.0).exp();
    let calm = |_: f64, _: f64| (3.0, 0.0);
    let frame = Frame { south_lat: 45.0, west_lon: 0.0, sea_level_pa: 103_000.0, terrain: &|_, _| 0.0, temperature: &temperature,
        vapour: &vapour, wind: &calm };
    let got = maps("wetbulb", &frame, &["wetbulb_2m"])["wetbulb_2m"];
    // Up dry to saturation, back down the saturated adiabat in 1 Pa steps (AMS glossary, "pseudoadiabatic").
    let (t, r, p0) = (temperature(2.0), vapour(2.0), frame.pressure(0.0));
    let es = |t: f64| 611.2 * (17.67 * (t - 273.15) / (t - 29.65)).exp();
    let saturated = |t: f64, p: f64| 0.622 * es(t) / (p - es(t));
    let kappa = RD / 1004.5;
    let mut p = p0;
    while saturated(t * (p / p0).powf(kappa), p) > r { p -= 1.0; }
    let mut parcel = t * (p / p0).powf(kappa);
    while p < p0 {
        let (rs, lv) = (saturated(parcel, p), 2.501e6 - 2370.0 * (parcel - 273.15));
        let slope = (RD * parcel + lv * rs) / (1004.5 + lv * lv * rs * 0.622 / (RD * parcel * parcel)) / p;
        parcel += slope;
        p += 1.0;
    }
    assert!(G > 9.8);
    close("wet bulb", got, parcel - 273.15, 0.15);
}

/// Equivalent and wet-bulb potential temperature of the lowest layer, in kelvin: Bolton (1980), and the temperature of
/// saturated air at 1000 hPa with the same equivalent temperature. THE BREAKAGE THIS PREVENTS: both fields had 273.15
/// added to a value already in kelvin (603 K and 565 K in ordinary summer air).
#[test]
fn theta_e_and_theta_w_are_in_kelvin_once() {
    let wind = |_: f64, h: f64| turning(h);
    let frame = storm_frame(35.0, &wind);
    let got = maps("theta", &frame, &["core:theta_e", "core:theta_w"]);
    let vapour_pressure = |t: f64| 611.2 * (17.67 * (t - 273.15) / (t - 29.65)).exp();
    let theta_e = |p: f64, t: f64, r: f64| {
        let e = p * r / (0.6220 + r);
        let x = (e / 611.2).ln();
        let td = 273.15 + 243.5 * x / (17.67 - x);
        let lcl = 56.0 + 1.0 / (1.0 / (td - 56.0) + (t / td).ln() / 800.0);
        t * (1.0e5 / (p - e)).powf(0.2854) * (t / lcl).powf(0.28 * r) * ((3036.0 / lcl - 1.78) * r * (1.0 + 0.448 * r)).exp()
    };
    // The middle of the lowest of the fixture's layers.
    let z = 0.5 * 16_000.0 * (1.0 / column_fixture::NZ as f64).powf(1.5);
    let want = theta_e(frame.pressure(z), capped(z), moist(z));
    close("theta-e", got["core:theta_e"], want, 0.3);
    let saturated = |t: f64| theta_e(1.0e5, t, 0.6220 * vapour_pressure(t) / (1.0e5 - vapour_pressure(t)));
    let (mut low, mut high) = (250.0, 320.0);
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if saturated(middle) < want { low = middle } else { high = middle }
    }
    // (wrf-core descends on SHARPpy's fitted adiabat.)
    close("theta-w", got["core:theta_w"], low, 0.5);
}

/// Updraft helicity worked out from the levels: the curl is per metre on the earth, which is a grid metre over the map
/// factor. THE BREAKAGE THIS PREVENTS: the gradient was divided by the factor where it is multiplied by it, 5 % too
/// large on a 750 m San Francisco grid (0.975) and 10 % too small where the factor is 1.05.
#[test]
fn updraft_helicity_is_per_metre_on_the_earth() {
    let frame = Frame {
        south_lat: 40.0, west_lon: -105.0, sea_level_pa: 101_300.0, terrain: &|y, _| 400.0 - 33.0 * y as f64,
        temperature: &capped, vapour: &moist, wind: &|z, _| (0.005 * z, 0.0),
    };
    let got = maps("uhel", &frame, &["core:uhel"]);
    // Along a level the westerly falls by 0.005 x 33 m/s a row, over 3335.8 m of grid.
    let curl = 0.005 * 33.0 / 3335.8 * column_fixture::MAP_FACTOR;
    close("2-5 km updraft helicity", got["core:uhel"], column_fixture::UPDRAFT * curl * 3000.0, 0.005);
}

/// Srock et al. (2018): the strongest wind of the lowest 500 m times its largest vapour pressure deficit, the air brought
/// down dry-adiabatically to the ground. THE BREAKAGE THIS PREVENTS: one of the two maps titled Hot-Dry-Windy Index was
/// the 10 m wind times the 2 m deficit, 154 on the 21 May 2024 Iowa frame where the index and the other map are 269.
#[test]
fn both_hot_dry_windy_maps_are_the_index() {
    let wind = |_: f64, h: f64| turning(h);
    let frame = storm_frame(35.0, &wind);
    let got = maps("hdw", &frame, &["core:hdw", "hot_dry_windy"]);
    let ground = frame.pressure(0.0);
    let deficit = |z: f64| {
        let t = capped(z) * (ground / frame.pressure(z)).powf(0.2859) - 273.15;
        6.112 * (17.67 * t / (t + 243.5)).exp() - moist(z) * ground / 100.0 / (0.622 + moist(z))
    };
    let largest = |f: &dyn Fn(f64) -> f64| (2..=100).map(|n| f(5.0 * f64::from(n))).fold(0.0, f64::max);
    let want = largest(&|z| turning(z).0.hypot(turning(z).1)) * largest(&deficit);
    close("wrf-core's index", got["core:hdw"], want, 0.01 * want);
    close("the shared index", got["hot_dry_windy"], want, 0.01 * want);
}

/// Esterheld and Giuliano (2008), as the clicked sounding (SHARPpy) reads it: the angle at the 10 m wind on the
/// hodograph, between the storm motion and the 500 m wind; a storm moving farther right makes it larger. THE BREAKAGE
/// THIS PREVENTS: the map drew 180 degrees less the angle, so a place the sounding gave 60 read 120.
#[test]
fn critical_angle_is_the_one_on_the_hodograph() {
    let wind = |_: f64, h: f64| turning(h);
    let got = maps("angle", &storm_frame(35.0, &wind), &["core:critical_angle", "core:bunkers_rm"]);
    let (ground, top) = (turning(10.0), turning(500.0));
    let bearing = |u: f64, v: f64| (v - ground.1).atan2(u - ground.0).to_degrees();
    let want = bearing(top.0, top.1) - bearing(got["core:bunkers_rm"], got["core:bunkers_rm:v"]);
    close("critical angle", got["core:critical_angle"], want, 0.5);
    let (near, far) = (wrf_core::met::wind::critical_angle(5.0, -2.0, 0.0, 0.0, 10.0, 0.0),
        wrf_core::met::wind::critical_angle(5.0, -9.0, 0.0, 0.0, 10.0, 0.0));
    assert!(near < far && far < 90.0, "farther right is larger: {near}, then {far}");
}
