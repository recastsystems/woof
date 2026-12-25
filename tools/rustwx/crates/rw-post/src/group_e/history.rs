//
// WOOF post-processor, group E: read the 2D carriers (and TKE) group E needs
// from a
// WRF-format WOOF history (variable names per the WRF ARW user's guide and
// spec 3.1), first time record.

use super::Carriers;

/// Owned carriers of one frame.
#[derive(Clone, Debug, Default)]
pub struct OwnedCarriers {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub vars: std::collections::BTreeMap<&'static str, Vec<f32>>,
    /// Where TKE came from (`TKE_PBL`, `QKE / 2`), when present.
    pub tke_source: Option<&'static str>,
    pub valid_time: String,
}

const REQUIRED: [&str; 5] = ["HGT", "PSFC", "U10", "V10", "XLAT"];
const OPTIONAL: [&str; 10] = ["UST", "T2", "TH2", "Q2", "HFX", "QFX", "LH", "SINALPHA", "COSALPHA", "PBLH"];

/// Turbulent kinetic energy on mass levels, with where it came from.
///
/// MYNN carries its turbulence as `QKE` (twice the TKE) and leaves `TKE_PBL`
/// at its zero start, in WRF as here, so `QKE` comes first.  A field that
/// still holds one start value was never written by its scheme and is not
/// turbulence ([`super::gust::written`]): it is passed over and the frame's
/// gust takes the surface layer's ([`OwnedCarriers::fill_surface_energy`]).
/// Breakage (3.0.19 and earlier): every MYNN history carries both, `TKE_PBL`
/// was read, and the gust of a 3 km derecho was 19.4 m/s where QKE gives 21.6.
fn turbulence(
    qke: bool,
    tke_pbl: bool,
    ncell: usize,
    nz: usize,
    read: impl Fn(&str) -> Result<Vec<f32>, String>,
) -> Result<(Option<Vec<f32>>, Option<&'static str>), String> {
    use super::gust::written as carried;
    if qke {
        let q = read("QKE")?;
        if carried(&q) {
            return Ok((Some(q.into_iter().map(|x| x * 0.5).collect()), Some("QKE / 2")));
        }
    }
    if tke_pbl {
        let tke = read("TKE_PBL")?;
        if carried(&tke) {
            if tke.len() != ncell * (nz + 1) {
                return Ok((Some(tke), Some("TKE_PBL")));
            }
            // WRF writes TKE_PBL on the full (w) levels, bottom_top_stag;
            // group E prices the mass levels, so each layer takes the mean of
            // its two bounding interfaces.  Breakage (2.9.2 box door test):
            // `gpuwm export-grib2` of a 3 km HRRR-recipe run refused "TKE has
            // 119637840 values, the grid needs 117292000" (1988 x 1180 x 51
            // against x 50) and wrote nothing.
            let layers = (0..ncell * nz).map(|i| 0.5 * (tke[i] + tke[i + ncell])).collect();
            return Ok((Some(layers), Some("TKE_PBL (layer mean of the full levels)")));
        }
    }
    Ok((None, None))
}

impl OwnedCarriers {
    /// Reads a history file.
    pub fn read(path: &std::path::Path) -> Result<Self, String> {
        let f = netcrust::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let dim = |name: &str| f.dimension(name).map(|d| d.len()).ok_or_else(|| format!("dimension {name} absent"));
        let nx = dim("west_east")?;
        let ny = dim("south_north")?;
        let nz = dim("bottom_top")?;
        let read = |name: &str| -> Result<Vec<f32>, String> {
            f.read_f64_first_record_or_all(name)
                .map(|v| v.into_iter().map(|x| x as f32).collect())
                .map_err(|e| format!("read {name}: {e}"))
        };
        // Every carrier on its own core with its own handle (no single-CPU
        // path): the serial reads held one core while the card waited.
        use rayon::prelude::*;
        let present: Vec<&'static str> = REQUIRED.iter().copied().chain(OPTIONAL.iter().copied().filter(|n| f.variable(n).is_some())).collect();
        let read_own = |name: &str| -> Result<Vec<f32>, String> {
            let g = netcrust::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
            let fill = g.variable(name).and_then(|v| v.attribute("_FillValue").and_then(|a| a.as_f64()));
            g.read_f64_first_record_or_all(name)
                .map(|v| v.into_iter().map(|x| if Some(x) == fill { f32::NAN } else { x as f32 }).collect())
                .map_err(|e| format!("read {name}: {e}"))
        };
        let mut vars = std::collections::BTreeMap::new();
        for (name, v) in present.iter().zip(present.par_iter().map(|n| read_own(n)).collect::<Vec<_>>()) {
            vars.insert(*name, v?);
        }
        let has = |name: &str| f.variable(name).is_some();
        let (tke, tke_source) = turbulence(has("QKE"), has("TKE_PBL"), nx * ny, nz, read)?;
        if let Some(tke) = tke {
            vars.insert("TKE", tke);
        }
        let valid_time = crate::history::read_times(&f)
            .ok()
            .and_then(|v| v.into_iter().next())
            .unwrap_or_default();
        Ok(Self { nx, ny, nz, vars, tke_source, valid_time })
    }

    fn get(&self, name: &str) -> Option<&[f32]> {
        self.vars.get(name).map(Vec::as_slice)
    }

    /// The surface layer's turbulence energy for a frame whose scheme carries none, as the map's gust takes it
    /// ([`super::gust::surface_energy`]).
    pub fn fill_surface_energy(&mut self, state: &crate::state::ColumnState) {
        use super::gust::{SURFACE_ENERGY, SurfaceFluxes, surface_energy};
        if self.vars.contains_key("TKE") {
            return;
        }
        let (Some(hgt), Some(psfc), Some(t2), Some(q2), Some(ust), Some(hfx)) =
            (self.get("HGT"), self.get("PSFC"), self.get("T2"), self.get("Q2"), self.get("UST"), self.get("HFX"))
        else {
            return;
        };
        let height = |k: usize, c: usize| f64::from(state.at(crate::state::MassState::ZMass, k, c)) - f64::from(hgt[c]);
        let s = SurfaceFluxes { psfc, t2, q2, ust, hfx, qfx: self.get("QFX"), lh: self.get("LH") };
        if let Some(energy) = surface_energy(self.nx * self.ny, self.nz, height, &s) {
            self.vars.insert("TKE", energy);
            self.tke_source = Some(SURFACE_ENERGY);
        }
    }

    /// Borrowed carriers over Group A's shared state of the same frame.
    #[must_use]
    pub fn carriers<'a>(&'a self, state: &'a crate::state::ColumnState) -> Carriers<'a> {
        let r = |n: &str| self.get(n).expect("required carrier was read");
        Carriers {
            nx: self.nx,
            ny: self.ny,
            nz: self.nz,
            state,
            tke: self.get("TKE"),
            hgt: r("HGT"),
            psfc: r("PSFC"),
            u10: r("U10"),
            v10: r("V10"),
            ust: self.get("UST"),
            t2: self.get("T2"),
            th2: self.get("TH2"),
            q2: self.get("Q2"),
            hfx: self.get("HFX"),
            qfx: self.get("QFX"),
            lh: self.get("LH"),
            sinalpha: self.get("SINALPHA"),
            cosalpha: self.get("COSALPHA"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::turbulence;

    fn pick(qke: Option<Vec<f32>>, tke: Option<Vec<f32>>) -> (Option<Vec<f32>>, Option<&'static str>) {
        turbulence(qke.is_some(), tke.is_some(), 1, 2, |name| {
            Ok(if name == "QKE" { qke.clone().unwrap() } else { tke.clone().unwrap() })
        })
        .unwrap()
    }

    /// The GRIB2 file's gust of a frame without turbulence energy is the map's.
    #[test]
    fn a_frame_without_turbulence_gets_the_gust_of_its_map() {
        use crate::group_e::{GustMethod, Options, compute_cpu, gust::{GustInputs, plane}};
        use crate::state::{ColumnState, MassState as M, Shape};
        let z = [20.0f32, 80.0, 180.0, 300.0, 500.0, 900.0];
        let (th, u) = ([297.0f32, 296.9, 296.9, 296.9, 296.9, 303.0], [3.0f32, 7.0, 14.0, 20.0, 16.0, 12.0]);
        let shape = Shape { nx: 1, ny: 1, nz: 6 };
        let mut state = ColumnState { shape, mass: vec![0.0; M::COUNT * 6], interface: vec![0.0; 14] };
        for k in 0..6 {
            for (slot, value) in [(M::ThetaV, th[k]), (M::Tk, th[k] - 0.0098 * z[k]), (M::P, 98_000.0 - 11.0 * z[k]), (M::ZMass, 1500.0 + z[k]), (M::U, u[k])] {
                state.mass[slot as usize * 6 + k] = value;
            }
        }
        let surface = [("HGT", 1500.0f32), ("PSFC", 98_000.0), ("U10", 2.0), ("V10", 0.0), ("UST", 2.4), ("T2", 296.0),
            ("Q2", 0.0), ("HFX", 300.0), ("LH", 0.0)];
        let vars = surface.iter().map(|(name, value)| (*name, vec![*value])).collect();
        let mut owned = super::OwnedCarriers { nx: 1, ny: 1, nz: 6, vars, tke_source: None, valid_time: Default::default() };
        owned.fill_surface_energy(&state);
        assert_eq!(owned.tke_source, Some(crate::group_e::gust::SURFACE_ENERGY));
        let exported = compute_cpu(&owned.carriers(&state), Options { earth_winds: false, gust: GustMethod::Lower }).unwrap();
        let v = |name: &str| owned.get(name);
        let (map, _) = plane(&GustInputs { cells: 1, nz: 6, theta_v: &th, height_agl: &z, u: &u, v: &[0.0; 6], tke: None,
            psfc: v("PSFC").unwrap(), u10: v("U10").unwrap(), v10: v("V10").unwrap(), ust: v("UST"), t2: v("T2"), q2: v("Q2"),
            hfx: v("HFX"), qfx: None, lh: v("LH") }, None).unwrap();
        assert_eq!((exported.plane("gust").unwrap()[0], map[0]), (20.0, 20.0));
    }

    #[test]
    fn mynn_turbulence_is_qke_not_its_zero_tke_pbl() {
        assert_eq!(pick(Some(vec![4.0, 2.0]), Some(vec![0.0; 3])), (Some(vec![2.0, 1.0]), Some("QKE / 2")));
        assert_eq!(pick(None, Some(vec![3.0, 1.0, 0.0])), (Some(vec![2.0, 0.5]), Some("TKE_PBL (layer mean of the full levels)")));
        assert_eq!(pick(None, Some(vec![3.0, 1.0])), (Some(vec![3.0, 1.0]), Some("TKE_PBL")));
    }

    #[test]
    fn a_field_its_scheme_never_wrote_is_not_turbulence() {
        assert_eq!(pick(None, Some(vec![0.0; 3])), (None, None));
        assert_eq!(pick(None, Some(vec![0.005, 0.005, 0.0])), (None, None));
        assert_eq!(pick(Some(vec![0.0; 2]), Some(vec![1.0, 2.0, 1.0])).1, Some("TKE_PBL (layer mean of the full levels)"));
    }
}
