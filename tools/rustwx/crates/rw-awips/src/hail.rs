//! Hail size: from the particle size distribution, and from reflectivity the
//! way the observed product is made.

/// The number concentration above the reported diameter, m-3: the engine's
/// own PSD hail diagnostic (docs/public/HAIL-DIAMETER.md) uses the same.
pub const TAIL_NUMBER_M3: f32 = 5.0e-4;
/// Hail is ice 5 mm or larger (AMS Glossary of Meteorology, "hail").
pub const HAIL_MIN_DIAMETER_M: f32 = 0.005;
/// Density of solid hail, kg m-3.  The size reported is that of a stone of
/// this density with the particle's mass.  P3 gives one ice a density that
/// falls with size unless it is fully rimed, so its maximum dimension would
/// call a 3 cm snow aggregate (0.02 g) hail; its mass does not.
pub const HAIL_DENSITY: f32 = 900.0;

/// A stated choice: P3 ice counts as hail only where rime is at least half of
/// its mass.
pub const HAIL_MIN_RIME: f32 = 0.5;

/// `MP_PHYSICS` the forecast's own size-distribution hail diagnostic fills
/// HAIL_MAXK1 and HAIL_MAX2D for: the rows of gpuwm/core/hail.py PSD_ROWS, the
/// further schemes of WRF's diagnostic package (gpuwm/core/nwp_diagnostics.py)
/// and TEMPO's own (900).
pub const PSD_SCHEMES: &[i32] = &[2, 6, 7, 8, 9, 10, 16, 18, 24, 26, 27, 28, 38, 40, 56, 97, 106, 900];

const MAX_BINS: usize = 256;

/// Collects one cell's ice distribution and returns its largest hailstone.
///
/// Bins arrive in rising diameter, so in rising mass.  The answer is the
/// solid-ice diameter of the particle that has [`TAIL_NUMBER_M3`] particles
/// above it; several populations (P3's two ice categories) give the larger of
/// their answers.
pub struct HailScan {
    /// Solid-ice equivalent diameter, m.
    diameter: [f32; MAX_BINS],
    number: [f32; MAX_BINS],
    count: usize,
    best: f32,
}

impl Default for HailScan {
    fn default() -> Self {
        Self::new()
    }
}

impl HailScan {
    pub fn new() -> Self {
        Self { diameter: [0.0; MAX_BINS], number: [0.0; MAX_BINS], count: 0, best: 0.0 }
    }

    pub fn begin(&mut self) {
        self.count = 0;
    }

    pub fn bin(&mut self, diameter_m: f32, number_m3: f32, density: f32) {
        if self.count < MAX_BINS {
            (self.diameter[self.count], self.number[self.count]) = (diameter_m * (density / HAIL_DENSITY).cbrt(), number_m3);
            self.count += 1;
        }
    }

    pub fn end(&mut self) {
        let mut above = 0.0f32;
        for k in (0..self.count).rev() {
            if self.diameter[k] < HAIL_MIN_DIAMETER_M {
                break;
            }
            let next = above + self.number[k];
            if next >= TAIL_NUMBER_M3 {
                // The bin where the count crosses the threshold holds the
                // answer between its neighbours' diameters, in log diameter.
                let mut d = self.diameter[k];
                if k + 1 < self.count && above > 0.0 {
                    let w = (TAIL_NUMBER_M3.ln() - above.ln()) / (next.ln() - above.ln());
                    d = self.diameter[k + 1] * (self.diameter[k] / self.diameter[k + 1]).powf(w);
                }
                self.best = self.best.max(d.max(HAIL_MIN_DIAMETER_M));
                break;
            }
            above = next;
        }
        self.count = 0;
    }

    /// Metres; 0 where no hail reaches the threshold.
    pub fn diameter(&self) -> f32 {
        self.best
    }
}

/// Witt et al. (1998, Wea. Forecasting 13, 286-303): severe hail index,
/// probability of severe hail and maximum expected hail size of one column.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Witt {
    pub shi: f32,
    pub posh: f32,
    pub mesh_mm: f32,
}

/// The height (m above ground) where temperature falls through `target_k`
/// going up, the highest such crossing; `None` where the column never is that
/// warm.
pub fn isotherm_height(temperature: &dyn Fn(usize) -> f64, height: &dyn Fn(usize) -> f64, nz: usize, target_k: f64) -> Option<(usize, f64)> {
    for k in (0..nz.saturating_sub(1)).rev() {
        let (a, b) = (temperature(k), temperature(k + 1));
        if a >= target_k && b < target_k {
            let w = (a - target_k) / (a - b);
            return Some((k, height(k) + w * (height(k + 1) - height(k))));
        }
    }
    None
}

/// `dbz(k)` and `height(k)` (m above ground) from the ground up.
pub fn witt(dbz: &dyn Fn(usize) -> f32, height: &dyn Fn(usize) -> f64, nz: usize, h0: f64, hm20: f64) -> Witt {
    let flux = |z: f32| -> f64 {
        let weight = ((z - 40.0) / 10.0).clamp(0.0, 1.0);
        if weight == 0.0 { 0.0 } else { 5.0e-6 * 10f64.powf(0.084 * f64::from(z)) * f64::from(weight) }
    };
    let thermal = |h: f64| if hm20 > h0 { ((h - h0) / (hm20 - h0)).clamp(0.0, 1.0) } else { f64::from(u8::from(h > h0)) };
    let mut shi = 0f64;
    for k in 0..nz {
        // Each level stands for the layer halfway to its neighbours, as the
        // algorithm gives each tilt's component its own depth.
        let low = if k == 0 { height(0) } else { 0.5 * (height(k - 1) + height(k)) };
        let high = if k + 1 == nz { height(k) } else { 0.5 * (height(k) + height(k + 1)) };
        if high > h0 {
            let z = dbz(k);
            if z.is_finite() {
                shi += thermal(height(k)) * flux(z) * (high - low.max(h0));
            }
        }
    }
    shi *= 0.1;
    if shi <= 0.0 {
        return Witt::default();
    }
    // The warning threshold falls with the melting level; the paper's fit is
    // in km above the radar, floored at 20.
    let threshold = (57.5 * h0 / 1000.0 - 121.0).max(20.0);
    Witt { shi: shi as f32, posh: (29.0 * (shi / threshold).ln() + 50.0).clamp(0.0, 100.0) as f32, mesh_mm: (2.54 * shi.sqrt()) as f32 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// N(D) = n exp(-L D) with constant density has D = ln(n/(L T))/L.
    #[test]
    fn the_tail_diameter_matches_the_analytic_exponential() {
        let (n0, lambda) = (4.0e4f64, 300.0f64);
        let exact = (n0 / lambda / f64::from(TAIL_NUMBER_M3)).ln() / lambda;
        let step = (0.08f64 / 2.0e-6).ln() / 191.0;
        let mut scan = HailScan::new();
        let fill = |scan: &mut HailScan, density: &dyn Fn(f64) -> f64| {
            scan.begin();
            for k in 0..192 {
                let d = 2.0e-6 * (step * k as f64).exp();
                scan.bin(d as f32, (n0 * (-lambda * d).exp() * d * step) as f32, density(d) as f32);
            }
            scan.end();
        };
        fill(&mut scan, &|_| 900.0);
        assert!((f64::from(scan.diameter()) / exact - 1.0).abs() < 0.03, "{} {exact}", scan.diameter());
        // Stones of half the density are the same mass at 0.79 of the size.
        let mut light = HailScan::new();
        fill(&mut light, &|_| 450.0);
        assert!((f64::from(light.diameter()) / exact - 0.7937).abs() < 0.03);
        // The same sizes as unrimed aggregates (P3's m = 0.0121 D^1.9): 4 cm
        // across, and not hail.
        let mut snow = HailScan::new();
        fill(&mut snow, &|d| 0.0121 * d.powf(1.9) / (std::f64::consts::PI / 6.0 * d.powi(3)));
        assert_eq!(snow.diameter(), 0.0);
    }

    /// Graupel under 5 mm is not hail, whatever its number.
    #[test]
    fn small_dense_ice_is_not_hail() {
        let mut scan = HailScan::new();
        scan.begin();
        scan.bin(0.003, 100.0, 900.0);
        scan.bin(0.0049, 100.0, 900.0);
        scan.end();
        assert_eq!(scan.diameter(), 0.0);
    }

    /// A 1 km deep 60 dBZ layer above the -20 C height, worked by hand:
    /// E = 5e-6 * 10^5.04 = 0.5482; SHI = 0.1 * 0.5482 * 1000 = 54.8;
    /// MESH = 2.54 * sqrt(54.8) = 18.8 mm.
    #[test]
    fn mesh_matches_a_hand_worked_column() {
        let height = |k: usize| 500.0 * k as f64;
        let dbz = |k: usize| if (16..18).contains(&k) { 60.0 } else { 10.0 };
        let w = witt(&dbz, &height, 30, 4000.0, 7000.0);
        assert!((w.shi - 54.82).abs() < 0.1, "{w:?}");
        assert!((w.mesh_mm - 18.81).abs() < 0.05, "{w:?}");
        // WT = 57.5 * 4 - 121 = 109; POSH = 29 ln(54.82/109) + 50 = 30.1 %.
        assert!((w.posh - 30.07).abs() < 0.2, "{w:?}");
        // The same echo below the melting level is rain.
        let rain = |k: usize| if (2..4).contains(&k) { 60.0 } else { 10.0 };
        assert_eq!(witt(&rain, &height, 30, 4000.0, 7000.0), Witt::default());
    }

    #[test]
    fn the_isotherm_is_the_highest_crossing() {
        // An inversion crosses 0 C three times; the top one is the melting
        // level a radar sees.
        let t = [274.0f64, 272.0, 275.0, 271.0, 250.0];
        let (k, z) = isotherm_height(&|k| t[k], &|k| 1000.0 * k as f64, 5, 273.15).unwrap();
        assert_eq!(k, 2);
        assert!((z - 2462.5).abs() < 1.0, "{z}");
        assert!(isotherm_height(&|_| 260.0, &|k| k as f64, 5, 273.15).is_none());
    }
}
