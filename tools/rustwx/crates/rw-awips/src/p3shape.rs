//! The ice size distribution of P3 with a predicted third moment
//! (`mp_physics` 53): lambda and mu from mass, number and the sixth moment.
//!
//! N(D) = N0 D^mu exp(-lambda D) with the scheme's own mass-diameter law m(D).
//! Number, mass and sixth moment fix lambda and mu (the three-moment closure
//! of Milbrandt and Yau 2005, J. Atmos. Sci. 62, 3051-3064, with P3's m(D) in
//! place of a constant density).  Both ratios are monotonic, so two nested
//! bisections solve them; no lookup table is read.

use bowecho_simradar::wrf_band_scattering::IceLaw;

/// The range the scheme allows for mu.
const MU_MAX: f32 = 20.0;
const BINS: usize = 96;

/// One mass law on a logarithmic diameter grid.
struct Grid {
    ln_d: [f32; BINS],
    ln_m: [f32; BINS],
}

impl Grid {
    fn new(law: IceLaw) -> Self {
        // 10 micrometres to 80 mm: the largest diameter of the scattering
        // table, and below the smallest size that carries any ice mass.
        let (a, b) = ((1.0e-5f32).ln(), (0.08f32).ln());
        let step = (b - a) / (BINS - 1) as f32;
        let mut g = Self { ln_d: [0.0; BINS], ln_m: [0.0; BINS] };
        for i in 0..BINS {
            g.ln_d[i] = a + step * i as f32;
            g.ln_m[i] = law.mass(g.ln_d[i].exp()).max(1.0e-30).ln();
        }
        g
    }

    /// (ln mean mass, ln mean D^6) of the distribution.
    fn means(&self, lambda: f32, mu: f32) -> (f32, f32) {
        let mut logs = [0f32; BINS];
        let mut top = f32::NEG_INFINITY;
        for i in 0..BINS {
            // D^mu exp(-lambda D) dD on a logarithmic grid: one more D.
            logs[i] = (mu + 1.0) * self.ln_d[i] - lambda * self.ln_d[i].exp();
            top = top.max(logs[i]);
        }
        let (mut n, mut m, mut z) = (0f64, 0f64, 0f64);
        for i in 0..BINS {
            let w = f64::from((logs[i] - top).exp());
            n += w;
            m += w * f64::from(self.ln_m[i].exp());
            z += w * f64::from((6.0 * self.ln_d[i]).exp());
        }
        ((m / n).ln() as f32, (z / n).ln() as f32)
    }

    fn lambda_for_mass(&self, ln_mean_mass: f32, mu: f32) -> f32 {
        let (mut lo, mut hi) = ((1.0e1f32).ln(), (1.0e7f32).ln());
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            // A larger lambda means smaller particles.
            if self.means(mid.exp(), mu).0 > ln_mean_mass {
                lo = mid
            } else {
                hi = mid
            }
        }
        (0.5 * (lo + hi)).exp()
    }
}

/// `[lambda, mu]` for mean particle mass `q/n` (kg) and mean sixth power of
/// diameter `z/n` (m6), or `None` when an input is not positive.
pub fn solve(law: IceLaw, mean_mass: f32, mean_d6: f32) -> Option<[f32; 2]> {
    if !(mean_mass > 0.0 && mean_d6 > 0.0) || !mean_mass.is_finite() || !mean_d6.is_finite() {
        return None;
    }
    let grid = Grid::new(law);
    let (target_m, target_z) = (mean_mass.ln(), mean_d6.ln());
    let (mut lo, mut hi) = (0.0f32, MU_MAX);
    for _ in 0..12 {
        let mu = 0.5 * (lo + hi);
        let lambda = grid.lambda_for_mass(target_m, mu);
        // For one mean mass a broader distribution (smaller mu) has the
        // larger sixth moment.
        if grid.means(lambda, mu).1 > target_z {
            lo = mu
        } else {
            hi = mu
        }
    }
    let mu = 0.5 * (lo + hi);
    Some([grid.lambda_for_mass(target_m, mu), mu])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Moments made from a known distribution give it back, across the mass
    /// law's regimes; a solver with the mu search reversed fails every row.
    #[test]
    fn a_known_distribution_comes_back_from_its_moments() {
        for (rime, density) in [(0.0f32, 50.0f32), (0.5, 400.0), (1.0, 900.0)] {
            let law = IceLaw::new(rime, density);
            let grid = Grid::new(law);
            for (lambda, mu) in [(400.0f32, 0.5f32), (1500.0, 3.0), (8000.0, 10.0)] {
                let (m, z) = grid.means(lambda, mu);
                let [l, u] = solve(law, m.exp(), z.exp()).unwrap();
                assert!((u - mu).abs() < 0.1, "rime {rime}: mu {u} for {mu}");
                assert!((l / lambda - 1.0).abs() < 0.05, "rime {rime}: lambda {l} for {lambda}");
            }
        }
        assert!(solve(IceLaw::new(0.0, 50.0), 0.0, 1.0).is_none());
        assert!(solve(IceLaw::new(0.0, 50.0), 1e-8, f32::NAN).is_none());
    }
}
