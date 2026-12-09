//! Geometry version 2's resolution field: the fine spacing holds to the line
//! asked, and coarsens outside it as a continuous ramp.
//!
//! THE DEFAULT RAMP (2026-11-18, second cut): one growth rate per cell from
//! the fine zone's own line out to the background, 3.7 % for the doors'
//! 18-cell transition width, and the doors' halving rings are replaced by it.
//! MEASURED on the 96-to-3 km globe with a 1,000 km core, every row with no
//! obtuse triangle: the rings' own slope (1.85 % a cell) costs 629,250
//! columns; 2.8 % costs 565,762; 3.7 % costs 537,346 with a largest neighbour
//! jump of 13 %; 5.6 % costs 511,234 with 17 %; 7.4 % costs 499,202 with
//! 19 %. Version 1 made 495,454 with a jump of 25 % and the fine zone ending
//! at 925 km of the 1,000 asked. The text below describes the ladder form
//! ([`RampOptions::ladder`]), which is the first cut and still buildable.
//!
//! THE TWO DEFECTS OF THE VERSION-1 FIELD THIS REPLACES, both measured on the
//! 96-to-3 km globe with a 1,000 km core (2026-11-18):
//!
//! 1. The fine spacing did not reach the radius asked. Version 1 centres each
//!    region's `tanh` ON its boundary, so the spacing has already doubled AT
//!    the line: 3 km held to about 925 km of the 1,000 asked.
//! 2. The spacing changed by up to 10.5 % from one cell to the next, because a
//!    `tanh` in `1/h` is steep on its coarse side; the largest jump between two
//!    delivered neighbours was 25 %.
//!
//! THE FIELD. Each region holds its spacing `h_i` everywhere inside its shape.
//! Outside, at distance `s` from the boundary, it allows `h_i * 2^(s / (3 W_i))`
//! with `W_i` the region's own transition width: the spacing doubles every
//! three widths. The field is the smallest allowance of any region, capped at
//! the background. On the doors' nested rings (each ring three widths outside
//! the one before, at twice its spacing) this is the straight line through the
//! rings' own corners on a log scale: every ring's spacing is reached exactly
//! at its boundary, and the change per cell is 1.3 to 2.6 % for the doors'
//! 18-cell width. Nothing in it needs the regions to be nested or the ratios
//! to be powers of two.

use crate::mesh::density::{
    Coverage, DensityField, MeshSpec, PolygonIndex, PreparedShape, PreparedSpec, TransitionField,
};
use crate::mesh::geom::{EARTH_RADIUS_M, V3, arc};

/// Widths of ramp per doubling of the spacing.
pub const WIDTHS_PER_DOUBLING: f64 = 3.0;

/// How the spacing grows outside a region.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RampOptions {
    /// Transition widths over which the spacing doubles. 3 reaches every ring
    /// of the doors' ladder exactly at its own line (the gentlest ramp the
    /// rings describe, and the most columns); 1 doubles within the region's
    /// own transition width and then holds the next ring's spacing to that
    /// ring's line, which is version 1's column count with the fine zone held
    /// to the radius asked.
    pub widths_per_doubling: f64,
    /// `true`: the spacing grows by the same number of metres every kilometre
    /// (one growth rate per cell along the whole ramp). `false`: by the same
    /// factor every kilometre (the rate per cell doubles along each ring).
    pub linear: bool,
    /// Replace the doors' halving rings by the ramp of the region they
    /// surround. A ring is recognised by what it is, not by its name: a region
    /// whose spacing is already met everywhere inside it by the three-width
    /// ramps of the finer regions asks for nothing of its own. A zone that
    /// asks for more than that ramp gives (a 2 km zone of 600 km around a 1 km
    /// core) is kept.
    pub replace_ladder_rings: bool,
    /// Linear ramps only: transition widths over which the growth rate rises
    /// from nothing to its full value at the start of the ramp, so the fine
    /// zone's line is a bend and not a corner. 0 is the corner.
    pub onset_widths: f64,
}

impl Default for RampOptions {
    fn default() -> Self {
        RampOptions { widths_per_doubling: 1.5, linear: true, replace_ladder_rings: true, onset_widths: 0.0 }
    }
}

impl RampOptions {
    /// The first cut: every ring of the doors' ladder kept and reached exactly
    /// at its own line.
    pub fn ladder() -> Self {
        RampOptions { widths_per_doubling: WIDTHS_PER_DOUBLING, linear: false, replace_ladder_rings: false, onset_widths: 0.0 }
    }
    /// Growth of the spacing per cell along a ramp, for a transition width of
    /// `cells` cells. Linear ramps only; `None` otherwise.
    pub fn growth_per_cell(&self, cells: f64) -> Option<f64> {
        if self.linear && cells > 0.0 { Some(1.0 / (self.widths_per_doubling * cells)) } else { None }
    }
}

/// What the field was built as, for the receipt.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct RampReport {
    pub widths_per_doubling: f64,
    pub shape: &'static str,
    pub regions_asked: usize,
    pub ladder_rings_replaced: usize,
}

struct RampRegion {
    shape: PreparedShape,
    index: Option<PolygonIndex>,
    bound: Option<(V3, f64)>,
    fine_m: f64,
    /// Distance over which the allowed spacing grows by `e`, in radians.
    efold_rad: f64,
    /// Distance over which the allowed spacing doubles, in radians.
    doubling_rad: f64,
    /// The region's transition width, in radians.
    width_rad: f64,
    /// Distance over which a linear ramp's rate rises to its full value.
    onset_rad: f64,
}

impl RampRegion {
    /// The spacing this region allows `s` radians outside its boundary.
    #[inline]
    fn allowed(&self, s: f64, linear: bool) -> f64 {
        if s <= 0.0 {
            self.fine_m
        } else if linear {
            if s < self.onset_rad {
                self.fine_m * (1.0 + s * s / (2.0 * self.onset_rad * self.doubling_rad))
            } else {
                self.fine_m * (1.0 + (s - 0.5 * self.onset_rad) / self.doubling_rad)
            }
        } else {
            self.fine_m * (s / self.efold_rad).exp()
        }
    }
}

/// See the module text.
pub struct RampField {
    background_m: f64,
    finest_m: f64,
    linear: bool,
    report: RampReport,
    /// Finest region first, so the cap bound prunes the rest.
    regions: Vec<RampRegion>,
    /// The version-1 preparation of the same spec, kept for its probe loci:
    /// every kink of this field is on a region boundary, which those cover.
    loci: PreparedSpec,
}

impl RampField {
    pub fn from_spec(spec: &MeshSpec) -> RampField {
        RampField::from_spec_with(spec, RampOptions::default())
    }

    pub fn from_spec_with(spec: &MeshSpec, opts: RampOptions) -> RampField {
        let mut regions: Vec<RampRegion> = spec
            .regions
            .iter()
            .filter(|r| r.spacing_km < spec.background_km)
            .map(|r| {
                let shape = r.shape.prepare();
                let width_rad = match r.transition {
                    TransitionField::Km(km) => km * 1000.0 / EARTH_RADIUS_M,
                    TransitionField::Cells(n) => n * r.spacing_km * 1000.0 / EARTH_RADIUS_M,
                };
                RampRegion {
                    bound: shape.enclosing_cap(),
                    index: PolygonIndex::build(&shape),
                    shape,
                    fine_m: r.spacing_km * 1000.0,
                    efold_rad: width_rad * opts.widths_per_doubling / std::f64::consts::LN_2,
                    doubling_rad: width_rad * opts.widths_per_doubling,
                    width_rad,
                    onset_rad: width_rad * opts.onset_widths,
                }
            })
            .collect();
        regions.sort_by(|a, b| a.fine_m.total_cmp(&b.fine_m));
        let asked = regions.len();
        if opts.replace_ladder_rings && regions.len() > 1 {
            regions = without_ladder_rings(regions);
        }
        RampField {
            background_m: spec.background_km * 1000.0,
            finest_m: spec.finest_km() * 1000.0,
            linear: opts.linear,
            report: RampReport {
                widths_per_doubling: opts.widths_per_doubling,
                shape: if opts.linear { "linear" } else { "factor" },
                regions_asked: asked,
                ladder_rings_replaced: asked - regions.len(),
            },
            regions,
            loci: spec.prepared(),
        }
    }

    pub fn report(&self) -> RampReport {
        self.report
    }
}

impl DensityField for RampField {
    fn spacing_m(&self, p: V3) -> f64 {
        let mut h = self.background_m;
        for r in &self.regions {
            if r.fine_m >= h {
                // Sorted finest first: nothing after this can lower `h`.
                break;
            }
            // A proven lower bound on the distance gives a lower bound on the
            // allowance; if even that cannot lower `h`, the shape is not asked.
            if let Some((c, radius)) = r.bound {
                let s_lower = arc(c, p) - radius;
                if s_lower > 0.0 && r.allowed(s_lower, self.linear) >= h {
                    continue;
                }
            }
            let s = match &r.index {
                Some(index) => index.signed_distance(&r.shape, p),
                None => r.shape.signed_distance(p),
            };
            let here = r.allowed(s, self.linear);
            if here < h {
                h = here;
            }
        }
        h
    }

    fn density(&self, p: V3) -> f64 {
        (self.finest_m / self.spacing_m(p)).powi(4)
    }

    fn variation_probes(&self, budget: usize, out: &mut Vec<V3>) -> Coverage {
        self.loci.variation_probes(budget, out)
    }
}

/// Drop every region that is one of the doors' halving rings: finest first,
/// a region goes when, at every probe point inside it, the regions kept so far
/// already allow no more than its spacing along the ladder's own line (the
/// spacing doubling three transition widths out, in equal metres per
/// kilometre, which is the straight line the doors' rings sit on).
fn without_ladder_rings(regions: Vec<RampRegion>) -> Vec<RampRegion> {
    use crate::mesh::density::fibonacci_point;
    use rayon::prelude::*;
    const PROBES: usize = 200_000;
    const FEWEST_INSIDE: usize = 16;
    let mut kept: Vec<RampRegion> = Vec::with_capacity(regions.len());
    for r in regions {
        if kept.is_empty() {
            kept.push(r);
            continue;
        }
        let (inside, unmet) = (0..PROBES)
            .into_par_iter()
            .map(|k| {
                let p = fibonacci_point(PROBES, k);
                let s = match &r.index {
                    Some(index) => index.signed_distance(&r.shape, p),
                    None => r.shape.signed_distance(p),
                };
                if s > 0.0 {
                    return (0usize, 0usize);
                }
                let mut h = f64::INFINITY;
                for f in &kept {
                    let sf = match &f.index {
                        Some(index) => index.signed_distance(&f.shape, p),
                        None => f.shape.signed_distance(p),
                    };
                    let here = if sf <= 0.0 {
                        f.fine_m
                    } else {
                        f.fine_m * (1.0 + sf / (f.width_rad * WIDTHS_PER_DOUBLING))
                    };
                    h = h.min(here);
                }
                (1, usize::from(h > r.fine_m * 1.02))
            })
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        if inside >= FEWEST_INSIDE && unmet == 0 {
            continue;
        }
        kept.push(r);
    }
    kept
}

/// The field a generation runs under: version 1's steps or version 2's ramp.
pub enum Grading {
    Steps(PreparedSpec),
    Ramp(RampField),
}

impl DensityField for Grading {
    fn spacing_m(&self, p: V3) -> f64 {
        match self {
            Grading::Steps(f) => f.spacing_m(p),
            Grading::Ramp(f) => f.spacing_m(p),
        }
    }
    fn density(&self, p: V3) -> f64 {
        match self {
            Grading::Steps(f) => f.density(p),
            Grading::Ramp(f) => f.density(p),
        }
    }
    fn variation_probes(&self, budget: usize, out: &mut Vec<V3>) -> Coverage {
        match self {
            Grading::Steps(f) => f.variation_probes(budget, out),
            Grading::Ramp(f) => f.variation_probes(budget, out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::density::{Region, Shape};
    use crate::mesh::geom::from_lat_lon;

    fn rings() -> MeshSpec {
        // The doors' rings for a 3 km core of 1,000 km on a 96 km globe.
        let cap = |radius_km: f64, spacing_km: f64| Region {
            shape: Shape::Cap { center_deg: [38.0, -92.0], radius_km },
            spacing_km,
            transition: TransitionField::Km(18.0 * spacing_km),
        };
        MeshSpec {
            background_km: 96.0,
            regions: vec![
                cap(3430.0, 48.0),
                cap(2134.0, 24.0),
                cap(1486.0, 12.0),
                cap(1162.0, 6.0),
                cap(1000.0, 3.0),
            ],
            name: None,
        }
    }

    fn at(km: f64) -> V3 {
        // A point `km` due north of the centre along its meridian.
        let lat = 38f64.to_radians() + km * 1000.0 / EARTH_RADIUS_M;
        from_lat_lon(lat, (-92f64).to_radians())
    }

    /// THE DEFECT: 3 km held to 925 km of the 1,000 asked.
    #[test]
    fn the_fine_spacing_holds_to_the_radius_asked() {
        let f = RampField::from_spec(&rings());
        let ladder = RampField::from_spec_with(&rings(), RampOptions::ladder());
        for km in [0.0, 500.0, 925.0, 990.0, 999.0] {
            assert_eq!(ladder.spacing_m(at(km)), 3000.0, "ladder form, {km} km from the centre");
        }
        for km in [0.0, 500.0, 925.0, 990.0, 999.0] {
            assert_eq!(f.spacing_m(at(km)), 3000.0, "{km} km from the centre");
        }
        let v1 = rings().prepared();
        assert!(v1.spacing_m(at(990.0)) > 4500.0, "version 1 was expected to have left 3 km by 990 km");
    }

    /// Every ring's spacing is reached at its own boundary, and never before.
    #[test]
    fn every_ring_is_reached_at_its_own_line() {
        let f = RampField::from_spec_with(&rings(), RampOptions::ladder());
        for (km, h) in [(1162.0, 6000.0), (1486.0, 12000.0), (2134.0, 24000.0), (3430.0, 48000.0)] {
            let just_in = f.spacing_m(at(km - 1.0));
            let just_out = f.spacing_m(at(km + 1.0));
            assert!(just_in <= h * 1.0001 && just_in > h * 0.97, "{km} km inside: {just_in}");
            assert!(just_out >= h * 0.9999 && just_out < h * 1.03, "{km} km outside: {just_out}");
        }
        assert_eq!(f.spacing_m(at(9000.0)), 96000.0);
    }

    /// THE DEFECT: 10.5 % from one cell to the next. Walk outward one local
    /// spacing at a time and read the largest step.
    #[test]
    fn the_spacing_changes_by_under_three_percent_a_cell() {
        let f = RampField::from_spec_with(&rings(), RampOptions::ladder());
        let mut km = 900.0;
        let mut worst = 0.0f64;
        while km < 8000.0 {
            let h = f.spacing_m(at(km));
            let next = f.spacing_m(at(km + h / 1000.0));
            worst = worst.max(next / h - 1.0);
            km += h / 1000.0;
        }
        assert!(worst < 0.03, "largest change in one cell: {:.2} %", worst * 100.0);
        assert!(worst > 0.01, "the ramp is flatter than its own rule: {:.2} %", worst * 100.0);
    }
    /// THE DEFAULT: the doors' four halving rings are recognised and replaced,
    /// and the spacing grows by one rate per cell, 3.7 %, from the line asked
    /// to the background, with no flat ring on the way.
    #[test]
    fn the_default_ramp_replaces_the_ladder_rings_with_one_growth_rate() {
        let f = RampField::from_spec(&rings());
        assert_eq!(f.report().regions_asked, 5);
        assert_eq!(f.report().ladder_rings_replaced, 4);
        let rate = RampOptions::default().growth_per_cell(18.0).unwrap();
        assert!((rate - 1.0 / 27.0).abs() < 1e-12);
        let mut km = 1000.5;
        let (mut least, mut most) = (f64::INFINITY, 0.0f64);
        while f.spacing_m(at(km)) < 95_000.0 {
            let h = f.spacing_m(at(km));
            let next = f.spacing_m(at(km + h / 1000.0));
            if next < 95_000.0 {
                least = least.min(next / h - 1.0);
                most = most.max(next / h - 1.0);
            }
            km += h / 1000.0;
        }
        assert!(least > 0.036 && most < 0.038, "growth per cell from {:.2} to {:.2} %", least * 100.0, most * 100.0);
        // 3 km to 96 km at one fine cell's worth every 27 cells: 93 km of
        // spacing over 93 * 27 = 2,511 km.
        assert!(f.spacing_m(at(1000.0 + 2400.0)) < 96_000.0);
        assert_eq!(f.spacing_m(at(1000.0 + 2600.0)), 96_000.0);
    }

    /// `--ramp-onset`: the corner where the ramp leaves the fine zone becomes
    /// a bend. At the line the spacing is the fine one and is not yet growing;
    /// one onset out the bend meets a straight ramp that started half an onset
    /// later, with the same slope, so there is no second corner.
    #[test]
    fn the_onset_turns_the_corner_at_the_line_into_a_bend() {
        let one = MeshSpec {
            background_km: 96.0,
            regions: vec![Region {
                shape: Shape::Cap { center_deg: [38.0, -92.0], radius_km: 1000.0 },
                spacing_km: 3.0,
                transition: TransitionField::Km(54.0),
            }],
            name: None,
        };
        let corner = RampField::from_spec(&one);
        let bend = RampField::from_spec_with(&one, RampOptions { onset_widths: 1.0, ..RampOptions::default() });
        // Inside and on the line: the fine spacing, both ways.
        for km in [0.0, 999.0, 1000.0] {
            assert!((bend.spacing_m(at(km)) - 3000.0).abs() < 1e-6, "{km} km");
        }
        // One kilometre out the corner has already grown 37 m; the bend 0.3 m.
        assert!((corner.spacing_m(at(1001.0)) - 3000.0 * (1.0 + 1.0 / 81.0)).abs() < 0.5);
        assert!((bend.spacing_m(at(1001.0)) - 3000.0 * (1.0 + 1.0 / (2.0 * 54.0 * 81.0))).abs() < 0.5);
        // Half an onset out (27 km): 3,250 m on the bend, 4,000 m on the corner.
        assert!((bend.spacing_m(at(1027.0)) - 3250.0).abs() < 1.0, "{}", bend.spacing_m(at(1027.0)));
        assert!((corner.spacing_m(at(1027.0)) - 4000.0).abs() < 1.0);
        // At the end of the onset (54 km) the bend is the straight ramp moved
        // out by half an onset, and stays that from there on.
        for out in [54.0, 80.0, 500.0, 2000.0] {
            let want = 3000.0 * (1.0 + (out - 27.0) / 81.0);
            assert!((bend.spacing_m(at(1000.0 + out)) - want).abs() < 2.0, "{out} km out: {}", bend.spacing_m(at(1000.0 + out)));
            assert!(bend.spacing_m(at(1000.0 + out)) < corner.spacing_m(at(1000.0 + out)));
        }
        // No second corner: the growth per kilometre is the same just inside
        // and just outside the end of the onset.
        let slope = |km: f64| bend.spacing_m(at(km + 0.5)) - bend.spacing_m(at(km - 0.5));
        assert!((slope(1053.0) - slope(1055.0)).abs() < 1.5, "{} against {}", slope(1053.0), slope(1055.0));
        // The background is reached half an onset later than without it.
        assert!(bend.spacing_m(at(1000.0 + 2511.0 + 20.0)) < 96_000.0);
        assert_eq!(bend.spacing_m(at(1000.0 + 2511.0 + 28.0)), 96_000.0);
        assert_eq!(corner.spacing_m(at(1000.0 + 2512.0)), 96_000.0);
    }

    /// WHY A MESH ROW IS BUILT WITH `--rings keep`. A limited-area row holds
    /// its rim spacing out to the cut: 12 km from where the ramp reaches it to
    /// 420 km outside a 3 km zone. The search for the doors' halving rings
    /// judges a region against the LADDER's line (a doubling in three widths),
    /// which has only reached 10.8 km there, so it takes the rim for a ring
    /// and drops it; the ramp built (a doubling in 1.5 widths) is then at
    /// 18 km on the cut. With the rings kept the rim is 12 km to its line.
    #[test]
    fn a_rim_zone_is_taken_for_a_ring_unless_the_rings_are_kept() {
        let cap = |radius_km: f64, spacing_km: f64| Region {
            shape: Shape::Cap { center_deg: [38.0, -92.0], radius_km },
            spacing_km,
            transition: TransitionField::Km(18.0 * spacing_km),
        };
        let spec = MeshSpec { background_km: 96.0, regions: vec![cap(300.0 + 420.0, 12.0), cap(300.0, 3.0)], name: None };
        let replaced = RampField::from_spec(&spec);
        assert_eq!(replaced.report().ladder_rings_replaced, 1);
        assert!(replaced.spacing_m(at(700.0)) > 17_000.0, "{}", replaced.spacing_m(at(700.0)));
        let kept = RampField::from_spec_with(&spec, RampOptions { replace_ladder_rings: false, ..RampOptions::default() });
        assert_eq!(kept.report().ladder_rings_replaced, 0);
        // The ramp reaches 12 km 243 km outside the zone, and the rim holds it
        // from there to its own line.
        assert!(kept.spacing_m(at(300.0 + 200.0)) < 12_000.0);
        for km in [300.0 + 243.5, 600.0, 700.0, 719.0] {
            assert_eq!(kept.spacing_m(at(km)), 12_000.0, "{km} km from the centre");
        }
        assert!(kept.spacing_m(at(760.0)) > 12_000.0);
        // A rim that reaches past where the ladder's line gets to 12 km
        // (486 km out) is kept either way: the search only drops what the
        // ladder itself would have given.
        let far = MeshSpec { background_km: 96.0, regions: vec![cap(300.0 + 700.0, 12.0), cap(300.0, 3.0)], name: None };
        assert_eq!(RampField::from_spec(&far).report().ladder_rings_replaced, 0);
    }

    /// A zone that asks for more than the ramp around its core gives is a
    /// request, not a ring, and is kept.
    #[test]
    fn a_real_zone_around_a_core_is_kept() {
        let cap = |radius_km: f64, spacing_km: f64| Region {
            shape: Shape::Cap { center_deg: [38.0, -92.0], radius_km },
            spacing_km,
            transition: TransitionField::Km(18.0 * spacing_km),
        };
        let spec = MeshSpec {
            background_km: 96.0,
            regions: vec![cap(600.0, 2.0), cap(150.0, 1.0)],
            name: None,
        };
        let f = RampField::from_spec(&spec);
        assert_eq!(f.report().ladder_rings_replaced, 0);
        assert_eq!(f.spacing_m(at(100.0)), 1000.0);
        assert_eq!(f.spacing_m(at(590.0)), 2000.0);
        assert!(f.spacing_m(at(160.0)) > 1000.0 && f.spacing_m(at(160.0)) < 2000.0);
    }
}
