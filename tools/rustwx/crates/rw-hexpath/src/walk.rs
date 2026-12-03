//! The walk: the cells a path crosses, in order, with their exact entry and exit points.
//!
//! A leg from a to b is p(θ) = a cos θ + t sin θ, θ in [0, Θ], t the unit tangent at a toward b. Inside cell c, the
//! leg leaves c across the bisector with neighbour n where f(θ) = p(θ) . (x_n - x_c) first rises through zero:
//! f(θ) = A cos θ + B sin θ = R sin(θ + α), with A = a . d, B = t . d, α = atan2(A, B), so its rising roots are
//! θ = -α + 2πk. The exit is the smallest rising root ahead of the entry over all neighbours; the walk steps into that
//! neighbour. Every number is in f64 and every bisector is worked from the difference of the two centres, so it is
//! the plane the page's outline shader draws (`cells-core.ts` `cellEdge`).

use crate::mesh::{angle, cross, dot, norm, unit, Mesh, Need};
use crate::{Crossed, MAX_LEG_DEG, R_KM};

const TAU: f64 = std::f64::consts::TAU;
/// A rising root this far behind the entry (radians, 0.6 m) is taken as here: the leg is already in the neighbour.
const JUST_PASSED: f64 = 1e-7;
/// Crossings shorter than this (km, 1 mm) are passed through and not listed: the path grazes a mesh vertex.
const GRAZE_KM: f64 = 1e-6;

#[derive(Clone, Debug, PartialEq)]
pub enum WalkError {
    /// Tiles to fetch first; ask again once they are loaded.
    Need(Need),
    /// A leg (0-based) is longer than `MAX_LEG_DEG`, degrees given.
    LegTooLong { leg: usize, deg: f64 },
    /// Fewer than two points, or a point that is not a direction.
    BadPath(String),
}

impl From<Need> for WalkError {
    fn from(n: Need) -> Self {
        WalkError::Need(n)
    }
}

impl std::fmt::Display for WalkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WalkError::Need(n) => write!(f, "needs tiles {:?}", n.0),
            WalkError::LegTooLong { leg, deg } => write!(
                f,
                "leg {} is {deg:.1} degrees long; a leg of more than {MAX_LEG_DEG} degrees has no single short great circle",
                leg + 1
            ),
            WalkError::BadPath(s) => write!(f, "{s}"),
        }
    }
}

/// The unit tangent at a toward b along their short great circle (any perpendicular when a and b coincide).
pub fn tangent(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let n = cross(a, b);
    if norm(n) < 1e-15 {
        let h = if a[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        return unit(cross(cross(a, h), a));
    }
    unit(cross(n, a))
}

fn at(a: [f64; 3], t: [f64; 3], th: f64) -> [f64; 3] {
    let (s, c) = th.sin_cos();
    [a[0] * c + t[0] * s, a[1] * c + t[1] * s, a[2] * c + t[2] * s]
}

/// The cells `points` crosses, leg by leg. A cell holding a waypoint is listed once, under the leg it is entered on,
/// its span running on through the waypoint. Every tile the walk reaches must be loaded; else [`WalkError::Need`].
pub fn walk(mesh: &Mesh, points: &[[f64; 3]]) -> Result<Vec<Crossed>, WalkError> {
    if points.len() < 2 {
        return Err(WalkError::BadPath("a path needs two points or more".into()));
    }
    let pts: Vec<[f64; 3]> = points.iter().map(|p| unit(*p)).collect();
    if pts.iter().any(|p| !p.iter().all(|x| x.is_finite())) {
        return Err(WalkError::BadPath("a point of the path is not a direction".into()));
    }
    for (i, w) in pts.windows(2).enumerate() {
        let deg = angle(w[0], w[1]).to_degrees();
        if deg > MAX_LEG_DEG {
            return Err(WalkError::LegTooLong { leg: i, deg });
        }
    }
    let mut out: Vec<Crossed> = Vec::new();
    let mut s_km = 0.0f64;
    let mut cell = mesh.locate(pts[0])?;
    for (leg, w) in pts.windows(2).enumerate() {
        let (a, b) = (w[0], w[1]);
        let big = angle(a, b);
        if leg > 0 {
            // The waypoint is in the last cell, up to rounding: confirm from there.
            cell = mesh.descend(cell, a)?;
        }
        let t = tangent(a, b);
        let mut th = 0.0f64;
        let mut entered = a;
        loop {
            let xc = mesh.centre(cell)?;
            let mut best: Option<(f64, f64, u32)> = None; // (root, slope, neighbour)
            let mut need = Vec::new();
            for &n in mesh.neighbours(cell)? {
                let xn = match mesh.centre(n) {
                    Ok(x) => x,
                    Err(Need(tt)) => {
                        need.extend(tt);
                        continue;
                    }
                };
                let d = [xn[0] - xc[0], xn[1] - xc[1], xn[2] - xc[2]];
                let (fa, fb) = (dot(a, d), dot(t, d));
                let r = fa.hypot(fb);
                if r == 0.0 {
                    continue;
                }
                let alpha = fa.atan2(fb);
                let w = (-alpha).rem_euclid(TAU);
                let mut root = w;
                while root < th {
                    root += TAU;
                }
                if th - (root - TAU) < JUST_PASSED {
                    root = th;
                }
                let slope = r * (root + alpha).cos();
                let better = match best {
                    None => true,
                    Some((br, bs, _)) => root < br || (root == br && slope > bs),
                };
                if better {
                    best = Some((root, slope, n));
                }
            }
            if !need.is_empty() {
                need.sort_unstable();
                need.dedup();
                return Err(WalkError::Need(Need(need)));
            }
            let (exit_th, next) = match best {
                Some((root, _, n)) if root < big => (root, Some(n)),
                _ => (big, None),
            };
            let exit = if next.is_some() { at(a, t, exit_th) } else { b };
            let s0 = s_km + th * R_KM;
            let s1 = s_km + exit_th * R_KM;
            match out.last_mut() {
                // The same cell across a waypoint: one crossing.
                Some(last) if last.pos == cell && (last.s1_km - s0).abs() < 1e-9 => {
                    last.s1_km = s1;
                    last.exit = exit;
                }
                _ if s1 - s0 < GRAZE_KM && next.is_some() => {}
                _ => out.push(Crossed { pos: cell, s0_km: s0, s1_km: s1, enter: entered, exit, leg: leg as u16 }),
            }
            match next {
                Some(n) => {
                    cell = n;
                    th = exit_th;
                    entered = exit;
                }
                None => break,
            }
            if out.len() > 4_000_000 {
                return Err(WalkError::BadPath("the walk does not end".into()));
            }
        }
        s_km += big * R_KM;
    }
    Ok(out)
}

/// The path's length, km.
pub fn length_km(points: &[[f64; 3]]) -> f64 {
    points.windows(2).map(|w| angle(unit(w[0]), unit(w[1])) * R_KM).sum()
}
