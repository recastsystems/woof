//! Speed-scaled wind arrows at the barb points, straight or bent along the
//! flow (`crate::request::QuiverStyle`).
//!
//! An arrow is `speed / reference_speed` key arrows long, the key arrow being
//! one barb spacing.  A straight arrow lies along the wind at its point and is
//! centred on it.  A curved arrow is the streamline through its point: half its
//! arc length is integrated upstream and half downstream, in map pixels, by the
//! midpoint rule (RK2).  The earth-relative wind is carried into the map by the
//! grid's own drawn geometry: at each grid point, the change of map pixel and
//! of longitude and latitude from one point to the next gives the pixel motion
//! of an eastward and a northward wind (`d pixel / d grid` times
//! `(d lon-lat / d grid)^-1`, from the projected pixels the map is drawn with),
//! so a straight and a curved arrow share one direction rule on a Lambert
//! grid, on a hex mesh's lat-lon window and on a plain lat-lon grid.  That
//! direction is interpolated bilinearly between points, and each pixel step
//! goes back to grid coordinates through the local Jacobian of the projected
//! pixels.  A path stops at the grid's edge, where a point holds no wind, at a
//! seam of the projection, and where the flow falls below calm.  The head sits
//! on the downstream end.  Arrows follow the barbs' points, stride and pixel
//! spacing, and keep wholly inside the drawn domain as a barb does.  In a wind
//! stronger than the key's an arrow is longer than the spacing: one that would
//! touch an arrow already placed is left out (`arrows_with_room`).

use super::{
    Layout, LocalRect, accept_pixel_spaced_barb, grid_to_pixel, mask_contains_local_pixel,
    projected_quad_is_continuous,
};
use crate::color::Rgba;
use crate::draw;
use crate::overlay::BarbOverlay;
use crate::text;
use image::RgbaImage;
use std::collections::HashMap;

/// The key of one layer of arrows: drawn after the map is finished, so the
/// clear outside the domain cannot take it.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct QuiverKey {
    pub reference_speed: f64,
    pub length_px: f64,
    pub units: String,
    pub color: Rgba,
    pub halo_color: Rgba,
    pub halo_width: u32,
    pub width: u32,
}

/// Round speeds a key may name; the automatic key takes the one nearest
/// (by ratio) to the 90th percentile of the layer's barb-point speeds.
const KEY_SPEEDS: [f64; 20] = [
    1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 75.0, 100.0, 125.0,
    150.0, 200.0, 250.0, 300.0, 400.0,
];

/// Arc length of one integration step, as a share of the arrow, and its floor
/// in pixels.
const STEPS_PER_ARROW: f64 = 24.0;
const MIN_STEP_PX: f64 = 0.5;

/// Head half-width as a share of the head's length.
const HEAD_HALF_WIDTH: f64 = 0.34;

/// Points of a simplified shaft lie within this many pixels of the integrated
/// path (a straight run of points becomes one segment).
const SIMPLIFY_PX: f64 = 0.05;

/// The arrow's drawn shaft width for a layer: twice the barb's line, so an
/// arrow reads at the weight of a barb's feathers.
pub(super) fn shaft_width(overlay: &BarbOverlay) -> u32 {
    overlay.width.max(1).saturating_mul(2)
}

/// The head's nominal length for a shaft width.
pub(super) fn head_length_px(width: u32) -> f64 {
    4.5 * width as f64 + 1.0
}

/// The key speed nearest (by ratio) to the 90th percentile of `speeds`.
pub(super) fn auto_reference_speed(speeds: &mut [f64]) -> Option<f64> {
    if speeds.is_empty() {
        return None;
    }
    let k = ((speeds.len() - 1) as f64 * 0.9).round() as usize;
    let (_, p90, _) = speeds.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    let p90 = *p90;
    if !(p90 > 0.0 && p90.is_finite()) {
        return None;
    }
    KEY_SPEEDS
        .iter()
        .copied()
        .min_by(|a, b| (a / p90).ln().abs().total_cmp(&(b / p90).ln().abs()))
}

/// The wind of one layer, read for arrows: positions, pixel directions and
/// steps, all in map-local pixels.
pub(super) struct Flow<'a> {
    overlay: &'a BarbOverlay,
    layout: &'a Layout,
    points: Option<&'a [Option<(f32, f32)>]>,
    calm: f64,
    /// Pixel direction of the wind at each grid point, filled when first
    /// read: NaN not yet read, infinite where the point has none.
    wind: Vec<[f32; 2]>,
}

impl<'a> Flow<'a> {
    pub(super) fn new(
        overlay: &'a BarbOverlay,
        layout: &'a Layout,
        points: Option<&'a [Option<(f32, f32)>]>,
        calm: f64,
    ) -> Option<Self> {
        let n = overlay.nx.checked_mul(overlay.ny)?;
        if overlay.nx < 2 || overlay.ny < 2 || overlay.u.len() < n || overlay.v.len() < n {
            return None;
        }
        let points = points.filter(|points| points.len() >= n);
        Some(Self { overlay, layout, points, calm, wind: vec![[f32::NAN; 2]; n] })
    }

    fn nx(&self) -> usize {
        self.overlay.nx
    }

    fn ny(&self) -> usize {
        self.overlay.ny
    }

    /// Map-local pixel of a grid point.
    pub(super) fn point_pixel(&self, idx: usize) -> Option<(f64, f64)> {
        match self.points {
            Some(points) => {
                let (x, y) = points.get(idx).copied().flatten()?;
                (x.is_finite() && y.is_finite()).then_some((x as f64, y as f64))
            }
            None => {
                let (i, j) = (idx % self.nx(), idx / self.nx());
                let (x, y) = grid_to_pixel(i as f64, j as f64, self.nx(), self.ny(), self.layout);
                Some((x - self.layout.map_x as f64, y - self.layout.map_y as f64))
            }
        }
    }

    /// The cell holding (i, j): its lower corner and the offsets in it.  The
    /// last row and column use the cell before them, so the edge has a cell.
    fn cell(&self, i: f64, j: f64) -> Option<(usize, usize, f64, f64)> {
        let (max_i, max_j) = ((self.nx() - 1) as f64, (self.ny() - 1) as f64);
        if !(i >= 0.0 && j >= 0.0 && i <= max_i && j <= max_j) {
            return None;
        }
        let i0 = (i.floor() as usize).min(self.nx() - 2);
        let j0 = (j.floor() as usize).min(self.ny() - 2);
        Some((i0, j0, i - i0 as f64, j - j0 as f64))
    }

    /// The four corners' pixels of a cell, when it is drawn in one piece.
    fn cell_pixels(&self, i0: usize, j0: usize) -> Option<[(f64, f64); 4]> {
        let nx = self.nx();
        let at = |i: usize, j: usize| self.point_pixel(j * nx + i);
        let corners = [at(i0, j0)?, at(i0 + 1, j0)?, at(i0, j0 + 1)?, at(i0 + 1, j0 + 1)?];
        if self.points.is_some()
            && !projected_quad_is_continuous(corners[0], corners[1], corners[3], corners[2])
        {
            return None;
        }
        Some(corners)
    }

    /// Map-local pixel at fractional grid coordinates.
    pub(super) fn pixel_at(&self, i: f64, j: f64) -> Option<(f64, f64)> {
        let (i0, j0, tx, ty) = self.cell(i, j)?;
        let [p00, p10, p01, p11] = self.cell_pixels(i0, j0)?;
        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
        Some((
            lerp(lerp(p00.0, p10.0, tx), lerp(p01.0, p11.0, tx), ty),
            lerp(lerp(p00.1, p10.1, tx), lerp(p01.1, p11.1, tx), ty),
        ))
    }

    /// d(pixel)/di and d(pixel)/dj at fractional grid coordinates.
    fn jacobian_at(&self, i: f64, j: f64) -> Option<((f64, f64), (f64, f64))> {
        let (i0, j0, tx, ty) = self.cell(i, j)?;
        let [p00, p10, p01, p11] = self.cell_pixels(i0, j0)?;
        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let di = (lerp(p10.0 - p00.0, p11.0 - p01.0, ty), lerp(p10.1 - p00.1, p11.1 - p01.1, ty));
        let dj = (lerp(p01.0 - p00.0, p11.0 - p10.0, tx), lerp(p01.1 - p00.1, p11.1 - p10.1, tx));
        Some((di, dj))
    }

    /// Earth-relative wind at fractional grid coordinates, in the layer's units.
    fn earth_wind_at(&self, i: f64, j: f64) -> Option<(f64, f64)> {
        let (i0, j0, tx, ty) = self.cell(i, j)?;
        let nx = self.nx();
        let idx = [j0 * nx + i0, j0 * nx + i0 + 1, (j0 + 1) * nx + i0, (j0 + 1) * nx + i0 + 1];
        let u = idx.map(|k| self.overlay.u[k] as f64);
        let v = idx.map(|k| self.overlay.v[k] as f64);
        if !u.iter().chain(v.iter()).all(|value| value.is_finite()) {
            return None;
        }
        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
        Some((
            lerp(lerp(u[0], u[1], tx), lerp(u[2], u[3], tx), ty),
            lerp(lerp(v[0], v[1], tx), lerp(v[2], v[3], tx), ty),
        ))
    }

    /// The wind's direction in map-local pixels (y down) at a grid point, not
    /// normalised.
    pub(super) fn point_wind_pixels(&mut self, idx: usize) -> Option<(f64, f64)> {
        let cached = *self.wind.get(idx)?;
        if cached[0].is_nan() {
            let (u, v) = (self.overlay.u[idx] as f64, self.overlay.v[idx] as f64);
            let value = if u.is_finite() && v.is_finite() {
                self.earth_to_pixels(idx, u, v)
                    .map(|(x, y)| [x as f32, y as f32])
                    .filter(|w| w[0].is_finite() && w[1].is_finite())
            } else {
                None
            };
            self.wind[idx] = value.unwrap_or([f32::INFINITY; 2]);
        }
        let w = self.wind[idx];
        w[0].is_finite().then_some((w[0] as f64, w[1] as f64))
    }

    /// Pixel motion (y down, up to a common factor) of an earth-relative wind
    /// (u east, v north) at a grid point, through the grid's drawn geometry.
    /// With no latitudes and longitudes for the grid, east is right and north
    /// is up, the direction arrows' rule for an unprojected map.
    fn earth_to_pixels(&self, idx: usize, u: f64, v: f64) -> Option<(f64, f64)> {
        let projection = self.overlay.direction_projection.as_deref();
        // A flat model plane's "degrees" are kilometres: every point has an
        // east, and a kilometre east is a kilometre.
        let flat = projection.is_some_and(|projection| projection.projection.is_cartesian());
        let Some(lat_lon) = projection
            .map(|projection| projection.lat_lon.as_slice())
            .filter(|lat_lon| lat_lon.len() > idx)
        else {
            return Some((u, -v));
        };
        let (lat, _) = lat_lon[idx];
        let lat = lat as f64;
        if !lat.is_finite() || (!flat && lat.abs() > 89.9) {
            return None;
        }
        let (pi, li) = self.axis_rates(idx, lat_lon, true)?;
        let (pj, lj) = self.axis_rates(idx, lat_lon, false)?;
        // (lon, lat) rates of the wind, degrees per unit time up to 180 / (pi R)
        let (dlon, dlat) = (if flat { u } else { u / lat.to_radians().cos() }, v);
        // grid-coordinate rates g with [li lj] g = (dlon, dlat)
        let det = li.0 * lj.1 - lj.0 * li.1;
        if !(det.abs() > 1.0e-12) {
            return None;
        }
        let gi = (dlon * lj.1 - lj.0 * dlat) / det;
        let gj = (li.0 * dlat - dlon * li.1) / det;
        Some((pi.0 * gi + pj.0 * gj, pi.1 * gi + pj.1 * gj))
    }

    /// Change of map pixel and of (lon, lat) degrees per grid step along i
    /// (`along_i`) or j at a point: centred where both neighbours sit on the
    /// same side of any seam (steps within a factor of two), else the shorter
    /// one-sided step, the side a seam is not on.
    fn axis_rates(
        &self,
        idx: usize,
        lat_lon: &[(f32, f32)],
        along_i: bool,
    ) -> Option<((f64, f64), (f64, f64))> {
        let (nx, ny) = (self.nx(), self.ny());
        let (i, j) = (idx % nx, idx / nx);
        let (stride, at, count) = if along_i { (1, i, nx) } else { (nx, j, ny) };
        let here_p = self.point_pixel(idx)?;
        let here_l = lat_lon[idx];
        let step = |other: usize, sign: f64| -> Option<((f64, f64), (f64, f64))> {
            let p = self.point_pixel(other)?;
            let l = *lat_lon.get(other)?;
            let dlon = ((l.1 as f64 - here_l.1 as f64 + 540.0).rem_euclid(360.0)) - 180.0;
            let dlat = l.0 as f64 - here_l.0 as f64;
            if !(dlon.is_finite() && dlat.is_finite()) {
                return None;
            }
            Some(((sign * (p.0 - here_p.0), sign * (p.1 - here_p.1)), (sign * dlon, sign * dlat)))
        };
        let forward = (at + 1 < count).then(|| step(idx + stride, 1.0)).flatten();
        let backward = (at > 0).then(|| step(idx - stride, -1.0)).flatten();
        let length = |rate: &((f64, f64), (f64, f64))| rate.0.0.hypot(rate.0.1);
        match (forward, backward) {
            (Some(f), Some(b)) => {
                let (lf, lb) = (length(&f), length(&b));
                if lf <= 2.0 * lb && lb <= 2.0 * lf {
                    Some((
                        (0.5 * (f.0.0 + b.0.0), 0.5 * (f.0.1 + b.0.1)),
                        (0.5 * (f.1.0 + b.1.0), 0.5 * (f.1.1 + b.1.1)),
                    ))
                } else if lf < lb {
                    Some(f)
                } else {
                    Some(b)
                }
            }
            (f, b) => f.or(b),
        }
    }

    /// Grid-coordinate change per pixel of arc along the flow at (i, j), or
    /// `None` where the path must stop.
    fn index_direction(&mut self, i: f64, j: f64) -> Option<(f64, f64)> {
        let (u, v) = self.earth_wind_at(i, j)?;
        let speed = u.hypot(v);
        if !(speed.is_finite() && speed >= self.calm && speed > 0.0) {
            return None;
        }
        let (i0, j0, tx, ty) = self.cell(i, j)?;
        let nx = self.nx();
        let w00 = self.point_wind_pixels(j0 * nx + i0)?;
        let w10 = self.point_wind_pixels(j0 * nx + i0 + 1)?;
        let w01 = self.point_wind_pixels((j0 + 1) * nx + i0)?;
        let w11 = self.point_wind_pixels((j0 + 1) * nx + i0 + 1)?;
        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let wx = lerp(lerp(w00.0, w10.0, tx), lerp(w01.0, w11.0, tx), ty);
        let wy = lerp(lerp(w00.1, w10.1, tx), lerp(w01.1, w11.1, tx), ty);
        let length = wx.hypot(wy);
        if !(length > 0.0 && length.is_finite()) {
            return None;
        }
        let (dx, dy) = (wx / length, wy / length);
        let ((ai, bi), (aj, bj)) = self.jacobian_at(i, j)?;
        let det = ai * bj - aj * bi;
        if !(det.abs() > 1.0e-12) {
            return None;
        }
        Some(((dx * bj - aj * dy) / det, (ai * dy - dx * bi) / det))
    }

    /// The streamline from grid coordinates `seed`, `arc_px` pixels long, in
    /// the flow's direction (`sign` 1) or against it (-1): map-local pixels
    /// and their grid coordinates, the seed first.
    pub(super) fn trace(
        &mut self,
        seed: (f64, f64),
        arc_px: f64,
        sign: f64,
        step_px: f64,
    ) -> Vec<((f64, f64), (f64, f64))> {
        let Some(start) = self.pixel_at(seed.0, seed.1) else {
            return Vec::new();
        };
        let mut path = vec![(start, seed)];
        let (mut p, mut travelled) = (seed, 0.0);
        let max_steps = (arc_px / step_px).ceil() as usize * 2 + 8;
        while travelled < arc_px - 1.0e-9 && path.len() <= max_steps {
            let h = step_px.min(arc_px - travelled);
            let Some(k1) = self.index_direction(p.0, p.1) else { break };
            let mid = (p.0 + 0.5 * h * sign * k1.0, p.1 + 0.5 * h * sign * k1.1);
            let Some(k2) = self.index_direction(mid.0, mid.1) else { break };
            let next = (p.0 + h * sign * k2.0, p.1 + h * sign * k2.1);
            let Some(pixel) = self.pixel_at(next.0, next.1) else { break };
            let last = path[path.len() - 1].0;
            let step = (pixel.0 - last.0).hypot(pixel.1 - last.1);
            if !(step > 0.0 && step.is_finite()) {
                break;
            }
            travelled += step;
            p = next;
            path.push((pixel, next));
        }
        path
    }

    /// A curved arrow through grid point (i, j), `length_px` of arc, as a
    /// map-local path from tail to tip.
    pub(super) fn curved_path(&mut self, i: usize, j: usize, length_px: f64) -> Option<Vec<(f64, f64)>> {
        let step = (length_px / STEPS_PER_ARROW).max(MIN_STEP_PX);
        let seed = (i as f64, j as f64);
        let upstream = self.trace(seed, 0.5 * length_px, -1.0, step);
        let downstream = self.trace(seed, 0.5 * length_px, 1.0, step);
        if upstream.is_empty() || downstream.is_empty() {
            return None;
        }
        let mut path: Vec<(f64, f64)> = upstream.iter().rev().map(|(pixel, _)| *pixel).collect();
        path.extend(downstream.iter().skip(1).map(|(pixel, _)| *pixel));
        (path.len() >= 2).then_some(path)
    }

    /// A straight arrow centred on grid point `idx`, `length_px` long, as a
    /// map-local path from tail to tip.
    pub(super) fn straight_path(&mut self, idx: usize, length_px: f64) -> Option<Vec<(f64, f64)>> {
        let anchor = self.point_pixel(idx)?;
        let (wx, wy) = self.point_wind_pixels(idx)?;
        let length = wx.hypot(wy);
        if !(length > 0.0 && length.is_finite()) {
            return None;
        }
        let half = 0.5 * length_px;
        let (dx, dy) = (wx / length, wy / length);
        Some(vec![(anchor.0 - dx * half, anchor.1 - dy * half), (anchor.0 + dx * half, anchor.1 + dy * half)])
    }

    /// Pixels between barb point (i, j) and its lattice neighbours: the
    /// smaller of the two lattice directions.
    fn lattice_spacing_px(&self, i: usize, j: usize, sx: usize, sy: usize) -> Option<f64> {
        let (nx, ny) = (self.nx(), self.ny());
        let here = self.point_pixel(j * nx + i)?;
        let distance = |idx: usize| {
            self.point_pixel(idx).map(|p| (p.0 - here.0).hypot(p.1 - here.1)).filter(|d| *d > 0.0)
        };
        let across = (i + sx < nx).then(|| distance(j * nx + i + sx)).flatten()
            .or_else(|| (i >= sx).then(|| distance(j * nx + i - sx)).flatten());
        let along = (j + sy < ny).then(|| distance((j + sy) * nx + i)).flatten()
            .or_else(|| (j >= sy).then(|| distance((j - sy) * nx + i)).flatten());
        match (across, along) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }
}

/// An arrow ready to draw, in map-local pixels: its shaft, from the tail to
/// the head's base, and its head (tip first).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ArrowGlyph {
    pub shaft: Vec<(f64, f64)>,
    pub head: [(f64, f64); 3],
}

/// The glyph for a tail-to-tip path: the head is `head_px` long (the whole
/// path when shorter), on the chord from its base to the tip, and the shaft is
/// the path up to the head's base, its straight runs joined.
pub(super) fn arrow_glyph(path: &[(f64, f64)], head_px: f64) -> Option<ArrowGlyph> {
    if path.len() < 2 {
        return None;
    }
    let total: f64 = path.windows(2).map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1)).sum();
    if !(total > 0.5 && total.is_finite()) {
        return None;
    }
    let head_len = head_px.min(total);
    let tip = path[path.len() - 1];
    let mut remaining = head_len;
    let mut k = path.len() - 1;
    let mut base = path[0];
    while k > 0 {
        let (a, b) = (path[k - 1], path[k]);
        let segment = (b.0 - a.0).hypot(b.1 - a.1);
        if segment >= remaining && segment > 0.0 {
            let t = remaining / segment;
            base = (b.0 + (a.0 - b.0) * t, b.1 + (a.1 - b.1) * t);
            break;
        }
        remaining -= segment;
        k -= 1;
        base = a;
    }
    let (cx, cy) = (tip.0 - base.0, tip.1 - base.1);
    let chord = cx.hypot(cy);
    if !(chord > 0.0) {
        return None;
    }
    let (nx, ny) = (-cy / chord, cx / chord);
    let half = head_len * HEAD_HALF_WIDTH;
    let mut shaft: Vec<(f64, f64)> = path[..k].to_vec();
    shaft.push(base);
    Some(ArrowGlyph {
        shaft: simplify(&shaft, SIMPLIFY_PX),
        head: [tip, (base.0 + nx * half, base.1 + ny * half), (base.0 - nx * half, base.1 - ny * half)],
    })
}

/// Douglas-Peucker: the points of `path` needed to keep every dropped point
/// within `tolerance` pixels of the result.
fn simplify(path: &[(f64, f64)], tolerance: f64) -> Vec<(f64, f64)> {
    if path.len() <= 2 {
        return path.to_vec();
    }
    let mut keep = vec![false; path.len()];
    keep[0] = true;
    keep[path.len() - 1] = true;
    let mut stack = vec![(0usize, path.len() - 1)];
    while let Some((first, last)) = stack.pop() {
        if last <= first + 1 {
            continue;
        }
        let (a, b) = (path[first], path[last]);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let length = dx.hypot(dy);
        let mut worst = (0.0, first);
        for k in first + 1..last {
            let p = path[k];
            let distance = if length > 0.0 {
                ((p.0 - a.0) * dy - (p.1 - a.1) * dx).abs() / length
            } else {
                (p.0 - a.0).hypot(p.1 - a.1)
            };
            if distance > worst.0 {
                worst = (distance, k);
            }
        }
        if worst.0 > tolerance {
            keep[worst.1] = true;
            stack.push((first, worst.1));
            stack.push((worst.1, last));
        }
    }
    path.iter().zip(keep).filter_map(|(p, kept)| kept.then_some(*p)).collect()
}

/// Whether every pixel the glyph can paint is inside the map rect (by
/// `margin`) and inside each mask.
fn glyph_inside(
    glyph: &ArrowGlyph,
    layout: &Layout,
    margin: f64,
    masks: [Option<&RgbaImage>; 2],
) -> bool {
    let mut samples: Vec<(f64, f64)> = Vec::with_capacity(glyph.shaft.len() * 2 + 6);
    for w in glyph.shaft.windows(2) {
        let (a, b) = (w[0], w[1]);
        let pieces = ((b.0 - a.0).hypot(b.1 - a.1) / 2.0).ceil().max(1.0) as usize;
        for k in 0..pieces {
            let t = k as f64 / pieces as f64;
            samples.push((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
        }
    }
    samples.extend(glyph.shaft.last().copied());
    for k in 0..3 {
        let (a, b) = (glyph.head[k], glyph.head[(k + 1) % 3]);
        samples.push(a);
        samples.push(((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5));
    }
    let (w, h) = (layout.map_w as f64, layout.map_h as f64);
    samples.iter().all(|&(x, y)| {
        x.is_finite()
            && y.is_finite()
            && x >= margin
            && y >= margin
            && x <= w - 1.0 - margin
            && y <= h - 1.0 - margin
            && masks.iter().flatten().all(|mask| mask_contains_local_pixel(mask, x, y))
    })
}

/// Paint a glyph given in canvas pixels: halo under, then the shaft and a
/// filled head with an antialiased edge.
fn paint_glyph(
    img: &mut RgbaImage,
    glyph: &ArrowGlyph,
    color: Rgba,
    halo_color: Rgba,
    halo_width: u32,
    width: u32,
) {
    let head_ring: Vec<(f64, f64)> =
        vec![glyph.head[0], glyph.head[1], glyph.head[2], glyph.head[0]];
    if halo_color.a > 0 && halo_width > 0 {
        draw::draw_polyline_aa(img, &glyph.shaft, halo_color, width + 2 * halo_width);
        draw::draw_polyline_aa(img, &head_ring, halo_color, 2 * halo_width + 1);
        draw::fill_polygon(img, &[glyph.head.to_vec()], halo_color, None);
    }
    draw::draw_polyline_aa(img, &glyph.shaft, color, width);
    draw::fill_polygon(img, &[glyph.head.to_vec()], color, None);
    draw::draw_polyline_aa(img, &head_ring, color, 1);
}

fn to_canvas(glyph: &ArrowGlyph, layout: &Layout) -> ArrowGlyph {
    let (ox, oy) = (layout.map_x as f64, layout.map_y as f64);
    ArrowGlyph {
        shaft: glyph.shaft.iter().map(|p| (p.0 + ox, p.1 + oy)).collect(),
        head: glyph.head.map(|p| (p.0 + ox, p.1 + oy)),
    }
}

/// Which arrows to draw so that none touches another: `true` for each kept one.
/// `rank` is how coarse a lattice the arrow's point belongs to (`lattice_rank`):
/// the coarsest points place their arrows first and the points between them fill
/// in where `clearance` pixels are left, so the points that keep their arrow are
/// the same ones from hour to hour, and weak winds keep them all.
///
/// THE BREAKAGE THIS PREVENTS (a 3 km hex region, 850 mb winds of 50 kt against
/// the level's 30 kt key): an arrow was 1.7 spacings long, so every row read as
/// one line with heads on it and no arrow's length could be read off the map.
pub(super) fn arrows_with_room(glyphs: &[ArrowGlyph], rank: &[u32], clearance: f64) -> Vec<bool> {
    let mut order: Vec<usize> = (0..glyphs.len()).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(rank[k]));
    let cell = clearance.max(1.0);
    let bin = |p: (f64, f64)| ((p.0 / cell).floor() as i64, (p.1 / cell).floor() as i64);
    let mut taken: HashMap<(i64, i64), Vec<(f64, f64)>> = HashMap::new();
    let mut keep = vec![false; glyphs.len()];
    for k in order {
        let mut line = glyphs[k].shaft.clone();
        line.extend([glyphs[k].head[0], glyphs[k].head[1], glyphs[k].head[2], glyphs[k].head[0]]);
        let mut samples: Vec<(f64, f64)> = Vec::new();
        for w in line.windows(2) {
            let pieces = ((w[1].0 - w[0].0).hypot(w[1].1 - w[0].1) / (cell * 0.5)).ceil().max(1.0) as usize;
            samples.extend((0..pieces).map(|n| {
                let t = n as f64 / pieces as f64;
                (w[0].0 + (w[1].0 - w[0].0) * t, w[0].1 + (w[1].1 - w[0].1) * t)
            }));
        }
        let touches = samples.iter().any(|&p| {
            let (x, y) = bin(p);
            (x - 1..=x + 1).flat_map(|x| (y - 1..=y + 1).map(move |y| (x, y))).any(|near| {
                taken.get(&near).is_some_and(|placed| placed.iter().any(|q| (p.0 - q.0).hypot(p.1 - q.1) < cell))
            })
        });
        if !touches {
            keep[k] = true;
            for p in samples {
                taken.entry(bin(p)).or_default().push(p);
            }
        }
    }
    keep
}

/// How coarse a lattice the barb point (column, row) is on: the halvings its
/// column and its row allow, together.
fn lattice_rank(column: usize, row: usize) -> u32 {
    column.trailing_zeros().min(8) + row.trailing_zeros().min(8)
}

/// Draw one layer's arrows at its barb points; the key it was drawn to, or
/// `None` when the layer has no arrows to draw.
pub(super) fn draw_quivers(
    img: &mut RgbaImage,
    layout: &Layout,
    overlay: &BarbOverlay,
    pixel_points: Option<&[Option<(f32, f32)>]>,
    clip_mask: Option<&RgbaImage>,
    footprint_mask: Option<&RgbaImage>,
) -> Option<QuiverKey> {
    let style = overlay.quiver.as_ref()?;
    let calm = if style.calm_speed.is_finite() { style.calm_speed.max(0.0) } else { 0.0 };
    let mut flow = Flow::new(overlay, layout, pixel_points, calm)?;
    let (nx, ny) = (overlay.nx, overlay.ny);
    let sx = overlay.stride_x.max(1);
    let sy = overlay.stride_y.max(1);
    let spacing_px = overlay.spacing_px.is_finite().then_some(overlay.spacing_px).unwrap_or(0.0);
    let use_pixel_spacing = spacing_px > 0.0;
    // The barbs' points on this map, in the barbs' order and by their tests:
    // inside the map and the clip, the pixel spacing, then calm.
    let mut seeds: Vec<(usize, usize, (f64, f64), f64)> = Vec::new();
    let mut occupied: HashMap<(i32, i32), (f64, f64)> = HashMap::new();
    for j in (0..ny).step_by(sy) {
        for i in (0..nx).step_by(sx) {
            let idx = j * nx + i;
            let Some(anchor) = flow.point_pixel(idx) else { continue };
            if !(anchor.0 >= 0.0
                && anchor.1 >= 0.0
                && anchor.0 < layout.map_w as f64
                && anchor.1 < layout.map_h as f64)
            {
                continue;
            }
            if let Some(mask) = clip_mask {
                if !mask_contains_local_pixel(mask, anchor.0, anchor.1) {
                    continue;
                }
            }
            if use_pixel_spacing && !accept_pixel_spaced_barb(&mut occupied, anchor.0, anchor.1, spacing_px) {
                continue;
            }
            let speed = (overlay.u[idx] as f64).hypot(overlay.v[idx] as f64);
            if speed.is_finite() && speed >= calm && speed > 0.0 {
                seeds.push((i, j, anchor, speed));
            }
        }
    }
    // The key: the given speed, or a round one near the 90th percentile of
    // the speeds on this map; one barb spacing long, measured at the point
    // nearest the map's middle.
    let reference = match style.reference_speed.filter(|s| s.is_finite() && *s > 0.0) {
        Some(speed) => speed,
        None => auto_reference_speed(&mut seeds.iter().map(|seed| seed.3).collect::<Vec<_>>())?,
    };
    let middle = (layout.map_w as f64 * 0.5, layout.map_h as f64 * 0.5);
    let key_length = seeds
        .iter()
        .min_by(|a, b| {
            let da = (a.2.0 - middle.0).hypot(a.2.1 - middle.1);
            let db = (b.2.0 - middle.0).hypot(b.2.1 - middle.1);
            da.total_cmp(&db)
        })
        .and_then(|seed| flow.lattice_spacing_px(seed.0, seed.1, sx, sy))
        .map(|lattice| lattice.max(spacing_px))
        .filter(|length| *length > 0.0)
        .unwrap_or(2.0 * overlay.length_px.max(1.0));
    let px_per_unit = key_length / reference;
    let width = shaft_width(overlay);
    let head_px = head_length_px(width);
    let margin = (width + 2 * overlay.halo_width) as f64 * 0.5 + 1.0;
    let (mut glyphs, mut rank) = (Vec::with_capacity(seeds.len()), Vec::with_capacity(seeds.len()));
    for &(i, j, _, speed) in &seeds {
        let length = speed * px_per_unit;
        let path = if style.curved { flow.curved_path(i, j, length) } else { flow.straight_path(j * nx + i, length) };
        let Some(glyph) = path.as_deref().and_then(|path| arrow_glyph(path, head_px)) else { continue };
        if !glyph_inside(&glyph, layout, margin, [clip_mask, footprint_mask]) {
            continue;
        }
        glyphs.push(glyph);
        rank.push(lattice_rank(i / sx, j / sy));
    }
    // clear of each other by a pixel beyond both halos
    let keep = arrows_with_room(&glyphs, &rank, (width + 2 * overlay.halo_width) as f64 + 1.0);
    for (glyph, _) in glyphs.iter().zip(keep).filter(|(_, kept)| *kept) {
        paint_glyph(img, &to_canvas(glyph, layout), overlay.color, overlay.halo_color, overlay.halo_width, width);
    }
    Some(QuiverKey {
        reference_speed: reference,
        length_px: key_length,
        units: style.units.clone(),
        color: overlay.color,
        halo_color: overlay.halo_color,
        halo_width: overlay.halo_width,
        width,
    })
}

/// The key's speed as written: whole numbers without a decimal.
pub(super) fn key_label(key: &QuiverKey) -> String {
    let speed = key.reference_speed;
    let number = if (speed - speed.round()).abs() < 1.0e-9 {
        format!("{}", speed.round() as i64)
    } else {
        format!("{speed:.1}")
    };
    if key.units.trim().is_empty() { number } else { format!("{number} {}", key.units.trim()) }
}

/// Draw the keys of a map's arrow layers in the lower-right corner of the
/// drawn map (`frame`, the domain frame the outside clear keeps, in map-local
/// pixels; absent, the whole map area), on a panel of the label halo colour,
/// the first key lowest.  The label is the size of the colour bar's tick
/// labels: the canvas plan's tick size, or on a fixed canvas the chrome's
/// text scale.
///
/// THE BREAKAGE THE FRAME PREVENTS: `woof hex render` draws a 1200 x 900
/// fixed canvas whose map area runs past the drawn frame and under the colour
/// bar; a key placed by the map area sat over the colour bar, off the map.
pub(super) fn draw_quiver_keys(img: &mut RgbaImage, layout: &Layout, frame: Option<LocalRect>, keys: &[QuiverKey]) {
    let plan_px = layout.plan.as_ref().map(|plan| plan.tick_px.max(8.0));
    let (line_h, pad) = match plan_px {
        Some(size_px) => (text::line_height_px(size_px, false) as f64, (size_px as f64 * 0.5).round().max(3.0)),
        None => {
            let line_h = text::regular_line_height_with_factor(layout.text_scale, layout.label_factor) as f64;
            (line_h, (line_h * 0.4).round().max(3.0))
        }
    };
    let label_width = |label: &str| match plan_px {
        Some(size_px) => text::text_width_px(label, size_px, false) as f64,
        None => text::text_width_with_factor(label, layout.text_scale, layout.label_factor) as f64,
    };
    let (map_left, map_top) = (layout.map_x as f64, layout.map_y as f64);
    let (map_right, map_bottom) = ((layout.map_x + layout.map_w) as f64, (layout.map_y + layout.map_h) as f64);
    let (left, top, right_edge, bottom_edge) = match frame {
        Some(rect) => (
            (map_left + rect.min_x as f64).max(map_left),
            (map_top + rect.min_y as f64).max(map_top),
            (map_left + rect.max_x as f64 + 1.0).min(map_right),
            (map_top + rect.max_y as f64 + 1.0).min(map_bottom),
        ),
        None => (map_left, map_top, map_right, map_bottom),
    };
    let mut bottom = bottom_edge - pad;
    for key in keys {
        let label = key_label(key);
        let text_w = label_width(&label);
        let head_px = head_length_px(key.width);
        let arrow_len = key.length_px.max(head_px * 1.5);
        let content_h = line_h.max(2.0 * head_px * HEAD_HALF_WIDTH + 2.0);
        let box_w = pad + arrow_len + pad + text_w + pad;
        let box_h = content_h + 2.0 * pad;
        let right = right_edge - pad;
        let (x0, y0) = ((right - box_w).round(), (bottom - box_h).round());
        if x0 < left || y0 < top {
            return;
        }
        let panel = vec![(x0, y0), (x0 + box_w, y0), (x0 + box_w, y0 + box_h), (x0, y0 + box_h)];
        draw::fill_polygon(img, &[panel.clone()], Rgba { a: 225, ..layout.halo }, None);
        let mut ring = panel;
        ring.push((x0, y0));
        draw::draw_polyline_aa(img, &ring, Rgba { a: 110, ..key.color }, 1);
        let mid_y = y0 + box_h * 0.5;
        let path = [(x0 + pad, mid_y), (x0 + pad + arrow_len, mid_y)];
        if let Some(glyph) = arrow_glyph(&path, head_px) {
            paint_glyph(img, &glyph, key.color, key.halo_color, key.halo_width, key.width);
        }
        let text_x = (x0 + pad + arrow_len + pad).round() as i32;
        let text_y = (mid_y - line_h * 0.5).round() as i32;
        match plan_px {
            Some(size_px) => text::draw_text_px(img, &label, text_x, text_y, key.color, size_px, false),
            None => text::draw_text_with_factor(
                img,
                &label,
                text_x,
                text_y,
                key.color,
                layout.text_scale,
                layout.label_factor,
            ),
        }
        bottom = y0 - pad * 0.5;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::georeference::ResolvedProjection;
    use crate::overlay::DirectionProjection;
    use crate::request::QuiverStyle;

    fn layout(size: u32) -> Layout {
        Layout {
            map_x: 0,
            map_y: 0,
            map_w: size,
            map_h: size,
            halo: Rgba::WHITE,
            title_factor: 1.0,
            label_factor: 1.0,
            cbar_x: 0,
            cbar_y: 0,
            cbar_w: 0,
            cbar_h: 0,
            title_y: 0,
            subtitle_y: 0,
            text_scale: 1,
            label_gap: 14,
            plan: None,
        }
    }

    fn overlay(nx: usize, ny: usize, wind: impl Fn(usize, usize) -> (f32, f32), curved: bool) -> BarbOverlay {
        let (mut u, mut v) = (Vec::with_capacity(nx * ny), Vec::with_capacity(nx * ny));
        for j in 0..ny {
            for i in 0..nx {
                let (a, b) = wind(i, j);
                u.push(a);
                v.push(b);
            }
        }
        BarbOverlay {
            direction_projection: None,
            latitude_deg: None,
            direction_arrows: false,
            quiver: Some(QuiverStyle {
                curved,
                reference_speed: Some(10.0),
                units: "kt".into(),
                calm_speed: 0.5,
            }),
            u,
            v,
            ny,
            nx,
            stride_x: 10,
            stride_y: 10,
            spacing_px: 0.0,
            color: Rgba::BLACK,
            halo_color: Rgba::WHITE,
            halo_width: 1,
            width: 1,
            length_px: 20.0,
        }
    }

    /// Radius of the circle through three points.
    fn circumradius(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
        let (ab, bc, ca) = (
            (b.0 - a.0).hypot(b.1 - a.1),
            (c.0 - b.0).hypot(c.1 - b.1),
            (a.0 - c.0).hypot(a.1 - c.1),
        );
        let area2 = ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs();
        ab * bc * ca / (2.0 * area2)
    }

    /// Solid rotation about the grid's middle: every curved arrow is an arc of
    /// the circle through its point, its curvature 1/r within 1 %, its points
    /// on the circle within 0.2 % of r, and it turns through its arc length over
    /// r (radians) within 1 %, at radii of 20 to 160 pixels.
    #[test]
    fn a_curved_arrow_in_solid_rotation_has_curvature_one_over_r() {
        // 101 x 101 points over 401 x 401 pixels: 4 px per cell, x east, y down
        let (n, size) = (101usize, 401u32);
        let layout = layout(size);
        let centre = 50.0;
        let wind = |i: usize, j: usize| {
            let (x, y) = (i as f64 - centre, j as f64 - centre);
            ((-0.4 * y) as f32, (0.4 * x) as f32)
        };
        let overlay = overlay(n, n, wind, true);
        let mut flow = Flow::new(&overlay, &layout, None, 0.0).unwrap();
        let middle = flow.point_pixel(50 * n + 50).unwrap();
        for (i, j) in [(55usize, 50usize), (60, 50), (50, 70), (30, 50), (50, 10)] {
            let seed = flow.point_pixel(j * n + i).unwrap();
            let r = (seed.0 - middle.0).hypot(seed.1 - middle.1);
            let arc = r; // one radian
            let path = flow.curved_path(i, j, arc).unwrap();
            for p in &path {
                let radius = (p.0 - middle.0).hypot(p.1 - middle.1);
                assert!((radius - r).abs() <= 0.002 * r, "r={r}: a point at {radius}");
            }
            let length: f64 = path.windows(2).map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1)).sum();
            assert!((length - arc).abs() <= 0.01 * arc, "r={r}: arc {length} for {arc}");
            let fitted = circumradius(path[0], path[path.len() / 2], path[path.len() - 1]);
            assert!((1.0 / fitted - 1.0 / r).abs() <= 0.01 / r, "r={r}: curvature 1/{fitted}");
            let heading = |a: (f64, f64), b: (f64, f64)| (b.1 - a.1).atan2(b.0 - a.0);
            let first = heading(path[0], path[1]);
            let last = heading(path[path.len() - 2], path[path.len() - 1]);
            let mut turn = (last - first).abs();
            if turn > std::f64::consts::PI {
                turn = 2.0 * std::f64::consts::PI - turn;
            }
            // the end segments' headings are taken at their midpoints, one step in from each end
            let step = (arc / STEPS_PER_ARROW).max(MIN_STEP_PX);
            let expected = (length - step) / r;
            assert!((turn - expected).abs() <= 0.01 * expected, "r={r}: turned {turn} for {expected}");
            let worst = path.iter().map(|p| ((p.0 - middle.0).hypot(p.1 - middle.1) - r).abs() / r).fold(0.0, f64::max);
            eprintln!(
                "ROTATION r={r:.0}px curvature_err={:.2e} turn_err={:.2e} worst_radius_err={worst:.2e} arc_err={:.2e}",
                ((1.0 / fitted - 1.0 / r) * r).abs(),
                ((turn - expected) / expected).abs(),
                ((length - arc) / arc).abs()
            );
            // counterclockwise on the map: the flow is cyclonic (north up)
            let cross = (path[1].0 - path[0].0) * (path[path.len() - 1].1 - path[0].1)
                - (path[1].1 - path[0].1) * (path[path.len() - 1].0 - path[0].0);
            assert!(cross < 0.0, "r={r}: the arc bends clockwise on the screen");
        }
    }

    /// The same rotation on the sphere, drawn on a Lambert map from a lat-lon
    /// grid (a hex mesh's window over an ArWen-style projection): every point
    /// of a curved arrow keeps its great-circle distance from the centre within
    /// 0.5 %.
    #[test]
    fn a_curved_arrow_on_a_lambert_map_follows_the_small_circle() {
        let projection = ResolvedProjection::LambertConformal {
            standard_parallel_1_deg: 30.0,
            standard_parallel_2_deg: 60.0,
            central_meridian_deg: -100.0,
            reference_latitude_deg: 45.0,
        };
        let (nx, ny) = (121usize, 81usize);
        let (lat0, lon0, dlat, dlon) = (30.0, -125.0, 0.375, 0.5);
        let mut lat_lon = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                lat_lon.push(((lat0 + dlat * j as f64) as f32, (lon0 + dlon * i as f64) as f32));
            }
        }
        let projected: Vec<(f64, f64)> =
            lat_lon.iter().map(|&(a, o)| projection.project(a as f64, o as f64)).collect();
        let (x_min, x_max) = projected.iter().fold((f64::MAX, f64::MIN), |m, p| (m.0.min(p.0), m.1.max(p.0)));
        let (y_min, y_max) = projected.iter().fold((f64::MAX, f64::MIN), |m, p| (m.0.min(p.1), m.1.max(p.1)));
        let size = 900u32;
        let layout = layout(size);
        let w = (size - 1) as f64;
        let points: Vec<Option<(f32, f32)>> = projected
            .iter()
            .map(|p| {
                Some((((p.0 - x_min) / (x_max - x_min) * w) as f32, ((1.0 - (p.1 - y_min) / (y_max - y_min)) * w) as f32))
            })
            .collect();
        // rotation about the axis through (45 N, 100 W): v = omega x r, earth-relative east/north
        let (clat, clon) = (45.0f64.to_radians(), (-100.0f64).to_radians());
        let axis = (clat.cos() * clon.cos(), clat.cos() * clon.sin(), clat.sin());
        let wind = |i: usize, j: usize| {
            let (lat, lon) = (lat_lon[j * nx + i].0 as f64, lat_lon[j * nx + i].1 as f64);
            let (la, lo) = (lat.to_radians(), lon.to_radians());
            let r = (la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin());
            let vel = (axis.1 * r.2 - axis.2 * r.1, axis.2 * r.0 - axis.0 * r.2, axis.0 * r.1 - axis.1 * r.0);
            let east = (-lo.sin(), lo.cos(), 0.0);
            let north = (-la.sin() * lo.cos(), -la.sin() * lo.sin(), la.cos());
            let dot = |a: (f64, f64, f64), b: (f64, f64, f64)| a.0 * b.0 + a.1 * b.1 + a.2 * b.2;
            ((40.0 * dot(vel, east)) as f32, (40.0 * dot(vel, north)) as f32)
        };
        let mut overlay = overlay(nx, ny, wind, true);
        overlay.direction_projection = Some(std::sync::Arc::new(DirectionProjection {
            projection,
            extent: crate::overlay::MapExtent { x_min, x_max, y_min, y_max },
            lat_lon: lat_lon.clone(),
        }));
        let mut flow = Flow::new(&overlay, &layout, Some(&points), 0.0).unwrap();
        let distance = |lat: f64, lon: f64| {
            let (la, lo) = (lat.to_radians(), lon.to_radians());
            (la.sin() * clat.sin() + la.cos() * clat.cos() * (lo - clon).cos()).clamp(-1.0, 1.0).acos()
        };
        let lat_lon_at = |i: f64, j: f64| (lat0 + dlat * j, lon0 + dlon * i);
        for (i, j) in [(60usize, 50usize), (70, 40), (40, 30), (80, 60)] {
            let seed_distance = distance(lat_lon_at(i as f64, j as f64).0, lat_lon_at(i as f64, j as f64).1);
            for sign in [1.0, -1.0] {
                let path = flow.trace((i as f64, j as f64), 120.0, sign, 1.0);
                assert!(path.len() > 60, "({i},{j}) stopped after {} points", path.len());
                let mut worst = 0.0f64;
                for (_, (gi, gj)) in &path {
                    let (lat, lon) = lat_lon_at(*gi, *gj);
                    let d = distance(lat, lon);
                    assert!((d - seed_distance).abs() <= 0.005 * seed_distance, "({i},{j}): {d} for {seed_distance}");
                    worst = worst.max((d - seed_distance).abs() / seed_distance);
                }
                eprintln!(
                    "LAMBERT seed ({i},{j}) {:.2} deg from the centre, {} px traced, worst distance err {worst:.2e}",
                    seed_distance.to_degrees(),
                    path.len() - 1
                );
            }
        }
    }

    /// A uniform wind: a curved arrow is the straight arrow, its tail, head and
    /// shaft within 1e-6 px, and the map the same pixels within one grey level.
    #[test]
    fn a_uniform_field_draws_curved_arrows_equal_to_straight_ones() {
        let (n, size) = (101usize, 401u32);
        let layout = layout(size);
        let curved = overlay(n, n, |_, _| (8.0, 6.0), true);
        let straight = overlay(n, n, |_, _| (8.0, 6.0), false);
        let mut flow_c = Flow::new(&curved, &layout, None, 0.0).unwrap();
        let mut flow_s = Flow::new(&straight, &layout, None, 0.0).unwrap();
        let path_c = flow_c.curved_path(50, 50, 37.0).unwrap();
        let path_s = flow_s.straight_path(50 * n + 50, 37.0).unwrap();
        let glyph_c = arrow_glyph(&path_c, 10.0).unwrap();
        let glyph_s = arrow_glyph(&path_s, 10.0).unwrap();
        assert_eq!(glyph_c.shaft.len(), 2, "a straight run is one segment");
        for (a, b) in glyph_c.shaft.iter().chain(glyph_c.head.iter()).zip(glyph_s.shaft.iter().chain(glyph_s.head.iter())) {
            assert!((a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6, "{a:?} against {b:?}");
        }
        let draw = |overlay: &BarbOverlay| {
            let mut img = RgbaImage::from_pixel(size, size, image::Rgba([255, 255, 255, 255]));
            let key = draw_quivers(&mut img, &layout, overlay, None, None, None).unwrap();
            (img, key)
        };
        let (img_c, key_c) = draw(&curved);
        let (img_s, key_s) = draw(&straight);
        assert_eq!(key_c, key_s);
        assert!(img_c.pixels().any(|p| p.0 != [255, 255, 255, 255]));
        // The same pixels painted, each within one level: the integrated ends
        // differ from the straight ones by rounding (1e-13 px), which can move
        // an antialiased edge pixel by one grey level and no more.
        for (x, y, c) in img_c.enumerate_pixels() {
            let s = img_s.get_pixel(x, y);
            assert_eq!(c.0 == [255, 255, 255, 255], s.0 == [255, 255, 255, 255], "({x},{y}) painted in one only");
            for k in 0..4 {
                assert!((c.0[k] as i32 - s.0[k] as i32).abs() <= 1, "({x},{y}): {:?} against {:?}", c.0, s.0);
            }
        }
    }

    /// Arrow length is speed over the key's speed times the key's length, the
    /// key is one barb spacing, and a calm point gets no arrow.
    #[test]
    fn arrows_are_speed_scaled_to_the_key_and_calm_points_have_none() {
        let (n, size) = (101usize, 401u32);
        let layout = layout(size);
        // 40 px between barb points (stride 10 at 4 px per cell)
        let mut fast = overlay(n, n, |_, _| (20.0, 0.0), false);
        let mut img = RgbaImage::from_pixel(size, size, image::Rgba([255, 255, 255, 255]));
        let key = draw_quivers(&mut img, &layout, &fast, None, None, None).unwrap();
        assert!((key.length_px - 40.0).abs() < 1e-9);
        assert_eq!(key.reference_speed, 10.0);
        assert_eq!(key_label(&key), "10 kt");
        let mut flow = Flow::new(&fast, &layout, None, 0.0).unwrap();
        let path = flow.straight_path(50 * n + 50, 20.0 * key.length_px / key.reference_speed).unwrap();
        assert!(((path[1].0 - path[0].0) - 80.0).abs() < 1e-9 && (path[1].1 - path[0].1).abs() < 1e-9);
        // the automatic key names a round speed near the 90th percentile
        fast.quiver.as_mut().unwrap().reference_speed = None;
        let mut img = RgbaImage::from_pixel(size, size, image::Rgba([255, 255, 255, 255]));
        assert_eq!(draw_quivers(&mut img, &layout, &fast, None, None, None).unwrap().reference_speed, 20.0);
        // calm everywhere: nothing drawn
        let calm = overlay(n, n, |_, _| (0.3, 0.0), false);
        let mut img = RgbaImage::from_pixel(size, size, image::Rgba([255, 255, 255, 255]));
        draw_quivers(&mut img, &layout, &calm, None, None, None);
        assert!(img.pixels().all(|p| p.0 == [255, 255, 255, 255]), "a calm point drew an arrow");
        let mut speeds = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 31.0, 33.0];
        assert_eq!(auto_reference_speed(&mut speeds), Some(30.0));
    }

    /// Arrows longer than the barb spacing do not touch: in a wind of 1.7 key
    /// speeds along the rows every second column keeps its arrow, the same ones
    /// at 1.5 and at 1.9 key speeds, and under the key's speed every point does.
    #[test]
    fn an_arrow_with_no_room_is_left_out_and_the_rest_keep_their_points() {
        let (n, size) = (101usize, 401u32);
        let layout = layout(size);
        let kept = |speed: f32, curved: bool| -> Vec<(usize, usize)> {
            let layer = overlay(n, n, |_, _| (speed, 0.0), curved);
            let mut flow = Flow::new(&layer, &layout, None, 0.0).unwrap();
            let points: Vec<(usize, usize)> = (1..10).flat_map(|j| (2..9).map(move |i| (i, j))).collect();
            let length = speed as f64 * 4.0;
            let glyphs: Vec<ArrowGlyph> = points.iter().map(|&(i, j)| {
                let (i, j) = (i * 10, j * 10);
                let path = if curved { flow.curved_path(i, j, length) } else { flow.straight_path(j * n + i, length) };
                arrow_glyph(&path.unwrap(), head_length_px(2)).unwrap()
            }).collect();
            let rank: Vec<u32> = points.iter().map(|&(i, j)| lattice_rank(i, j)).collect();
            let keep = arrows_with_room(&glyphs, &rank, 5.0);
            for (a, _) in glyphs.iter().zip(&keep).filter(|(_, k)| **k) {
                for (b, _) in glyphs.iter().zip(&keep).filter(|(b, k)| **k && *b != a) {
                    let (tail, tip) = (b.shaft[0], a.head[0]);
                    assert!((tail.0 - tip.0).hypot(tail.1 - tip.1) >= 5.0, "two drawn arrows touch at {tip:?}");
                }
            }
            points.into_iter().zip(keep).filter_map(|(p, k)| k.then_some(p)).collect()
        };
        for curved in [false, true] {
            assert_eq!(kept(8.0, curved).len(), 63, "a weak wind lost an arrow");
            let strong = kept(17.0, curved);
            assert!(strong.iter().all(|(i, _)| i % 2 == 0) && strong.len() == 4 * 9, "{strong:?}");
            assert_eq!(strong, kept(15.0, curved));
            assert_eq!(strong, kept(18.0, curved));
        }
        // drawn: white columns between the arrows of a row, where one line ran before
        let layer = overlay(n, n, |_, _| (17.0, 0.0), false);
        let mut img = RgbaImage::from_pixel(size, size, image::Rgba([255, 255, 255, 255]));
        draw_quivers(&mut img, &layout, &layer, None, None, None).unwrap();
        let gaps = (100..300).filter(|&x| img.get_pixel(x, 200).0 == [255, 255, 255, 255]).count();
        assert!(gaps >= 15, "the middle row is one line: {gaps} clear pixels");
    }

    /// A point off the mesh (NaN) stops a curved arrow, and an arrow that
    /// would cross the drawn domain's edge is not drawn.
    #[test]
    fn arrows_stop_off_the_mesh_and_stay_inside_the_domain() {
        let (n, size) = (101usize, 401u32);
        let layout = layout(size);
        let holed = overlay(n, n, |i, _| if i > 55 { (f32::NAN, f32::NAN) } else { (10.0, 0.0) }, true);
        let mut flow = Flow::new(&holed, &layout, None, 0.0).unwrap();
        let downstream = flow.trace((50.0, 50.0), 60.0, 1.0, 1.0);
        let last = downstream.last().unwrap().1;
        assert!(last.0 <= 55.0 + 1e-9, "the path ran onto the missing points: {last:?}");
        // a footprint holding only the left half: no paint crosses into the right half
        let mut footprint = RgbaImage::new(size, size);
        for y in 0..size {
            for x in 0..200 {
                footprint.put_pixel(x, y, image::Rgba([255, 255, 255, 255]));
            }
        }
        let uniform = overlay(n, n, |_, _| (10.0, 0.0), true);
        let mut img = RgbaImage::from_pixel(size, size, image::Rgba([255, 255, 255, 255]));
        draw_quivers(&mut img, &layout, &uniform, None, None, Some(&footprint));
        assert!(img.enumerate_pixels().any(|(x, _, p)| x < 200 && p.0 != [255, 255, 255, 255]));
        assert!(img.enumerate_pixels().all(|(x, _, p)| x < 200 || p.0 == [255, 255, 255, 255]));
    }

    /// Draw time of one wind layer against barbs: a 560 x 560 lat-lon grid on
    /// a Lambert map of 900 x 800 px (a hex 3 km window's shape), a vortex in a
    /// jet, points 44 px apart (a planned frame's barb spacing).  Prints the
    /// median of 15 draws; run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn draw_time_against_barbs() {
        let projection = ResolvedProjection::LambertConformal {
            standard_parallel_1_deg: 30.0,
            standard_parallel_2_deg: 60.0,
            central_meridian_deg: -81.0,
            reference_latitude_deg: 30.0,
        };
        let (nx, ny, w, h) = (560usize, 560usize, 900u32, 800u32);
        let (lat0, lon0, step) = (26.0, -86.0, 0.018);
        let lat_lon: Vec<(f32, f32)> = (0..ny)
            .flat_map(|j| (0..nx).map(move |i| ((lat0 + step * j as f64) as f32, (lon0 + step * i as f64) as f32)))
            .collect();
        let projected: Vec<(f64, f64)> = lat_lon.iter().map(|&(a, o)| projection.project(a as f64, o as f64)).collect();
        let (x_min, x_max) = projected.iter().fold((f64::MAX, f64::MIN), |m, p| (m.0.min(p.0), m.1.max(p.0)));
        let (y_min, y_max) = projected.iter().fold((f64::MAX, f64::MIN), |m, p| (m.0.min(p.1), m.1.max(p.1)));
        let points: Vec<Option<(f32, f32)>> = projected
            .iter()
            .map(|p| {
                Some((
                    ((p.0 - x_min) / (x_max - x_min) * (w - 1) as f64) as f32,
                    ((1.0 - (p.1 - y_min) / (y_max - y_min)) * (h - 1) as f64) as f32,
                ))
            })
            .collect();
        let mut layout = layout(w);
        layout.map_h = h;
        let wind = |i: usize, j: usize| {
            let (x, y) = (i as f64 - 280.0, j as f64 - 300.0);
            let r2 = (x * x + y * y) / (80.0 * 80.0);
            let swirl = 60.0 * (-r2).exp();
            let jet = 50.0 * (-((j as f64 - 450.0) / 40.0).powi(2)).exp();
            ((-swirl * y / 80.0 + jet + 5.0) as f32, (swirl * x / 80.0 + 3.0) as f32)
        };
        let stride = (44.0 / (w as f64 / (nx - 1) as f64)).round() as usize;
        let projection_arc = std::sync::Arc::new(DirectionProjection {
            projection,
            extent: crate::overlay::MapExtent { x_min, x_max, y_min, y_max },
            lat_lon,
        });
        let layer = |quiver: Option<bool>| {
            let mut layer = overlay(nx, ny, wind, quiver.unwrap_or(false));
            layer.stride_x = stride;
            layer.stride_y = stride;
            layer.quiver.as_mut().unwrap().reference_speed = None;
            if quiver.is_none() {
                layer.quiver = None;
            } else {
                layer.direction_projection = Some(projection_arc.clone());
            }
            layer
        };
        for (name, layer) in [("barbs", layer(None)), ("straight", layer(Some(false))), ("curved", layer(Some(true)))] {
            let mut times = Vec::new();
            for _ in 0..15 {
                let mut img = RgbaImage::from_pixel(w, h, image::Rgba([255, 255, 255, 255]));
                let start = std::time::Instant::now();
                if layer.quiver.is_some() {
                    let key = draw_quivers(&mut img, &layout, &layer, Some(&points), None, None);
                    draw_quiver_keys(&mut img, &layout, None, &key.into_iter().collect::<Vec<_>>());
                } else {
                    super::super::draw_barbs(&mut img, &layout, &layer, Some(&points), None, None);
                }
                times.push(start.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(f64::total_cmp);
            eprintln!("DRAW_MS {name} median {:.2} min {:.2} (stride {stride})", times[7], times[0]);
        }
    }

    /// The key sits inside the drawn map frame, not merely inside the map area:
    /// on a fixed canvas the area runs past the frame and under the colour bar
    /// (`woof hex render`, 1200 x 900), and a key placed by the area sat there.
    #[test]
    fn the_key_sits_inside_the_drawn_frame() {
        let mut layout = layout(400);
        layout.map_h = 300;
        layout.text_scale = 3;
        let key = QuiverKey {
            reference_speed: 15.0,
            length_px: 40.0,
            units: "kt".to_string(),
            color: Rgba::BLACK,
            halo_color: Rgba::WHITE,
            halo_width: 1,
            width: 2,
        };
        let frame = LocalRect { min_x: 50, max_x: 249, min_y: 20, max_y: 219 };
        let blank = image::Rgba([10, 200, 10, 255]);
        let mut img = RgbaImage::from_pixel(400, 300, blank);
        draw_quiver_keys(&mut img, &layout, Some(frame), std::slice::from_ref(&key));
        let mut painted = 0;
        for (x, y, pixel) in img.enumerate_pixels() {
            if *pixel != blank {
                painted += 1;
                assert!((50..=249).contains(&x) && (20..=219).contains(&y), "key paint at ({x}, {y}) outside the frame");
            }
        }
        assert!(painted > 0, "no key drawn");
        // The label is the colour bar tick labels' size on a fixed canvas.
        let tick_line = text::regular_line_height_with_factor(layout.text_scale, layout.label_factor);
        let mut rows: Vec<u32> = img.enumerate_pixels().filter(|p| *p.2 != blank).map(|p| p.1).collect();
        rows.sort_unstable();
        let panel_h = rows[rows.len() - 1] - rows[0] + 1;
        assert!(panel_h as f64 <= tick_line as f64 * 1.9 + 2.0, "panel {panel_h} px for a {tick_line} px tick line");
    }

    /// The off state: a layer without `quiver` serializes as before (no key),
    /// and a request written before quivers existed reads with none.
    #[test]
    fn a_layer_without_quivers_serializes_as_before() {
        let layer = crate::request::WindBarbLayer {
            direction_arrows: false,
            u: vec![1.0],
            v: vec![2.0],
            stride_x: 1,
            stride_y: 1,
            spacing_px: 0.0,
            color: crate::request::Color::BLACK,
            halo_color: crate::request::Color::WHITE,
            halo_width: 1,
            width: 1,
            length_px: 20.0,
            quiver: None,
        };
        let json = serde_json::to_string(&layer).unwrap();
        assert!(!json.contains("quiver"), "{json}");
        let read: crate::request::WindBarbLayer = serde_json::from_str(&json).unwrap();
        assert_eq!(read, layer);
    }
}
