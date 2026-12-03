//! A cell's exact outline: its corners are the circumcentres of its dual triangles (the cell and two consecutive
//! neighbours), the points equally far from the three centres, so each side lies on the bisector the walk crosses.

use crate::mesh::{cross, dot, norm, sub, unit, Mesh, Need};

/// The point on the sphere equally far from three centres (`cells-core.ts` `vertexOf`), on the side they face.
pub fn circumcentre(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let n = cross(sub(b, a), sub(c, a));
    let l = norm(n) * dot(n, a).signum();
    [n[0] / l, n[1] / l, n[2] / l]
}

/// The cell's neighbours in turn, counter-clockwise seen from outside the sphere.
pub fn ring(mesh: &Mesh, pos: u32) -> Result<Vec<(u32, [f64; 3])>, Need> {
    let c = mesh.centre(pos)?;
    let mut need = Vec::new();
    let mut ns = Vec::new();
    for &n in mesh.neighbours(pos)? {
        match mesh.centre(n) {
            Ok(x) => ns.push((n, x)),
            Err(Need(t)) => need.extend(t),
        }
    }
    if !need.is_empty() {
        need.sort_unstable();
        need.dedup();
        return Err(Need(need));
    }
    let h = if c[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let e1 = unit(cross(h, c));
    let e2 = cross(c, e1);
    let mut keyed: Vec<(f64, u32, [f64; 3])> = ns
        .into_iter()
        .map(|(n, x)| {
            let d = sub(x, c);
            (dot(d, e2).atan2(dot(d, e1)), n, x)
        })
        .collect();
    keyed.sort_by(|p, q| p.0.total_cmp(&q.0));
    Ok(keyed.into_iter().map(|(_, n, x)| (n, x)).collect())
}

/// The cell's corners, counter-clockwise seen from outside, one for each pair of neighbours in turn.
pub fn polygon(mesh: &Mesh, pos: u32) -> Result<Vec<[f64; 3]>, Need> {
    let c = mesh.centre(pos)?;
    let r = ring(mesh, pos)?;
    let k = r.len();
    Ok((0..k).map(|i| circumcentre(c, r[i].1, r[(i + 1) % k].1)).collect())
}

/// Does the polygon (counter-clockwise from outside) hold the point: on the inner side of every side's great circle.
pub fn contains(corners: &[[f64; 3]], p: [f64; 3]) -> bool {
    let k = corners.len();
    (0..k).all(|i| dot(cross(corners[i], corners[(i + 1) % k]), p) >= 0.0)
}
