//! The walk on a whole geodesic sphere (an icosahedron cut 2^k times: a Voronoi mesh of 12 pentagons and hexagons,
//! like the MPAS meshes), filed as a version 2 cell file and a neighbour file by this test's own small writer.

use rw_hexpath::mesh::{angle, dot, face_uv, unit, v3, Mesh};
use rw_hexpath::polygon::{contains, polygon, ring};
use rw_hexpath::walk::{length_km, tangent};
use rw_hexpath::wcn::native::{encode, load_wcn, sha256};
use rw_hexpath::{walk, WalkError, MAX_LEG_DEG, R_KM};
use std::collections::{BTreeSet, HashMap};

/// The geodesic sphere: vertices and their neighbours (the triangulation's edges).
fn icosphere(cuts: usize) -> (Vec<[f64; 3]>, Vec<BTreeSet<usize>>) {
    let t = (1.0 + 5f64.sqrt()) / 2.0;
    let mut v: Vec<[f64; 3]> = [
        [-1.0, t, 0.0], [1.0, t, 0.0], [-1.0, -t, 0.0], [1.0, -t, 0.0], [0.0, -1.0, t], [0.0, 1.0, t],
        [0.0, -1.0, -t], [0.0, 1.0, -t], [t, 0.0, -1.0], [t, 0.0, 1.0], [-t, 0.0, -1.0], [-t, 0.0, 1.0],
    ]
    .iter()
    .map(|p| unit(*p))
    .collect();
    let mut f: Vec<[usize; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
        [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
        [8, 6, 7], [9, 8, 1],
    ];
    for _ in 0..cuts {
        let mut mid: HashMap<(usize, usize), usize> = HashMap::new();
        let mut nf = Vec::with_capacity(4 * f.len());
        for tri in &f {
            let mut m = [0usize; 3];
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                let key = (a.min(b), a.max(b));
                m[k] = *mid.entry(key).or_insert_with(|| {
                    let (p, q) = (v[a], v[b]);
                    v.push(unit([p[0] + q[0], p[1] + q[1], p[2] + q[2]]));
                    v.len() - 1
                });
            }
            nf.push([tri[0], m[0], m[2]]);
            nf.push([tri[1], m[1], m[0]]);
            nf.push([tri[2], m[2], m[1]]);
            nf.push([m[0], m[1], m[2]]);
        }
        f = nf;
    }
    let mut nb = vec![BTreeSet::new(); v.len()];
    for tri in &f {
        for k in 0..3 {
            nb[tri[k]].insert(tri[(k + 1) % 3]);
            nb[tri[(k + 1) % 3]].insert(tri[k]);
        }
    }
    // Turn the points a little, so no mesh line runs along a meridian or the cube's edges by symmetry.
    let (s, c) = (0.3f64.sin(), 0.3f64.cos());
    let (s2, c2) = (0.2f64.sin(), 0.2f64.cos());
    let v = v
        .into_iter()
        .map(|p| {
            let q = [c * p[0] + s * p[2], p[1], -s * p[0] + c * p[2]];
            unit([q[0], c2 * q[1] - s2 * q[2], s2 * q[1] + c2 * q[2]])
        })
        .collect();
    (v, nb)
}

/// A small cell file (version 2, one tile level) and the matching lists, as `keep/cells.rs` files them.
fn files(cuts: usize, level: u8) -> (Vec<u8>, Vec<Vec<u32>>, Vec<[f64; 3]>) {
    let (v, nb) = icosphere(cuts);
    let n = v.len();
    let s = (1u32 << level) as f64;
    let face_km = std::f64::consts::FRAC_PI_2 * R_KM;
    let key: Vec<(u8, u16, u16, u16, u16)> = v
        .iter()
        .map(|p| {
            let (f, u, w) = face_uv(*p);
            let x = (u * s).floor().min(s - 1.0);
            let y = (w * s).floor().min(s - 1.0);
            let qu = ((u * s - x) * 65535.0).round().clamp(0.0, 65535.0) as u16;
            let qv = ((w * s - y) * 65535.0).round().clamp(0.0, 65535.0) as u16;
            (f as u8, y as u16, x as u16, qu, qv)
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (key[i].0, key[i].1, key[i].2));
    let mut pos_of = vec![0u32; n];
    for (p, &i) in order.iter().enumerate() {
        pos_of[i] = p as u32;
    }
    let spacing_km = nb[0].iter().map(|&j| angle(v[0], v[j])).fold(0.0, f64::max) * R_KM;
    let radius_km = 0.75 * spacing_km;
    let mut rows = Vec::new();
    let mut blocks = Vec::new();
    let mut start = 0;
    let mut tiles = 0;
    while start < n {
        let k0 = (key[order[start]].0, key[order[start]].1, key[order[start]].2);
        let mut end = start;
        while end < n && (key[order[end]].0, key[order[end]].1, key[order[end]].2) == k0 {
            end += 1;
        }
        rows.push(level);
        rows.push(k0.0);
        rows.extend_from_slice(&k0.2.to_le_bytes());
        rows.extend_from_slice(&k0.1.to_le_bytes());
        rows.extend_from_slice(&0u16.to_le_bytes());
        rows.extend_from_slice(&(start as u32).to_le_bytes());
        rows.extend_from_slice(&((end - start) as u32).to_le_bytes());
        rows.extend_from_slice(&(radius_km as f32).to_le_bytes());
        for &i in &order[start..end] {
            blocks.extend_from_slice(&key[i].3.to_le_bytes());
            blocks.extend_from_slice(&key[i].4.to_le_bytes());
            let qr = ((radius_km / (face_km / s)) * 65535.0).ceil() as u16 + 1;
            blocks.extend_from_slice(&qr.to_le_bytes());
        }
        for &i in &order[start..end] {
            blocks.extend_from_slice(&(i as u32 + 1).to_le_bytes());
        }
        tiles += 1;
        start = end;
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"WCC1");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(tiles as u32).to_le_bytes());
    let mut name = b"icosphere".to_vec();
    name.resize(48, 0);
    out.extend_from_slice(&name);
    out.extend_from_slice(&rows);
    out.extend_from_slice(&blocks);
    let mut lists = vec![Vec::new(); n];
    for i in 0..n {
        lists[pos_of[i] as usize] = nb[i].iter().map(|&j| pos_of[j]).collect();
    }
    let mut centres = vec![[0.0; 3]; n];
    for i in 0..n {
        centres[pos_of[i] as usize] = v[i];
    }
    (out, lists, centres)
}

fn whole(cuts: usize, level: u8) -> Mesh {
    let (wcc, lists, _) = files(cuts, level);
    let sha = sha256(&wcc);
    let mut m = rw_hexpath::wcn::native::mesh_from_wcc(&wcc).unwrap();
    let bytes = encode(&m, &lists, &sha, &serde_json::json!({"test": true})).unwrap();
    load_wcn(&mut m, &bytes, &sha).unwrap();
    m
}

fn brute_nearest(m: &Mesh, p: [f64; 3]) -> u32 {
    let mut best = (f64::NEG_INFINITY, 0);
    for q in 0..m.cells {
        let d = dot(m.centre(q).unwrap(), p);
        if d > best.0 {
            best = (d, q);
        }
    }
    best.1
}

/// The point `s_km` along a path of legs.
fn point_at(pts: &[[f64; 3]], s_km: f64) -> [f64; 3] {
    let mut left = s_km / R_KM;
    for w in pts.windows(2) {
        let (a, b) = (unit(w[0]), unit(w[1]));
        let th = angle(a, b);
        if left <= th {
            let t = tangent(a, b);
            return [a[0] * left.cos() + t[0] * left.sin(), a[1] * left.cos() + t[1] * left.sin(), a[2] * left.cos() + t[2] * left.sin()];
        }
        left -= th;
    }
    unit(*pts.last().unwrap())
}

struct Rnd(u64);
impl Rnd {
    fn f(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn point(&mut self) -> [f64; 3] {
        let z = 2.0 * self.f() - 1.0;
        let o = std::f64::consts::TAU * self.f();
        let r = (1.0 - z * z).sqrt();
        [r * o.cos(), z, r * o.sin()]
    }
}

#[test]
fn lengths_sum_to_the_path_steps_go_to_neighbours_and_every_crossing_is_the_nearest_cell() {
    let m = whole(5, 1); // 10,242 cells, about 220 km apart, 24 tiles
    let mut r = Rnd(99);
    let mut cells = 0;
    for i in 0..300 {
        let k = 2 + i % 3;
        let mut pts = vec![r.point()];
        while pts.len() < k {
            let q = *pts.last().unwrap();
            let p = r.point();
            let w = angle(q, p) * if i % 7 == 0 { 0.001 } else { 0.8 };
            let t = tangent(q, p);
            pts.push([q[0] * w.cos() + t[0] * w.sin(), q[1] * w.cos() + t[1] * w.sin(), q[2] * w.cos() + t[2] * w.sin()]);
        }
        let cs = walk(&m, &pts).unwrap();
        cells += cs.len();
        let sum: f64 = cs.iter().map(|c| c.s1_km - c.s0_km).sum();
        assert!((sum - length_km(&pts)).abs() < 1e-6, "path {i}: crossings sum to {sum} km, the path is {}", length_km(&pts));
        assert!(cs[0].s0_km == 0.0 && (cs.last().unwrap().s1_km - length_km(&pts)).abs() < 1e-6);
        for w in cs.windows(2) {
            assert!((w[0].s1_km - w[1].s0_km).abs() < 1e-9, "path {i}: a gap between crossings");
            assert!(m.neighbours(w[0].pos).unwrap().contains(&w[1].pos), "path {i}: a step to a cell that is not a neighbour");
        }
        // The middle of each crossing lies in that cell, and both ends lie on its outline.
        for c in &cs {
            let mid = point_at(&pts, 0.5 * (c.s0_km + c.s1_km));
            if c.s1_km - c.s0_km > 1e-3 {
                assert_eq!(brute_nearest(&m, mid), c.pos, "path {i}: a crossing's middle is in another cell");
            }
        }
        assert_eq!(cs[0].pos, brute_nearest(&m, unit(pts[0])));
        assert_eq!(cs.last().unwrap().pos, brute_nearest(&m, unit(*pts.last().unwrap())));
    }
    assert!(cells > 3000, "only {cells} crossings in all");
}

#[test]
fn a_leg_over_179_degrees_is_refused_by_name() {
    let m = whole(3, 1);
    let a = v3(0.0, 0.0);
    let b = v3(0.0, 179.5);
    match walk(&m, &[v3(10.0, 0.0), a, b]) {
        Err(WalkError::LegTooLong { leg, deg }) => {
            assert_eq!(leg, 1);
            assert!(deg > MAX_LEG_DEG && deg < 180.0);
            let msg = WalkError::LegTooLong { leg, deg }.to_string();
            assert!(msg.contains("leg 2") && msg.contains("179"), "{msg}");
        }
        other => panic!("not refused: {other:?}"),
    }
    assert!(walk(&m, &[a, v3(0.0, 178.9)]).is_ok());
    assert!(matches!(walk(&m, &[a]), Err(WalkError::BadPath(_))));
}

#[test]
fn polygons_close_hold_their_centre_and_every_corner_is_equally_far_from_its_three_cells() {
    let m = whole(4, 1);
    let mut sides = [0usize; 8];
    for p in 0..m.cells {
        let c = m.centre(p).unwrap();
        let poly = polygon(&m, p).unwrap();
        let rg = ring(&m, p).unwrap();
        sides[poly.len()] += 1;
        assert!(poly.len() >= 5 && contains(&poly, c), "cell {p}");
        for i in 0..poly.len() {
            let dc = angle(poly[i], c);
            for x in [rg[i].1, rg[(i + 1) % rg.len()].1] {
                assert!((angle(poly[i], x) - dc).abs() < 1e-12, "cell {p} corner {i}");
            }
            // Consecutive cells share their corners: the polygon's sides meet with no gap.
            let other = polygon(&m, rg[i].0).unwrap();
            assert!(other.iter().any(|q| angle(*q, poly[i]) < 1e-12), "cell {p} corner {i} is not its neighbour's");
        }
    }
    assert_eq!(sides[5], 12, "the 12 pentagons");
    assert_eq!(sides[6] as u32 + 12, m.cells);
}

#[test]
fn locate_is_the_nearest_centre_and_tiles_load_one_by_one() {
    let (wcc, lists, centres) = files(5, 1);
    let sha = sha256(&wcc);
    let full = whole(5, 1);
    let mut r = Rnd(5);
    for _ in 0..500 {
        let p = r.point();
        assert_eq!(full.locate(p).unwrap(), brute_nearest(&full, p));
    }
    // A mesh loaded tile by tile answers Need until every tile the call reaches is in, then the same answer.
    let bytes = encode(&full, &lists, &sha, &serde_json::json!({})).unwrap();
    let h = rw_hexpath::wcn::WcnHeader::parse(&bytes).unwrap();
    let mut lazy = Mesh::from_header(&wcc).unwrap();
    let pts = [v3(40.0, -140.0), v3(40.0, -60.0), v3(10.0, -30.0)];
    let mut rounds = 0;
    let want = walk(&full, &pts).unwrap();
    let ahead = lazy.tiles_along(&pts, 50.0);
    assert!(!ahead.is_empty() && ahead.len() < lazy.tiles.len());
    let got = loop {
        match walk(&lazy, &pts) {
            Ok(cs) => break cs,
            Err(WalkError::Need(n)) => {
                rounds += 1;
                for t in n.0 {
                    let (a, b) = lazy.tile_cell_bytes(t);
                    lazy.load_centres(t, &wcc[a..b]).unwrap();
                    let (off, len, _) = h.table[t as usize];
                    let mut raw = Vec::new();
                    use std::io::Read;
                    flate2::read::ZlibDecoder::new(&bytes[off as usize..(off + len as u64) as usize]).read_to_end(&mut raw).unwrap();
                    lazy.load_neighbours(t, &raw).unwrap();
                }
            }
            Err(e) => panic!("{e}"),
        }
    };
    assert!(rounds >= 2, "loaded in {rounds} rounds");
    assert_eq!(got, want);
    for c in &got {
        assert!(ahead.contains(&lazy.tile_of(c.pos)), "a crossed cell's tile was not in tiles_along");
    }
    assert!(centres.len() as u32 == full.cells);
}

#[test]
fn the_neighbour_file_reads_back_and_is_refused_for_another_cell_file() {
    let (wcc, lists, _) = files(3, 1);
    let sha = sha256(&wcc);
    let m0 = rw_hexpath::wcn::native::mesh_from_wcc(&wcc).unwrap();
    let bytes = encode(&m0, &lists, &sha, &serde_json::json!({"x": 1})).unwrap();
    let mut m = rw_hexpath::wcn::native::mesh_from_wcc(&wcc).unwrap();
    load_wcn(&mut m, &bytes, &sha).unwrap();
    for p in 0..m.cells {
        assert_eq!(m.neighbours(p).unwrap(), lists[p as usize].as_slice());
    }
    let mut other = sha;
    other[0] ^= 1;
    let e = load_wcn(&mut m, &bytes, &other).unwrap_err();
    assert!(e.contains("another cell file"), "{e}");
    let h = rw_hexpath::wcn::WcnHeader::parse(&bytes).unwrap();
    assert!(h.len() <= 65536);
    assert_eq!(h.sha_hex().len(), 64);
}
