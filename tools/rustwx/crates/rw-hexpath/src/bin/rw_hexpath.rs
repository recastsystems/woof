//! rw_hexpath: the cells a path crosses, and the per-mesh neighbour file.
//!
//! ```text
//! rw_hexpath neighbours --cells cells.wcc --mesh GRID.nc [--out cells.wcn]   write the neighbour file beside the cell file
//! rw_hexpath walk   --cells cells.wcc [--wcn cells.wcn] --points "lat,lon;lat,lon[;...]" [--full]
//! rw_hexpath random --cells cells.wcc [--wcn cells.wcn] --n 1000 --seed 7 --out paths.jsonl   paths for the wasm comparer
//! rw_hexpath check  --cells cells.wcc [--wcn cells.wcn] [--every K]   polygons and walks checked over the mesh
//! ```
//! `--wcn` defaults to `cells.wcn` beside the cell file. Output is JSON on stdout.

use rw_hexpath::mesh::{angle, dot, lat_lon, v3, Mesh};
use rw_hexpath::polygon::{contains, polygon};
use rw_hexpath::walk::length_km;
use rw_hexpath::wcn::native::{encode, lists_from_grid, load_wcn, mesh_from_wcc, sha256};
use rw_hexpath::{walk, Crossed, R_KM};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("rw_hexpath: {msg}");
    std::process::exit(2)
}

struct Args(Vec<String>);
impl Args {
    fn get(&self, k: &str) -> Option<String> {
        self.0.iter().position(|a| a == k).and_then(|i| self.0.get(i + 1)).cloned()
    }
    fn need(&self, k: &str) -> String {
        self.get(k).unwrap_or_else(|| die(format!("{k} is needed")))
    }
    fn has(&self, k: &str) -> bool {
        self.0.iter().any(|a| a == k)
    }
}

fn read(p: &Path) -> Vec<u8> {
    std::fs::read(p).unwrap_or_else(|e| die(format!("{}: {e}", p.display())))
}

fn mesh_with_wcn(a: &Args) -> (Mesh, [u8; 32], f64) {
    let t0 = Instant::now();
    let wcc_path = PathBuf::from(a.need("--cells"));
    let wcc = read(&wcc_path);
    let sha = sha256(&wcc);
    let mut m = mesh_from_wcc(&wcc).unwrap_or_else(|e| die(e));
    let wcn_path = a.get("--wcn").map(PathBuf::from).unwrap_or_else(|| wcc_path.with_file_name("cells.wcn"));
    load_wcn(&mut m, &read(&wcn_path), &sha).unwrap_or_else(|e| die(e));
    (m, sha, t0.elapsed().as_secs_f64())
}

fn parse_points(s: &str) -> Vec<[f64; 3]> {
    s.split(';')
        .map(|p| {
            let mut it = p.split(',').map(|x| x.trim().parse::<f64>().unwrap_or_else(|_| die(format!("bad point {p}"))));
            let (lat, lon) = (it.next().unwrap(), it.next().unwrap_or_else(|| die(format!("bad point {p}"))));
            v3(lat, lon)
        })
        .collect()
}

fn summary(m: &Mesh, pts: &[[f64; 3]], cs: &[Crossed]) -> serde_json::Value {
    let len: Vec<f64> = cs.iter().map(|c| c.s1_km - c.s0_km).collect();
    let mut sorted = len.clone();
    sorted.sort_by(f64::total_cmp);
    let sum: f64 = len.iter().sum();
    let mut not_neighbour = 0;
    for w in cs.windows(2) {
        if !m.neighbours(w[0].pos).unwrap().contains(&w[1].pos) {
            not_neighbour += 1;
        }
    }
    let mut seen = std::collections::HashSet::new();
    let repeats = cs.iter().filter(|c| !seen.insert(c.pos)).count();
    let mut tiles: Vec<u32> = cs.iter().map(|c| m.tile_of(c.pos)).collect();
    tiles.sort_unstable();
    tiles.dedup();
    json!({
        "cells": cs.len(), "lengthKm": length_km(pts), "sumKm": sum, "sumMinusLengthM": (sum - length_km(pts)) * 1000.0,
        "crossingKm": {"min": sorted.first(), "median": sorted.get(sorted.len() / 2), "max": sorted.last()},
        "stepsNotToANeighbour": not_neighbour, "cellsListedTwice": repeats,
        "tiles": tiles.len(),
    })
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let cmd = argv.first().cloned().unwrap_or_default();
    let a = Args(argv);
    match cmd.as_str() {
        "neighbours" => {
            let t0 = Instant::now();
            let wcc_path = PathBuf::from(a.need("--cells"));
            let wcc = read(&wcc_path);
            let sha = sha256(&wcc);
            let m = mesh_from_wcc(&wcc).unwrap_or_else(|e| die(e));
            let (lists, mut note) = lists_from_grid(&m, Path::new(&a.need("--mesh"))).unwrap_or_else(|e| die(e));
            note["cellsSha256"] = json!(sha.iter().map(|b| format!("{b:02x}")).collect::<String>());
            let bytes = encode(&m, &lists, &sha, &note).unwrap_or_else(|e| die(e));
            // Read back before it is put in place: every list as written.
            let mut back = mesh_from_wcc(&wcc).unwrap();
            load_wcn(&mut back, &bytes, &sha).unwrap_or_else(|e| die(format!("read back: {e}")));
            for p in 0..m.cells {
                if back.neighbours(p).unwrap() != lists[p as usize].as_slice() {
                    die(format!("read back: position {p} differs"));
                }
            }
            let out = a.get("--out").map(PathBuf::from).unwrap_or_else(|| wcc_path.with_file_name("cells.wcn"));
            let tmp = out.with_file_name(format!(".{}.part", out.file_name().unwrap().to_string_lossy()));
            std::fs::write(&tmp, &bytes).unwrap_or_else(|e| die(format!("{}: {e}", tmp.display())));
            std::fs::rename(&tmp, &out).unwrap_or_else(|e| die(format!("{}: {e}", out.display())));
            let mut table_max = 0u32;
            let h = rw_hexpath::wcn::WcnHeader::parse(&bytes).unwrap();
            for r in &h.table {
                table_max = table_max.max(r.1);
            }
            println!(
                "{}",
                json!({"out": out.file_name().unwrap().to_string_lossy(), "bytes": bytes.len(), "headerBytes": h.len(),
                       "largestBlock": table_max, "tiles": m.tiles.len(), "cells": m.cells, "seconds": t0.elapsed().as_secs_f64(),
                       "sha256": sha256(&bytes).iter().map(|b| format!("{b:02x}")).collect::<String>(), "note": note})
            );
        }
        "walk" => {
            let (m, _, load_s) = mesh_with_wcn(&a);
            let pts = parse_points(&a.need("--points"));
            let t0 = Instant::now();
            let cs = walk(&m, &pts).unwrap_or_else(|e| die(e));
            let walk_ms = t0.elapsed().as_secs_f64() * 1e3;
            let mut s = summary(&m, &pts, &cs);
            s["walkMs"] = json!(walk_ms);
            s["loadS"] = json!(load_s);
            if a.has("--verify") {
                // Apart from the walk: the middle of each crossing, its nearest centre over every cell of the mesh.
                let mut wrong = 0;
                for c in &cs {
                    if c.s1_km - c.s0_km < 1e-3 {
                        continue;
                    }
                    let mid = rw_hexpath::mesh::unit([c.enter[0] + c.exit[0], c.enter[1] + c.exit[1], c.enter[2] + c.exit[2]]);
                    let mut best = (f64::NEG_INFINITY, 0u32);
                    for q in 0..m.cells {
                        let d = dot(m.centre(q).unwrap(), mid);
                        if d > best.0 {
                            best = (d, q);
                        }
                    }
                    if best.1 != c.pos {
                        wrong += 1;
                    }
                }
                s["middlesNotInTheirCellByBruteForce"] = json!(wrong);
            }
            if a.has("--full") {
                s["crossings"] = cs
                    .iter()
                    .map(|c| {
                        let (la, lo) = lat_lon(c.enter);
                        json!({"pos": c.pos, "s0": c.s0_km, "s1": c.s1_km, "leg": c.leg, "enterLat": la, "enterLon": lo})
                    })
                    .collect();
            }
            println!("{s}");
        }
        "random" => {
            let (m, _, _) = mesh_with_wcn(&a);
            let n: usize = a.get("--n").map(|s| s.parse().unwrap()).unwrap_or(1000);
            let mut seed: u64 = a.get("--seed").map(|s| s.parse().unwrap()).unwrap_or(7);
            let mut rnd = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) as f64 / (1u64 << 53) as f64
            };
            let mut lines = String::new();
            let t0 = Instant::now();
            let mut total_cells = 0usize;
            for i in 0..n {
                // 2 to 4 points; a point uniformly on the sphere; legs of up to about 120 degrees, some very short.
                let k = 2 + (rnd() * 3.0) as usize;
                let mut pts: Vec<[f64; 3]> = Vec::new();
                while pts.len() < k {
                    let z: f64 = 2.0 * rnd() - 1.0;
                    let o = 2.0 * std::f64::consts::PI * rnd();
                    let r = (1.0 - z * z).sqrt();
                    let mut p = [r * o.cos(), z, r * o.sin()];
                    if let Some(&q) = pts.last() {
                        // Pull the point toward the last one by a random share, so legs run from metres to 120 degrees.
                        let share = if i % 5 == 0 { 1e-5 } else { rnd() * 0.66 };
                        let w = angle(q, p).min(2.0);
                        let t = rw_hexpath::walk::tangent(q, p);
                        let s = w * share.max(1e-6);
                        p = [q[0] * s.cos() + t[0] * s.sin(), q[1] * s.cos() + t[1] * s.sin(), q[2] * s.cos() + t[2] * s.sin()];
                    }
                    pts.push(p);
                }
                let cs = walk(&m, &pts).unwrap_or_else(|e| die(e));
                total_cells += cs.len();
                let row = json!({
                    "i": i, "points": pts.iter().map(|p| p.to_vec()).collect::<Vec<_>>(),
                    "pos": cs.iter().map(|c| c.pos).collect::<Vec<_>>(),
                    "s1": cs.iter().map(|c| c.s1_km).collect::<Vec<_>>(),
                    "leg": cs.iter().map(|c| c.leg).collect::<Vec<_>>(),
                });
                lines.push_str(&row.to_string());
                lines.push('\n');
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            std::fs::write(a.need("--out"), lines).unwrap_or_else(|e| die(e));
            println!("{}", json!({"paths": n, "cells": total_cells, "walkMsTotal": ms}));
        }
        "check" => {
            let (m, _, load_s) = mesh_with_wcn(&a);
            let every: u32 = a.get("--every").map(|s| s.parse().unwrap()).unwrap_or(1);
            let t0 = Instant::now();
            let (mut checked, mut open, mut outside, mut worst_m, mut sides) = (0u64, 0u64, 0u64, 0.0f64, [0u64; 9]);
            let mut p = 0u32;
            while p < m.cells {
                let c = m.centre(p).unwrap();
                let poly = polygon(&m, p).unwrap();
                let ring = rw_hexpath::polygon::ring(&m, p).unwrap();
                sides[poly.len().min(8)] += 1;
                if poly.len() < 3 {
                    open += 1;
                }
                if !contains(&poly, c) {
                    outside += 1;
                }
                // Each corner is equally far from the cell and the two neighbours it is made from.
                for i in 0..poly.len() {
                    let dc = angle(poly[i], c);
                    for x in [ring[i].1, ring[(i + 1) % ring.len()].1] {
                        worst_m = worst_m.max((angle(poly[i], x) - dc).abs() * R_KM * 1000.0);
                    }
                }
                // The cell's corners stand within its stored radius (to the cell file's quantisation).
                let r = m.radius_km(p).unwrap() as f64;
                for q in &poly {
                    let d = angle(*q, c) * R_KM;
                    if d > r * 1.05 + 0.1 {
                        outside += 1;
                        break;
                    }
                }
                checked += 1;
                p += every;
            }
            let _ = dot;
            println!(
                "{}",
                json!({"checked": checked, "notClosed": open, "centreOutsideOrCornerPastRadius": outside,
                       "cornerEquidistanceWorstM": worst_m, "cellsBySides": sides.to_vec(), "seconds": t0.elapsed().as_secs_f64(), "loadS": load_s})
            );
        }
        _ => die("usage: rw_hexpath neighbours|walk|random|check (see the source's head)"),
    }
}
