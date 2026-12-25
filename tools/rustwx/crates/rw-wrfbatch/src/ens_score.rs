//! The numbers behind `gpuwm verify-ensemble` (experimental), reached as `rw_verify --ensemble-score COMMAND ...`.
//!
//! Station location, regridding onto the verification lattice, flash binning, vertical interpolation of
//! model columns and every score are done here; Python only reads files, fetches observations and draws charts.
//!
//! Commands (all arrays are raw little-endian, row-major, [lead][j][i]; NaN = missing):
//!   locate LAT.f32 LON.f32 NY NX POINTS.tsv OUT.tsv MAX_KM EDGE RULE LAND.f32|- MOVE_KM
//!       POINTS.tsv rows: id, lat, lon, kind (land|water). RULE nearest | nearest-land.
//!       OUT.tsv rows: id, j, i, dist_km, status (kept | moved | outside | edge | dropped-water | dropped-land).
//!   regrid LAT.f32 LON.f32 NY NX SRC OUT_IDX.i32 MAX_KM
//!       SRC = lambert:NX:NY:LAT1:LON1:LOV:LATIN1:LATIN2:DX:DY  |  regular:NX:NY:LAT0:LON0:DLAT:DLON
//!             | points|LAT.f32|LON.f32     (nearest source point to each lattice cell; -1 when farther than MAX_KM)
//!   bin LAT.f32 LON.f32 NY NX NLEAD POINTS.tsv OUT.f32 MAX_KM   (rows: lead_index, lat, lon; counts per cell)
//!   columns IN.tsv OUT.tsv   (rows: key, target_hpa, p_list(Pa), v_list; log-p linear; NaN outside the column)
//!   score SPEC.tsv OUT.json  (see `Spec`)
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};

type Res<T> = Result<T, String>;
/// What `rw_verify --ensemble-score version` prints: the commands and file layouts above.
pub const CONTRACT: &str = "gpuwm.ensemble-score.v1";
const R_EARTH_KM: f64 = 6371.0;

fn die<T>(msg: impl Into<String>) -> Res<T> {
    Err(msg.into())
}
fn pf(s: &str) -> Res<f64> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("nan") || t.is_empty() || t == "-" {
        return Ok(f64::NAN);
    }
    t.parse::<f64>().map_err(|e| format!("bad number {t:?}: {e}"))
}
fn pu(s: &str) -> Res<usize> {
    s.trim().parse::<usize>().map_err(|e| format!("bad count {s:?}: {e}"))
}
fn read_f32(path: &str) -> Res<Vec<f32>> {
    let b = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if b.len() % 4 != 0 {
        return die(format!("{path}: size {} is not a whole number of f32", b.len()));
    }
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}
fn read_f32_slab(path: &str, start: usize, len: usize) -> Res<Vec<f32>> {
    let mut f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    f.seek(SeekFrom::Start((start * 4) as u64)).map_err(|e| format!("{path}: {e}"))?;
    let mut b = vec![0u8; len * 4];
    f.read_exact(&mut b).map_err(|e| format!("{path}: slab {start}+{len}: {e}"))?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}
fn write_f32(path: &str, v: &[f32]) -> Res<()> {
    let mut w = BufWriter::new(File::create(path).map_err(|e| format!("{path}: {e}"))?);
    for x in v {
        w.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}
fn xyz(lat: f64, lon: f64) -> [f64; 3] {
    let (la, lo) = (lat.to_radians(), lon.to_radians());
    [la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()]
}
fn chord_km(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
    2.0 * R_EARTH_KM * (d / 2.0).min(1.0).asin()
}

/// Nearest-cell search over any curvilinear lattice: cells bucketed by latitude/longitude.
struct Nearest {
    p: Vec<[f64; 3]>,
    bucket_deg: f64,
    buckets: BTreeMap<(i64, i64), Vec<usize>>,
}
impl Nearest {
    fn new(lat: &[f32], lon: &[f32], bucket_deg: f64) -> Nearest {
        let mut buckets: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
        let mut p = Vec::with_capacity(lat.len());
        for k in 0..lat.len() {
            let (a, b) = (lat[k] as f64, norm_lon(lon[k] as f64));
            p.push(xyz(a, b));
            if a.is_finite() && b.is_finite() {
                buckets.entry(((a / bucket_deg).floor() as i64, (b / bucket_deg).floor() as i64)).or_default().push(k);
            }
        }
        Nearest { p, bucket_deg, buckets }
    }
    /// Nearest cell within max_km satisfying `ok`, searching rings of buckets.
    fn find(&self, lat: f64, lon: f64, max_km: f64, ok: &dyn Fn(usize) -> bool) -> Option<(usize, f64)> {
        let lon = norm_lon(lon);
        let q = xyz(lat, lon);
        let (bj, bi) = ((lat / self.bucket_deg).floor() as i64, (lon / self.bucket_deg).floor() as i64);
        let dlat_deg = max_km / 111.0;
        let coslat = lat.to_radians().cos().abs().max(0.05);
        let rj = (dlat_deg / self.bucket_deg).ceil() as i64 + 1;
        let ri = ((dlat_deg / coslat) / self.bucket_deg).ceil() as i64 + 1;
        let nlon = (360.0 / self.bucket_deg).round() as i64;
        let mut best: Option<(usize, f64)> = None;
        for dj in -rj..=rj {
            for di in -ri.min(nlon / 2)..=ri.min(nlon / 2) {
                let mut kb = bi + di;
                let lo_b = (-180.0 / self.bucket_deg).floor() as i64;
                if kb < lo_b {
                    kb += nlon;
                } else if kb >= lo_b + nlon {
                    kb -= nlon;
                }
                if let Some(cells) = self.buckets.get(&(bj + dj, kb)) {
                    for &k in cells {
                        if !ok(k) {
                            continue;
                        }
                        let d = chord_km(&q, &self.p[k]);
                        if d <= max_km && best.map_or(true, |b| d < b.1 || (d == b.1 && k < b.0)) {
                            best = Some((k, d));
                        }
                    }
                }
            }
        }
        best
    }
}
fn norm_lon(lon: f64) -> f64 {
    let mut l = lon;
    while l >= 180.0 {
        l -= 360.0;
    }
    while l < -180.0 {
        l += 360.0;
    }
    l
}

fn cmd_locate(a: &[String]) -> Res<()> {
    if a.len() < 11 {
        return die("locate LAT LON NY NX POINTS OUT MAX_KM EDGE RULE LAND|- MOVE_KM");
    }
    let lat = read_f32(&a[0])?;
    let lon = read_f32(&a[1])?;
    let (ny, nx) = (pu(&a[2])?, pu(&a[3])?);
    if lat.len() != ny * nx || lon.len() != ny * nx {
        return die("locate: lattice size differs from NY*NX");
    }
    let max_km = pf(&a[6])?;
    let edge = pu(&a[7])?;
    let rule = a[8].as_str();
    let land = if a[9] == "-" { None } else { Some(read_f32(&a[9])?) };
    let move_km = pf(&a[10])?;
    let idx = Nearest::new(&lat, &lon, 0.25);
    let text = fs::read_to_string(&a[4]).map_err(|e| format!("{}: {e}", a[4]))?;
    let mut out = BufWriter::new(File::create(&a[5]).map_err(|e| e.to_string())?);
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 4 || line.starts_with('#') {
            continue;
        }
        let (id, la, lo, kind) = (f[0], pf(f[1])?, pf(f[2])?, f[3]);
        let near = idx.find(la, lo, max_km, &|_| true);
        let (status, k, d) = match near {
            None => ("outside".to_string(), usize::MAX, f64::NAN),
            Some((k, d)) => {
                let (j, i) = (k / nx, k % nx);
                if j < edge || i < edge || j + edge >= ny || i + edge >= nx {
                    ("edge".to_string(), k, d)
                } else if rule == "nearest-land" && land.is_some() {
                    let lm = land.as_ref().unwrap();
                    let want_land = kind != "water";
                    let is_land = |c: usize| lm[c] >= 0.5;
                    if is_land(k) == want_land {
                        ("kept".to_string(), k, d)
                    } else {
                        match idx.find(la, lo, move_km, &|c| is_land(c) == want_land) {
                            Some((k2, d2)) => {
                                let (j2, i2) = (k2 / nx, k2 % nx);
                                if j2 < edge || i2 < edge || j2 + edge >= ny || i2 + edge >= nx {
                                    ("edge".to_string(), k2, d2)
                                } else {
                                    ("moved".to_string(), k2, d2)
                                }
                            }
                            None => (if want_land { "dropped-water" } else { "dropped-land" }.to_string(), k, d),
                        }
                    }
                } else {
                    ("kept".to_string(), k, d)
                }
            }
        };
        let (j, i) = if k == usize::MAX { (-1i64, -1i64) } else { ((k / nx) as i64, (k % nx) as i64) };
        writeln!(out, "{id}\t{j}\t{i}\t{d:.3}\t{status}").map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())
}

/// Forward Lambert conformal (sphere, NCEP radius) to fractional grid index.
struct Lambert {
    n: f64,
    f: f64,
    lov: f64,
    x1: f64,
    y1: f64,
    dx: f64,
    dy: f64,
    nx: usize,
    ny: usize,
}
const R_NCEP_M: f64 = 6371229.0;
impl Lambert {
    fn new(nx: usize, ny: usize, lat1: f64, lon1: f64, lov: f64, latin1: f64, latin2: f64, dx: f64, dy: f64) -> Lambert {
        let (p1, p2) = (latin1.to_radians(), latin2.to_radians());
        let t = |p: f64| (std::f64::consts::FRAC_PI_4 + p / 2.0).tan();
        let n = if (latin1 - latin2).abs() < 1e-9 { p1.sin() } else { (p1.cos() / p2.cos()).ln() / (t(p2) / t(p1)).ln() };
        let f = p1.cos() * t(p1).powf(n) / n;
        let mut l = Lambert { n, f, lov, x1: 0.0, y1: 0.0, dx, dy, nx, ny };
        let (x1, y1) = l.xy(lat1, lon1);
        l.x1 = x1;
        l.y1 = y1;
        l
    }
    fn xy(&self, lat: f64, lon: f64) -> (f64, f64) {
        let t = (std::f64::consts::FRAC_PI_4 + lat.to_radians() / 2.0).tan();
        let rho = R_NCEP_M * self.f / t.powf(self.n);
        let th = self.n * norm_lon(lon - self.lov).to_radians();
        (rho * th.sin(), -rho * th.cos())
    }
    fn index(&self, lat: f64, lon: f64) -> Option<usize> {
        let (x, y) = self.xy(lat, lon);
        let i = ((x - self.x1) / self.dx).round();
        let j = ((y - self.y1) / self.dy).round();
        if i < 0.0 || j < 0.0 || i >= self.nx as f64 || j >= self.ny as f64 {
            return None;
        }
        Some(j as usize * self.nx + i as usize)
    }
}

fn cmd_regrid(a: &[String]) -> Res<()> {
    if a.len() < 7 {
        return die("regrid LAT LON NY NX SRC OUT_IDX MAX_KM");
    }
    let lat = read_f32(&a[0])?;
    let lon = read_f32(&a[1])?;
    let (ny, nx) = (pu(&a[2])?, pu(&a[3])?);
    if lat.len() != ny * nx {
        return die("regrid: lattice size differs from NY*NX");
    }
    let max_km = pf(&a[6])?;
    // A source named by files is split on '|': a Windows path holds ':'.
    let src: Vec<&str> = if a[4].starts_with("points|") { a[4].split('|').collect() } else { a[4].split(':').collect() };
    let want = match src[0] {
        "lambert" => 10,
        "regular" => 7,
        "points" => 3,
        other => return die(format!("regrid: unknown source kind {other}")),
    };
    if src.len() != want {
        return die(format!("regrid: source {:?} has {} parts, want {want}", a[4], src.len()));
    }
    let mut idx = vec![-1i32; ny * nx];
    match src[0] {
        "lambert" => {
            let v: Vec<f64> = src[3..].iter().map(|s| pf(s)).collect::<Res<_>>()?;
            let g = Lambert::new(pu(src[1])?, pu(src[2])?, v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
            for k in 0..ny * nx {
                if let Some(s) = g.index(lat[k] as f64, lon[k] as f64) {
                    idx[k] = s as i32;
                }
            }
        }
        "regular" => {
            let (snx, sny) = (pu(src[1])?, pu(src[2])?);
            let (lat0, lon0, dlat, dlon) = (pf(src[3])?, pf(src[4])?, pf(src[5])?, pf(src[6])?);
            for k in 0..ny * nx {
                let j = ((lat[k] as f64 - lat0) / dlat).round();
                let mut dl = lon[k] as f64 - lon0;
                while dl < 0.0 {
                    dl += 360.0;
                }
                while dl >= 360.0 {
                    dl -= 360.0;
                }
                let i = (dl / dlon).round();
                if j >= 0.0 && i >= 0.0 && (j as usize) < sny && (i as usize) < snx {
                    idx[k] = (j as usize * snx + i as usize) as i32;
                }
            }
        }
        "points" => {
            let slat = read_f32(src[1])?;
            let slon = read_f32(src[2])?;
            let near = Nearest::new(&slat, &slon, (max_km / 111.0).max(0.02) * 2.0);
            for k in 0..ny * nx {
                if let Some((s, _)) = near.find(lat[k] as f64, lon[k] as f64, max_km, &|_| true) {
                    idx[k] = s as i32;
                }
            }
        }
        other => return die(format!("regrid: unknown source kind {other}")),
    }
    let mut w = BufWriter::new(File::create(&a[5]).map_err(|e| e.to_string())?);
    for x in &idx {
        w.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    let n = idx.iter().filter(|&&x| x >= 0).count();
    println!("{{\"cells\":{},\"mapped\":{}}}", idx.len(), n);
    Ok(())
}

fn cmd_bin(a: &[String]) -> Res<()> {
    if a.len() < 8 {
        return die("bin LAT LON NY NX NLEAD POINTS OUT MAX_KM");
    }
    let lat = read_f32(&a[0])?;
    let lon = read_f32(&a[1])?;
    let (ny, nx, nl) = (pu(&a[2])?, pu(&a[3])?, pu(&a[4])?);
    let max_km = pf(&a[7])?;
    let near = Nearest::new(&lat, &lon, (max_km / 111.0).max(0.02) * 2.0);
    let mut grid = vec![0f32; nl * ny * nx];
    let f = File::open(&a[5]).map_err(|e| e.to_string())?;
    let (mut n, mut placed) = (0usize, 0usize);
    for line in BufReader::new(f).lines() {
        let line = line.map_err(|e| e.to_string())?;
        let v: Vec<&str> = line.split('\t').collect();
        if v.len() < 3 {
            continue;
        }
        n += 1;
        let l = pu(v[0])?;
        if l >= nl {
            continue;
        }
        if let Some((k, _)) = near.find(pf(v[1])?, pf(v[2])?, max_km, &|_| true) {
            grid[l * ny * nx + k] += 1.0;
            placed += 1;
        }
    }
    write_f32(&a[6], &grid)?;
    println!("{{\"points\":{n},\"placed\":{placed}}}");
    Ok(())
}

fn interp_logp(p: &[f64], v: &[f64], target: f64) -> f64 {
    // p in Pa, any order; log-p linear between the bracketing levels; NaN outside the column.
    let mut best = f64::NAN;
    for k in 0..p.len().saturating_sub(1) {
        let (p0, p1) = (p[k], p[k + 1]);
        if !(p0.is_finite() && p1.is_finite() && v[k].is_finite() && v[k + 1].is_finite()) {
            continue;
        }
        let (lo, hi) = if p0 < p1 { (p0, p1) } else { (p1, p0) };
        if target >= lo && target <= hi {
            let w = if p0 == p1 { 0.0 } else { (target.ln() - p0.ln()) / (p1.ln() - p0.ln()) };
            best = v[k] + w * (v[k + 1] - v[k]);
            break;
        }
    }
    best
}

fn cmd_columns(a: &[String]) -> Res<()> {
    if a.len() < 2 {
        return die("columns IN.tsv OUT.tsv");
    }
    let text = fs::read_to_string(&a[0]).map_err(|e| format!("{}: {e}", a[0]))?;
    let mut out = BufWriter::new(File::create(&a[1]).map_err(|e| e.to_string())?);
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 4 {
            continue;
        }
        let target = pf(f[1])? * 100.0;
        let p: Vec<f64> = f[2].split(',').map(pf).collect::<Res<_>>()?;
        let v: Vec<f64> = f[3].split(',').map(pf).collect::<Res<_>>()?;
        writeln!(out, "{}\t{}", f[0], interp_logp(&p, &v, target)).map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())
}

// ------------------------------------------------------------------------------------------------ scores
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        // xorshift64*, uniform in (0, 1)
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let x = self.0.wrapping_mul(0x2545F4914F6CDD1D);
        ((x >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.next(), self.next());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

#[derive(Default, Clone)]
struct PointAcc {
    n: usize,
    sum_err: f64,
    sum_sq: f64,
    sum_abs: f64,
    sum_var: f64,
    crps: f64,
    crps_fair: f64,
    rank: Vec<f64>,
    obs_err: f64,
    members: usize,
}
impl PointAcc {
    fn new(members: usize, obs_err: f64) -> PointAcc {
        PointAcc { rank: vec![0.0; members + 1], obs_err, members, ..Default::default() }
    }
    fn add(&mut self, x: &mut [f64], y: f64, rng: &mut Rng) {
        let n = x.len();
        let mean = x.iter().sum::<f64>() / n as f64;
        let var = if n > 1 { x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0) } else { 0.0 };
        self.n += 1;
        self.sum_err += mean - y;
        self.sum_sq += (mean - y).powi(2);
        self.sum_abs += (mean - y).abs();
        self.sum_var += var;
        // CRPS of the empirical distribution: mean|x-y| - sum_ij|xi-xj| / (2 N^2); fair: / (2 N (N-1)).
        let e1 = x.iter().map(|v| (v - y).abs()).sum::<f64>() / n as f64;
        let mut s = x.to_vec();
        s.sort_by(f64::total_cmp);
        let mut pair = 0.0;
        for (k, v) in s.iter().enumerate() {
            pair += (2.0 * (k as f64 + 1.0) - n as f64 - 1.0) * v;
        }
        pair *= 2.0; // sum over ordered pairs i != j of |xi - xj|
        self.crps += e1 - pair / (2.0 * (n * n) as f64);
        self.crps_fair += if n > 1 { e1 - pair / (2.0 * (n * (n - 1)) as f64) } else { e1 };
        // Rank of the observation among members perturbed by the observation error (Hamill 2001); ties random.
        for v in x.iter_mut() {
            *v += self.obs_err * rng.normal();
        }
        let below = x.iter().filter(|&&v| v < y).count();
        let ties = x.iter().filter(|&&v| v == y).count();
        let r = below + if ties > 0 { ((rng.next() * (ties + 1) as f64) as usize).min(ties) } else { 0 };
        self.rank[r] += 1.0;
    }
    fn merge(&mut self, o: &PointAcc) {
        self.n += o.n;
        self.sum_err += o.sum_err;
        self.sum_sq += o.sum_sq;
        self.sum_abs += o.sum_abs;
        self.sum_var += o.sum_var;
        self.crps += o.crps;
        self.crps_fair += o.crps_fair;
        for (a, b) in self.rank.iter_mut().zip(&o.rank) {
            *a += b;
        }
    }
    fn json(&self, lead: Option<f64>) -> String {
        let n = self.n as f64;
        let m = self.members as f64;
        let mut s = String::from("{");
        if let Some(l) = lead {
            s += &format!("\"lead\":{},", num(l));
        }
        s += &format!("\"n\":{}", self.n);
        if self.n > 0 {
            let rmse = (self.sum_sq / n).sqrt();
            let spread = (self.sum_var / n).sqrt();
            let spread_obs = (spread * spread + self.obs_err * self.obs_err).sqrt();
            let corrected = ((m + 1.0) / m * spread * spread + self.obs_err * self.obs_err).sqrt();
            let total: f64 = self.rank.iter().sum();
            let flat = 1.0 / (m + 1.0);
            let outer = if total > 0.0 { self.rank[0].max(self.rank[self.members]) / total } else { f64::NAN };
            s += &format!(
                ",\"bias\":{},\"rmse\":{},\"mae\":{},\"spread\":{},\"spread_obs\":{},\"spread_error_ratio\":{},\
                 \"spread_error_ratio_corrected\":{},\"crps\":{},\"crps_fair\":{},\"rank\":[{}],\
                 \"rank_outer_max_share\":{},\"rank_outer_over_flat\":{}",
                num(self.sum_err / n), num(rmse), num(self.sum_abs / n), num(spread), num(spread_obs),
                num(if rmse > 0.0 { spread_obs / rmse } else { f64::NAN }),
                num(if rmse > 0.0 { corrected / rmse } else { f64::NAN }),
                num(self.crps / n), num(self.crps_fair / n),
                self.rank.iter().map(|v| format!("{}", *v as u64)).collect::<Vec<_>>().join(","),
                num(outer), num(outer / flat)
            );
        }
        s + "}"
    }
}

/// A name from a caller's file as a JSON string, quotes and backslashes included.
fn quoted(s: &str) -> String {
    serde_json::Value::from(s).to_string()
}

fn num(v: f64) -> String {
    if v.is_finite() {
        let r = (v * 1e6).round() / 1e6;
        format!("{r}")
    } else {
        "null".to_string()
    }
}

/// Probability accumulator: Brier, reliability (11 bins), ROC from 101 probability levels.
#[derive(Clone)]
struct ProbAcc {
    n: f64,
    brier: f64,
    obs: f64,
    rel_p: Vec<f64>,
    rel_o: Vec<f64>,
    rel_n: Vec<f64>,
    roc_yes: Vec<f64>,
    roc_no: Vec<f64>,
}
impl ProbAcc {
    fn new() -> ProbAcc {
        ProbAcc { n: 0.0, brier: 0.0, obs: 0.0, rel_p: vec![0.0; 11], rel_o: vec![0.0; 11], rel_n: vec![0.0; 11],
                  roc_yes: vec![0.0; 101], roc_no: vec![0.0; 101] }
    }
    fn add(&mut self, p: f64, o: f64) {
        self.n += 1.0;
        self.brier += (p - o).powi(2);
        self.obs += o;
        let b = ((p * 10.0).round() as usize).min(10);
        self.rel_p[b] += p;
        self.rel_o[b] += o;
        self.rel_n[b] += 1.0;
        let r = ((p * 100.0).round() as usize).min(100);
        if o > 0.5 {
            self.roc_yes[r] += 1.0;
        } else {
            self.roc_no[r] += 1.0;
        }
    }
    fn merge(&mut self, o: &ProbAcc) {
        self.n += o.n;
        self.brier += o.brier;
        self.obs += o.obs;
        for k in 0..11 {
            self.rel_p[k] += o.rel_p[k];
            self.rel_o[k] += o.rel_o[k];
            self.rel_n[k] += o.rel_n[k];
        }
        for k in 0..101 {
            self.roc_yes[k] += o.roc_yes[k];
            self.roc_no[k] += o.roc_no[k];
        }
    }
    fn roc(&self) -> (f64, Vec<(f64, f64)>) {
        let (ty, tn): (f64, f64) = (self.roc_yes.iter().sum(), self.roc_no.iter().sum());
        if ty == 0.0 || tn == 0.0 {
            return (f64::NAN, vec![]);
        }
        // Warn at p >= level, levels descending: points from (0,0) to (1,1).
        let mut pts = vec![(0.0, 0.0)];
        let (mut h, mut f) = (0.0, 0.0);
        for k in (0..=100).rev() {
            if self.roc_yes[k] == 0.0 && self.roc_no[k] == 0.0 {
                continue;
            }
            h += self.roc_yes[k];
            f += self.roc_no[k];
            pts.push((f / tn, h / ty));
        }
        let mut area = 0.0;
        for w in pts.windows(2) {
            area += (w[1].0 - w[0].0) * (w[1].1 + w[0].1) / 2.0;
        }
        (area, pts)
    }
    fn json(&self, lead: Option<f64>) -> String {
        let mut s = String::from("{");
        if let Some(l) = lead {
            s += &format!("\"lead\":{},", num(l));
        }
        s += &format!("\"n\":{}", self.n as u64);
        if self.n > 0.0 {
            let base = self.obs / self.n;
            let bs = self.brier / self.n;
            let clim = base * (1.0 - base);
            let (area, pts) = self.roc();
            let rel: Vec<String> = (0..11)
                .filter(|&k| self.rel_n[k] > 0.0)
                .map(|k| format!("[{},{},{}]", num(self.rel_p[k] / self.rel_n[k]), num(self.rel_o[k] / self.rel_n[k]), self.rel_n[k] as u64))
                .collect();
            s += &format!(
                ",\"base_rate\":{},\"brier\":{},\"brier_climatology\":{},\"bss\":{},\"roc_area\":{},\
                 \"reliability\":[{}],\"roc\":[{}]",
                num(base), num(bs), num(clim), num(if clim > 0.0 { 1.0 - bs / clim } else { f64::NAN }), num(area),
                rel.join(","), pts.iter().map(|(f, h)| format!("[{},{}]", num(*f), num(*h))).collect::<Vec<_>>().join(",")
            );
        }
        s + "}"
    }
}

/// Square-window sums by summed-area table, zero outside the lattice (scipy uniform_filter mode constant).
fn window_sum(v: &[f64], ny: usize, nx: usize, r: usize) -> Vec<f64> {
    let mut sat = vec![0.0f64; (ny + 1) * (nx + 1)];
    for j in 0..ny {
        let mut row = 0.0;
        for i in 0..nx {
            row += v[j * nx + i];
            sat[(j + 1) * (nx + 1) + i + 1] = sat[j * (nx + 1) + i + 1] + row;
        }
    }
    let mut out = vec![0.0; ny * nx];
    for j in 0..ny {
        let (j0, j1) = (j.saturating_sub(r), (j + r + 1).min(ny));
        for i in 0..nx {
            let (i0, i1) = (i.saturating_sub(r), (i + r + 1).min(nx));
            out[j * nx + i] = sat[j1 * (nx + 1) + i1] - sat[j0 * (nx + 1) + i1] - sat[j1 * (nx + 1) + i0] + sat[j0 * (nx + 1) + i0];
        }
    }
    out
}

fn fss(f: &[f64], o: &[f64], mask: &[bool]) -> Option<f64> {
    let (mut num_, mut den) = (0.0, 0.0);
    for k in 0..f.len() {
        if mask[k] {
            num_ += (f[k] - o[k]).powi(2);
            den += f[k] * f[k] + o[k] * o[k];
        }
    }
    if den == 0.0 {
        None
    } else {
        Some(1.0 - num_ / den)
    }
}

struct Group {
    name: String,
    kind: String,
    members: Vec<usize>,
}
struct PointVar {
    var: String,
    path: String,
    obs_err: f64,
    debias: bool,
    units: String,
    given: bool, // values per member given in the file (soundings): lead, station, obs, m1..mN
}
struct PointEvent {
    name: String,
    var: String,
    thr: f64,
    cmp: String,
}
struct Event {
    name: String,
    var: String,
    obs: String,
    fthr: f64,
    othr: f64,
    cmp: String,
    radii: Vec<usize>,
    sizes: Vec<usize>,
    mask: Option<String>,
}

fn exceeds(v: f64, t: f64, cmp: &str) -> bool {
    match cmp {
        "gt" => v > t,
        "le" => v <= t,
        "lt" => v < t,
        _ => v >= t,
    }
}

/// One event window's FSS at one lead.
struct WindowFss {
    efss: Option<f64>,
    member_mean: f64,
    dispersion: f64,
    members_scored: usize,
}
/// One event at one lead: its coverage, a probability tally per radius, an FSS per window.
struct EventLead {
    cells: usize,
    obs_frac: f64,
    fc_frac: f64,
    prob: Vec<ProbAcc>,
    fss: Vec<WindowFss>,
}

fn event_lead(ev: &Event, l: usize, ny: usize, nx: usize, n: usize, paths: &[&String], others: &[&String],
              mask_all: Option<&[f32]>) -> Res<Option<EventLead>> {
    let plane = ny * nx;
    let ob = read_f32_slab(&ev.obs, l * plane, plane)?;
    let mem: Vec<Vec<f32>> = paths.iter().map(|p| read_f32_slab(p, l * plane, plane)).collect::<Res<_>>()?;
    let rest: Vec<Vec<f32>> = others.iter().map(|p| read_f32_slab(p, l * plane, plane)).collect::<Res<_>>()?;
    let mask: Vec<bool> = (0..plane)
        .map(|k| ob[k].is_finite() && mem.iter().all(|m| m[k].is_finite()) && rest.iter().all(|m| m[k].is_finite())
             && mask_all.map_or(true, |mk| mk[k] >= 0.5))
        .collect();
    let cells = mask.iter().filter(|&&b| b).count();
    if cells == 0 {
        return Ok(None);
    }
    let obin: Vec<f64> = (0..plane).map(|k| if mask[k] && exceeds(ob[k] as f64, ev.othr, &ev.cmp) { 1.0 } else { 0.0 }).collect();
    let mbin: Vec<Vec<f64>> = mem
        .iter()
        .map(|m| (0..plane).map(|k| if mask[k] && exceeds(m[k] as f64, ev.fthr, &ev.cmp) { 1.0 } else { 0.0 }).collect())
        .collect();
    let obs_frac = obin.iter().sum::<f64>() / cells as f64;
    let fc_frac = mbin.iter().map(|b| b.iter().sum::<f64>()).sum::<f64>() / (cells * n) as f64;
    let mut prob = Vec::with_capacity(ev.radii.len());
    for &r in &ev.radii {
        let oany: Vec<bool> = window_sum(&obin, ny, nx, r).iter().map(|&s| s > 0.5).collect();
        let many: Vec<Vec<f64>> = mbin.iter().map(|b| window_sum(b, ny, nx, r)).collect();
        let mut acc = ProbAcc::new();
        for k in 0..plane {
            if !mask[k] {
                continue;
            }
            let p = many.iter().filter(|w| w[k] > 0.5).count() as f64 / n as f64;
            acc.add(p, if oany[k] { 1.0 } else { 0.0 });
        }
        prob.push(acc);
    }
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let mut windows = Vec::with_capacity(ev.sizes.len());
    for &s in &ev.sizes {
        let r = s / 2;
        let area = ((2 * r + 1) * (2 * r + 1)) as f64;
        let of: Vec<f64> = window_sum(&obin, ny, nx, r).iter().map(|v| v / area).collect();
        let mf: Vec<Vec<f64>> = mbin.iter().map(|b| window_sum(b, ny, nx, r).iter().map(|v| v / area).collect()).collect();
        let nep: Vec<f64> = (0..plane).map(|k| mf.iter().map(|m| m[k]).sum::<f64>() / n as f64).collect();
        let efss = fss(&nep, &of, &mask);
        let member: Vec<f64> = mf.iter().filter_map(|m| fss(m, &of, &mask)).collect();
        let mut pairs = vec![];
        for x in 0..n {
            for y in x + 1..n {
                if let Some(v) = fss(&mf[x], &mf[y], &mask) {
                    pairs.push(v);
                }
            }
        }
        windows.push(WindowFss { efss, member_mean: mean(&member), dispersion: mean(&pairs), members_scored: member.len() });
    }
    Ok(Some(EventLead { cells, obs_frac, fc_frac, prob, fss: windows }))
}

fn cmd_score(a: &[String]) -> Res<()> {
    if a.len() < 2 {
        return die("score SPEC.tsv OUT.json");
    }
    let text = fs::read_to_string(&a[0]).map_err(|e| format!("{}: {e}", a[0]))?;
    let (mut nl, mut ny, mut nx) = (0usize, 0usize, 0usize);
    let mut leads: Vec<f64> = vec![];
    let mut seed = 1u64;
    let mut common = false;
    let mut member_ids: Vec<String> = vec![];
    let mut member_engine: Vec<String> = vec![];
    let mut groups: Vec<Group> = vec![];
    let mut fields: BTreeMap<(String, usize), String> = BTreeMap::new();
    let mut pvars: Vec<PointVar> = vec![];
    let mut pevents: Vec<PointEvent> = vec![];
    let mut events: Vec<Event> = vec![];
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "dims" => {
                nl = pu(f[1])?;
                ny = pu(f[2])?;
                nx = pu(f[3])?;
            }
            "leads" => leads = f[1].split(',').map(pf).collect::<Res<_>>()?,
            "seed" => seed = pu(f[1])? as u64,
            "common" => common = f[1] == "1",
            "member" => {
                member_ids.push(f[1].to_string());
                member_engine.push(f.get(2).unwrap_or(&"").to_string());
            }
            "group" => {
                let ids: Vec<usize> = f[3]
                    .split(',')
                    .map(|m| member_ids.iter().position(|x| x == m).ok_or(format!("group {}: no member {m}", f[1])))
                    .collect::<Res<_>>()?;
                groups.push(Group { name: f[1].into(), kind: f[2].into(), members: ids });
            }
            "field" => {
                let m = member_ids.iter().position(|x| x == f[2]).ok_or(format!("field: no member {}", f[2]))?;
                fields.insert((f[1].to_string(), m), f[3].to_string());
            }
            "points" | "pointvals" => pvars.push(PointVar {
                var: f[1].into(), path: f[2].into(), obs_err: pf(f[3])?, debias: f[4] == "1",
                units: f.get(5).unwrap_or(&"").to_string(), given: f[0] == "pointvals" }),
            "pointevent" => pevents.push(PointEvent { name: f[1].into(), var: f[2].into(), thr: pf(f[3])?, cmp: f[4].into() }),
            "event" => events.push(Event {
                name: f[1].into(), var: f[2].into(), obs: f[3].into(), fthr: pf(f[4])?, othr: pf(f[5])?, cmp: f[6].into(),
                radii: f[7].split(',').filter(|s| !s.is_empty()).map(pu).collect::<Res<_>>()?,
                sizes: f[8].split(',').filter(|s| !s.is_empty()).map(pu).collect::<Res<_>>()?,
                mask: if f.len() > 9 && f[9] != "-" { Some(f[9].to_string()) } else { None } }),
            "" | "#" => {}
            other if other.starts_with('#') => {}
            other => return die(format!("spec: unknown line kind {other}")),
        }
    }
    if leads.len() != nl {
        return die("spec: leads list differs from dims");
    }
    let plane = ny * nx;
    let nm = member_ids.len();
    // Station values per variable for every member once: rows (lead, station, obs, values in member order).
    let mut allrows: Vec<Vec<(usize, String, f64, Vec<f64>)>> = vec![];
    let mut lacking: Vec<String> = vec![];
    for pv in &pvars {
        let mut rows: Vec<(usize, String, f64, Vec<f64>)> = vec![];
        let text = fs::read_to_string(&pv.path).map_err(|e| format!("{}: {e}", pv.path))?;
        if pv.given {
            for line in text.lines() {
                let f: Vec<&str> = line.split('\t').collect();
                if f.len() < 3 + nm {
                    continue;
                }
                let all: Vec<f64> = f[3..3 + nm].iter().map(|s| pf(s)).collect::<Res<_>>()?;
                rows.push((pu(f[0])?, f[1].to_string(), pf(f[2])?, all));
            }
        } else {
            let obs: Vec<(usize, String, usize, f64)> = text
                .lines()
                .filter(|l| !l.is_empty())
                .map(|l| {
                    let f: Vec<&str> = l.split('\t').collect();
                    Ok((pu(f[0])?, f[1].to_string(), pu(f[2])? * nx + pu(f[3])?, pf(f[4])?))
                })
                .collect::<Res<_>>()?;
            let mut vals: Vec<Vec<f64>> = vec![vec![f64::NAN; nm]; obs.len()];
            for m in 0..nm {
                let Some(path) = fields.get(&(pv.var.clone(), m)) else { continue };
                let data = read_f32(path)?;
                if data.len() != nl * plane {
                    return die(format!("{path}: {} values, want {}", data.len(), nl * plane));
                }
                for (r, o) in obs.iter().enumerate() {
                    if o.0 < nl {
                        vals[r][m] = data[o.0 * plane + o.2] as f64;
                    }
                }
            }
            for (r, o) in obs.into_iter().enumerate() {
                rows.push((o.0, o.1, o.3, vals[r].clone()));
            }
        }
        rows.retain(|r| r.0 < nl && r.2.is_finite());
        // A member with no value anywhere does not carry the variable. It is named, and it takes no part in the common
        // sample: one group without gusts left every other group without a gust score.
        let carries: Vec<bool> = (0..nm).map(|m| rows.iter().any(|r| r.3[m].is_finite())).collect();
        if !rows.is_empty() && carries.contains(&false) {
            let names: Vec<String> = (0..nm).filter(|&m| !carries[m]).map(|m| quoted(&member_ids[m])).collect();
            lacking.push(format!("{}:[{}]", quoted(&pv.var), names.join(",")));
        }
        if common {
            rows.retain(|r| r.3.iter().zip(&carries).all(|(v, &c)| !c || v.is_finite()));
        }
        allrows.push(rows);
    }
    let mut out = String::from("{\"schema\":\"gpuwm.verify-ensemble.scores.v1\",\"groups\":{");
    let mut first_group = true;
    for g in &groups {
        // Wrapping, as the release build has always done: a debug build stopped here on the overflow.
        let mut rng = Rng(seed ^ (g.name.len() as u64).wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1));
        let n = g.members.len();
        let engines: Vec<String> = g.members.iter().map(|&m| member_engine[m].clone()).collect();
        if !first_group {
            out += ",";
        }
        first_group = false;
        out += &format!(
            "{}:{{\"kind\":{},\"members\":[{}],\"engines\":[{}],\"points\":{{",
            quoted(&g.name), quoted(&g.kind),
            g.members.iter().map(|&m| quoted(&member_ids[m])).collect::<Vec<_>>().join(","),
            engines.iter().map(|e| quoted(e)).collect::<Vec<_>>().join(",")
        );
        // Station values per variable: rows (lead, station, obs, member values in group order).
        let mut samples: BTreeMap<String, Vec<(usize, String, f64, Vec<f64>)>> = BTreeMap::new();
        let mut first_var = true;
        for (pvi, pv) in pvars.iter().enumerate() {
            let mut rows: Vec<(usize, String, f64, Vec<f64>)> = allrows[pvi]
                .iter()
                .map(|r| (r.0, r.1.clone(), r.2, g.members.iter().map(|&m| r.3[m]).collect()))
                .collect();
            // Only complete cases: the observation and every member of the group present.
            rows.retain(|r| r.2.is_finite() && r.3.iter().all(|v| v.is_finite()));
            if pv.debias {
                // Each engine's mean error over the whole sample, removed from its own members (in-sample).
                let mut by: BTreeMap<String, (f64, f64)> = BTreeMap::new();
                for r in &rows {
                    for (gi, v) in r.3.iter().enumerate() {
                        let e = by.entry(engines[gi].clone()).or_insert((0.0, 0.0));
                        e.0 += v - r.2;
                        e.1 += 1.0;
                    }
                }
                for r in rows.iter_mut() {
                    for (gi, v) in r.3.iter_mut().enumerate() {
                        let e = by[&engines[gi]];
                        *v -= e.0 / e.1;
                    }
                }
            }
            let mut per: Vec<PointAcc> = (0..nl).map(|_| PointAcc::new(n, pv.obs_err)).collect();
            for r in &rows {
                let mut x = r.3.clone();
                per[r.0].add(&mut x, r.2, &mut rng);
            }
            let mut all = PointAcc::new(n, pv.obs_err);
            for p in &per {
                all.merge(p);
            }
            if !first_var {
                out += ",";
            }
            first_var = false;
            out += &format!(
                "{}:{{\"units\":{},\"obs_error\":{},\"debiased\":{},\"all\":{},\"leads\":[{}]}}",
                quoted(&pv.var), quoted(&pv.units), num(pv.obs_err), pv.debias, all.json(None),
                per.iter().enumerate().filter(|(_, p)| p.n > 0).map(|(l, p)| p.json(Some(leads[l]))).collect::<Vec<_>>().join(",")
            );
            samples.insert(pv.var.clone(), rows);
        }
        out += "},\"point_events\":{";
        let mut first_pe = true;
        for pe in &pevents {
            let Some(rows) = samples.get(&pe.var) else { continue };
            let mut per: Vec<ProbAcc> = (0..nl).map(|_| ProbAcc::new()).collect();
            for r in rows {
                let p = r.3.iter().filter(|&&v| exceeds(v, pe.thr, &pe.cmp)).count() as f64 / n as f64;
                per[r.0].add(p, if exceeds(r.2, pe.thr, &pe.cmp) { 1.0 } else { 0.0 });
            }
            let mut all = ProbAcc::new();
            for p in &per {
                all.merge(p);
            }
            if !first_pe {
                out += ",";
            }
            first_pe = false;
            out += &format!(
                "{}:{{\"var\":{},\"threshold\":{},\"comparison\":{},\"all\":{},\"leads\":[{}]}}",
                quoted(&pe.name), quoted(&pe.var), num(pe.thr), quoted(&pe.cmp), all.json(None),
                per.iter().enumerate().filter(|(_, p)| p.n > 0.0).map(|(l, p)| p.json(Some(leads[l]))).collect::<Vec<_>>().join(",")
            );
        }
        out += "},\"events\":{";
        let mut first_ev = true;
        for ev in &events {
            let Some(paths) = g.members.iter().map(|&m| fields.get(&(ev.var.clone(), m))).collect::<Option<Vec<&String>>>()
                else { continue };
            let others: Vec<&String> = if common {
                (0..nm).filter(|m| !g.members.contains(m)).filter_map(|m| fields.get(&(ev.var.clone(), m))).collect()
            } else {
                vec![]
            };
            let mask_all = match &ev.mask {
                Some(p) => Some(read_f32(p)?),
                None => None,
            };
            // One lead at a time on each core, as many at once as about 4 GB of planes allows; joined in lead order.
            let held = (n + others.len()).max(1) * plane * 28;
            let at_once = (4usize << 30).checked_div(held.max(1)).unwrap_or(1).clamp(1, rayon::current_num_threads().max(1));
            let mut scored: Vec<Option<EventLead>> = Vec::with_capacity(nl);
            for block in (0..nl).collect::<Vec<_>>().chunks(at_once) {
                scored.extend(block.par_iter().map(|&l| event_lead(ev, l, ny, nx, n, &paths, &others, mask_all.as_deref()))
                    .collect::<Res<Vec<_>>>()?);
            }
            let mut prob: Vec<Vec<ProbAcc>> = ev.radii.iter().map(|_| (0..nl).map(|_| ProbAcc::new()).collect()).collect();
            let mut fss_rows: Vec<Vec<String>> = ev.sizes.iter().map(|_| vec![]).collect();
            let mut fss_sum: Vec<(f64, f64)> = ev.sizes.iter().map(|_| (0.0, 0.0)).collect();
            let mut cover: Vec<String> = vec![];
            for (l, done) in scored.into_iter().enumerate() {
                let Some(done) = done else { continue };
                cover.push(format!("{{\"lead\":{},\"cells\":{},\"obs_frac\":{},\"fc_frac\":{}}}",
                    num(leads[l]), done.cells, num(done.obs_frac), num(done.fc_frac)));
                for (ri, acc) in done.prob.into_iter().enumerate() {
                    prob[ri][l] = acc;
                }
                for (si, w) in done.fss.into_iter().enumerate() {
                    if let Some(e) = w.efss {
                        fss_sum[si].0 += e;
                        fss_sum[si].1 += 1.0;
                    }
                    fss_rows[si].push(format!(
                        "{{\"lead\":{},\"efss\":{},\"member_fss_mean\":{},\"dispersion_fss\":{},\"members_scored\":{}}}",
                        num(leads[l]), num(w.efss.unwrap_or(f64::NAN)), num(w.member_mean), num(w.dispersion), w.members_scored
                    ));
                }
            }
            if !first_ev {
                out += ",";
            }
            first_ev = false;
            out += &format!(
                "{}:{{\"var\":{},\"forecast_threshold\":{},\"obs_threshold\":{},\"comparison\":{},\"coverage\":[{}],\"nmep\":{{",
                quoted(&ev.name), quoted(&ev.var), num(ev.fthr), num(ev.othr), quoted(&ev.cmp), cover.join(",")
            );
            out += &ev
                .radii
                .iter()
                .enumerate()
                .map(|(ri, r)| {
                    let mut all = ProbAcc::new();
                    for p in &prob[ri] {
                        all.merge(p);
                    }
                    format!(
                        "\"{r}\":{{\"all\":{},\"leads\":[{}]}}",
                        all.json(None),
                        prob[ri].iter().enumerate().filter(|(_, p)| p.n > 0.0).map(|(l, p)| p.json(Some(leads[l]))).collect::<Vec<_>>().join(",")
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            out += "},\"fss\":{";
            out += &ev
                .sizes
                .iter()
                .enumerate()
                .map(|(si, s)| format!("\"{s}\":{{\"efss_mean\":{},\"leads\":[{}]}}",
                    num(if fss_sum[si].1 > 0.0 { fss_sum[si].0 / fss_sum[si].1 } else { f64::NAN }), fss_rows[si].join(",")))
                .collect::<Vec<_>>()
                .join(",");
            out += "}}";
        }
        out += "}}";
    }
    out += &format!("}},\"points_lacking\":{{{}}}}}\n", lacking.join(","));
    fs::write(&a[1], out).map_err(|e| e.to_string())
}

/// Run one command; the arguments after `--ensemble-score`.
pub fn run(args: &[String]) -> Res<()> {
    let Some((command, rest)) = args.split_first() else {
        return die("needs a command: locate, regrid, bin, columns, score or version");
    };
    match command.as_str() {
        "locate" => cmd_locate(rest),
        "regrid" => cmd_regrid(rest),
        "bin" => cmd_bin(rest),
        "columns" => cmd_columns(rest),
        "score" => cmd_score(rest),
        "version" => {
            println!("{CONTRACT}");
            Ok(())
        }
        other => die(format!("unknown command {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_contract_answers_and_an_unknown_command_is_refused() {
        assert!(run(&args(&["version"])).is_ok());
        assert!(run(&[]).unwrap_err().contains("needs a command"));
        assert!(run(&args(&["apply"])).unwrap_err().contains("unknown command apply"));
    }

    #[test]
    fn a_source_named_by_files_is_split_on_bars_and_its_parts_counted() {
        // A Windows path holds ':', so files are joined with '|'; a source with a wrong part count is refused.
        let dir = std::env::temp_dir().join(format!("ens-score-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = |n: &str| dir.join(n).to_string_lossy().to_string();
        write_f32(&p("lat.f32"), &[35.0, 35.0, 35.1, 35.1]).unwrap();
        write_f32(&p("lon.f32"), &[-97.0, -96.9, -97.0, -96.9]).unwrap();
        write_f32(&p("slat.f32"), &[35.1]).unwrap();
        write_f32(&p("slon.f32"), &[-96.9]).unwrap();
        let src = format!("points|{}|{}", p("slat.f32"), p("slon.f32"));
        run(&args(&["regrid", &p("lat.f32"), &p("lon.f32"), "2", "2", &src, &p("idx.i32"), "5"])).unwrap();
        let idx: Vec<i32> = fs::read(p("idx.i32")).unwrap().chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert_eq!(idx, vec![-1, -1, -1, 0]);
        let bad = run(&args(&["regrid", &p("lat.f32"), &p("lon.f32"), "2", "2", "regular:1:2", &p("idx.i32"), "5"]));
        assert!(bad.unwrap_err().contains("has 3 parts, want 7"));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_column_is_interpolated_in_log_pressure_and_nan_outside() {
        let p = [100000.0, 50000.0];
        let v = [300.0, 260.0];
        let mid = interp_logp(&p, &v, 70710.678);
        assert!((mid - 280.0).abs() < 1e-3, "{mid}");
        assert!(interp_logp(&p, &v, 30000.0).is_nan());
    }
}
