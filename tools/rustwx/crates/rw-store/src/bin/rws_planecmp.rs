//! `rws_planecmp A.rws B.rws`: every plane of two store hours, compared value for value.
//!
//! [`rw_store::compare`] answers whether two hour FILES are the same (one plan, two builds). A keep profile writes a
//! subset of the planes, so its file differs from the whole plan's by construction; the question is then whether every
//! plane it does keep holds the same values, units, kind, codec, levels and selector as the same plane of the whole
//! plan. This answers that, plane by plane, as a table: `EQUAL`, `DIFFERENT` (with the first differing value), `ONLY_A`
//! and `ONLY_B`, then one `SUMMARY` line. Values are compared by their f32 bits, so NaN equals NaN only where both
//! files hold the same NaN.
//!
//! Exit 0 when no plane present in both differs and, with `--subset`, every plane of B is also in A (B a subset of A);
//! without `--subset` the two must hold the same names. Exit 1 on any difference, 2 on a usage or read error.
//!
//! `rws_planecmp --list A.rws` lists one hour's planes instead: `PLANE name kind levels units sha256`, the sha256 of
//! the plane's decoded values as little-endian f32 words, so two hours kept by different plans can be compared plane
//! by plane from their listings alone (the store-replay bench).

use std::path::PathBuf;
use std::process::ExitCode;

use rw_store::reader::HourReader;

fn main() -> ExitCode {
    let mut subset = false;
    let mut list = false;
    let mut paths = Vec::new();
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--subset" => subset = true,
            "--list" => list = true,
            "-h" | "--help" => {
                println!("usage: rws_planecmp [--subset] A.rws B.rws | rws_planecmp --list A.rws");
                return ExitCode::SUCCESS;
            }
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    if list {
        let [a] = paths.as_slice() else {
            eprintln!("usage: rws_planecmp --list A.rws");
            return ExitCode::from(2);
        };
        return match list_planes(a) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("rws_planecmp: {err}");
                ExitCode::from(2)
            }
        };
    }
    let [a, b] = paths.as_slice() else {
        eprintln!("usage: rws_planecmp [--subset] A.rws B.rws");
        return ExitCode::from(2);
    };
    match run(a, b, subset) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(err) => {
            eprintln!("rws_planecmp: {err}");
            ExitCode::from(2)
        }
    }
}

fn list_planes(a: &PathBuf) -> Result<(), String> {
    use sha2::{Digest, Sha256};
    let reader = HourReader::open(a).map_err(|e| format!("open {}: {e}", a.display()))?;
    let meta = reader.meta();
    let mut names: Vec<&str> = meta.variables.iter().map(|v| v.name.as_str()).collect();
    names.sort_unstable();
    for name in &names {
        let var = reader.variable(name).expect("listed");
        let values = if var.kind == "pressure3d" { reader.read_full_3d(name) } else { reader.read_full_2d(name) }
            .map_err(|e| format!("read {name} from {}: {e}", a.display()))?;
        let mut hash = Sha256::new();
        for value in &values {
            hash.update(value.to_le_bytes());
        }
        let levels = var.levels_hpa.iter().map(u16::to_string).collect::<Vec<_>>().join(",");
        println!("PLANE	{name}	{}	{}	{}	{:x}", var.kind, if levels.is_empty() { "-" } else { &levels }, var.units, hash.finalize());
    }
    println!("PLANES count={} nx={} ny={} grid_hash={}", names.len(), meta.nx, meta.ny, meta.grid_hash);
    Ok(())
}

fn run(a: &PathBuf, b: &PathBuf, subset: bool) -> Result<bool, String> {
    let ra = HourReader::open(a).map_err(|e| format!("open {}: {e}", a.display()))?;
    let rb = HourReader::open(b).map_err(|e| format!("open {}: {e}", b.display()))?;
    let (ma, mb) = (ra.meta(), rb.meta());
    if (ma.nx, ma.ny) != (mb.nx, mb.ny) || ma.grid_hash != mb.grid_hash {
        println!("GRID different: {}x{} {} against {}x{} {}", ma.nx, ma.ny, ma.grid_hash, mb.nx, mb.ny, mb.grid_hash);
        return Ok(false);
    }
    let (mut equal, mut different, mut only_a, mut only_b) = (0usize, 0usize, 0usize, 0usize);
    let mut names: Vec<&str> = ma.variables.iter().map(|v| v.name.as_str()).collect();
    names.sort_unstable();
    for name in &names {
        let va = ra.variable(name).expect("listed");
        let Some(vb) = rb.variable(name) else {
            println!("ONLY_A\t{name}");
            only_a += 1;
            continue;
        };
        let meta_a = (&va.units, &va.kind, &va.codec, &va.levels_hpa, &va.selector);
        let meta_b = (&vb.units, &vb.kind, &vb.codec, &vb.levels_hpa, &vb.selector);
        if meta_a != meta_b {
            println!("DIFFERENT\t{name}\tmeta {meta_a:?} against {meta_b:?}");
            different += 1;
            continue;
        }
        let read = |r: &HourReader, kind: &str| {
            if kind == "pressure3d" { r.read_full_3d(name) } else { r.read_full_2d(name) }
        };
        let xa = read(&ra, &va.kind).map_err(|e| format!("read {name} from {}: {e}", a.display()))?;
        let xb = read(&rb, &vb.kind).map_err(|e| format!("read {name} from {}: {e}", b.display()))?;
        if xa.len() != xb.len() {
            println!("DIFFERENT\t{name}\t{} values against {}", xa.len(), xb.len());
            different += 1;
            continue;
        }
        match xa.iter().zip(&xb).position(|(p, q)| p.to_bits() != q.to_bits()) {
            None => {
                println!("EQUAL\t{name}\t{}", xa.len());
                equal += 1;
            }
            Some(at) => {
                let count = xa.iter().zip(&xb).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                println!("DIFFERENT\t{name}\t{count} of {} values; first at {at}: {} against {}", xa.len(), xa[at], xb[at]);
                different += 1;
            }
        }
    }
    let mut extra: Vec<&str> = mb
        .variables
        .iter()
        .map(|v| v.name.as_str())
        .filter(|name| ra.variable(name).is_none())
        .collect();
    extra.sort_unstable();
    for name in extra {
        println!("ONLY_B\t{name}");
        only_b += 1;
    }
    println!("SUMMARY equal={equal} different={different} only_a={only_a} only_b={only_b} subset_mode={subset}");
    Ok(different == 0 && only_b == 0 && (subset || only_a == 0))
}
