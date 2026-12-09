//! Durable publication using the boundary consumer's existing series contract.
use super::{BoundaryInterval, IntervalReceipt, LbcConfig};
use crate::error::MpasResult;
use std::{io::Write, path::Path};

fn atomic(path: &Path, value: &serde_json::Value) -> MpasResult<()> {
    let temporary = path.with_extension("json.partial");
    let mut file = std::fs::File::create(&temporary)?;
    serde_json::to_writer(&mut file, value)
        .map_err(|e| crate::error::MpasError::Refusal(e.to_string()))?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    std::fs::rename(temporary, path)?;
    Ok(())
}
pub fn begin(cfg: &LbcConfig) -> MpasResult<()> {
    std::fs::create_dir_all(&cfg.out_dir)?;
    let _ = std::fs::remove_file(cfg.out_dir.join("lbc-failed.json"));
    for interval in &cfg.intervals {
        let path = cfg.out_dir.join(format!(
            "lbc.{}.nc.ready.json",
            interval.valid_time.replace(':', ".")
        ));
        if path.exists() {
            std::fs::remove_file(path)?;
        }
    }
    if cfg.intervals.len() >= 2 {
        atomic(
            &cfg.out_dir.join("lbc-series.json"),
            &serde_json::json!({
                "schema":"gpuwm-hex.lbc-series/v1","interval_seconds":cfg.fg_interval_seconds,
                "valid_times":cfg.intervals.iter().map(|i|&i.valid_time).collect::<Vec<_>>()
            }),
        )?;
    }
    Ok(())
}
pub fn ready(one: &IntervalReceipt) -> MpasResult<()> {
    let path = Path::new(&one.out_path);
    atomic(
        &path.with_file_name(format!(
            "{}.ready.json",
            path.file_name().unwrap().to_string_lossy()
        )),
        &serde_json::json!({"schema":"gpuwm-hex.lbc.hour/v1","valid_time":one.valid_time,
            "path":path.file_name().unwrap().to_string_lossy(),"bytes":path.metadata()?.len(),
            "sha256":one.out_sha256}),
    )
}
pub fn failed(cfg: &LbcConfig, error: &str) {
    let _ = atomic(
        &cfg.out_dir.join("lbc-failed.json"),
        &serde_json::json!({"error":error}),
    );
}

/// A pool can start from cold zeros after the first time only if every wind
/// slot is overwritten and the same fields retain the same level slots.
/// Explicit pressure donors keep the native sequential pool behavior.
pub struct Independent {
    pub levels: Vec<f32>,
    pub scalar_species: usize,
}
pub fn independent_levels(intervals: &[BoundaryInterval]) -> MpasResult<Option<Independent>> {
    use crate::rrfs_init::{metfile::MetReader, scalars};
    let mut first = None;
    let mut levels = Vec::<f32>::new();
    for interval in intervals {
        let mut reader = MetReader::open_headers(&interval.met_path)?;
        let mut signature = Vec::new();
        while let Some((slab, _)) = reader.next_header()? {
            if super::LBC_MET_FIELDS.contains(&slab.field.as_str())
                || scalars::input_index(&slab.field).is_some()
            {
                if matches!(slab.field.as_str(), "PRES" | "PRESSURE") {
                    return Ok(None);
                }
                signature.push((slab.field, slab.xlvl.to_bits()));
            }
        }
        if let Some(ref expected) = first {
            if expected != &signature {
                return Ok(None);
            }
        } else {
            for (field, bits) in &signature {
                let level = f32::from_bits(*bits);
                if field != "SOILHGT" && !levels.contains(&level) {
                    levels.push(level);
                }
            }
            for wind in ["UU", "VV"] {
                if levels
                    .iter()
                    .any(|v| !signature.contains(&(wind.into(), v.to_bits())))
                {
                    return Ok(None);
                }
            }
            first = Some(signature);
        }
    }
    let scalar_species = first
        .unwrap_or_default()
        .iter()
        .filter_map(|(f, _)| scalars::input_index(f))
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    Ok(Some(Independent {
        levels,
        scalar_species,
    }))
}

pub fn workers(cfg: &LbcConfig, nc: usize, ne: usize, nz: usize, scalar_species: usize) -> usize {
    let (shared, per_job) = memory_per_time(cfg, nc, ne, nz, scalar_species);
    let requested = std::env::var("RW_MPAS_LBC_JOBS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    workers_for(memory_budget(), shared, per_job, requested, rayon::current_num_threads(), cfg.intervals.len())
}

/// Bytes shared by every boundary time, and bytes one time in flight holds.
pub fn memory_per_time(cfg: &LbcConfig, nc: usize, ne: usize, nz: usize, scalar_species: usize) -> (u64, u64) {
    // Include columns, work arrays, output fields and vector headers. Shared
    // mesh/metrics and two contributing aerosol months are counted once.
    let shared = (ne as u64 * 2 * (nz + 1) as u64 + nc as u64 * (nz + 1) as u64) * 4
        + nc as u64 * cfg.gocart_levels as u64 * 3 * 2 * 4
        + 1_000_000_000;
    let per_job = nc as u64
        * (cfg.n_fg_levels as u64 * 24
            + nz as u64 * 40
            + 192
            + scalar_species as u64 * (cfg.n_fg_levels + nz) as u64 * 4)
        + ne as u64 * (cfg.n_fg_levels as u64 * 8 + nz as u64 * 12 + 64);
    (shared, per_job)
}

/// How many boundary times run at once: as many as the memory budget holds after the shared arrays (at least one),
/// never more than the times after the first (which runs alone), a quarter of the pool's threads, or
/// `RW_MPAS_LBC_JOBS`.
///
/// THE BREAKAGE THIS PREVENTS (30 Nov 2026, North America 3 km, 13.4 M cells): the budget was the machine's
/// MemAvailable capped at 56 GB and the count capped at 2, neither tied to a measured failure, so on a 2 TB machine a
/// time (about 167 GB by this estimate; one worker measured 128.6 GB) never had a partner and four 76 GB boundary
/// times ran one after another while the machine had room for three at once. The budget is now the memory this process
/// can really use (the smaller of MemAvailable and its cgroup's headroom; see `memory_budget`).
pub fn workers_for(budget: u64, shared: u64, per_job: u64, requested: usize, threads: usize, intervals: usize) -> usize {
    let count = (budget.saturating_sub(shared) / per_job.max(1)) as usize;
    count
        .max(1)
        .min(requested.max(1))
        .min((threads / 4).max(1))
        .min(intervals.saturating_sub(1).max(1))
}

/// Bytes the boundary times may hold: `RW_MPAS_LBC_MEMORY_GB` when set (a shared machine's share), else three
/// quarters of what the process can use now: the smaller of MemAvailable and the headroom of its own cgroup
/// (a container sees the host's MemAvailable, not its limit).
pub fn memory_budget() -> u64 {
    if let Some(gb) = std::env::var("RW_MPAS_LBC_MEMORY_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
        return (gb.max(0.0) * 1e9) as u64;
    }
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| {
        s.lines().find_map(|line| {
            line.strip_prefix("MemAvailable:")
                .and_then(|v| v.split_whitespace().next())
                .and_then(|v| v.parse::<u64>().ok())
                .map(|v| v * 1024)
        })
    });
    // The tightest limit on the way from this process's cgroup up to the root (a user slice or a container
    // carries the limit, the scope below it often says "max").
    let cgroup = std::fs::read_to_string("/proc/self/cgroup").ok().and_then(|s| {
        let path = s.lines().find_map(|l| l.strip_prefix("0::"))?.trim().to_string();
        let mut dir = std::path::Path::new("/sys/fs/cgroup").join(path.trim_start_matches('/'));
        let mut tightest: Option<u64> = None;
        loop {
            if let (Ok(max), Ok(current)) = (
                std::fs::read_to_string(dir.join("memory.max")),
                std::fs::read_to_string(dir.join("memory.current")),
            ) {
                let stat = std::fs::read_to_string(dir.join("memory.stat")).unwrap_or_default();
                if let Some(h) = cgroup_headroom_with_stat(&max, &current, &stat) {
                    tightest = Some(tightest.map_or(h, |t| t.min(h)));
                }
            }
            if dir == std::path::Path::new("/sys/fs/cgroup") || !dir.pop() {
                break;
            }
        }
        tightest
    });
    let available = match (meminfo, cgroup) {
        (Some(m), Some(c)) => m.min(c),
        (Some(m), None) => m,
        (None, Some(c)) => c,
        (None, None) => 32_000_000_000,
    };
    available / 4 * 3
}

/// A cgroup v2 limit less its usage, or `None` when it has no limit ("max") or the files do not parse.
pub fn cgroup_headroom(max: &str, current: &str) -> Option<u64> {
    cgroup_headroom_with_stat(max, current, "")
}

/// A cgroup v2 limit less the usage the kernel cannot drop: `memory.current` counts the page cache of every file the
/// cgroup has read or written, and its `inactive_file` pages are given back on demand, so they are not counted as used.
///
/// THE BREAKAGE THIS PREVENTS (single-thread fix verification, 1 Dec 2026): a container's limit is where this budget
/// binds (the North America boxes: memory.max 725 GiB, MemAvailable is the host's), and the page cache of the files
/// the start producer has just written is charged to it. Measured on conus3km (2.34 M cells, a cgroup scope): 21 GiB
/// of file pages charged as the first boundary time ended, with 0.3 GiB of private memory. At 13.4 M cells the start
/// alone is 190 GB, so counting its cache as used takes the three times the budget allows on that container down to
/// one or two.
pub fn cgroup_headroom_with_stat(max: &str, current: &str, stat: &str) -> Option<u64> {
    let max = max.trim();
    if max == "max" {
        return None;
    }
    let max: u64 = max.parse().ok()?;
    let current: u64 = current.trim().parse().ok()?;
    let reclaimable = stat
        .lines()
        .find_map(|l| l.strip_prefix("inactive_file "))
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0);
    Some(max.saturating_sub(current.saturating_sub(reclaimable)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_machine_runs_boundary_times_together() {
        // The North America 3 km shape: 13,430,326 cells, 40,301,541 edges, 59 layers, 58 first-guess levels,
        // 10 scalar species, 3 GOCART levels: the formula of memory_per_time written out.
        let (nc, ne, nz, nfg, species, gocart) = (13_430_326u64, 40_301_541u64, 59u64, 58u64, 10u64, 3u64);
        let shared = (ne * 2 * (nz + 1) + nc * (nz + 1)) * 4 + nc * gocart * 3 * 2 * 4 + 1_000_000_000;
        let per_job = nc * (nfg * 24 + nz * 40 + 192 + species * (nfg + nz) * 4) + ne * (nfg * 8 + nz * 12 + 64);
        // A 2 TiB machine (three quarters usable): the three times after the first all run at once.
        assert_eq!(workers_for(2_199_023_255_552 / 4 * 3, shared, per_job, usize::MAX, 192, 4), 3);
        // The old 56 GB budget held none beside the first; one at a time is still the floor.
        assert_eq!(workers_for(56_000_000_000, shared, per_job, usize::MAX, 192, 4), 1);
        // The caller's own word and the pool's threads still bound it.
        assert_eq!(workers_for(u64::MAX, shared, per_job, 2, 192, 10), 2);
        assert_eq!(workers_for(u64::MAX, shared, per_job, usize::MAX, 8, 10), 2);
        // One time only: one worker.
        assert_eq!(workers_for(u64::MAX, shared, per_job, usize::MAX, 192, 1), 1);
    }

    #[test]
    fn cgroup_headroom_reads_limit_less_usage() {
        assert_eq!(cgroup_headroom("778630594560
", "100
"), Some(778_630_594_460));
        assert_eq!(cgroup_headroom("max
", "100
"), None);
        assert_eq!(cgroup_headroom("10", "20"), Some(0));
        assert_eq!(cgroup_headroom("x", "1"), None);
    }

    #[test]
    fn cgroup_page_cache_is_not_counted_as_used() {
        // A 725 GiB container that has just written a 190 GB start: 300 GB charged, 250 GB of it inactive page cache.
        let stat = "anon 40000000000
file 260000000000
active_file 10000000000
inactive_file 250000000000
";
        assert_eq!(cgroup_headroom_with_stat("778630594560
", "300000000000
", stat), Some(728_630_594_560));
        // Without a memory.stat the old answer stands; cache never makes the headroom pass the limit.
        assert_eq!(cgroup_headroom_with_stat("778630594560
", "300000000000
", ""), Some(478_630_594_560));
        assert_eq!(cgroup_headroom_with_stat("100", "50", "inactive_file 80
"), Some(100));
        assert_eq!(cgroup_headroom_with_stat("max", "50", stat), None);
    }
}
