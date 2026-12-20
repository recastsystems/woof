#![recursion_limit = "512"]
//! Public sounding viewer, ported from the live sounding window.
//! rw-store columns -> rustwx-sounding column contract -> sharppyrs (the
//! SHARPpy SPC window in Rust) rendered headless, plus JSON for the site.
pub mod analysis;
pub mod api;
pub mod options;
pub mod render;
pub mod store;
pub mod tables;

pub mod batch;
pub mod cape;
pub mod columns;
pub mod input;
pub mod nbm;
pub mod surface;
pub mod typed;

/// The fewest grid cells (or values) one task of a per-cell parallel loop takes (`with_min_len`).
///
/// THE BREAKAGE THIS PREVENTS (a live hex cycle's column stores, 2026-11-23: 12 whole-globe 0.25 degree writes at once
/// on a 384-core box, every writer's pool 384 threads; 17 of 164 aborted "has overflowed its stack", every one the
/// global view, the 2.25 km regional views never). A rayon worker that waits in a join runs other stolen jobs on top
/// of its own stack. A per-cell loop with no minimum length is split down to single cells, every stolen piece split
/// again as many ways as the pool has threads, so on a big oversubscribed pool the stolen chains nest: a backtrace of
/// the same abort (reproduced with a 256 KiB stack) was 4,381 frames of the 1,038,240-cell 2 m dewpoint loop. 8,192
/// cells (~0.1 ms of the cheapest loop) bounds each loop's split tree at a few hundred tasks a grid; the values are
/// the same, cell by cell.
pub const CELLS_PER_TASK: usize = 8192;

/// Every worker's stack in the pools this crate builds (column store, series, soundings), instead of the standard
/// library's 2 MiB default (or whatever `RUST_MIN_STACK` says). The pools also run loops of other crates (wrf-core's
/// CAPE, cloud and wind diagnostics) whose per-column splits this crate cannot bound, and a worker's stack nests one
/// stolen chain per wait (see [`CELLS_PER_TASK`] for the breakage): 32 MiB is 16 times the default under which 17 of
/// 164 global writes aborted. It is address space, not memory: a stack's pages are touched only as deep as it goes.
pub const WORKER_STACK_BYTES: usize = 32 << 20;

/// A rayon pool of `threads` workers (at least one), each with a [`WORKER_STACK_BYTES`] stack.
pub fn pool(threads: usize) -> Result<rayon::ThreadPool, String> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .stack_size(WORKER_STACK_BYTES)
        .build()
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    /// Every worker of [`crate::pool`] runs 8 MiB deep: four times the standard 2 MiB default the column store's
    /// global writes overflowed (see [`crate::CELLS_PER_TASK`]). Run in a child process, since an overflow aborts the
    /// whole process.
    #[test]
    fn pool_workers_have_the_explicit_stack() {
        if std::env::var_os("RW_POOL_STACK_CHILD").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "tests::pool_workers_have_the_explicit_stack", "--test-threads", "1"])
                .env("RW_POOL_STACK_CHILD", "1")
                .output()
                .unwrap();
            assert!(out.status.success(), "child: {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
            return;
        }
        #[inline(never)]
        fn deep(n: usize) -> u64 {
            let mut frame = [0u8; 64 << 10];
            frame[n % 4096] = n as u8;
            let frame = std::hint::black_box(&mut frame);
            if n == 0 { u64::from(frame[0]) } else { deep(n - 1) + u64::from(frame[n % 4096]) }
        }
        use rayon::prelude::*;
        let pool = crate::pool(4).unwrap();
        let sums: Vec<u64> = pool.install(|| (0..4).into_par_iter().map(|_| deep(128)).collect());
        assert_eq!(sums.len(), 4);
    }
}
