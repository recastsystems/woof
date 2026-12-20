//! Persistent, explicitly sized Rayon pool for independent host kernels.
//! A task owns a disjoint output range and retains the serial arithmetic.

use rayon::prelude::*;
use std::io::Write;
use std::sync::OnceLock;

#[path = "../../preparation_resources.rs"]
pub mod resources;

fn pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| rayon::ThreadPoolBuilder::new()
        .num_threads(resources::available_workers())
        .thread_name(|index| format!("preprocess-{index}"))
        .build().map_err(|error| {
            let _ = writeln!(std::io::stderr(),
                "preparation worker warning: native Rayon pool could not start ({error}); running host kernels with one worker");
        }).ok()).as_ref()
}

/// Join every scoped worker, then re-raise the first worker panic.
///
/// Every `std::thread::scope` spawn in this crate and its bridge binaries
/// hands its handles here.  A `ScopedJoinHandle` that is dropped instead of
/// joined is detached (`pthread_detach`) while its thread may be exiting,
/// and glibc before its single-CAS `joinstate` rewrite (BZ #19951; Ubuntu
/// 24.04's 2.39 among them) can then read the exiting thread's freed
/// descriptor.  Named breakage: on 6 Dec 2026 member 3 of a 10-member RRFS
/// ensemble died on SIGSEGV inside `pthread_detach` on a `forcing-time`
/// thread, after about 3,600 detaches from this library in that member's
/// preparation; joined instead, the same pattern faulted 0 times on that
/// glibc.  Every handle is joined before a panic is re-raised, so none is
/// dropped on the way out either.
pub fn join_all<T>(handles: Vec<std::thread::ScopedJoinHandle<'_, T>>) -> Vec<T> {
    let mut values = Vec::with_capacity(handles.len());
    let mut first_panic = None;
    for handle in handles {
        match handle.join() {
            Ok(value) => values.push(value),
            Err(payload) => {
                if first_panic.is_none() {
                    first_panic = Some(payload);
                }
            }
        }
    }
    if let Some(payload) = first_panic {
        std::panic::resume_unwind(payload);
    }
    values
}

pub fn run_ranges(length: usize, workers: usize, body: impl Fn(usize, usize) + Sync) {
    if length == 0 { return; }
    let workers = workers.max(1).min(resources::available_workers()).min(length);
    if workers == 1 { body(0, length); return; }
    let ranges = crate::worker_ranges(length, workers);
    match pool() {
        Some(pool) => pool.install(|| ranges.par_iter().for_each(|&(start, stop)| body(start, stop))),
        None => for (start, stop) in ranges { body(start, stop); },
    }
}

/// Report the actual capacity of the native pool, independent of inherited
/// global Rayon and BLAS settings. Zero asks for all available workers.
#[no_mangle]
pub extern "C" fn gpuwm_preprocess_cpu_parallelism(requested: usize) -> usize {
    let width = pool().map_or(1, rayon::ThreadPool::current_num_threads)
        .min(resources::available_workers());
    if requested == 0 { width } else { requested.min(width).max(1) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[test]
    fn every_element_has_one_owner_at_every_width() {
        for workers in [1, 8, 32, resources::available_cpus()] {
            let output: Vec<_> = (0..257).map(|_| AtomicUsize::new(0)).collect();
            run_ranges(output.len(), workers, |start, stop| {
                for cell in &output[start..stop] { cell.fetch_add(1, Ordering::Relaxed); }
            });
            assert!(output.iter().all(|v| v.load(Ordering::Relaxed) == 1));
        }
    }
}
