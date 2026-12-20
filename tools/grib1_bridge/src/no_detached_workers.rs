//! Every worker thread this library starts is joined, never detached.
//!
//! The unit-test binary carries its own `pthread_detach`, which counts the
//! calling thread's detaches and forwards to the C library's.  Each site
//! that starts scoped workers is driven at a width that starts several, and
//! the calling thread must have detached none of them.  Named breakage:
//! glibc BZ #19951 (a detach racing the detached thread's exit reads freed
//! memory; present in Ubuntu 24.04's glibc 2.39), which killed member 3's
//! preparation of a 10-member RRFS ensemble on 6 Dec 2026 with SIGSEGV in
//! `pthread_detach`; see `parallel::join_all`.

use std::cell::Cell;
use std::os::raw::{c_char, c_int, c_ulong, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};

thread_local! {
    static DETACHES: Cell<usize> = const { Cell::new(0) };
}

extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

/// glibc's `RTLD_NEXT`.
const RTLD_NEXT: *mut c_void = -1isize as *mut c_void;

static REAL_DETACH: AtomicUsize = AtomicUsize::new(0);

/// The test binary's `pthread_detach`: counted per calling thread, then the
/// C library's own.  std's `Thread::drop` calls this symbol, and a symbol
/// defined in the executable is the one its references bind to.
#[no_mangle]
pub unsafe extern "C" fn pthread_detach(thread: c_ulong) -> c_int {
    let _ = DETACHES.try_with(|count| count.set(count.get() + 1));
    let mut real = REAL_DETACH.load(Ordering::Acquire);
    if real == 0 {
        real = dlsym(RTLD_NEXT, c"pthread_detach".as_ptr()) as usize;
        assert_ne!(real, 0, "the C library's pthread_detach was not found");
        REAL_DETACH.store(real, Ordering::Release);
    }
    let real: unsafe extern "C" fn(c_ulong) -> c_int = std::mem::transmute(real);
    real(thread)
}

/// Detaches the calling thread made while `work` ran.
fn detaches_during(work: impl FnOnce()) -> usize {
    let before = DETACHES.with(Cell::get);
    work();
    DETACHES.with(Cell::get) - before
}

const WORKERS: usize = 8;

#[test]
fn the_counter_sees_a_dropped_handle() {
    // Without this the guard below could pass with a counter that never ran.
    let counted = detaches_during(|| {
        drop(std::thread::spawn(|| {}));
    });
    assert_eq!(counted, 1);
    let joined = detaches_during(|| {
        std::thread::spawn(|| {}).join().unwrap();
    });
    assert_eq!(joined, 0);
}

#[test]
fn chunked_workers_are_joined() {
    let mut out = vec![0u32; 2048 * WORKERS * 2];
    let n = detaches_during(|| {
        crate::water_blend::run_chunks(&mut out, WORKERS, |start, piece| {
            for (offset, slot) in piece.iter_mut().enumerate() {
                *slot = (start + offset) as u32;
            }
        });
    });
    assert_eq!(n, 0, "water_blend::run_chunks detached {n} worker(s)");
    assert!(out.iter().enumerate().all(|(i, &v)| v == i as u32));
}

#[test]
fn indexed_workers_are_joined() {
    let mut values = Vec::new();
    let n = detaches_during(|| {
        values = crate::water_repair::parallel_map(WORKERS * 4, WORKERS, |index| index * 3);
    });
    assert_eq!(n, 0, "water_repair::parallel_map detached {n} worker(s)");
    assert_eq!(values, (0..WORKERS * 4).map(|i| i * 3).collect::<Vec<_>>());
}

#[test]
fn row_workers_are_joined() {
    let seen = AtomicUsize::new(0);
    let n = detaches_during(|| {
        crate::wps_masked::run_rows(WORKERS * 4, 16, WORKERS, |start, stop| {
            seen.fetch_add(stop - start, Ordering::Relaxed);
        });
    });
    assert_eq!(n, 0, "wps_masked::run_rows detached {n} worker(s)");
    assert_eq!(seen.load(Ordering::Relaxed), WORKERS * 4 * 16);
}

#[test]
fn stencil_apply_workers_are_joined() {
    let (ny, nx, ntarget) = (4usize, 4usize, 2048 * WORKERS * 2);
    let field: Vec<f32> = (0..ny * nx).map(|v| v as f32).collect();
    let iy: Vec<i32> = (0..4 * ntarget).map(|v| (v % ny) as i32).collect();
    let ix: Vec<i32> = (0..4 * ntarget).map(|v| ((v / 3) % nx) as i32).collect();
    let weights = vec![0.25f32; 4 * ntarget];
    let mut output = vec![0f32; ntarget];
    let mut code = -1;
    let n = detaches_during(|| unsafe {
        code = crate::masked_stencil::gpuwm_masked_stencil_apply_f32(
            field.as_ptr(), 1, ny, nx, iy.as_ptr(), ix.as_ptr(), weights.as_ptr(), ntarget,
            std::ptr::null(), 0, 0.0, std::ptr::null(), output.as_mut_ptr(), WORKERS,
        );
    });
    assert_eq!(code, crate::OK);
    assert_eq!(n, 0, "gpuwm_masked_stencil_apply_f32 detached {n} worker(s)");
}

#[test]
fn ensemble_recenter_workers_are_joined() {
    let (cells, population, members) = (64usize, 3usize, 2usize);
    let base = vec![5.0f32; cells];
    let donors: Vec<f32> = (0..cells * population).map(|v| 4.0 + (v % 3) as f32).collect();
    let selected = [0i32, 1];
    let mut out = vec![0f32; cells * members];
    let mut code = -1;
    let n = detaches_during(|| unsafe {
        code = crate::ensemble::gpuwm_ensemble_recenter_f32(
            base.as_ptr(), donors.as_ptr(), selected.as_ptr(), out.as_mut_ptr(),
            cells, population, members, 1.0, 1.0, 0.0, 10.0, 0.0, 10.0, WORKERS,
        );
    });
    assert_eq!(code, crate::OK);
    assert_eq!(n, 0, "gpuwm_ensemble_recenter_f32 detached {n} worker(s)");
}

#[test]
fn cyclic_bilinear_workers_are_joined() {
    let (ny, nx, ntarget) = (4usize, 8usize, 64usize);
    let source: Vec<f32> = (0..ny * nx).map(|v| 250.0 + v as f32).collect();
    let lat: Vec<f64> = (0..ntarget).map(|i| -5.0 + 0.3 * i as f64).collect();
    let lon: Vec<f64> = (0..ntarget).map(|i| 5.5 * i as f64).collect();
    let mut output = vec![0f32; ntarget];
    let mut code = -1;
    let n = detaches_during(|| unsafe {
        code = crate::wif_ffi::gpuwm_regular_cyclic_bilinear_f32(
            source.as_ptr(), lat.as_ptr(), lon.as_ptr(), output.as_mut_ptr(),
            1, ny, nx, ntarget, -10.0, 10.0, 0.0, 45.0, WORKERS,
        );
    });
    assert_eq!(code, crate::OK);
    assert_eq!(n, 0, "gpuwm_regular_cyclic_bilinear_f32 detached {n} worker(s)");
}

#[test]
fn dealias_cost_workers_are_joined() {
    let nband = 4usize;
    let offsets: Vec<usize> = (0..=nband).map(|b| b * 8).collect();
    let total = offsets[nband];
    let values: Vec<f64> = (0..total).map(|i| -9.0 + 0.5 * i as f64 % 18.0).collect();
    let azimuth: Vec<f64> = (0..total).map(|i| 0.2 * i as f64).collect();
    let sin_az: Vec<f64> = azimuth.iter().map(|a| a.sin()).collect();
    let cos_az: Vec<f64> = azimuth.iter().map(|a| a.cos()).collect();
    let speeds = [0.0f64, 1.0, 2.0, 3.0];
    let directions: Vec<f64> = (0..8).map(|d| d as f64 * std::f64::consts::FRAC_PI_4).collect();
    let mut cost = vec![0f64; nband * speeds.len() * directions.len()];
    let mut code = -1;
    let n = detaches_during(|| unsafe {
        code = crate::dealias::gpuwm_dealias_coarse_cost_f64(
            values.as_ptr(), sin_az.as_ptr(), cos_az.as_ptr(), offsets.as_ptr(), nband,
            speeds.as_ptr(), speeds.len(), directions.as_ptr(), directions.len(), 10.0,
            cost.as_mut_ptr(), WORKERS,
        );
    });
    assert_eq!(code, crate::OK);
    assert_eq!(n, 0, "gpuwm_dealias_coarse_cost_f64 detached {n} worker(s)");
}

#[test]
fn a_worker_panic_still_joins_every_worker() {
    // The panic is re-raised only after every handle is joined.
    let n = detaches_during(|| {
        let outcome = std::panic::catch_unwind(|| {
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..WORKERS)
                    .map(|index| scope.spawn(move || if index == 0 { panic!("worker 0") } else { index }))
                    .collect();
                crate::parallel::join_all(handles)
            })
        });
        assert!(outcome.is_err());
    });
    assert_eq!(n, 0);
}
