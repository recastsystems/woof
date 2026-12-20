//! Stacks for the threads the renderer starts itself.
//!
//! Every thread that runs import or render work gets an explicit stack of [`WORKER_STACK_BYTES`] (or a larger
//! `RUST_MIN_STACK`), the size `rw_wrfbatch` already gives its global rayon pool. THE BREAKAGE THIS PREVENTS (a
//! storm-scale ensemble, 10 Dec 2026): `woof render` of a 3 km ArWen frame with extreme rain, on gpuwm 3.0.14, ended
//! "fatal runtime error: stack overflow, aborting" with the default 8 MB stack and drew every map with
//! `RUST_MIN_STACK=268435456`. The global pool had 32 MiB stacks since 24 Oct 2026 (a waiting worker steals and runs
//! other jobs on top of its own stack, a scheduling outcome rather than a property of the data); the threads started
//! outside it (the import thread, the frame lanes, the render lanes, the private pools) kept std's 2 MiB default and
//! ran the same kernels. Pages are touched only as deep as a thread reaches, so an idle large stack costs nothing.

use std::sync::OnceLock;

/// The stack every renderer thread gets (std's default is 2 MiB).
pub const WORKER_STACK_BYTES: usize = 32 << 20;

/// [`WORKER_STACK_BYTES`], or `RUST_MIN_STACK` when that asks for more.
pub fn stack_bytes() -> usize {
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let requested = std::env::var("RUST_MIN_STACK").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0);
        WORKER_STACK_BYTES.max(requested)
    })
}

/// A thread builder with the renderer's stack.
pub fn builder() -> std::thread::Builder {
    std::thread::Builder::new().stack_size(stack_bytes())
}

/// `scope.spawn(f)` with the renderer's stack (panics where `Scope::spawn` would: the OS refused a thread).
pub fn spawn_scoped<'scope, 'env, F, T>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    f: F,
) -> std::thread::ScopedJoinHandle<'scope, T>
where
    F: FnOnce() -> T + Send + 'scope,
    T: Send + 'scope,
{
    builder().spawn_scoped(scope, f).expect("failed to spawn thread")
}

/// A rayon pool builder whose workers get the renderer's stack.
pub fn pool_builder() -> rayon::ThreadPoolBuilder {
    rayon::ThreadPoolBuilder::new().stack_size(stack_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    /// A synthetic field: a `side` x `side` grid, wet everywhere, filled from one corner by the recursive four-way
    /// flood fill a contour or region pass would use. Its depth is the whole field, about 65,536 frames at 256 x 256:
    /// several MiB of stack, past std's 2 MiB default and well inside the renderer's 32 MiB.
    fn fill(field: &[f32], seen: &mut [bool], side: usize, i: usize, j: usize) -> usize {
        let k = j * side + i;
        if seen[k] || field[k] <= 0.0 {
            return 0;
        }
        seen[k] = true;
        let mut n = 1;
        if i + 1 < side { n += fill(field, seen, side, i + 1, j); }
        if j + 1 < side { n += fill(field, seen, side, i, j + 1); }
        if i > 0 { n += fill(field, seen, side, i - 1, j); }
        if j > 0 { n += fill(field, seen, side, i, j - 1); }
        std::hint::black_box(n)
    }

    fn deep_work() -> usize {
        let side = 256;
        let field: Vec<f32> = (0..side * side).map(|k| 1.0 + (k % 7) as f32).collect();
        let mut seen = vec![false; side * side];
        fill(std::hint::black_box(&field), &mut seen, side, 0, 0)
    }

    fn nested_join(depth: usize) -> usize {
        let buffer = std::hint::black_box([depth as u8; 16 << 10]);
        if depth == 0 {
            return 256 * 256;
        }
        let (a, _) = rayon::join(|| nested_join(depth - 1), || std::hint::black_box(0usize));
        a + std::hint::black_box(buffer[0] as usize) * 0
    }

    const CHILD: &str = "RUSTWX_THREADS_TEST_CHILD";

    fn child(mode: &str) {
        let cells = match mode {
            // The old code's threads: std's default stack (here RUST_MIN_STACK, set small by the parent).
            "default" => std::thread::spawn(deep_work).join().unwrap(),
            "default-scoped" => std::thread::scope(|s| s.spawn(deep_work).join().unwrap()),
            "default-pool" => rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(deep_work),
            // The renderer's threads.
            "builder" => builder().spawn(deep_work).unwrap().join().unwrap(),
            "scoped" => std::thread::scope(|s| spawn_scoped(s, deep_work).join().unwrap()),
            "pool" => pool_builder().num_threads(2).build().unwrap().install(deep_work),
            // Nested joins: a pool worker waiting in join runs the next job on its own stack (rayon's work stealing),
            // here 320 levels of 16 KiB each, about 5 MiB, past std's 2 MiB default.
            "default-pool-join" => rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| nested_join(320)),
            "pool-join" => pool_builder().num_threads(2).build().unwrap().install(|| nested_join(320)),
            other => panic!("unknown mode {other}"),
        };
        assert_eq!(cells, 256 * 256);
    }

    #[test]
    fn each_kind_of_renderer_thread_carries_deep_work_whatever_rust_min_stack_says() {
        if let Ok(mode) = std::env::var(CHILD) {
            child(&mode);
            return;
        }
        let exe = std::env::current_exe().unwrap();
        for (mode, survives) in [("default", false), ("default-scoped", false), ("default-pool", false),
                                 ("builder", true), ("scoped", true), ("pool", true)] {
            let out = Command::new(&exe)
                .args(["--exact", "threads::tests::each_kind_of_renderer_thread_carries_deep_work_whatever_rust_min_stack_says",
                       "--test-threads=1", "--nocapture"])
                .env(CHILD, mode)
                .env("RUST_MIN_STACK", "262144")
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.success(), survives, "{mode}: {stderr}");
            if !survives {
                assert!(stderr.contains("has overflowed its stack"), "{mode} failed for another reason: {stderr}");
            }
        }
    }

    /// The nested-join case under std's own 2 MiB default (no RUST_MIN_STACK): the old private-pool setup overflows,
    /// the renderer's pool does not.
    #[test]
    fn nested_joins_overflow_a_default_pool_and_not_the_renderers() {
        if let Ok(mode) = std::env::var(CHILD) {
            child(&mode);
            return;
        }
        let exe = std::env::current_exe().unwrap();
        for (mode, survives) in [("default-pool-join", false), ("pool-join", true)] {
            let out = Command::new(&exe)
                .args(["--exact", "threads::tests::nested_joins_overflow_a_default_pool_and_not_the_renderers",
                       "--test-threads=1", "--nocapture"])
                .env(CHILD, mode)
                .env_remove("RUST_MIN_STACK")
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.success(), survives, "{mode}: {stderr}");
            if !survives {
                assert!(stderr.contains("has overflowed its stack"), "{mode} failed for another reason: {stderr}");
            }
        }
    }

    /// Structural: every thread and pool the renderer's import and render code starts takes its stack from here.
    /// Any `rayon::ThreadPoolBuilder::new()`, `std::thread::Builder::new()`, `thread::spawn(` or `scope.spawn(` with a
    /// plain closure in these crates' sources fails this test, except the named few below, each with its reason.
    #[test]
    fn every_renderer_thread_and_pool_takes_the_explicit_stack() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        // (file, pattern, why): allowed.
        let allowed: &[(&str, &str, &str)] = &[
            ("rw-wrfbatch/src/main.rs", "rayon::ThreadPoolBuilder::new()", "the global pool: its next line sets stack_size from WORKER_STACK_BYTES"),
            ("rw-wrfbatch/src/worker.rs", "thread::spawn(", "the worker's memory watch: a sleep loop, no import or render work"),
            ("rustwx-render/src/rasterize.rs", "rayon::ThreadPoolBuilder::new()", "inside the module's tests"),
        ];
        // Matched on the source with its whitespace collapsed, so a call split over lines is found too.
        let patterns = ["rayon::ThreadPoolBuilder::new()", "std::thread::Builder::new()", "thread::spawn(",
                        "scope.spawn(move ||", "scope.spawn( move ||", "scope .spawn("];
        let mut found = Vec::new();
        for krate in ["rustwx-render/src", "rustwx-products/src", "rustwx-calc/src", "rw-wrfbatch/src"] {
            let mut stack = vec![root.join(krate)];
            while let Some(dir) = stack.pop() {
                for entry in std::fs::read_dir(&dir).unwrap() {
                    let path = entry.unwrap().path();
                    if path.is_dir() {
                        stack.push(path);
                        continue;
                    }
                    let name = path.to_string_lossy().replace('\\', "/");
                    if !name.ends_with(".rs") || name.ends_with("tests.rs") || name.contains("/tests/")
                        || name.ends_with("rustwx-render/src/threads.rs") {
                        continue;
                    }
                    let flat = std::fs::read_to_string(&path).unwrap().split_whitespace().collect::<Vec<_>>().join(" ");
                    for pattern in patterns {
                        if flat.contains(pattern)
                            && !allowed.iter().any(|(file, text, _)| name.ends_with(file) && pattern == *text) {
                            found.push(format!("{name}: {pattern}"));
                        }
                    }
                }
            }
        }
        assert!(found.is_empty(), "threads or pools without the renderer's stack (rustwx_render::threads): {found:#?}");
    }

    #[test]
    fn the_stack_is_at_least_the_global_pools() {
        assert!(stack_bytes() >= WORKER_STACK_BYTES);
        assert_eq!(WORKER_STACK_BYTES, 32 << 20);
    }
}
