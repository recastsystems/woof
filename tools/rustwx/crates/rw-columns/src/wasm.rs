//! The page's wasm module (`--target wasm32-unknown-unknown --no-default-features`): a plain C ABI over the
//! module's own memory, so the page needs no generated glue.
//!
//! ```text
//! alloc(n) -> ptr                 n bytes the page writes into; dealloc(ptr, n) gives them back
//! wcx_values(raw, len, n, levels, coding, out) -> 0 | 1
//!     raw: one block inflated by the browser (DecompressionStream "deflate"), 2 n levels bytes
//!     coding: 4 f64 a level (type 0 linear / 1 log10 / 2 none, lo, step, floor)
//!     out: n x levels f32, cell-major, NaN where no value (a log field's "clear" reads 0)
//! wcx_codes(raw, len, n, levels, out) -> 0 | 1          the same, the codes themselves (u16)
//! sounding(inp, levels) -> ptr    inp: f64 [lat, lon, p[L] hPa, t[L] K, qv[L] g/kg, u[L], v[L] m/s,
//!                                 w[L+1] m/s, zi[L+1] m]; the answer is UTF-8 JSON at ptr, result_len() bytes:
//!                                 {"column": the renderer's column, "levels": kept levels, "numbers": ...}
//! ```

use std::cell::RefCell;

use crate::coding::Coding;
use crate::column::{sounding_column, CellInputs};

thread_local! {
    static RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[unsafe(no_mangle)]
pub extern "C" fn alloc(n: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(n.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `p` and `n` from one [`alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dealloc(p: *mut u8, n: usize) {
    unsafe { drop(Vec::from_raw_parts(p, 0, n.max(1))) }
}

fn codings(ptr: *const f64, levels: usize) -> Vec<Coding> {
    let c = unsafe { std::slice::from_raw_parts(ptr, 4 * levels) };
    (0..levels)
        .map(|k| match c[4 * k] as i32 {
            0 => Coding::Linear { lo: c[4 * k + 1], step: c[4 * k + 2] },
            1 => Coding::Log10 { lo: c[4 * k + 1], step: c[4 * k + 2], floor: c[4 * k + 3] },
            _ => Coding::Wind,
        })
        .collect()
}

/// # Safety
/// The pointers name buffers of the sizes above, in this module's memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wcx_codes(raw: *const u8, len: usize, n: usize, levels: usize, out: *mut u16) -> i32 {
    let raw = unsafe { std::slice::from_raw_parts(raw, len) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, n * levels) };
    match crate::wcx::codes_from_residuals(raw, n, levels, out) {
        Ok(()) => 0,
        Err(_) => 1,
    }
}

/// # Safety
/// The pointers name buffers of the sizes above, in this module's memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wcx_values(
    raw: *const u8,
    len: usize,
    n: usize,
    levels: usize,
    coding: *const f64,
    out: *mut f32,
) -> i32 {
    let raw = unsafe { std::slice::from_raw_parts(raw, len) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, n * levels) };
    let mut codes = vec![0u16; n * levels];
    if crate::wcx::codes_from_residuals(raw, n, levels, &mut codes).is_err() {
        return 1;
    }
    crate::coding::decode_values(&codes, &codings(coding, levels), out);
    0
}

/// # Safety
/// `inp` names `2 + 5 levels + 2 (levels + 1)` f64 in this module's memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sounding(inp: *const f64, levels: usize) -> *const u8 {
    let l = levels;
    let a = unsafe { std::slice::from_raw_parts(inp, 2 + 5 * l + 2 * (l + 1)) };
    let at = |i: usize, n: usize| a[2 + i..2 + i + n].to_vec();
    let c = CellInputs {
        p_hpa: at(0, l),
        t_k: at(l, l),
        qv_gkg: at(2 * l, l),
        u: at(3 * l, l),
        v: at(4 * l, l),
        w: at(5 * l, l + 1),
        zi: at(6 * l + 1, l + 1),
    };
    let (lat, lon) = (a[0], a[1]);
    let col = sounding_column(&c);
    let mut v = crate::numbers::sounding(&col, lat, lon);
    v["column"] = col.to_json(lat, lon);
    let text = serde_json::to_vec(&v).unwrap_or_default();
    RESULT.with(|r| {
        *r.borrow_mut() = text;
        r.borrow().as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn result_len() -> usize {
    RESULT.with(|r| r.borrow().len())
}
