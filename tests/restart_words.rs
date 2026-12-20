//! rustc -O --edition=2021 restart_words.rs -o restart_words
//! Compare stored primitive words, without unpacking, masking, or promoting floats.
//! Output is TSV: variable, type id, number of words, unequal words, first mismatch.
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;

#[link(name = "netcdf")]
extern "C" {
    fn nc_open(path: *const c_char, mode: c_int, id: *mut c_int) -> c_int;
    fn nc_close(id: c_int) -> c_int;
    fn nc_strerror(code: c_int) -> *const c_char;
    fn nc_inq_grps(id: c_int, count: *mut c_int, ids: *mut c_int) -> c_int;
    fn nc_inq_nvars(id: c_int, n: *mut c_int) -> c_int;
    fn nc_inq_varndims(id: c_int, var: c_int, n: *mut c_int) -> c_int;
    fn nc_inq_var(
        id: c_int,
        var: c_int,
        name: *mut c_char,
        ty: *mut c_int,
        n: *mut c_int,
        dims: *mut c_int,
        attrs: *mut c_int,
    ) -> c_int;
    fn nc_inq_dim(id: c_int, dim: c_int, name: *mut c_char, size: *mut usize) -> c_int;
    fn nc_inq_att(
        id: c_int,
        var: c_int,
        name: *const c_char,
        ty: *mut c_int,
        len: *mut usize,
    ) -> c_int;
    fn nc_get_att(id: c_int, var: c_int, name: *const c_char, data: *mut c_void) -> c_int;
    fn nc_get_vara(
        id: c_int,
        var: c_int,
        start: *const usize,
        count: *const usize,
        data: *mut c_void,
    ) -> c_int;
}

fn check(code: i32) {
    if code != 0 {
        panic!("{:?}", unsafe { CStr::from_ptr(nc_strerror(code)) });
    }
}
fn name(buf: &[c_char]) -> String {
    let s = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
    assert!(!s.contains(['\t', '\n', '\r']));
    s.to_string()
}
struct File(i32);
impl Drop for File {
    fn drop(&mut self) {
        unsafe {
            nc_close(self.0);
        }
    }
}
type Fields = BTreeMap<String, (i32, i32, Vec<(String, usize)>)>;

fn primitive_width(ty: i32, key: &str) -> usize {
    match ty {
        1 | 2 | 7 => 1,
        3 | 8 => 2,
        4 | 5 | 9 => 4,
        6 | 10 | 11 => 8,
        _ => panic!("unsupported NetCDF type {ty} for {key}"),
    }
}
impl File {
    fn open(path: &str) -> File {
        let mut id = 0;
        unsafe {
            check(nc_open(CString::new(path).unwrap().as_ptr(), 0, &mut id));
        }
        File(id)
    }
    fn attribute(&self, var: i32, key: &str) -> Option<(i32, Vec<u8>)> {
        const NC_ENOTATT: i32 = -43;
        let name = CString::new(key).unwrap();
        let (mut ty, mut count) = (0, 0);
        unsafe {
            let status = nc_inq_att(self.0, var, name.as_ptr(), &mut ty, &mut count);
            if status == NC_ENOTATT {
                return None;
            }
            check(status);
            let size = count.checked_mul(primitive_width(ty, key)).unwrap();
            assert!(size <= 1 << 20, "oversized attribute {key}");
            let mut data = vec![0u64; size.div_ceil(8)];
            if size > 0 {
                check(nc_get_att(
                    self.0,
                    var,
                    name.as_ptr(),
                    data.as_mut_ptr().cast(),
                ));
            }
            Some((ty, bytes(&data, size).to_vec()))
        }
    }
    fn fields(&self) -> Fields {
        let mut fields = Fields::new();
        let mut n = 0;
        unsafe {
            check(nc_inq_grps(self.0, &mut n, ptr::null_mut()));
            assert_eq!(n, 0, "grouped files need an explicit recursive inventory");
            check(nc_inq_nvars(self.0, &mut n));
            for v in 0..n {
                let (mut rank, mut ty) = (0, 0);
                let mut buf = [0; 257];
                check(nc_inq_varndims(self.0, v, &mut rank));
                let mut ids = vec![0; rank as usize];
                check(nc_inq_var(
                    self.0,
                    v,
                    buf.as_mut_ptr(),
                    &mut ty,
                    &mut rank,
                    ids.as_mut_ptr(),
                    ptr::null_mut(),
                ));
                let key = name(&buf);
                let mut dims = Vec::new();
                for d in ids {
                    let mut len = 0;
                    check(nc_inq_dim(self.0, d, buf.as_mut_ptr(), &mut len));
                    dims.push((name(&buf), len));
                }
                assert!(fields.insert(key, (v, ty, dims)).is_none());
            }
        }
        fields
    }
    fn read(&self, var: i32, start: &[usize], count: &[usize], words: &mut [u64]) {
        unsafe {
            check(nc_get_vara(
                self.0,
                var,
                start.as_ptr(),
                count.as_ptr(),
                words.as_mut_ptr().cast(),
            ));
        }
    }
}
fn bytes(words: &[u64], len: usize) -> &[u8] {
    assert!(len <= words.len() * 8);
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), len) }
}
/// Take contiguous rows up to the word budget, including the last short slab.
fn read_plan(shape: &[usize]) -> (usize, usize) {
    const WORDS: usize = 2_097_152;
    let mut stride = 1;
    for (axis, &rows) in shape.iter().enumerate().rev() {
        if rows > WORDS / stride {
            return (axis, WORDS / stride);
        }
        stride *= rows.max(1);
    }
    (0, shape.first().copied().unwrap_or(1).max(1))
}

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    assert_eq!(args.len(), 3);
    let a = File::open(&args[1]);
    let b = File::open(&args[2]);
    // Check grid interpretation separately from per-file provenance.
    const NC_GLOBAL: i32 = -1;
    for attr in [
        "DX",
        "DY",
        "MAP_PROJ",
        "CEN_LAT",
        "CEN_LON",
        "TRUELAT1",
        "TRUELAT2",
        "STAND_LON",
    ] {
        assert_eq!(
            a.attribute(NC_GLOBAL, attr),
            b.attribute(NC_GLOBAL, attr),
            "grid attribute {attr}"
        );
    }
    let left = a.fields();
    let right = b.fields();
    assert_eq!(
        left.keys().collect::<Vec<_>>(),
        right.keys().collect::<Vec<_>>(),
        "field inventory"
    );
    let (mut numeric, mut differences) = (0usize, 0usize);
    for (key, (av, ty, dims)) in left {
        let (bv, bty, bdims) = &right[&key];
        assert_eq!((&ty, &dims), (bty, bdims), "{key}");
        // Packed values alone do not determine the decoded field.
        for attr in [
            "scale_factor",
            "add_offset",
            "_FillValue",
            "missing_value",
            "_Unsigned",
            "valid_range",
            "valid_min",
            "valid_max",
            "units",
            "calendar",
            "coordinates",
            "grid_mapping",
            "cell_methods",
        ] {
            assert_eq!(
                a.attribute(av, attr),
                b.attribute(*bv, attr),
                "{key} attribute {attr}"
            );
        }
        let width = primitive_width(ty, &key);
        let shape = dims.iter().map(|d| d.1).collect::<Vec<_>>();
        let product = |ds: &[usize]| {
            ds.iter()
                .copied()
                .try_fold(1usize, usize::checked_mul)
                .unwrap()
        };
        let total = product(&shape);
        if ty != 2 {
            numeric += total;
        } // NC_CHAR is checked separately too
        if total == 0 {
            println!("{key}\t{ty}\t0\t0\t-");
            continue;
        }
        let (axis, step) = read_plan(&shape);
        let mut counts = shape.clone();
        counts[..axis].fill(1);
        let rows = shape.get(axis).copied().unwrap_or(1);
        let stride = product(shape.get(axis + 1..).unwrap_or_default());
        let mut start = vec![0; shape.len()];
        let capacity = (step * stride).checked_mul(width).unwrap();
        let mut x = vec![0u64; capacity.div_ceil(8)];
        let mut y = x.clone();
        let mut failed = 0;
        let mut first = String::from("-");
        for plane in 0..product(&shape[..axis]) {
            for offset in (0..rows).step_by(step) {
                let n = (rows - offset).min(step);
                let len = n * stride * width;
                let pos = (plane * rows + offset) * stride;
                if !shape.is_empty() {
                    start[axis] = offset;
                    counts[axis] = n;
                }
                a.read(av, &start, &counts, &mut x);
                b.read(*bv, &start, &counts, &mut y);
                if bytes(&x, len) != bytes(&y, len) {
                    for (i, (l, r)) in bytes(&x, len)
                        .chunks_exact(width)
                        .zip(bytes(&y, len).chunks_exact(width))
                        .enumerate()
                    {
                        if l != r {
                            if failed == 0 {
                                first = format!("{} {:02x?} {:02x?}", pos + i, l, r);
                            }
                            failed += 1;
                        }
                    }
                }
            }
            for i in (0..axis).rev() {
                start[i] += 1;
                if start[i] < shape[i] {
                    break;
                }
                start[i] = 0;
            }
        }
        differences += failed;
        println!("{key}\t{ty}\t{total}\t{failed}\t{first}");
    }
    assert!(numeric > 0, "no numeric values");
    if differences > 0 {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_reads_cover_long_vectors_and_every_partial_plane() {
        for shape in [
            vec![2_621_442],
            vec![1, 163_842, 55],
            vec![3, 51_684, 55],
            vec![],
            vec![9, 0],
        ] {
            let (axis, step) = read_plan(&shape);
            let tail: usize = shape.iter().skip(axis + 1).product();
            let rows = shape.get(axis).copied().unwrap_or(1);
            assert!(step > 0 && step * tail <= 2_097_152);
            assert!(rows.div_ceil(step) <= 5);
        }
    }
}
