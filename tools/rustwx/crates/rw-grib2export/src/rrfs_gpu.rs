//! The RRFS field-set extras on the GPU (`kernels/rrfs_upp.cu`, prebuilt
//! `kernels/rrfs_upp.ptx`; driver-only, no toolkit at run time).
//!
//! Three kernels: the column diagnostics (one thread per column), the
//! isobaric interpolation of extra 3-D fields, and the absolute vorticity
//! stencil.  The planes they return are host vectors in the exporter's
//! layout (x fastest).

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const PTX: &str = include_str!("../kernels/rrfs_upp.ptx");
const INVENTORY_PTX: &str = include_str!("../kernels/nam_inventory.ptx");
const THREADS: u32 = 128;

/// Column-kernel input slots (`kernels/rrfs_upp.cu` V_*, S_*), output count.
pub const V_COUNT: usize = 13;
pub const S_COUNT: usize = 23; // legacy 21, NAM specific humidity, NAM shelter pressure
pub const LEGACY_COUNT: usize = 35;
pub const O_COUNT: usize = LEGACY_COUNT + 2;

/// Output plane names, in kernel order (O_*).
pub const OUT_NAMES: [&str; O_COUNT] = [
    "lftx", "best_lftx", "mucape255", "mucin255", "plpl255", "cape_0_3km", "lfc_height", "el_height",
    "effective_srh", "esp", "critical_angle", "dendritic_depth", "rh_wrt_pw", "tcolw", "tcoli", "tcolp",
    "vil", "echo_top", "refl_minus10c", "refl_1km", "refl_4km", "u_pbl", "v_pbl", "ventilation_rate",
    "tcdc_pbl", "rh_freezing", "rh_highest_freezing", "pres_cloud_base", "pres_cloud_top", "tcdc_total",
    "cpofp", "crain", "csnow", "cicep", "cfrzr", "tmp_cloud_top", "pres_lcl",
];

pub struct RrfsGpu {
    _ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    column: CudaFunction,
    inventory: CudaFunction,
    isobaric: CudaFunction,
    absv: CudaFunction,
    pub label: String,
}

fn drv<E: std::fmt::Display>(what: &'static str) -> impl Fn(E) -> String {
    move |e| format!("{what}: {e}")
}

fn cfg(n: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: ((n as u32).div_ceil(THREADS), 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 }
}

impl RrfsGpu {
    pub fn open(ordinal: usize) -> Result<Self, String> {
        // SAFETY: probes for the driver library by name only.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err("no NVIDIA driver library (libcuda/nvcuda) could be loaded".into());
        }
        let ctx = CudaContext::new(ordinal).map_err(drv("open CUDA device"))?;
        let name = ctx.name().map_err(drv("device name"))?;
        let hip=cudarc::gpuwm_hip::requested();
        let image=if hip {
            let source=cudarc::gpuwm_hip::compose(include_str!("../kernels/rrfs_upp.cu"), &[
                ("woof_math.cuh",include_str!("../../rw-post/kernels/woof_math.cuh")),
                ("severe_c.cu",include_str!("../../rw-post/kernels/severe_c.cu")),
            ]);
            Ptx::from_binary(cudarc::gpuwm_hip::compile(&source,&["--std=c++17".into(),"--fmad=false".into(),"--ftz=false".into()]).map_err(drv("compile HIP RRFS source"))?)
        } else {Ptx::from_src(PTX)};
        let inventory_image = if hip {
            let source = cudarc::gpuwm_hip::compose(include_str!("../kernels/nam_inventory.cu"), &[
                ("rrfs_upp.cu", include_str!("../kernels/rrfs_upp.cu")),
                ("woof_math.cuh", include_str!("../../rw-post/kernels/woof_math.cuh")),
                ("severe_c.cu", include_str!("../../rw-post/kernels/severe_c.cu")),
            ]);
            Ptx::from_binary(cudarc::gpuwm_hip::compile(&source,
                &["--std=c++17".into(), "--fmad=false".into(), "--ftz=false".into()])
                .map_err(drv("compile HIP NAM inventory source"))?)
        } else { Ptx::from_src(INVENTORY_PTX) };
        let inventory_module = ctx.load_module(inventory_image).map_err(drv("load NAM inventory image"))?;
        let inventory = inventory_module.load_function("nam_inventory_v1")
            .map_err(drv("resolve NAM inventory kernel"))?;
        let module=ctx.load_module(image).map_err(drv("load RRFS image"))?;
        let f = |n: &str| module.load_function(n).map_err(drv("resolve rrfs_upp kernel"));
        Ok(Self {
            stream: ctx.default_stream(),
            column: f("rrfs_upp_column_v1")?,
            inventory,
            isobaric: f("rrfs_upp_isobaric_v1")?,
            absv: f("rrfs_upp_absv_v1")?,
            label: if hip {format!("{name}: HIP {} canonical RRFS source",cudarc::gpuwm_hip::architecture(ordinal)?)} else {format!("{name}: rrfs_upp.ptx (compute_60, JIT)")},
            _ctx: ctx,
        })
    }

    /// Column diagnostics.  `v3`: V_COUNT * nz * n, `vi`: 2 * (nz + 1) * n,
    /// `s2`: S_COUNT * n.  Returns O_COUNT * n.
    pub fn column(&self, nz: usize, n: usize, v3: &[f32], vi: &[f32], s2: &[f32]) -> Result<Vec<f32>, String> {
        let s = &self.stream;
        let d3 = s.clone_htod(v3).map_err(drv("upload column volumes"))?;
        let di = s.clone_htod(vi).map_err(drv("upload interfaces"))?;
        let d2 = s.clone_htod(s2).map_err(drv("upload column planes"))?;
        let mut out = s.alloc_zeros::<f32>(O_COUNT * n).map_err(drv("allocate column outputs"))?;
        let (nzi, ni) = (nz as i32, n as i32);
        let mut l = s.launch_builder(&self.column);
        l.arg(&nzi).arg(&ni).arg(&d3).arg(&di).arg(&d2).arg(&mut out);
        unsafe { l.launch(cfg(n)) }.map_err(drv("launch rrfs_upp_column_v1"))?;
        // Additive diagnostics use a separate image and separate output slots.
        // The legacy image and all 35 old output planes are untouched.
        {
            let mut added = out.slice_mut(LEGACY_COUNT * n..);
            let mut l = s.launch_builder(&self.inventory);
            l.arg(&nzi).arg(&ni).arg(&d3).arg(&di).arg(&d2).arg(&mut added);
            unsafe { l.launch(cfg(n)) }.map_err(drv("launch nam_inventory_v1"))?;
        }
        s.clone_dtoh(&out).map_err(drv("download column outputs"))
    }

    /// `fields` (nf * nz * n) to `levels` (Pa); returns [field][level][cell].
    pub fn isobaric(&self, nz: usize, n: usize, p: &[f32], fields: &[f32], nf: usize, levels: &[f64]) -> Result<Vec<f32>, String> {
        let s = &self.stream;
        let dp = s.clone_htod(p).map_err(drv("upload pressure"))?;
        let df = s.clone_htod(fields).map_err(drv("upload isobaric fields"))?;
        let dl = s.clone_htod(levels).map_err(drv("upload levels"))?;
        let mut out = s.alloc_zeros::<f32>(nf * levels.len() * n).map_err(drv("allocate isobaric outputs"))?;
        let (nzi, ni, nfi, nli) = (nz as i32, n as i32, nf as i32, levels.len() as i32);
        let mut l = s.launch_builder(&self.isobaric);
        l.arg(&nzi).arg(&ni).arg(&nfi).arg(&nli).arg(&dp).arg(&df).arg(&dl).arg(&mut out);
        unsafe { l.launch(cfg(n)) }.map_err(drv("launch rrfs_upp_isobaric_v1"))?;
        s.clone_dtoh(&out).map_err(drv("download isobaric outputs"))
    }

    /// Absolute vorticity of grid-relative winds on `nlev` planes.
    #[allow(clippy::too_many_arguments)]
    pub fn absv(&self, nx: usize, ny: usize, nlev: usize, dx: f64, u: &[f32], v: &[f32], mapf: &[f32], fcor: &[f32]) -> Result<Vec<f32>, String> {
        let s = &self.stream;
        let du = s.clone_htod(u).map_err(drv("upload u"))?;
        let dv = s.clone_htod(v).map_err(drv("upload v"))?;
        let dm = s.clone_htod(mapf).map_err(drv("upload map factor"))?;
        let df = s.clone_htod(fcor).map_err(drv("upload coriolis"))?;
        let total = nx * ny * nlev;
        let mut out = s.alloc_zeros::<f32>(total).map_err(drv("allocate vorticity"))?;
        let (nxi, nyi, nli) = (nx as i32, ny as i32, nlev as i32);
        let mut l = s.launch_builder(&self.absv);
        l.arg(&nxi).arg(&nyi).arg(&nli).arg(&dx).arg(&du).arg(&dv).arg(&dm).arg(&df).arg(&mut out);
        unsafe { l.launch(cfg(total)) }.map_err(drv("launch rrfs_upp_absv_v1"))?;
        s.clone_dtoh(&out).map_err(drv("download vorticity"))
    }
}

#[cfg(test)]
mod inventory_tests {
    use super::*;

    #[test]
    #[ignore = "requires an admitted CUDA device; no CPU fallback"]
    fn nam_inventory_cloud_top_and_lcl() {
        let gpu = RrfsGpu::open(0).expect("DEFECT inventory GPU unavailable");
        let (n, nz) = (6, 3);
        let mut v3 = vec![0.0; V_COUNT * nz * n];
        let mut vi = vec![0.0; 2 * (nz + 1) * n];
        let mut s2 = vec![0.0; S_COUNT * n];
        for c in 0..n {
            for k in 0..nz {
                v3[k * n + c] = 99_000.0 - 10_000.0 * k as f32;
                v3[(nz + k) * n + c] = 290.0 - 10.0 * k as f32;
                v3[(2 * nz + k) * n + c] = 0.005;
                v3[(3 * nz + k) * n + c] = 100.0 + 1000.0 * k as f32;
            }
            for k in 0..=nz {
                vi[k * n + c] = 100_000.0 - 10_000.0 * k as f32;
                vi[((nz + 1) + k) * n + c] = 1000.0 * k as f32;
            }
            s2[n + c] = 100_000.0;
            s2[2 * n + c] = 300.0;
            s2[3 * n + c] = [0.03, 0.01, 0.0, 0.01, -0.01, 0.01][c];
            s2[4 * n + c] = if c == 3 { -100.0 } else { 100_000.0 };
            s2[14 * n + c] = [600.0, f32::NAN, 0.0, 2100.0, 2200.0, -1.0][c];
        }
        s2[2 * n + 5] = f32::NAN;
        // Generic WRF columns have no explicit NAM shelter carriers.
        s2[21 * n..].fill(f32::NAN);
        let out = gpu.column(nz, n, &v3, &vi, &s2).unwrap();
        assert_eq!(out.len(), O_COUNT * n);
        let temperature = &out[LEGACY_COUNT * n..(LEGACY_COUNT + 1) * n];
        for (a, b) in temperature.iter().zip([285.0, f32::NAN, 290.0, 270.0, f32::NAN, f32::NAN]) {
            assert!((a.is_nan() && b.is_nan()) || *a == b, "cloud top: {a} != {b}");
        }
        let pressure = &out[(LEGACY_COUNT + 1) * n..];
        assert_eq!(pressure[0], 100_000.0); // saturated parcel condenses immediately
        let tl = rw_post::severe::thermo::lcl_temperature(300.0, 0.01f32 as f64, 100_000.0);
        let expected = (100_000.0 * rw_post::math::pow(tl / 300.0, 3.5)) as f32;
        assert_eq!(pressure[1], expected);
        assert!(pressure[2] > 0.0 && pressure[2] < pressure[1]);
        assert!(pressure[3..].iter().all(|p| p.is_nan()));
        // NAM history Q2 is specific humidity, unlike WRF Q2. It also
        // carries the actual shelter pressure, which can differ from the
        // generic post's hydrostatic estimate. Only the new result uses these.
        s2[21 * n + 1] = 0.01;
        s2[22 * n + 1] = 95_000.0;
        s2[21 * n] = 1.0; // invalid specific humidity
        s2[22 * n + 2] = -1.0; // invalid native shelter pressure
        let nam = gpu.column(nz, n, &v3, &vi, &s2).unwrap();
        let r = 0.01f32 as f64 / (1.0 - 0.01f32 as f64);
        let tl = rw_post::severe::thermo::lcl_temperature(300.0, r, 95_000.0);
        let expected_nam = (95_000.0 * rw_post::math::pow(tl / 300.0, 3.5)) as f32;
        assert_eq!(nam[(LEGACY_COUNT + 1) * n + 1], expected_nam);
        assert!(nam[(LEGACY_COUNT + 1) * n].is_nan());
        assert!(nam[(LEGACY_COUNT + 1) * n + 2].is_nan());
        assert!(out[..LEGACY_COUNT*n].iter().zip(&nam[..LEGACY_COUNT*n])
            .all(|(a,b)| a.to_bits() == b.to_bits()), "NAM carriers changed a legacy plane");
        println!("NAM inventory: 12 generic cases, 3 native shelter cases, and all 210 legacy words passed; NAM LCL {expected_nam} Pa");
    }
}
