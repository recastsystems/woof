//! The HREF kernels on the card (`kernels/href.cu`, prebuilt
//! `kernels/href.ptx`; driver-only at run time, JIT on the card).
//!
//! There is no host implementation of these stages: when no card can be
//! opened the run refuses (no CPU fallback).

use std::collections::HashMap;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const PTX: &str = include_str!("../kernels/href.ptx");
const THREADS: u32 = 256;

const KERNELS: &[&str] = &[
    "href_regrid_bilinear",
    "href_regrid_neighbor",
    "href_rotate_winds",
    "href_speed",
    "href_level_mean",
    "href_llws",
    "href_flight",
    "href_joint_wind_rh",
    "href_haines",
    "href_mean_spread",
    "href_cond_mean_spread",
    "href_ens_max",
    "href_prob",
    "href_nbr_max",
    "href_gsmooth",
    "href_exceed",
    "href_row_prefix",
    "href_circle_count",
    "href_eas_step",
    "href_gauss_axis",
    "href_eas_final",
    "href_sum_members",
    "href_where_eq",
    "href_zero_below",
    "href_omega",
    "href_dewpoint",
    "href_diff",
];

pub type Buf = CudaSlice<f32>;

pub struct Gpu {
    _ctx: Arc<CudaContext>,
    pub s: Arc<CudaStream>,
    f: HashMap<&'static str, CudaFunction>,
    pub label: String,
}

fn drv<E: std::fmt::Display>(what: &'static str) -> impl Fn(E) -> String {
    move |e| format!("{what}: {e}")
}

fn cfg(n: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: ((n as u32).div_ceil(THREADS), 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 }
}

macro_rules! launch {
    ($g:expr, $name:expr, $n:expr; $($a:expr),* $(,)?) => {{
        let f = $g.f.get($name).ok_or(concat!("no kernel ", $name))?;
        let mut l = $g.s.launch_builder(f);
        $( l.arg($a); )*
        unsafe { l.launch(cfg($n)) }.map_err(drv($name))?;
    }};
}

impl Gpu {
    pub fn open(ordinal: usize) -> Result<Self, String> {
        // SAFETY: probes for the driver library by name only.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err("DEFECT: no NVIDIA driver library (libcuda) could be loaded; the HREF post runs on the card only".into());
        }
        let ctx = CudaContext::new(ordinal).map_err(drv("open CUDA device"))?;
        let name = ctx.name().map_err(drv("device name"))?;
        let module = ctx.load_module(Ptx::from_src(PTX)).map_err(drv("load href.ptx"))?;
        let mut f = HashMap::new();
        for k in KERNELS {
            f.insert(*k, module.load_function(k).map_err(drv("resolve href kernel"))?);
        }
        Ok(Self { s: ctx.default_stream(), f, label: format!("{name}: href.ptx (compute_75, JIT)"), _ctx: ctx })
    }

    pub fn mem_info(&self) -> (usize, usize) {
        self._ctx.mem_get_info().unwrap_or((0, 0))
    }

    pub fn up(&self, h: &[f32]) -> Result<Buf, String> {
        self.s.clone_htod(h).map_err(drv("upload"))
    }
    pub fn down(&self, d: &Buf) -> Result<Vec<f32>, String> {
        self.s.clone_dtoh(d).map_err(drv("download"))
    }
    pub fn zeros(&self, n: usize) -> Result<Buf, String> {
        self.s.alloc_zeros::<f32>(n).map_err(drv("allocate"))
    }

    /// Stack planes into one [m][n] device buffer.
    pub fn stack(&self, planes: &[&[f32]], n: usize) -> Result<Buf, String> {
        let mut h = Vec::with_capacity(planes.len() * n);
        for p in planes {
            h.extend_from_slice(p);
        }
        self.up(&h)
    }

    pub fn stack_dev(&self, planes: &[&Buf], n: usize) -> Result<Buf, String> {
        let mut out = self.zeros(planes.len() * n)?;
        for (k, p) in planes.iter().enumerate() {
            let mut dst = out.slice_mut(k * n..(k + 1) * n);
            self.s.memcpy_dtod(*p, &mut dst).map_err(drv("stack planes"))?;
        }
        Ok(out)
    }

    pub fn regrid(&self, src: &Buf, snx: usize, sny: usize, fi: &Buf, fj: &Buf, n: usize, neighbor: bool) -> Result<Buf, String> {
        let mut out = self.zeros(n)?;
        let (a, b, ni) = (snx as i32, sny as i32, n as i32);
        if neighbor {
            launch!(self, "href_regrid_neighbor", n; src, &a, &b, fi, fj, &mut out, &ni);
        } else {
            launch!(self, "href_regrid_bilinear", n; src, &a, &b, fi, fj, &mut out, &ni);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rotate(&self, u: &mut Buf, v: &mut Buf, cs: &Buf, ss: &Buf, ct: &Buf, st: &Buf, n: usize) -> Result<(), String> {
        let ni = n as i32;
        launch!(self, "href_rotate_winds", n; u, v, cs, ss, ct, st, &ni);
        Ok(())
    }

    pub fn speed(&self, u: &Buf, v: &Buf, n: usize) -> Result<Buf, String> {
        let mut out = self.zeros(n)?;
        let ni = n as i32;
        launch!(self, "href_speed", n; u, v, &mut out, &ni);
        Ok(out)
    }

    pub fn level_mean(&self, stack: &Buf, nl: usize, n: usize, speed: bool) -> Result<Buf, String> {
        let mut out = self.zeros(n)?;
        let (l, ni, sp) = (nl as i32, n as i32, speed as i32);
        launch!(self, "href_level_mean", n; stack, &l, &mut out, &ni, &sp);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn llws(&self, up: &Buf, vp: &Buf, hp: &Buf, lv: usize, u10: &Buf, v10: &Buf, hsfc: &Buf, n: usize) -> Result<Buf, String> {
        let mut out = self.zeros(n)?;
        let (l, ni) = (lv as i32, n as i32);
        launch!(self, "href_llws", n; up, vp, hp, &l, u10, v10, hsfc, &mut out, &ni);
        Ok(out)
    }

    pub fn flight(&self, tcdc: &Buf, cbase: &Buf, hsfc: &Buf, vis: &Buf, n: usize) -> Result<Buf, String> {
        let mut out = self.zeros(n)?;
        let ni = n as i32;
        launch!(self, "href_flight", n; tcdc, cbase, hsfc, vis, &mut out, &ni);
        Ok(out)
    }

    pub fn joint_wind_rh(&self, u10: &Buf, v10: &Buf, rh2: &Buf, tw: f32, trh: f32, n: usize) -> Result<Buf, String> {
        let mut out = self.zeros(n)?;
        let ni = n as i32;
        launch!(self, "href_joint_wind_rh", n; u10, v10, rh2, &tw, &trh, &mut out, &ni);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn haines(&self, t925: &Buf, t850: &Buf, td850: &Buf, t700: &Buf, td700: &Buf, t500: &Buf, hsfc: &Buf, n: usize) -> Result<Buf, String> {
        let mut out = self.zeros(n)?;
        let ni = n as i32;
        launch!(self, "href_haines", n; t925, t850, td850, t700, td700, t500, hsfc, &mut out, &ni);
        Ok(out)
    }

    /// Dewpoint (K) from temperature (K) and relative humidity (%), Bolton's vapour pressure.
    pub fn dewpoint(&self, t: &Buf, rh: &Buf, n: usize) -> Result<Buf, String> {
        let mut out = self.zeros(n)?;
        let ni = n as i32;
        launch!(self, "href_dewpoint", n; t, rh, &mut out, &ni);
        Ok(out)
    }

    /// a - b, point by point.
    pub fn diff(&self, a: &Buf, b: &Buf, n: usize) -> Result<Buf, String> {
        let mut out = self.zeros(n)?;
        let ni = n as i32;
        launch!(self, "href_diff", n; a, b, &mut out, &ni);
        Ok(out)
    }

    pub fn omega(&self, w: &Buf, t: &Buf, p_pa: f32, n: usize) -> Result<Buf, String> {
        let mut out = self.zeros(n)?;
        let ni = n as i32;
        launch!(self, "href_omega", n; w, t, &p_pa, &mut out, &ni);
        Ok(out)
    }

    pub fn mean_spread(&self, stack: &Buf, m: usize, n: usize) -> Result<(Buf, Buf), String> {
        let (mut a, mut b) = (self.zeros(n)?, self.zeros(n)?);
        let (mi, ni) = (m as i32, n as i32);
        launch!(self, "href_mean_spread", n; stack, &mi, &mut a, &mut b, &ni);
        Ok((a, b))
    }

    pub fn cond_mean_spread(&self, stack: &Buf, m: usize, alarge: f32, n: usize) -> Result<(Buf, Buf), String> {
        let (mut a, mut b) = (self.zeros(n)?, self.zeros(n)?);
        let (mi, ni) = (m as i32, n as i32);
        launch!(self, "href_cond_mean_spread", n; stack, &mi, &alarge, &mut a, &mut b, &ni);
        Ok((a, b))
    }

    pub fn ens_max(&self, stack: &Buf, m: usize, n: usize) -> Result<Buf, String> {
        let mut out = self.zeros(n)?;
        let (mi, ni) = (m as i32, n as i32);
        launch!(self, "href_ens_max", n; stack, &mi, &mut out, &ni);
        Ok(out)
    }

    pub fn prob(&self, stack: &Buf, m: usize, op: i32, t1: f32, t2: f32, n: usize) -> Result<Buf, String> {
        let mut out = self.zeros(n)?;
        let (mi, ni) = (m as i32, n as i32);
        launch!(self, "href_prob", n; stack, &mi, &op, &t1, &t2, &mut out, &ni);
        Ok(out)
    }

    pub fn nbr_max(&self, stack: &Buf, m: usize, nx: usize, ny: usize, r: f32) -> Result<Buf, String> {
        let mut out = self.zeros(m * nx * ny)?;
        let (mi, a, b) = (m as i32, nx as i32, ny as i32);
        launch!(self, "href_nbr_max", m * nx * ny; stack, &mi, &a, &b, &r, &mut out);
        Ok(out)
    }

    pub fn gsmooth(&self, a: &Buf, nx: usize, ny: usize, nbr: i32, s: f32) -> Result<Buf, String> {
        let mut out = self.zeros(nx * ny)?;
        let (x, y) = (nx as i32, ny as i32);
        launch!(self, "href_gsmooth", nx * ny; a, &x, &y, &nbr, &s, &mut out);
        Ok(out)
    }

    /// scipy.ndimage.gaussian_filter (reflect, truncate 4) in two passes.
    pub fn gauss(&self, a: &Buf, nx: usize, ny: usize, sigma: f32) -> Result<Buf, String> {
        let mut t = self.zeros(nx * ny)?;
        let mut out = self.zeros(nx * ny)?;
        let (x, y, ax0, ax1) = (nx as i32, ny as i32, 0i32, 1i32);
        launch!(self, "href_gauss_axis", nx * ny; a, &x, &y, &sigma, &ax0, &mut t);
        launch!(self, "href_gauss_axis", nx * ny; &t, &x, &y, &sigma, &ax1, &mut out);
        Ok(out)
    }

    pub fn where_eq(&self, a: &mut Buf, key: &Buf, kv: f32, val: f32, n: usize) -> Result<(), String> {
        let ni = n as i32;
        launch!(self, "href_where_eq", n; a, key, &kv, &val, &ni);
        Ok(())
    }

    pub fn zero_below(&self, a: &mut Buf, key: &Buf, kmin: f32, n: usize) -> Result<(), String> {
        let ni = n as i32;
        launch!(self, "href_zero_below", n; a, key, &kmin, &ni);
        Ok(())
    }

    /// Ensemble agreement scale probability of `stack` >= t (NCEP
    /// make_easfracqpf_combo.py calculate_eas_probability and its final
    /// radius selection), radii 10..100 km on a 5 km grid.
    pub fn eas(&self, stack: &Buf, m: usize, nx: usize, ny: usize, t: f32, alpha: f32) -> Result<Buf, String> {
        let n = nx * ny;
        const RADII_KM: [i32; 7] = [10, 25, 40, 55, 70, 85, 100];
        let dx_km = 5;
        let mut ex = self.zeros(m * n)?;
        let mn = (m * n) as i32;
        launch!(self, "href_exceed", m * n; stack, &mn, &t, &mut ex);
        let rows = m * ny;
        let mut pre = self.zeros(rows * (nx + 1))?;
        let (ri, xi, yi, mi, ni) = (rows as i32, nx as i32, ny as i32, m as i32, n as i32);
        launch!(self, "href_row_prefix", rows; &ex, &ri, &xi, &mut pre);
        drop(ex);
        let mut optrad = self.up(&vec![100.0f32; n])?;
        let mut fracsum = self.zeros(n)?;
        let mut cnts = self.zeros(7 * n)?;
        let mut fsums = [0f32; 7];
        let mut cnt = self.zeros(m * n)?;
        for (step, b) in (0..7).rev().enumerate() {
            let r_km = RADII_KM[b];
            let rg = r_km / dx_km;
            let mut fs = 0f32;
            for dj in -rg..=rg {
                for di in -rg..=rg {
                    if di * di + dj * dj <= rg * rg {
                        fs += 1.0;
                    }
                }
            }
            fsums[b] = fs;
            launch!(self, "href_circle_count", m * n; &pre, &mi, &xi, &yi, &rg, &mut cnt);
            let first = (step == 0) as i32;
            let rf = r_km as f32;
            launch!(self, "href_eas_step", n; &cnt, &mi, &fs, &alpha, &rf, &first, &mut optrad, &mut fracsum, &ni);
            let mut dst = cnts.slice_mut(b * n..(b + 1) * n);
            launch!(self, "href_sum_members", n; &cnt, &mi, &mut dst, &ni);
        }
        drop(cnt);
        drop(pre);
        let mut opt = self.gauss(&optrad, nx, ny, 3.0)?;
        // slim + 5 where no member exceeds within the largest radius
        self.where_eq(&mut opt, &fracsum, 0.0, 105.0, n)?;
        let fsd = self.up(&fsums)?;
        let mut fin = self.zeros(n)?;
        let edge = 100 / dx_km;
        launch!(self, "href_eas_final", n; &opt, &cnts, &fsd, &mi, &xi, &yi, &edge, &mut fin);
        self.gauss(&fin, nx, ny, 1.0)
    }

    pub fn sync(&self) -> Result<(), String> {
        self.s.synchronize().map_err(drv("synchronize"))
    }
}
