//! Vorticity diagnostic variables: avo, pvo

use crate::compute::ComputeOpts;
use crate::error::WrfResult;
use crate::file::WrfFile;

const OMEGA: f64 = 7.2921159e-5; // Earth's angular velocity (rad/s)
const EARTH_RADIUS_M: f64 = 6_370_000.0; // WRF's sphere

/// Absolute vorticity (s^-1). `[nz, ny, nx]`
///
/// wrf-python's `avo` (fortran/wrf_pvo.f90 DCOMPUTEABSVORT, Apache-2.0),
/// in s^-1 rather than its 10^-5 s^-1: on the native staggered winds, each
/// face wind divided by its own map factor, centred differences (one-sided
/// at the domain edge, as wrf-python clamps), times the mass-point map
/// factor squared, plus the file's Coriolis parameter F (2 Omega sin(lat)
/// when the file carries no F):
///
///   dvdx = 0.5 (v(i+1,j)/mv + v(i+1,j+1)/mv - v(i-1,j)/mv - v(i-1,j+1)/mv) / dsx * m^2
///   dudy = 0.5 (u(i,j+1)/mu + u(i+1,j+1)/mu - u(i,j-1)/mu - u(i+1,j-1)/mu) / dsy * m^2
///   avo  = dvdx - dudy + F
///
/// A frame on the earth that carries no map factors (gpuwm-hex's converted
/// frames: earth-relative winds on a lat-lon or Lambert window), and any
/// lat-lon grid (`MAP_PROJ = 6`, whose one map factor cannot hold cells that
/// narrow in one direction), takes its cells from XLAT and XLONG instead
/// ([`absolute_vorticity_on_sphere`]).  Every other WRF file is unchanged.
///
/// Breakage it fixes (2026-10-21, WOOF vs HRRR ABSV at the same analysis):
/// the earlier body passed (v, u) to `met::dynamics::vorticity(u, v, ..)`,
/// so it returned du/dx - dv/dy -- zero for solid rotation -- and every
/// closed low vanished from the 500 hPa vorticity map while jet shear
/// zones stayed (corr 0.23 with NOAA's ABSV at 500 hPa, 0.06 at 850 hPa,
/// with the winds themselves matching to 0.3 kt).
pub fn compute_avo(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    let map_proj = f.global_attr_i32("MAP_PROJ").unwrap_or(0);
    let map_factors = ["MAPFAC_M", "MAPFAC_U", "MAPFAC_V"].iter().all(|name| f.has_var(name));
    if map_proj == 6 || (map_proj != 0 && !map_factors) {
        let (lat, lon) = (f.xlat(t)?, f.xlong(t)?);
        let cor = match f.read_var("F", t) {
            Ok(cor) if cor.len() == f.nxy() => cor,
            _ => lat.iter().map(|lat| 2.0 * OMEGA * lat.to_radians().sin()).collect(),
        };
        let winds = crate::diag::wind::compute_uvmet(f, t, _opts)?;
        let (u, v) = winds.split_at(winds.len() / 2);
        return absolute_vorticity_on_sphere(u, v, &lat, &lon, &cor, f.nx, f.ny, f.nz);
    }
    let u = f.read_var("U", t)?;
    let v = f.read_var("V", t)?;
    let (nx, ny, nz) = (f.nx, f.ny, f.nz);
    let nxy = nx * ny;
    let ones_u = vec![1.0; (nx + 1) * ny];
    let ones_v = vec![1.0; nx * (ny + 1)];
    let ones_m = vec![1.0; nxy];
    let msfu = f.read_var("MAPFAC_U", t).unwrap_or(ones_u);
    let msfv = f.read_var("MAPFAC_V", t).unwrap_or(ones_v);
    let msfm = f.read_var("MAPFAC_M", t).unwrap_or(ones_m);
    let cor = match f.read_var("F", t) {
        Ok(cor) if cor.len() == nxy => cor,
        _ => f.xlat(t)?.iter().map(|lat| 2.0 * OMEGA * lat.to_radians().sin()).collect(),
    };
    absolute_vorticity_staggered(&u, &v, &msfu, &msfv, &msfm, &cor, nx, ny, nz, f.dx, f.dy)
}

/// The arithmetic of [`compute_avo`] on plain arrays, row-major
/// `[k][j][i]` with j south to north: `u` is `[nz][ny][nx+1]`, `v`
/// `[nz][ny+1][nx]`, `msfu` `[ny][nx+1]`, `msfv` `[ny+1][nx]`, `msfm` and
/// `cor` `[ny][nx]`.
#[allow(clippy::too_many_arguments)]
pub fn absolute_vorticity_staggered(
    u: &[f64],
    v: &[f64],
    msfu: &[f64],
    msfv: &[f64],
    msfm: &[f64],
    cor: &[f64],
    nx: usize,
    ny: usize,
    nz: usize,
    dx: f64,
    dy: f64,
) -> WrfResult<Vec<f64>> {
    let nxu = nx + 1;
    let nxy = nx * ny;
    if u.len() != nz * ny * nxu || v.len() != nz * (ny + 1) * nx || msfu.len() != ny * nxu
        || msfv.len() != (ny + 1) * nx || msfm.len() != nxy || cor.len() != nxy
        || nx < 2 || ny < 2
    {
        return Err(crate::error::WrfError::DimMismatch(format!(
            "avo needs U [{nz},{ny},{nxu}], V [{nz},{},{nx}] and their map factors",
            ny + 1
        )));
    }
    let mut av = vec![0.0f64; nz * nxy];
    for k in 0..nz {
        let uk = &u[k * ny * nxu..(k + 1) * ny * nxu];
        let vk = &v[k * (ny + 1) * nx..(k + 1) * (ny + 1) * nx];
        for j in 0..ny {
            let jp1 = (j + 1).min(ny - 1);
            let jm1 = j.saturating_sub(1);
            let dsy = (jp1 - jm1) as f64 * dy;
            for i in 0..nx {
                let ip1 = (i + 1).min(nx - 1);
                let im1 = i.saturating_sub(1);
                let dsx = (ip1 - im1) as f64 * dx;
                let mm = msfm[j * nx + i] * msfm[j * nx + i];
                let uu = |jj: usize, ii: usize| uk[jj * nxu + ii] / msfu[jj * nxu + ii];
                let vv = |jj: usize, ii: usize| vk[jj * nx + ii] / msfv[jj * nx + ii];
                let dudy = 0.5 * (uu(jp1, i) + uu(jp1, i + 1) - uu(jm1, i) - uu(jm1, i + 1)) / dsy * mm;
                let dvdx = 0.5 * (vv(j, ip1) + vv(j + 1, ip1) - vv(j, im1) - vv(j + 1, im1)) / dsx * mm;
                av[k * nxy + j * nx + i] = dvdx - dudy + cor[j * nx + i];
            }
        }
    }
    Ok(av)
}

/// Absolute vorticity from earth-relative mass-point winds `[nz][ny][nx]`
/// (u east, v north, m/s) on any grid over the sphere, its shape read from
/// `lat` and `lon` (degrees, `[ny][nx]`).
///
/// In the grid's own coordinates (i, j), with r_i and r_j the metres east
/// and north a cell spans along a row and along a column,
///
///   zeta = ( d(V . r_j)/di - d(V . r_i)/dj ) / |r_i x r_j|
///
/// which on a lat-lon grid is ( dv/dlon - d(u cos lat)/dlat ) / (R cos lat).
/// Centred differences, one-sided at the grid's edge, around the globe where
/// the rows close on themselves.  A row on a pole itself, whose cells have
/// no width, takes the mean of the row beside it.
///
/// THE BREAKAGE THIS PREVENTS (21 Dec 2026): gpuwm-hex's frames carry no map
/// factors, and with all of them taken as 1 every cell was DX wide.  The 500
/// hPa vorticity map of a global run had its relative vorticity 20 % too weak
/// at 40 to 60 degrees and 30 to 35 % too weak at 60 to 75, against the
/// vorticity the model writes on its own mesh.
#[allow(clippy::too_many_arguments)]
pub fn absolute_vorticity_on_sphere(
    u: &[f64],
    v: &[f64],
    lat: &[f64],
    lon: &[f64],
    cor: &[f64],
    nx: usize,
    ny: usize,
    nz: usize,
) -> WrfResult<Vec<f64>> {
    let nxy = nx * ny;
    if u.len() != nz * nxy || v.len() != nz * nxy || lat.len() != nxy || lon.len() != nxy
        || cor.len() != nxy || nx < 3 || ny < 3
    {
        return Err(crate::error::WrfError::DimMismatch(format!(
            "avo on the sphere needs winds [{nz},{ny},{nx}] with their latitudes and longitudes"
        )));
    }
    let turn = |dlon: f64| (dlon + 540.0).rem_euclid(360.0) - 180.0;
    // the rows close on themselves: the step from the last column to the first is a cell's own
    let step = turn(lon[1] - lon[0]);
    let wraps = (step * nx as f64).abs() > 359.0
        && (0..ny).all(|j| (turn(lon[j * nx] - lon[j * nx + nx - 1]) - step).abs() < 0.1 * step.abs());
    let beside_i = |i: usize| {
        if wraps {
            ((i + nx - 1) % nx, (i + 1) % nx, 2.0)
        } else {
            let (a, b) = (i.saturating_sub(1), (i + 1).min(nx - 1));
            (a, b, (b - a) as f64)
        }
    };
    let beside_j = |j: usize| {
        let (a, b) = (j.saturating_sub(1), (j + 1).min(ny - 1));
        (a, b, (b - a) as f64)
    };
    let degree = EARTH_RADIUS_M.to_radians();
    // metres (east, north) a cell spans along its row and along its column
    let mut row = vec![(0.0, 0.0); nxy];
    let mut column = vec![(0.0, 0.0); nxy];
    for j in 0..ny {
        let (j0, j1, nj) = beside_j(j);
        for i in 0..nx {
            let k = j * nx + i;
            let (i0, i1, ni) = beside_i(i);
            let east = degree * lat[k].to_radians().cos();
            let span = |a: usize, b: usize, cells: f64| {
                (east * turn(lon[b] - lon[a]) / cells, degree * (lat[b] - lat[a]) / cells)
            };
            row[k] = span(j * nx + i0, j * nx + i1, ni);
            column[k] = span(j0 * nx + i, j1 * nx + i, nj);
        }
    }
    let on_a_pole = |j: usize| (0..nx).all(|i| lat[j * nx + i].abs() > 89.999);
    let mut av = vec![0.0f64; nz * nxy];
    for (level, out) in av.chunks_mut(nxy).enumerate() {
        let (u, v) = (&u[level * nxy..(level + 1) * nxy], &v[level * nxy..(level + 1) * nxy]);
        let along_row: Vec<f64> = (0..nxy).map(|k| u[k] * row[k].0 + v[k] * row[k].1).collect();
        let along_column: Vec<f64> = (0..nxy).map(|k| u[k] * column[k].0 + v[k] * column[k].1).collect();
        for j in 0..ny {
            let (j0, j1, nj) = beside_j(j);
            for i in 0..nx {
                let k = j * nx + i;
                let (i0, i1, ni) = beside_i(i);
                let area = row[k].0 * column[k].1 - row[k].1 * column[k].0;
                let curl = (along_column[j * nx + i1] - along_column[j * nx + i0]) / ni
                    - (along_row[j1 * nx + i] - along_row[j0 * nx + i]) / nj;
                out[k] = curl / area + cor[k];
            }
        }
        for (j, beside) in [(0, 1), (ny - 1, ny - 2)] {
            if on_a_pole(j) {
                let mean = (0..nx).map(|i| out[beside * nx + i] - cor[beside * nx + i]).sum::<f64>() / nx as f64;
                for i in 0..nx {
                    out[j * nx + i] = mean + cor[j * nx + i];
                }
            }
        }
    }
    Ok(av)
}

/// Potential vorticity (PVU, 1 PVU = 10^-6 K m^2 kg^-1 s^-1). `[nz, ny, nx]`
///
/// PVO = -g * (f + zeta) * (dtheta/dp)
pub fn compute_pvo(f: &WrfFile, t: usize, _opts: &ComputeOpts) -> WrfResult<Vec<f64>> {
    let u = f.u_destag(t)?;
    let v = f.v_destag(t)?;
    let theta = f.full_theta(t)?;
    let pres = f.full_pressure(t)?;
    let lat = f.xlat(t)?;

    let nx = f.nx;
    let ny = f.ny;
    let nz = f.nz;
    let nxy = nx * ny;
    let dx = f.dx;
    let dy = f.dy;

    let g = 9.80665;

    let mut pvo = vec![0.0f64; nz * nxy];

    pvo.chunks_mut(nxy).enumerate().for_each(|(k, plane)| {
        let u_plane = &u[k * nxy..(k + 1) * nxy];
        let v_plane = &v[k * nxy..(k + 1) * nxy];

        // (u, v) in that order: vorticity(u, v) is dv/dx - du/dy.  The
        // earlier (v, u) gave du/dx - dv/dy (see compute_avo).
        let rel_vort = crate::met::dynamics::vorticity(u_plane, v_plane, nx, ny, dx, dy);

        for ij in 0..nxy {
            let f_cor = 2.0 * OMEGA * (lat[ij].to_radians()).sin();
            let abs_vort = rel_vort[ij] + f_cor;

            // dtheta/dp using centered differences in the vertical
            let dtheta_dp = if k == 0 {
                let idx0 = ij;
                let idx1 = nxy + ij;
                (theta[idx1] - theta[idx0]) / (pres[idx1] - pres[idx0])
            } else if k == nz - 1 {
                let idx0 = (k - 1) * nxy + ij;
                let idx1 = k * nxy + ij;
                (theta[idx1] - theta[idx0]) / (pres[idx1] - pres[idx0])
            } else {
                let idx_b = (k - 1) * nxy + ij;
                let idx_t = (k + 1) * nxy + ij;
                (theta[idx_t] - theta[idx_b]) / (pres[idx_t] - pres[idx_b])
            };

            // PVO = -g * abs_vort * dtheta/dp, convert to PVU (*1e6)
            plane[ij] = -g * abs_vort * dtheta_dp * 1e6;
        }
    });

    Ok(pvo)
}
