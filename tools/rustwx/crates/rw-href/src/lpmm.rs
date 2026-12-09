//! Localized probability-matched mean (LPM) of accumulated precipitation,
//! patch by patch.
//!
//! Written from the published method only (no code was read):
//!
//! - Ebert, E. E., 2001: Ability of a poor man's ensemble to predict the
//!   probability and distribution of precipitation. Mon. Wea. Rev., 129,
//!   2461-2480. The probability-matched (PM) mean: the ensemble mean gives
//!   the placement (the rank of each point), the pooled member values give
//!   the amounts.
//! - Clark, A. J., 2017: Generation of ensemble mean precipitation forecasts
//!   from convection-allowing ensembles. Wea. Forecasting, 32, 1569-1583.
//!   Section 2b: the localized PM mean does the PM matching only over the
//!   points near each grid point, so heavy amounts are not moved across the
//!   whole domain. Eq. (1) gives the member rank R_ens from the mean rank
//!   R_mean; with s = 1 it is the linear rank R_ens = M R_mean.
//! - Snook, N., F. Kong, K. A. Brewster, M. Xue, K. W. Thomas, T. A. Supinie,
//!   S. Perfater and B. Albright, 2019: Evaluation of convection-permitting
//!   precipitation forecast products using WRF, NMMB, and FV3 for the
//!   2016-17 NOAA Hydrometeorology Testbed Flash Flood and Intense Rainfall
//!   Experiments. Wea. Forecasting, 34, 781-804. Section 2b: the patch-wise
//!   LPM. The grid is cut into patches that do not overlap; each patch gets
//!   one PM mean computed over a larger rectangle around it (its "LPM
//!   domain"); the patches are stitched together and a Gaussian smoother of
//!   about one grid point is applied (the caller does the smoothing).
//!
//! The choices the papers leave open are listed in the comments below.

use rayon::prelude::*;

/// Clark (2017) eq. (1) exponent. 1 gives Ebert's linear rank (every M-th
/// pooled value), which is the PM mean the patch-wise LPM of Snook et al.
/// (2019) applies on each patch.
const RANK_EXPONENT_S: f64 = 1.0;

/// A member or mean value as the method sees it: missing (NaN), infinite or
/// negative amounts count as no precipitation.
#[inline]
fn amount(x: f32) -> f32 {
    if x.is_finite() && x > 0.0 {
        x
    } else {
        0.0
    }
}

/// Clark (2017) eq. (1): the 1-based rank in the pooled member values that
/// goes to the point whose ensemble mean has 1-based rank `r_mean` among
/// `n` points, with `m` members.
///
///   R_ens = nint( -M N (N - R_mean)^s / N^s + M N )
///
/// With s = 1 this is exactly M * R_mean, worked in integers so no rounding
/// enters. The result is kept in 1..=M N.
fn member_rank(r_mean: usize, n: usize, m: usize, s: f64) -> usize {
    let mn = m * n;
    if s == 1.0 {
        return (m * r_mean).clamp(1, mn);
    }
    let nf = n as f64;
    let frac = ((nf - r_mean as f64) / nf).max(0.0);
    let r = (mn as f64 * (1.0 - frac.powf(s))).round() as usize;
    r.clamp(1, mn)
}

/// Localized probability-matched mean, patch-wise.
///
/// `stack` holds `m` member planes of `nx * ny` values, row-major with i
/// fastest. `mean` is the ensemble mean of the same field. The grid is cut
/// into squares of `patch_pts` points (the last row and column of patches
/// are cut short at the grid edge). For each patch, the LPM domain is the
/// patch grown by `halo_pts` on every side and clipped to the grid. Over
/// that domain the ensemble-mean values are ranked from lowest to highest,
/// and all member values in it are pooled and sorted. Each point of the
/// patch gets the pooled value at rank R_ens (Clark 2017 eq. 1, linear
/// here) for its own mean rank. Points whose mean is below `mean_floor`
/// get 0.
///
/// Ties among equal mean values are ranked by grid index (south-west
/// first), so the result does not depend on thread order.
#[allow(clippy::too_many_arguments)]
pub fn local_pm_mean(
    stack: &[f32],
    m: usize,
    nx: usize,
    ny: usize,
    mean: &[f32],
    patch_pts: usize,
    halo_pts: usize,
    mean_floor: f32,
) -> Vec<f32> {
    let n = nx * ny;
    let mut out = vec![0.0f32; n];
    if n == 0 || m == 0 {
        return out;
    }
    assert!(stack.len() >= m * n, "local_pm_mean: stack has {} values, needs {}", stack.len(), m * n);
    assert!(mean.len() >= n, "local_pm_mean: mean has {} values, needs {}", mean.len(), n);
    let p = patch_pts.max(1);
    let npx = nx.div_ceil(p);
    // One band of patch rows per task; each band owns its output rows.
    out.par_chunks_mut(p * nx).enumerate().for_each(|(pj, band)| {
        let mut means: Vec<u64> = Vec::new();
        let mut zero_mean_idx: Vec<u32> = Vec::new();
        let mut pool: Vec<u32> = Vec::new();
        let j0 = pj * p;
        let j1 = (j0 + p).min(ny);
        let dj0 = j0.saturating_sub(halo_pts);
        let dj1 = (j1 + halo_pts).min(ny);
        for pi in 0..npx {
            let i0 = pi * p;
            let i1 = (i0 + p).min(nx);
            // A patch with no point at or above the floor stays 0: no sort.
            let wanted = (j0..j1).any(|j| (i0..i1).any(|i| amount(mean[j * nx + i]) >= mean_floor));
            if !wanted {
                continue;
            }
            let di0 = i0.saturating_sub(halo_pts);
            let di1 = (i1 + halo_pts).min(nx);
            let n_dom = (dj1 - dj0) * (di1 - di0);
            // Ensemble mean over the domain. Positive values are sorted by
            // (value, grid index); a positive f32's bit pattern sorts as the
            // value does, so the key is (bits << 32 | index).
            means.clear();
            zero_mean_idx.clear();
            let mut zero_means = 0usize;
            for j in dj0..dj1 {
                for i in di0..di1 {
                    let q = j * nx + i;
                    let v = amount(mean[q]);
                    if v > 0.0 {
                        means.push(((v.to_bits() as u64) << 32) | q as u64);
                    } else {
                        zero_means += 1;
                        if mean_floor <= 0.0 {
                            zero_mean_idx.push(q as u32);
                        }
                    }
                }
            }
            means.sort_unstable();
            // Pooled member values over the domain: zeros counted, positive
            // values sorted.
            pool.clear();
            let mut zero_pool = 0usize;
            for k in 0..m {
                let plane = &stack[k * n..(k + 1) * n];
                for j in dj0..dj1 {
                    let row = &plane[j * nx + di0..j * nx + di1];
                    for &x in row {
                        let v = amount(x);
                        if v > 0.0 {
                            pool.push(v.to_bits());
                        } else {
                            zero_pool += 1;
                        }
                    }
                }
            }
            pool.sort_unstable();
            for j in j0..j1 {
                for i in i0..i1 {
                    let q = j * nx + i;
                    let v = amount(mean[q]);
                    if !(v >= mean_floor) {
                        continue;
                    }
                    // 0-based rank of this point's mean in the domain.
                    let r0 = if v > 0.0 {
                        let key = ((v.to_bits() as u64) << 32) | q as u64;
                        zero_means + means.partition_point(|&x| x < key)
                    } else {
                        zero_mean_idx.partition_point(|&x| x < q as u32)
                    };
                    let k = member_rank(r0 + 1, n_dom, m, RANK_EXPONENT_S) - 1;
                    band[(j - j0) * nx + i] = if k < zero_pool { 0.0 } else { f32::from_bits(pool[k - zero_pool]) };
                }
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic generator for test fields (xorshift64*).
    struct Gen(u64);
    impl Gen {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / (1u64 << 24) as f32
        }
    }

    /// Rain-like members: about half the points dry, the rest skewed.
    fn members(m: usize, n: usize, seed: u64) -> Vec<f32> {
        let mut g = Gen(seed);
        (0..m * n)
            .map(|_| {
                let u = g.next();
                if u < 0.5 { 0.0 } else { 40.0 * (u - 0.5).powi(3) * 8.0 }
            })
            .collect()
    }

    fn ens_mean(stack: &[f32], m: usize, n: usize) -> Vec<f32> {
        (0..n).map(|p| (0..m).map(|k| amount(stack[k * n + p])).sum::<f32>() / m as f32).collect()
    }

    /// The method written out in the plainest way, point by point: find the
    /// point's patch and domain, sort the domain's (mean, index) pairs and
    /// its pooled member values in full, take the pooled value at rank
    /// M * R_mean.
    fn reference(stack: &[f32], m: usize, nx: usize, ny: usize, mean: &[f32], p: usize, h: usize, floor: f32) -> Vec<f32> {
        let n = nx * ny;
        let mut out = vec![0.0f32; n];
        for j in 0..ny {
            for i in 0..nx {
                let q = j * nx + i;
                let v = amount(mean[q]);
                if !(v >= floor) {
                    continue;
                }
                let (pi, pj) = (i / p, j / p);
                let (i0, j0) = (pi * p, pj * p);
                let (i1, j1) = ((i0 + p).min(nx), (j0 + p).min(ny));
                let (di0, dj0) = (i0.saturating_sub(h), j0.saturating_sub(h));
                let (di1, dj1) = ((i1 + h).min(nx), (j1 + h).min(ny));
                let mut ms: Vec<(f32, usize)> = Vec::new();
                let mut pool: Vec<f32> = Vec::new();
                for jj in dj0..dj1 {
                    for ii in di0..di1 {
                        let qq = jj * nx + ii;
                        ms.push((amount(mean[qq]), qq));
                        for k in 0..m {
                            pool.push(amount(stack[k * n + qq]));
                        }
                    }
                }
                ms.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                pool.sort_by(|a, b| a.total_cmp(b));
                let r1 = ms.iter().position(|&(_, qq)| qq == q).unwrap() + 1;
                out[q] = pool[m * r1 - 1];
            }
        }
        out
    }

    #[test]
    fn matches_the_plain_point_by_point_reference() {
        // Odd sizes so patches are cut short at the edges; NaN holes.
        for &(nx, ny, m, p, h, seed) in &[(37, 23, 4, 4, 5, 1u64), (50, 41, 10, 6, 7, 2), (19, 30, 3, 5, 0, 3), (64, 9, 2, 6, 30, 4)] {
            let n = nx * ny;
            let mut st = members(m, n, seed);
            for q in (0..m * n).step_by(17) {
                st[q] = f32::NAN;
            }
            let mean = ens_mean(&st, m, n);
            let got = local_pm_mean(&st, m, nx, ny, &mean, p, h, 0.01);
            let want = reference(&st, m, nx, ny, &mean, p, h, 0.01);
            assert_eq!(got, want, "nx {nx} ny {ny} m {m} patch {p} halo {h}");
        }
    }

    #[test]
    fn matches_the_reference_with_floor_at_or_below_zero() {
        // Floor 0 and below: dry points are matched too (their rank comes
        // from the grid-index order of the zero means).
        for &(nx, ny, m, p, h, seed, floor) in &[(29, 17, 3, 4, 3, 7u64, 0.0f32), (31, 26, 5, 6, 9, 8, -1.0)] {
            let n = nx * ny;
            let st = members(m, n, seed);
            let mean = ens_mean(&st, m, n);
            let got = local_pm_mean(&st, m, nx, ny, &mean, p, h, floor);
            let want = reference(&st, m, nx, ny, &mean, p, h, floor);
            assert_eq!(got, want, "nx {nx} ny {ny} m {m} patch {p} halo {h} floor {floor}");
        }
    }

    #[test]
    fn uniform_field_returns_itself() {
        let (nx, ny, m) = (40, 30, 5);
        let st = vec![3.5f32; m * nx * ny];
        let mean = vec![3.5f32; nx * ny];
        let out = local_pm_mean(&st, m, nx, ny, &mean, 6, 30, 0.01);
        assert!(out.iter().all(|&v| v == 3.5));
    }

    #[test]
    fn identical_members_give_back_the_member() {
        let (nx, ny, m) = (61, 47, 6);
        let n = nx * ny;
        let one = members(1, n, 9);
        let st: Vec<f32> = (0..m).flat_map(|_| one.iter().copied()).collect();
        let mean = ens_mean(&st, m, n);
        let out = local_pm_mean(&st, m, nx, ny, &mean, 6, 30, 0.01);
        for q in 0..n {
            if mean[q] >= 0.01 {
                assert!((out[q] - one[q]).abs() <= 1e-6 * one[q].max(1.0), "point {q}: {} vs {}", out[q], one[q]);
            } else {
                assert_eq!(out[q], 0.0);
            }
        }
    }

    #[test]
    fn one_patch_over_the_grid_has_the_pooled_distribution() {
        // Ebert (2001) / Clark (2017) section 2b: with one domain, the PM
        // mean's values are every M-th value of the sorted pool, highest
        // mean -> highest pooled value.
        let (nx, ny, m) = (33, 21, 7);
        let n = nx * ny;
        let st = members(m, n, 5);
        let mean = ens_mean(&st, m, n);
        let out = local_pm_mean(&st, m, nx, ny, &mean, 1000, 0, f32::NEG_INFINITY);
        let mut pool: Vec<f32> = st.iter().map(|&x| amount(x)).collect();
        pool.sort_by(|a, b| a.total_cmp(b));
        let want: Vec<f32> = pool.iter().copied().skip(m - 1).step_by(m).collect();
        let mut got = out.clone();
        got.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(got, want);
        let qmax = (0..n).max_by(|&a, &b| mean[a].total_cmp(&mean[b]).then(a.cmp(&b))).unwrap();
        assert_eq!(out[qmax], *pool.last().unwrap());
    }

    #[test]
    fn ranks_follow_the_ensemble_mean_within_each_patch() {
        let (nx, ny, m, p) = (70, 52, 5, 6);
        let n = nx * ny;
        let st = members(m, n, 11);
        let mean = ens_mean(&st, m, n);
        let out = local_pm_mean(&st, m, nx, ny, &mean, p, 8, 0.01);
        for pj in 0..ny.div_ceil(p) {
            for pi in 0..nx.div_ceil(p) {
                let pts: Vec<usize> = (pj * p..((pj + 1) * p).min(ny))
                    .flat_map(|j| (pi * p..((pi + 1) * p).min(nx)).map(move |i| j * nx + i))
                    .filter(|&q| mean[q] >= 0.01)
                    .collect();
                for &a in &pts {
                    for &b in &pts {
                        if mean[a] < mean[b] {
                            assert!(out[a] <= out[b], "patch ({pi},{pj}): mean {} < {} but out {} > {}", mean[a], mean[b], out[a], out[b]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn zero_in_gives_zero_out() {
        let (nx, ny, m) = (25, 25, 4);
        let out = local_pm_mean(&vec![0.0; m * nx * ny], m, nx, ny, &vec![0.0; nx * ny], 6, 30, 0.01);
        assert!(out.iter().all(|&v| v == 0.0));
        // Floor at 0: every point is matched, still all zeros.
        let out = local_pm_mean(&vec![0.0; m * nx * ny], m, nx, ny, &vec![0.0; nx * ny], 6, 30, 0.0);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn zero_below_the_floor() {
        let (nx, ny, m) = (45, 33, 4);
        let n = nx * ny;
        let st = members(m, n, 21);
        let mean = ens_mean(&st, m, n);
        let out = local_pm_mean(&st, m, nx, ny, &mean, 6, 30, 1.0);
        for q in 0..n {
            if mean[q] < 1.0 {
                assert_eq!(out[q], 0.0);
            }
        }
        assert!(out.iter().any(|&v| v > 0.0));
    }

    #[test]
    fn missing_member_values_count_as_zero() {
        let (nx, ny, m) = (40, 28, 3);
        let n = nx * ny;
        let st = members(m, n, 31);
        let mut holes = st.clone();
        let mut zeros = st.clone();
        for q in (0..m * n).step_by(7) {
            holes[q] = f32::NAN;
            zeros[q] = 0.0;
        }
        let mut mean = ens_mean(&zeros, m, n);
        let a = local_pm_mean(&zeros, m, nx, ny, &mean, 6, 30, 0.01);
        // A NaN mean (no member covers the point) is finite 0 out.
        mean[5] = f32::NAN;
        let b = local_pm_mean(&holes, m, nx, ny, &mean, 6, 30, 0.01);
        for q in 0..n {
            if q != 5 {
                assert_eq!(a[q].to_bits(), b[q].to_bits(), "point {q}");
            }
        }
        assert_eq!(b[5], 0.0);
        assert!(b.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn one_member_returns_that_member() {
        let (nx, ny) = (52, 37);
        let n = nx * ny;
        let st = members(1, n, 41);
        let out = local_pm_mean(&st, 1, nx, ny, &st, 6, 30, 0.01);
        for q in 0..n {
            assert_eq!(out[q], if st[q] >= 0.01 { st[q] } else { 0.0 });
        }
    }

    #[test]
    fn grid_smaller_than_patch_and_halo_is_one_domain() {
        // 5 x 3 with patch 6 and halo 30: one patch, the domain is the grid,
        // so the LPM is the PM mean over the whole grid.
        let (nx, ny, m) = (5, 3, 3);
        let n = nx * ny;
        let st = members(m, n, 51);
        let mean = ens_mean(&st, m, n);
        let out = local_pm_mean(&st, m, nx, ny, &mean, 6, 30, 0.01);
        let whole = local_pm_mean(&st, m, nx, ny, &mean, 100, 0, 0.01);
        assert_eq!(out, whole);
        assert_eq!(out.len(), n);
        // 1 x 1, and an empty grid.
        assert_eq!(local_pm_mean(&[2.0, 4.0], 2, 1, 1, &[3.0], 6, 30, 0.01), vec![4.0]);
        assert!(local_pm_mean(&[], 2, 0, 0, &[], 6, 30, 0.01).is_empty());
    }

    #[test]
    fn never_negative_never_nan() {
        let (nx, ny, m) = (48, 40, 4);
        let n = nx * ny;
        let mut st = members(m, n, 61);
        for q in (0..m * n).step_by(5) {
            st[q] = -3.0;
        }
        for q in (1..m * n).step_by(11) {
            st[q] = f32::INFINITY;
        }
        for q in (2..m * n).step_by(13) {
            st[q] = f32::NAN;
        }
        let mut mean = ens_mean(&st, m, n);
        mean[0] = f32::NAN;
        mean[1] = -1.0;
        let out = local_pm_mean(&st, m, nx, ny, &mean, 6, 30, 0.01);
        assert!(out.iter().all(|&v| v.is_finite() && v >= 0.0));
    }

    #[test]
    fn hand_worked_case() {
        // 4 x 1 grid, 2 members, one domain.
        //   member A = [0, 1, 2, 3], member B = [4, 0, 0, 0]
        //   mean     = [2, 0.5, 1, 1.5]  -> 1-based ranks [4, 1, 2, 3]
        //   pool sorted = [0, 0, 0, 0, 1, 2, 3, 4]
        //   R_ens = M R_mean = [8, 2, 4, 6] -> values [4, 0, 0, 2]
        let st = [0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0];
        let mean = [2.0, 0.5, 1.0, 1.5];
        assert_eq!(local_pm_mean(&st, 2, 4, 1, &mean, 6, 30, 0.01), vec![4.0, 0.0, 0.0, 2.0]);
    }

    #[test]
    fn clark_eq1_worked_example() {
        // Clark (2017) after eq. (1): M = 10, N = 3125, s = 1.05,
        // R_mean = 2000 gives R_ens = 20 560, against 20 000 for the linear
        // rank.
        assert_eq!(member_rank(2000, 3125, 10, 1.05), 20_560);
        assert_eq!(member_rank(2000, 3125, 10, 1.0), 20_000);
        // Ends: the highest mean gets the highest pooled value.
        assert_eq!(member_rank(3125, 3125, 10, 1.05), 31_250);
        assert_eq!(member_rank(3125, 3125, 10, 1.0), 31_250);
    }

    #[test]
    fn far_away_rain_does_not_move_here() {
        // Clark (2017) section 2b: the localized mean uses only the points
        // near each point. A storm far west (beyond the halo) must not
        // change the values in the east; under one domain-wide PM it does.
        let (nx, ny, m, p, h) = (240, 24, 2, 6, 30);
        let n = nx * ny;
        let mut st = vec![0.0f32; m * n];
        for j in 6..18 {
            for i in 180..200 {
                st[j * nx + i] = 5.0 + (i - 180) as f32 * 0.1;
                st[n + j * nx + i + 2] = 4.0 + (j as f32) * 0.1;
            }
        }
        let calm = st.clone();
        for j in 10..13 {
            for i in 10..13 {
                st[j * nx + i] = 80.0;
            }
        }
        let east = |v: &[f32]| v.iter().enumerate().filter(|(q, _)| q % nx >= 150).map(|(_, &x)| x).collect::<Vec<f32>>();
        let (mc, ms) = (ens_mean(&calm, m, n), ens_mean(&st, m, n));
        let a = local_pm_mean(&calm, m, nx, ny, &mc, p, h, 0.01);
        let b = local_pm_mean(&st, m, nx, ny, &ms, p, h, 0.01);
        assert_eq!(east(&a), east(&b), "LPM: the western storm changed the east");
        let ga = local_pm_mean(&calm, m, nx, ny, &mc, 10_000, 0, 0.01);
        let gb = local_pm_mean(&st, m, nx, ny, &ms, 10_000, 0, 0.01);
        assert_ne!(east(&ga), east(&gb), "domain-wide PM should feel the western storm");
        // And the storm's own amount stays where it fell under LPM.
        let west_max = b.iter().enumerate().filter(|(q, _)| q % nx < 40).map(|(_, &x)| x).fold(0.0f32, f32::max);
        assert_eq!(west_max, 80.0);
    }

    /// Timing at NCEP grid 227 size (1473 x 1025, 10 members) with the
    /// caller's settings. Run: cargo test --release -p rw-href lpmm_timing --
    /// --ignored --nocapture
    #[test]
    #[ignore]
    fn lpmm_timing_grid227() {
        let (nx, ny, m) = (1473usize, 1025usize, 10usize);
        let n = nx * ny;
        // Wet everywhere: every patch is matched (the slowest case).
        let st = members(m, n, 71).iter().map(|&x| x + 0.05).collect::<Vec<f32>>();
        let mean = ens_mean(&st, m, n);
        let t = std::time::Instant::now();
        let out = local_pm_mean(&st, m, nx, ny, &mean, 6, 30, 0.01);
        let wet = t.elapsed().as_secs_f64();
        // Rain over a quarter of the grid, the rest dry.
        let part: Vec<f32> = st.iter().enumerate().map(|(q, &x)| if (q % n) % nx < nx / 4 { x } else { 0.0 }).collect();
        let pmean = ens_mean(&part, m, n);
        let t = std::time::Instant::now();
        let out2 = local_pm_mean(&part, m, nx, ny, &pmean, 6, 30, 0.01);
        let quarter = t.elapsed().as_secs_f64();
        println!(
            "lpmm timing 1473x1025x10 patch 6 halo 30, {} threads: all wet {wet:.3} s, quarter wet {quarter:.3} s",
            rayon::current_num_threads()
        );
        assert_eq!(out.len(), n);
        assert_eq!(out2.len(), n);
    }
}
