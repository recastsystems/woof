//! Probability-matched mean (NCEP pmatch_mean.f), across all cores.  It is a
//! rank sort; the means, spreads and probabilities run on the card.

use rayon::prelude::*;

fn sort_f32(v: &mut [f32]) {
    v.par_sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
}

/// PMM of an [m][n] host stack over the points every member covers (others
/// NaN).  `zero_neg`: reflectivity-type fields count negatives as 0;
/// `precip`: where the ensemble mean is 0 the PMM is 0 (APCP).
pub fn pmm(stack: &[f32], m: usize, n: usize, mean: &[f32], zero_neg: bool, precip: bool) -> Vec<f32> {
    let clean = |x: f32| if zero_neg && x < 0.0 { 0.0 } else { x };
    let valid: Vec<usize> = (0..n)
        .into_par_iter()
        .filter(|&p| (0..m).all(|k| stack[k * n + p].is_finite()) && mean[p].is_finite())
        .collect();
    let mut out = vec![f32::NAN; n];
    if valid.is_empty() || m == 0 {
        return out;
    }
    let mut pooled: Vec<f32> = valid.par_iter().flat_map_iter(|&p| (0..m).map(move |k| clean(stack[k * n + p]))).collect();
    sort_f32(&mut pooled);
    let mut order: Vec<(f32, usize)> = valid.par_iter().map(|&p| (mean[p], p)).collect();
    order.par_sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let vals: Vec<(usize, f32)> = order
        .par_iter()
        .enumerate()
        .map(|(r, &(mu, p))| {
            if precip && mu == 0.0 {
                return (p, 0.0);
            }
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for k in 0..m {
                let x = clean(stack[k * n + p]);
                lo = lo.min(x);
                hi = hi.max(x);
            }
            (p, pooled[r * m].clamp(lo, hi))
        })
        .collect();
    for (p, v) in vals {
        out[p] = v;
    }
    out
}
