//! Precipitation buckets: a run with `bucket_mm` set (WRF's namelist, `phys/module_diag_misc.F`) empties RAINC and
//! RAINNC by that amount each time they pass it and counts the emptyings in I_RAINC and I_RAINNC. The rain that fell
//! is amount + counter x BUCKET_MM. Every reader of a run total takes it from here.
//!
//! WHAT BREAKAGE THIS PREVENTS: the readers summed RAINC + RAINNC alone, so where a run had emptied a bucket the maps,
//! the point tables and the ensemble products lost that rain, the heaviest first.
use wrf_core::WrfFile;

/// Each amount a run may empty, and the counter beside it.
pub const COUNTERS: [(&str, &str); 2] = [("RAINC", "I_RAINC"), ("RAINNC", "I_RAINNC")];

/// The counter of `amount`, or `None` for an amount no run empties (RAINSH, SNOWNC, ...).
#[must_use]
pub fn counter_of(amount: &str) -> Option<&'static str> {
    COUNTERS.iter().find(|(name, _)| *name == amount).map(|(_, counter)| *counter)
}

/// Add what was emptied from `amount` (mm) back to it. A file whose counters are all zero is left as it is, whatever
/// its BUCKET_MM; one that has emptied a bucket and does not say its size is an error, never a smaller total.
pub fn refill(name: &str, amount: &mut [f64], counts: &[f64], bucket_mm: Option<f64>) -> Result<(), String> {
    if counts.len() != amount.len() {
        return Err(format!("the bucket counter of {name} has {} cells and {name} has {}", counts.len(), amount.len()));
    }
    if counts.iter().all(|n| *n == 0.0) {
        return Ok(());
    }
    let size = bucket_mm.filter(|mm| mm.is_finite() && *mm > 0.0).ok_or_else(|| {
        format!("{name} was emptied into its bucket counter and the file has no positive BUCKET_MM, so its total cannot be rebuilt")
    })?;
    for (value, n) in amount.iter_mut().zip(counts) {
        *value += n * size;
    }
    Ok(())
}

/// [`refill`] with the counter and BUCKET_MM of an open history: unchanged when the file has no counter for `name`.
pub fn refill_from(file: &WrfFile, name: &str, timeidx: usize, amount: &mut [f64]) -> Result<(), String> {
    let Some(counter) = counter_of(name).filter(|counter| file.has_var(counter)) else {
        return Ok(());
    };
    let counts = file.read_var(counter, timeidx).map_err(|e| format!("{counter}: {e}"))?;
    refill(name, amount, &counts, file.global_attr_f64("BUCKET_MM").ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emptied_buckets_are_added_back() {
        let mut rain = vec![3.0, 0.5, f64::NAN];
        refill("RAINNC", &mut rain, &[5.0, 0.0, 1.0], Some(10.0)).unwrap();
        assert_eq!(&rain[..2], &[53.0, 0.5]);
        assert!(rain[2].is_nan());
    }

    #[test]
    fn a_run_that_emptied_nothing_is_unchanged_whatever_its_attribute() {
        for size in [None, Some(-1.0), Some(10.0)] {
            let mut rain = vec![99.0, 0.0];
            refill("RAINC", &mut rain, &[0.0, 0.0], size).unwrap();
            assert_eq!(rain, [99.0, 0.0]);
        }
    }

    #[test]
    fn an_emptied_bucket_of_unknown_size_is_refused() {
        for size in [None, Some(-1.0), Some(0.0), Some(f64::NAN)] {
            assert!(refill("RAINNC", &mut [1.0], &[2.0], size).unwrap_err().contains("BUCKET_MM"));
        }
        assert!(refill("RAINNC", &mut [1.0], &[2.0, 0.0], Some(10.0)).is_err());
    }

    #[test]
    fn only_the_amounts_a_run_empties_have_a_counter() {
        assert_eq!(counter_of("RAINC"), Some("I_RAINC"));
        assert_eq!(counter_of("RAINNC"), Some("I_RAINNC"));
        assert_eq!(counter_of("RAINSH"), None);
        assert_eq!(counter_of("SNOWNC"), None);
    }
}
