//! Any 3-D wrfout field on a height above ground, a pressure level or a model
//! level the user names, as a 2-D plane the generic `var:` product draws.
//!
//! THE BREAKAGE THIS PREVENTS: the renderer had vertical velocity at 1 km and
//! 3 km above ground only (two fixed rows in `wrf_vertical_velocity.rs`); a
//! comparison that needed it at 1.5 km, or reflectivity at 700 hPa, or a
//! field on one model level, could not be drawn.
//!
//! The spelling is the generic product with a level after `@`:
//!
//! | product | meaning |
//! |---|---|
//! | `var:W@1500m` | vertical velocity 1500 m above ground (`@1.5km` is the same) |
//! | `var:REFL_10CM@700hPa` | reflectivity on the 700 hPa surface |
//! | `var:QVAPOR@k1` | water vapour on the lowest model level (k1 is the lowest) |
//!
//! NAME is any wrfout variable on the model's 3-D grid (staggered ones are
//! averaged onto the mass points: `W`, `U`, `V`, `PH`), or one of the derived
//! volumes `temperature` (K), `theta` (K), `pressure` (hPa) and `height`
//! (m above sea level).  Heights and pressures are interpolated linearly
//! between the two model levels around them (in the logarithm of pressure for
//! a pressure level); a point the level does not cross (below the ground,
//! above the model top) is left empty.  The plane is stored under the name as
//! written (`W@1500m`) and drawn by the generic lane, so `--range` and
//! `--ladder` name it as `var:W@1500m`.
//!
//! Only planes a render asks for are computed: a whole-plan import (no
//! product list) computes none, so every existing import is unchanged.

use wrf_core::WrfFile;

/// One plane, ready for the store.
pub(crate) struct LevelPlane {
    pub name: String,
    pub units: String,
    pub values: Vec<f32>,
}

/// The level a plane is cut on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Level {
    /// Metres above the ground.
    HeightAgl(f64),
    /// Pascals.
    Pressure(f64),
    /// Model mass level, 0 = lowest.
    ModelLevel(usize),
}

/// `NAME@LEVEL` split and read; `None` for a name without `@` (an ordinary
/// stored plane).
pub fn parse(name: &str) -> Option<Result<(String, Level), String>> {
    let (variable, spec) = name.split_once('@')?;
    Some(parse_parts(variable, spec).map_err(|err| format!("var:{name}: {err}")))
}

fn parse_parts(variable: &str, spec: &str) -> Result<(String, Level), String> {
    let variable = variable.trim();
    if variable.is_empty() || !variable.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err("the field before '@' must be a wrfout variable name".into());
    }
    let spec = spec.trim();
    let lower = spec.to_ascii_lowercase();
    let number = |text: &str| -> Result<f64, String> {
        text.trim()
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
            .ok_or_else(|| format!("{spec:?} is not a level: give 1500m, 1.5km, 700hPa or k1"))
    };
    let level = if let Some(rest) = lower.strip_prefix('k') {
        let index: usize = rest
            .parse()
            .ok()
            .filter(|index| *index >= 1)
            .ok_or_else(|| format!("{spec:?}: a model level is k1 (the lowest) or above"))?;
        Level::ModelLevel(index - 1)
    } else if let Some(value) = lower.strip_suffix("hpa") {
        let hpa = number(value)?;
        if !(1.0..=1100.0).contains(&hpa) {
            return Err(format!("{spec:?}: a pressure level is 1 to 1100 hPa"));
        }
        Level::Pressure(hpa * 100.0)
    } else if let Some(value) = lower.strip_suffix("km") {
        Level::HeightAgl(number(value)? * 1000.0)
    } else if let Some(value) = lower.strip_suffix('m') {
        Level::HeightAgl(number(value)?)
    } else {
        return Err(format!("{spec:?} is not a level: give 1500m, 1.5km, 700hPa or k1"));
    };
    if let Level::HeightAgl(metres) = level {
        if !(0.0..=40_000.0).contains(&metres) {
            return Err(format!("{spec:?}: a height above ground is 0 to 40 km"));
        }
    }
    Ok((variable.to_string(), level))
}

/// The units a plane of `variable` is stored in.
///
/// A WRF `QN...` field (QNWFA, QNIFA, QNCLOUD, QNRAIN, QNICE ...) is a
/// number per kilogram, not a mass mixing ratio, so it is `kg-1`, as the
/// section route has it (`section::units_and_scale`).  Labelled `kg kg-1`
/// it was drawn as `g kg-1` and scaled by 1000, so the bar spoke a unit the
/// field does not have and a `--range` or `--ladder` in the field's own
/// unit drew one flat colour.
fn units_for(variable: &str) -> &'static str {
    match variable {
        "W" | "U" | "V" => "m s-1",
        "REFL_10CM" | "DBZ" => "dBZ",
        "temperature" | "theta" => "K",
        "pressure" => "hPa",
        "height" | "PH" | "PHB" => "m",
        name if name.starts_with("QN") => "kg-1",
        name if name.starts_with('Q') => "kg kg-1",
        _ => "",
    }
}

/// `variable` on the mass points, `[nz, ny, nx]`.
fn mass_volume(file: &WrfFile, variable: &str, t: usize) -> Result<Vec<f64>, String> {
    let (nx, ny, nz) = (file.nx, file.ny, file.nz);
    let derived = match variable {
        "W" => Some(file.w_destag(t)),
        "U" => Some(file.u_destag(t)),
        "V" => Some(file.v_destag(t)),
        "temperature" => Some(file.temperature(t)),
        "theta" => Some(file.full_theta(t)),
        "height" => Some(file.height_msl(t)),
        "pressure" => {
            return file
                .full_pressure(t)
                .map(|p| p.iter().map(|value| value / 100.0).collect())
                .map_err(|err| format!("pressure: {err}"));
        }
        _ => None,
    };
    if let Some(result) = derived {
        return result.map(|values| values.to_vec()).map_err(|err| format!("{variable}: {err}"));
    }
    if !file.has_var(variable) {
        return Err(format!("the file has no variable {variable:?}"));
    }
    let dims = file.var_shape_no_time(variable).map_err(|err| format!("{variable}: {err}"))?;
    let raw = file.read_var(variable, t).map_err(|err| format!("{variable}: {err}"))?;
    let cells = nx * ny;
    let mut out = vec![0.0; nz * cells];
    match dims.as_slice() {
        [z, y, x] if (*z, *y, *x) == (nz, ny, nx) => return Ok(raw),
        [z, y, x] if (*z, *y, *x) == (nz + 1, ny, nx) => {
            for k in 0..nz {
                for c in 0..cells {
                    out[k * cells + c] = 0.5 * (raw[k * cells + c] + raw[(k + 1) * cells + c]);
                }
            }
        }
        [z, y, x] if (*z, *y, *x) == (nz, ny, nx + 1) => {
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let row = (k * ny + j) * (nx + 1);
                        out[k * cells + j * nx + i] = 0.5 * (raw[row + i] + raw[row + i + 1]);
                    }
                }
            }
        }
        [z, y, x] if (*z, *y, *x) == (nz, ny + 1, nx) => {
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let lower = (k * (ny + 1) + j) * nx + i;
                        out[k * cells + j * nx + i] = 0.5 * (raw[lower] + raw[lower + nx]);
                    }
                }
            }
        }
        other => {
            return Err(format!(
                "{variable} has shape {other:?}, not a 3-D field on the model grid ({nz} x {ny} x {nx})"
            ))
        }
    }
    Ok(out)
}

fn usable(value: f64) -> bool {
    value.is_finite() && value.abs() < 1.0e30
}

/// Each column of `field` where its `coordinate` crosses `target`, linear in
/// the coordinate; empty (NaN) where the column does not cross it.
fn cut(field: &[f64], coordinate: &[f64], cells: usize, nz: usize, target: f64) -> Vec<f32> {
    let mut out = vec![f32::NAN; cells];
    for (cell, value) in out.iter_mut().enumerate() {
        for k in 0..nz {
            let i = k * cells + cell;
            if coordinate[i] == target && usable(field[i]) {
                *value = field[i] as f32;
                break;
            }
            if k + 1 == nz {
                break;
            }
            let (c0, c1) = (coordinate[i], coordinate[i + cells]);
            let (f0, f1) = (field[i], field[i + cells]);
            if !(usable(c0) && usable(c1) && usable(f0) && usable(f1)) || c0 == c1 {
                continue;
            }
            if (c0 - target) * (c1 - target) < 0.0 {
                let fraction = (target - c0) / (c1 - c0);
                *value = (f0 + fraction * (f1 - f0)) as f32;
                break;
            }
        }
    }
    out
}

/// The planes `names` ask for (those spelled `NAME@LEVEL`), and a note for
/// each one that cannot be cut.
pub(crate) fn planes(file: &WrfFile, t: usize, names: &[String]) -> (Vec<LevelPlane>, Vec<String>) {
    let (mut planes, mut notes) = (Vec::new(), Vec::new());
    let cells = file.nx * file.ny;
    let nz = file.nz;
    for name in names {
        let Some(parsed) = parse(name) else { continue };
        let result = parsed.and_then(|(variable, level)| {
            let field = mass_volume(file, &variable, t)?;
            if field.len() != nz * cells {
                return Err(format!("{variable}: {} values, expected {}", field.len(), nz * cells));
            }
            let values = match level {
                Level::ModelLevel(k) if k < nz => field[k * cells..(k + 1) * cells].iter().map(|v| *v as f32).collect(),
                Level::ModelLevel(k) => return Err(format!("k{} is above the model's {nz} levels", k + 1)),
                Level::HeightAgl(metres) => {
                    let height = file.height_agl(t).map_err(|err| format!("height above ground: {err}"))?;
                    cut(&field, &height, cells, nz, metres)
                }
                Level::Pressure(pascals) => {
                    let pressure = file.full_pressure(t).map_err(|err| format!("pressure: {err}"))?;
                    let log_p: Vec<f64> = pressure.iter().map(|p| if *p > 0.0 { p.ln() } else { f64::NAN }).collect();
                    cut(&field, &log_p, cells, nz, pascals.ln())
                }
            };
            Ok(LevelPlane { name: name.clone(), units: units_for(&variable).to_string(), values })
        });
        match result {
            Ok(plane) => planes.push(plane),
            Err(err) => notes.push(format!("var:{name} unavailable: {err}")),
        }
    }
    (planes, notes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_level_spelling_reads_and_a_bad_one_says_how() {
        assert_eq!(parse("W@1500m").unwrap().unwrap(), ("W".into(), Level::HeightAgl(1500.0)));
        assert_eq!(parse("W@1.5km").unwrap().unwrap(), ("W".into(), Level::HeightAgl(1500.0)));
        assert_eq!(parse("REFL_10CM@700hPa").unwrap().unwrap(), ("REFL_10CM".into(), Level::Pressure(70000.0)));
        assert_eq!(parse("QVAPOR@k1").unwrap().unwrap(), ("QVAPOR".into(), Level::ModelLevel(0)));
        assert!(parse("wrf_t2").is_none(), "an ordinary stored plane is not a level plane");
        for bad in ["W@", "W@1500", "W@k0", "W@2000hPa", "W@-5m", "@1500m", "W X@1500m"] {
            let err = parse(bad).unwrap().unwrap_err();
            assert!(err.contains(bad), "{bad}: {err}");
        }
    }

    #[test]
    fn a_number_concentration_is_per_kilogram_and_never_drawn_in_grams() {
        use rustwx_products::viewer::{generic_style_for_store_variable, grams_per_kilogram};
        for name in ["QNWFA", "QNIFA", "QNCLOUD", "QNRAIN", "QNICE"] {
            assert_eq!(units_for(name), "kg-1", "{name}");
            assert_eq!(grams_per_kilogram(units_for(name)), None, "{name}");
        }
        // The 3 km case's QNWFA at k1 runs about 8e11 to 2.3e12 per kg: the
        // bar states that unit on a decade, with no thousand-fold into grams.
        let style = generic_style_for_store_variable("QNWFA@k1", units_for("QNWFA"), Some((8.0e11, 2.3e12)));
        assert!(!style.display_units.contains("g kg-1"), "{}", style.display_units);
        assert!(style.display_units.ends_with("kg-1"), "{}", style.display_units);
        // A mass mixing ratio is still drawn in grams per kilogram.
        assert_eq!(units_for("QVAPOR"), "kg kg-1");
        assert_eq!(grams_per_kilogram(units_for("QCLOUD")), Some((1000.0, "g kg-1")));
    }

    #[test]
    fn a_cut_interpolates_between_levels_and_leaves_uncrossed_columns_empty() {
        // Two columns, three levels.  Column 0 rises 500, 1000, 2000 m with
        // w 1, 2, 4; column 1 starts above the target.
        let field = [1.0, 10.0, 2.0, 20.0, 4.0, 40.0];
        let height = [500.0, 1600.0, 1000.0, 1800.0, 2000.0, 2500.0];
        let out = cut(&field, &height, 2, 3, 1500.0);
        assert_eq!(out[0], 3.0);
        assert!(out[1].is_nan());
        assert_eq!(cut(&field, &height, 2, 3, 1000.0)[0], 2.0, "an exact hit keeps its value");
        // Pressure falls with height: the same walk works on a falling coordinate.
        let log_p = [85000f64.ln(), 85000f64.ln(), 70000f64.ln(), 70000f64.ln(), 50000f64.ln(), 50000f64.ln()];
        let at_700 = cut(&field, &log_p, 2, 3, 70000f64.ln());
        assert_eq!((at_700[0], at_700[1]), (2.0, 20.0));
    }
}
