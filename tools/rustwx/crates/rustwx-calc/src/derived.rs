use rayon::prelude::*;
use rustwx_core::GridShape;

use crate::ecape::{EcapeVolumeInputs, SurfaceInputs, validate_len, validate_len_or_absent};
use crate::error::CalcError;
use crate::severe::{
    CapeCinOutputs, WindGridInputs, compute_cape_cin, compute_ehi, compute_shear, compute_srh,
    compute_srh_hemispheric,
};

#[derive(Debug, Clone, Copy)]
pub struct TemperatureAdvectionInputs<'a> {
    pub grid: GridShape,
    pub temperature_2d: &'a [f64],
    pub u_2d_ms: &'a [f64],
    pub v_2d_ms: &'a [f64],
    pub dx_m: f64,
    pub dy_m: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceThermoOutputs {
    pub dewpoint_2m_c: Vec<f64>,
    pub relative_humidity_2m_pct: Vec<f64>,
    pub theta_e_2m_k: Vec<f64>,
    pub wetbulb_2m_c: Vec<f64>,
    pub dewpoint_depression_2m_c: Vec<f64>,
    pub vpd_2m_hpa: Vec<f64>,
    pub fire_weather_composite: Vec<f64>,
    pub apparent_temperature_2m_c: Vec<f64>,
    pub heat_index_2m_c: Vec<f64>,
    pub wind_chill_2m_c: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EhiLayerOutputs {
    pub ehi_01km: Vec<f64>,
    pub ehi_03km: Vec<f64>,
}

pub fn compute_2m_dewpoint(
    grid: GridShape,
    surface: SurfaceInputs<'_>,
) -> Result<Vec<f64>, CalcError> {
    Ok(compute_surface_thermo(grid, surface)?.dewpoint_2m_c)
}

pub fn compute_2m_relative_humidity(
    grid: GridShape,
    surface: SurfaceInputs<'_>,
) -> Result<Vec<f64>, CalcError> {
    Ok(compute_surface_thermo(grid, surface)?.relative_humidity_2m_pct)
}

pub fn compute_2m_theta_e(
    grid: GridShape,
    surface: SurfaceInputs<'_>,
) -> Result<Vec<f64>, CalcError> {
    Ok(compute_surface_thermo(grid, surface)?.theta_e_2m_k)
}

pub fn compute_dewpoint_from_pressure_and_mixing_ratio(
    pressure_hpa: &[f64],
    mixing_ratio_kgkg: &[f64],
) -> Result<Vec<f64>, CalcError> {
    let n = pressure_hpa.len();
    validate_len("mixing_ratio_kgkg", mixing_ratio_kgkg.len(), n)?;

    Ok(pressure_hpa
        .iter()
        .zip(mixing_ratio_kgkg.iter())
        .map(|(&pressure_hpa, &mixing_ratio_kgkg)| {
            dewpoint_from_mixing_ratio(pressure_hpa, mixing_ratio_kgkg)
        })
        .collect())
}

pub fn compute_relative_humidity_from_pressure_temperature_and_mixing_ratio(
    pressure_hpa: &[f64],
    temperature_c: &[f64],
    mixing_ratio_kgkg: &[f64],
) -> Result<Vec<f64>, CalcError> {
    let n = pressure_hpa.len();
    validate_len("temperature_c", temperature_c.len(), n)?;
    let dewpoint_c =
        compute_dewpoint_from_pressure_and_mixing_ratio(pressure_hpa, mixing_ratio_kgkg)?;

    Ok(temperature_c
        .iter()
        .zip(dewpoint_c.iter())
        .map(|(&temperature_c, &dewpoint_c)| {
            metrust::calc::thermo::relative_humidity_from_dewpoint(temperature_c, dewpoint_c)
        })
        .collect())
}

/// VPD in hPa, using the same dewpoint and saturation calculation as
/// `compute_surface_thermo`, without requiring wind or other surface indices.
pub fn compute_vpd_from_pressure_temperature_and_mixing_ratio(
    pressure_hpa: &[f64],
    temperature_c: &[f64],
    mixing_ratio_kgkg: &[f64],
) -> Result<Vec<f64>, CalcError> {
    let n = pressure_hpa.len();
    validate_len("temperature_c", temperature_c.len(), n)?;
    validate_len("mixing_ratio_kgkg", mixing_ratio_kgkg.len(), n)?;
    Ok((0..n)
        .into_par_iter()
        .map(|i| {
            // f64::max would otherwise turn a missing input into zero deficit.
            if !pressure_hpa[i].is_finite()
                || !temperature_c[i].is_finite()
                || !mixing_ratio_kgkg[i].is_finite()
            {
                return f64::NAN;
            }
            vapor_pressure_deficit_hpa(
                temperature_c[i],
                dewpoint_from_mixing_ratio(pressure_hpa[i], mixing_ratio_kgkg[i]),
            )
        })
        .collect())
}

pub fn compute_theta_e_from_pressure_temperature_and_mixing_ratio(
    pressure_hpa: &[f64],
    temperature_c: &[f64],
    mixing_ratio_kgkg: &[f64],
) -> Result<Vec<f64>, CalcError> {
    let n = pressure_hpa.len();
    validate_len("temperature_c", temperature_c.len(), n)?;
    let dewpoint_c =
        compute_dewpoint_from_pressure_and_mixing_ratio(pressure_hpa, mixing_ratio_kgkg)?;

    Ok(pressure_hpa
        .iter()
        .zip(temperature_c.iter())
        .zip(dewpoint_c.iter())
        .map(|((&pressure_hpa, &temperature_c), &dewpoint_c)| {
            metrust::calc::thermo::equivalent_potential_temperature(
                pressure_hpa,
                temperature_c,
                dewpoint_c,
            )
        })
        .collect())
}

pub fn compute_2m_heat_index(
    grid: GridShape,
    surface: SurfaceInputs<'_>,
) -> Result<Vec<f64>, CalcError> {
    Ok(compute_surface_thermo(grid, surface)?.heat_index_2m_c)
}

pub fn compute_2m_wind_chill(
    grid: GridShape,
    surface: SurfaceInputs<'_>,
) -> Result<Vec<f64>, CalcError> {
    Ok(compute_surface_thermo(grid, surface)?.wind_chill_2m_c)
}

pub fn compute_2m_apparent_temperature(
    grid: GridShape,
    surface: SurfaceInputs<'_>,
) -> Result<Vec<f64>, CalcError> {
    Ok(compute_surface_thermo(grid, surface)?.apparent_temperature_2m_c)
}

pub fn compute_temperature_advection(
    inputs: TemperatureAdvectionInputs<'_>,
) -> Result<Vec<f64>, CalcError> {
    validate_temperature_advection_inputs(inputs)?;
    Ok(metrust::calc::kinematics::temperature_advection(
        inputs.temperature_2d,
        inputs.u_2d_ms,
        inputs.v_2d_ms,
        inputs.grid.nx,
        inputs.grid.ny,
        inputs.dx_m,
        inputs.dy_m,
    ))
}

pub fn compute_temperature_advection_700mb(
    inputs: TemperatureAdvectionInputs<'_>,
) -> Result<Vec<f64>, CalcError> {
    compute_temperature_advection(inputs)
}

pub fn compute_temperature_advection_850mb(
    inputs: TemperatureAdvectionInputs<'_>,
) -> Result<Vec<f64>, CalcError> {
    compute_temperature_advection(inputs)
}

pub fn compute_lifted_index(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
    surface: SurfaceInputs<'_>,
) -> Result<Vec<f64>, CalcError> {
    validate_volume_inputs(grid, volume)?;
    validate_surface_inputs(grid, surface)?;

    let nxy = grid.len();
    Ok((0..nxy)
        .into_par_iter()
        .map(|ij| {
            let p_prof =
                column_with_surface_hpa(volume.pressure_pa, surface.psfc_pa, nxy, volume.nz, ij);
            if !profile_contains_pressure(&p_prof, 500.0) {
                return f64::NAN;
            }
            let mut t_prof = Vec::with_capacity(volume.nz + 1);
            let mut td_prof = Vec::with_capacity(volume.nz + 1);
            t_prof.push(surface.t2_k[ij] - 273.15);
            td_prof.push(dewpoint_from_mixing_ratio(
                surface.psfc_pa[ij] / 100.0,
                surface.q2_kgkg[ij],
            ));
            for k in 0..volume.nz {
                let idx = k * nxy + ij;
                let p_hpa = pressure_hpa_at(volume, nxy, k, ij);
                t_prof.push(volume.temperature_c[idx]);
                td_prof.push(dewpoint_from_mixing_ratio(p_hpa, volume.qvapor_kgkg[idx]));
            }

            metrust::calc::thermo::lifted_index(&p_prof, &t_prof, &td_prof)
        })
        .collect())
}

pub fn compute_dcape(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
    surface: SurfaceInputs<'_>,
) -> Result<Vec<f64>, CalcError> {
    validate_volume_inputs(grid, volume)?;
    validate_surface_inputs(grid, surface)?;

    // A missing mixing ratio is a missing dewpoint: `dewpoint_from_mixing_ratio` clamps NaN to zero and would read the
    // level as bone-dry air, the lowest theta-e of the column, where the downdraft would then start.
    let dewpoint = |p_hpa: f64, q: f64| {
        if q.is_finite() {
            dewpoint_from_mixing_ratio(p_hpa, q)
        } else {
            f64::NAN
        }
    };
    let nxy = grid.len();
    Ok((0..nxy)
        .into_par_iter()
        .map(|ij| {
            let mut p_prof = Vec::with_capacity(volume.nz + 1);
            let mut t_prof = Vec::with_capacity(volume.nz + 1);
            let mut td_prof = Vec::with_capacity(volume.nz + 1);
            p_prof.push(surface.psfc_pa[ij] / 100.0);
            t_prof.push(surface.t2_k[ij] - 273.15);
            td_prof.push(dewpoint(surface.psfc_pa[ij] / 100.0, surface.q2_kgkg[ij]));
            for k in 0..volume.nz {
                let idx = k * nxy + ij;
                let p_hpa = pressure_hpa_at(volume, nxy, k, ij);
                let t_c = volume.temperature_c[idx];
                let td_c = dewpoint(p_hpa, volume.qvapor_kgkg[idx]);
                // An isobaric volume interpolated from model levels (the wrfout import) has no value below the
                // ground or above the model top; the descent uses the levels the column has, as the parcel
                // columns do, instead of losing the whole column to one missing level.
                if p_hpa.is_finite() && t_c.is_finite() && td_c.is_finite() {
                    p_prof.push(p_hpa);
                    t_prof.push(t_c);
                    td_prof.push(td_c);
                }
            }

            if p_prof.len() < 3
                || p_prof.iter().any(|value| !value.is_finite())
                || t_prof.iter().any(|value| !value.is_finite())
                || td_prof.iter().any(|value| !value.is_finite())
            {
                return f64::NAN;
            }

            metrust::calc::thermo::downdraft_cape(&p_prof, &t_prof, &td_prof)
        })
        .collect())
}

pub fn compute_lapse_rate_700_500(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
) -> Result<Vec<f64>, CalcError> {
    validate_volume_inputs(grid, volume)?;
    let nxy = grid.len();
    Ok((0..nxy)
        .into_par_iter()
        .map(|ij| {
            let pressures_hpa = column_hpa(volume.pressure_pa, nxy, volume.nz, ij);
            let temperatures_c = column(volume.temperature_c, nxy, volume.nz, ij);
            let qvapor_kgkg = column(volume.qvapor_kgkg, nxy, volume.nz, ij);
            let heights_m = column(volume.height_agl_m, nxy, volume.nz, ij);

            let dewpoints_c = pressures_hpa
                .iter()
                .zip(qvapor_kgkg.iter())
                .map(|(pressure_hpa, mixing_ratio_kgkg)| {
                    dewpoint_from_mixing_ratio(*pressure_hpa, *mixing_ratio_kgkg)
                })
                .collect::<Vec<_>>();
            let virtual_temperatures_c = pressures_hpa
                .iter()
                .zip(temperatures_c.iter())
                .zip(dewpoints_c.iter())
                .map(|((pressure_hpa, temperature_c), dewpoint_c)| {
                    metrust::calc::thermo::virtual_temperature_from_dewpoint(
                        *temperature_c,
                        *dewpoint_c,
                        *pressure_hpa,
                    )
                })
                .collect::<Vec<_>>();

            let Some(tv700) = interp_at_pressure(&pressures_hpa, &virtual_temperatures_c, 700.0)
            else {
                return f64::NAN;
            };
            let Some(tv500) = interp_at_pressure(&pressures_hpa, &virtual_temperatures_c, 500.0)
            else {
                return f64::NAN;
            };
            let Some(z700) = interp_at_pressure(&pressures_hpa, &heights_m, 700.0) else {
                return f64::NAN;
            };
            let Some(z500) = interp_at_pressure(&pressures_hpa, &heights_m, 500.0) else {
                return f64::NAN;
            };

            let dz_km = (z500 - z700) / 1000.0;
            if dz_km > 0.0 {
                (tv700 - tv500) / dz_km
            } else {
                f64::NAN
            }
        })
        .collect())
}

pub fn compute_lapse_rate_0_3km(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
    surface: SurfaceInputs<'_>,
) -> Result<Vec<f64>, CalcError> {
    validate_volume_inputs(grid, volume)?;
    validate_surface_inputs(grid, surface)?;
    let nxy = grid.len();
    Ok((0..nxy)
        .into_par_iter()
        .map(|ij| {
            let mut heights_m = Vec::with_capacity(volume.nz + 1);
            let mut temperatures_c = Vec::with_capacity(volume.nz + 1);
            heights_m.push(0.0);
            temperatures_c.push(surface.t2_k[ij] - 273.15);
            for k in 0..volume.nz {
                let idx = k * nxy + ij;
                heights_m.push(volume.height_agl_m[idx]);
                temperatures_c.push(volume.temperature_c[idx]);
            }

            let Some(t_3km) = interp_at_height(&heights_m, &temperatures_c, 3000.0) else {
                return f64::NAN;
            };
            (temperatures_c[0] - t_3km) / 3.0
        })
        .collect())
}

pub fn compute_shear_01km(wind: WindGridInputs<'_>) -> Result<Vec<f64>, CalcError> {
    compute_shear(wind, 0.0, 1000.0)
}

pub fn compute_shear_06km(wind: WindGridInputs<'_>) -> Result<Vec<f64>, CalcError> {
    compute_shear(wind, 0.0, 6000.0)
}

pub fn compute_srh_01km(wind: WindGridInputs<'_>) -> Result<Vec<f64>, CalcError> {
    compute_srh(wind, 1000.0)
}

pub fn compute_srh_03km(wind: WindGridInputs<'_>) -> Result<Vec<f64>, CalcError> {
    compute_srh(wind, 3000.0)
}

pub fn compute_srh_01km_hemispheric(
    wind: WindGridInputs<'_>,
    lat_deg: &[f64],
) -> Result<Vec<f64>, CalcError> {
    compute_srh_hemispheric(wind, lat_deg, 1000.0)
}

pub fn compute_srh_03km_hemispheric(
    wind: WindGridInputs<'_>,
    lat_deg: &[f64],
) -> Result<Vec<f64>, CalcError> {
    compute_srh_hemispheric(wind, lat_deg, 3000.0)
}

pub fn compute_ehi_01km(
    grid: GridShape,
    cape_jkg: &[f64],
    srh_01km_m2s2: &[f64],
) -> Result<Vec<f64>, CalcError> {
    compute_ehi(grid, cape_jkg, srh_01km_m2s2)
}

pub fn compute_ehi_03km(
    grid: GridShape,
    cape_jkg: &[f64],
    srh_03km_m2s2: &[f64],
) -> Result<Vec<f64>, CalcError> {
    compute_ehi(grid, cape_jkg, srh_03km_m2s2)
}

pub fn compute_ehi_layers(
    grid: GridShape,
    cape_jkg: &[f64],
    srh_01km_m2s2: &[f64],
    srh_03km_m2s2: &[f64],
) -> Result<EhiLayerOutputs, CalcError> {
    Ok(EhiLayerOutputs {
        ehi_01km: compute_ehi_01km(grid, cape_jkg, srh_01km_m2s2)?,
        ehi_03km: compute_ehi_03km(grid, cape_jkg, srh_03km_m2s2)?,
    })
}

pub fn compute_sbcape_cin(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
    surface: SurfaceInputs<'_>,
    top_m: Option<f64>,
) -> Result<CapeCinOutputs, CalcError> {
    compute_cape_cin(grid, volume, surface, "sb", top_m)
}

pub fn compute_mlcape_cin(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
    surface: SurfaceInputs<'_>,
    top_m: Option<f64>,
) -> Result<CapeCinOutputs, CalcError> {
    compute_cape_cin(grid, volume, surface, "ml", top_m)
}

pub fn compute_mucape_cin(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
    surface: SurfaceInputs<'_>,
    top_m: Option<f64>,
) -> Result<CapeCinOutputs, CalcError> {
    compute_cape_cin(grid, volume, surface, "mu", top_m)
}

pub fn compute_sbcape(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
    surface: SurfaceInputs<'_>,
    top_m: Option<f64>,
) -> Result<Vec<f64>, CalcError> {
    Ok(compute_sbcape_cin(grid, volume, surface, top_m)?.cape_jkg)
}

pub fn compute_sbcin(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
    surface: SurfaceInputs<'_>,
    top_m: Option<f64>,
) -> Result<Vec<f64>, CalcError> {
    let out = compute_sbcape_cin(grid, volume, surface, top_m)?;
    Ok(crate::severe::cin_plane(&out.cin_jkg, &out.lfc_m))
}

pub fn compute_sblcl(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
    surface: SurfaceInputs<'_>,
    top_m: Option<f64>,
) -> Result<Vec<f64>, CalcError> {
    Ok(compute_sbcape_cin(grid, volume, surface, top_m)?.lcl_m)
}

pub fn compute_mlcape(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
    surface: SurfaceInputs<'_>,
    top_m: Option<f64>,
) -> Result<Vec<f64>, CalcError> {
    Ok(compute_mlcape_cin(grid, volume, surface, top_m)?.cape_jkg)
}

pub fn compute_mlcin(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
    surface: SurfaceInputs<'_>,
    top_m: Option<f64>,
) -> Result<Vec<f64>, CalcError> {
    let out = compute_mlcape_cin(grid, volume, surface, top_m)?;
    Ok(crate::severe::cin_plane(&out.cin_jkg, &out.lfc_m))
}

pub fn compute_mucape(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
    surface: SurfaceInputs<'_>,
    top_m: Option<f64>,
) -> Result<Vec<f64>, CalcError> {
    Ok(compute_mucape_cin(grid, volume, surface, top_m)?.cape_jkg)
}

pub fn compute_mucin(
    grid: GridShape,
    volume: EcapeVolumeInputs<'_>,
    surface: SurfaceInputs<'_>,
    top_m: Option<f64>,
) -> Result<Vec<f64>, CalcError> {
    let out = compute_mucape_cin(grid, volume, surface, top_m)?;
    Ok(crate::severe::cin_plane(&out.cin_jkg, &out.lfc_m))
}

fn validate_surface_inputs(grid: GridShape, surface: SurfaceInputs<'_>) -> Result<(), CalcError> {
    let n = grid.len();
    validate_len("psfc_pa", surface.psfc_pa.len(), n)?;
    validate_len("t2_k", surface.t2_k.len(), n)?;
    validate_len("q2_kgkg", surface.q2_kgkg.len(), n)?;
    validate_len("u10_ms", surface.u10_ms.len(), n)?;
    validate_len("v10_ms", surface.v10_ms.len(), n)?;
    Ok(())
}

/// Volume validation for the purely thermodynamic kernels in this module
/// (lifted index, DCAPE, lapse rates), none of which read the wind
/// members: winds may be absent (empty) so the store-ingest derived lane
/// can free them before these kernels run. Wrong-length non-empty winds
/// are still rejected.
fn validate_volume_inputs(grid: GridShape, volume: EcapeVolumeInputs<'_>) -> Result<(), CalcError> {
    let n3d = grid.len() * volume.nz;
    if pressure_is_levels(volume) {
        validate_len("pressure_levels_pa", volume.pressure_pa.len(), volume.nz)?;
    } else {
        validate_len("pressure_pa", volume.pressure_pa.len(), n3d)?;
    }
    validate_len("temperature_c", volume.temperature_c.len(), n3d)?;
    validate_len("qvapor_kgkg", volume.qvapor_kgkg.len(), n3d)?;
    validate_len("height_agl_m", volume.height_agl_m.len(), n3d)?;
    validate_len_or_absent("u_ms", volume.u_ms.len(), n3d)?;
    validate_len_or_absent("v_ms", volume.v_ms.len(), n3d)?;
    Ok(())
}

fn pressure_is_levels(volume: EcapeVolumeInputs<'_>) -> bool {
    volume.pressure_pa.len() == volume.nz
}

fn pressure_hpa_at(volume: EcapeVolumeInputs<'_>, nxy: usize, k: usize, ij: usize) -> f64 {
    if pressure_is_levels(volume) {
        volume.pressure_pa[k] / 100.0
    } else {
        volume.pressure_pa[k * nxy + ij] / 100.0
    }
}

fn validate_temperature_advection_inputs(
    inputs: TemperatureAdvectionInputs<'_>,
) -> Result<(), CalcError> {
    let n = inputs.grid.len();
    validate_len("temperature_2d", inputs.temperature_2d.len(), n)?;
    validate_len("u_2d_ms", inputs.u_2d_ms.len(), n)?;
    validate_len("v_2d_ms", inputs.v_2d_ms.len(), n)?;
    Ok(())
}

/// One grid point's surface-thermo bundle, computed in a single pass so the
/// shared intermediates (dewpoint, RH, wind speed, VPD) are evaluated once.
/// Per-point math is exactly the former serial loop's; only the iteration
/// is rayon-parallel now (each point is independent, results are identical).
#[derive(Debug, Clone, Copy)]
struct SurfaceThermoPoint {
    dewpoint_c: f64,
    relative_humidity_pct: f64,
    theta_e_k: f64,
    wetbulb_c: f64,
    dewpoint_depression_c: f64,
    vpd_hpa: f64,
    fire_weather: f64,
    heat_index_c: f64,
    wind_chill_c: f64,
    apparent_temperature_c: f64,
}

pub fn compute_surface_thermo(
    grid: GridShape,
    surface: SurfaceInputs<'_>,
) -> Result<SurfaceThermoOutputs, CalcError> {
    validate_surface_inputs(grid, surface)?;

    let points: Vec<SurfaceThermoPoint> = (0..grid.len())
        .into_par_iter()
        .map(|idx| {
            let pressure_hpa = surface.psfc_pa[idx] / 100.0;
            let temperature_c = surface.t2_k[idx] - 273.15;
            // Never above the 2 m temperature: over cold snow a model's 2 m vapour can stay the air's while its 2 m
            // temperature falls with the snow.
            let dewpoint_c = match dewpoint_from_mixing_ratio(pressure_hpa, surface.q2_kgkg[idx]) {
                dewpoint_c if dewpoint_c > temperature_c => temperature_c,
                dewpoint_c => dewpoint_c,
            };
            let relative_humidity_pct =
                metrust::calc::thermo::relative_humidity_from_dewpoint(temperature_c, dewpoint_c);
            let wind_speed_ms = (surface.u10_ms[idx] * surface.u10_ms[idx]
                + surface.v10_ms[idx] * surface.v10_ms[idx])
                .sqrt();
            let vpd_hpa = vapor_pressure_deficit_hpa(temperature_c, dewpoint_c);
            SurfaceThermoPoint {
                dewpoint_c,
                relative_humidity_pct,
                theta_e_k: metrust::calc::thermo::equivalent_potential_temperature(
                    pressure_hpa,
                    temperature_c,
                    dewpoint_c,
                ),
                wetbulb_c: metrust::calc::wet_bulb_temperature(
                    pressure_hpa,
                    temperature_c,
                    dewpoint_c,
                ),
                dewpoint_depression_c: temperature_c - dewpoint_c,
                vpd_hpa,
                fire_weather: fire_weather_composite_value(
                    temperature_c,
                    relative_humidity_pct,
                    wind_speed_ms,
                    vpd_hpa,
                ),
                heat_index_c: metrust::calc::atmo::heat_index(temperature_c, relative_humidity_pct),
                wind_chill_c: wind_chill(temperature_c, wind_speed_ms),
                apparent_temperature_c: metrust::calc::atmo::apparent_temperature(
                    temperature_c,
                    relative_humidity_pct,
                    wind_speed_ms,
                ),
            }
        })
        .collect();

    let unzip = |field: fn(&SurfaceThermoPoint) -> f64| -> Vec<f64> {
        points.par_iter().map(field).collect()
    };
    Ok(SurfaceThermoOutputs {
        dewpoint_2m_c: unzip(|p| p.dewpoint_c),
        relative_humidity_2m_pct: unzip(|p| p.relative_humidity_pct),
        theta_e_2m_k: unzip(|p| p.theta_e_k),
        wetbulb_2m_c: unzip(|p| p.wetbulb_c),
        dewpoint_depression_2m_c: unzip(|p| p.dewpoint_depression_c),
        vpd_2m_hpa: unzip(|p| p.vpd_hpa),
        fire_weather_composite: unzip(|p| p.fire_weather),
        heat_index_2m_c: unzip(|p| p.heat_index_c),
        wind_chill_2m_c: unzip(|p| p.wind_chill_c),
        apparent_temperature_2m_c: unzip(|p| p.apparent_temperature_c),
    })
}

fn dewpoint_from_mixing_ratio(pressure_hpa: f64, mixing_ratio_kgkg: f64) -> f64 {
    // f64::max takes its number over a missing value: the driest air there is, -142 C.
    if pressure_hpa.is_nan() || mixing_ratio_kgkg.is_nan() {
        return f64::NAN;
    }
    let q = mixing_ratio_kgkg.max(0.0);
    let vapor_pressure_hpa = (q * pressure_hpa / (0.622 + q)).max(1.0e-10);
    let ln_e = (vapor_pressure_hpa / 6.112).ln();
    (243.5 * ln_e) / (17.67 - ln_e)
}

fn vapor_pressure_deficit_hpa(temperature_c: f64, dewpoint_c: f64) -> f64 {
    if temperature_c.is_nan() || dewpoint_c.is_nan() {
        return f64::NAN;
    }
    let saturation_hpa = metrust::calc::thermo::saturation_vapor_pressure(temperature_c);
    let actual_hpa = metrust::calc::thermo::vapor_pressure(dewpoint_c);
    (saturation_hpa - actual_hpa).max(0.0)
}

fn fire_weather_composite_value(
    temperature_c: f64,
    relative_humidity_pct: f64,
    wind_speed_ms: f64,
    vpd_hpa: f64,
) -> f64 {
    const MPH_PER_MS: f64 = 2.236_936_292_054_4;

    // Blend Fosberg and capped HDW so the public-facing composite stays on
    // a stable 0-100 scale while still responding directly to VPD.
    let fosberg = metrust::calc::fosberg_fire_weather_index(
        temperature_c * 9.0 / 5.0 + 32.0,
        relative_humidity_pct,
        wind_speed_ms * MPH_PER_MS,
    );
    let hdw =
        metrust::calc::hot_dry_windy(temperature_c, relative_humidity_pct, wind_speed_ms, vpd_hpa)
            .clamp(0.0, 100.0);

    (0.5 * fosberg + 0.5 * hdw).clamp(0.0, 100.0)
}

fn column(values: &[f64], nxy: usize, nz: usize, ij: usize) -> Vec<f64> {
    (0..nz).map(|k| values[k * nxy + ij]).collect()
}

fn column_hpa(values_pa: &[f64], nxy: usize, nz: usize, ij: usize) -> Vec<f64> {
    if values_pa.len() == nz {
        values_pa.iter().map(|value| value / 100.0).collect()
    } else {
        (0..nz).map(|k| values_pa[k * nxy + ij] / 100.0).collect()
    }
}

fn column_with_surface_hpa(
    values_pa: &[f64],
    surface_pa: &[f64],
    nxy: usize,
    nz: usize,
    ij: usize,
) -> Vec<f64> {
    let mut column = Vec::with_capacity(nz + 1);
    column.push(surface_pa[ij] / 100.0);
    if values_pa.len() == nz {
        column.extend(values_pa.iter().map(|value| value / 100.0));
    } else {
        column.extend((0..nz).map(|k| values_pa[k * nxy + ij] / 100.0));
    }
    column
}

fn profile_contains_pressure(pressures_hpa: &[f64], target_hpa: f64) -> bool {
    let Some((&surface_hpa, rest)) = pressures_hpa.split_first() else {
        return false;
    };
    let Some(&top_hpa) = rest.last().or(Some(&surface_hpa)) else {
        return false;
    };
    surface_hpa >= target_hpa && top_hpa <= target_hpa
}

fn interp_at_pressure(pressures_hpa: &[f64], values: &[f64], target_hpa: f64) -> Option<f64> {
    if pressures_hpa.len() != values.len() || pressures_hpa.is_empty() {
        return None;
    }
    for i in 0..pressures_hpa.len() - 1 {
        let p0 = pressures_hpa[i];
        let p1 = pressures_hpa[i + 1];
        if (p0 >= target_hpa && p1 <= target_hpa) || (p0 <= target_hpa && p1 >= target_hpa) {
            let frac = (target_hpa - p0) / (p1 - p0);
            return Some(values[i] + frac * (values[i + 1] - values[i]));
        }
    }
    None
}

fn interp_at_height(heights_m: &[f64], values: &[f64], target_m: f64) -> Option<f64> {
    if heights_m.len() != values.len() || heights_m.is_empty() {
        return None;
    }
    if target_m < heights_m[0] || target_m > *heights_m.last().unwrap() {
        return None;
    }
    for i in 0..heights_m.len() - 1 {
        let h0 = heights_m[i];
        let h1 = heights_m[i + 1];
        if h0 <= target_m && h1 >= target_m {
            let frac = if (h1 - h0).abs() < f64::EPSILON {
                0.0
            } else {
                (target_m - h0) / (h1 - h0)
            };
            return Some(values[i] + frac * (values[i + 1] - values[i]));
        }
    }
    None
}

/// The US National Weather Service wind chill, where it is defined: air at 50 F (10 C) or colder. In wind under 3 mph
/// it is the air temperature itself. The formula alone made calm air at -20 C read +0.7 C, and gave a chill to a warm
/// afternoon.
fn wind_chill(temperature_c: f64, wind_speed_ms: f64) -> f64 {
    if !(temperature_c <= 10.0) || !wind_speed_ms.is_finite() {
        return f64::NAN;
    }
    if wind_speed_ms <= 1.34 {
        return temperature_c;
    }
    metrust::calc::atmo::windchill(temperature_c, wind_speed_ms).min(temperature_c)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One warm-season column (surface 970 hPa, a dry layer aloft, veering wind) on 1000..500 hPa, every 50 hPa.
    /// Returns (pressure Pa per level, T C, q kg/kg, height AGL m, u, v) bottom first, and the surface.
    fn warm_column() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let p_hpa: [f64; 11] = [1000.0, 950.0, 900.0, 850.0, 800.0, 750.0, 700.0, 650.0, 600.0, 550.0, 500.0];
        let t_c: [f64; 11] = [30.0, 25.0, 21.0, 18.0, 14.0, 10.0, 7.0, 3.0, -1.0, -5.0, -10.0];
        let td_c: [f64; 11] = [21.0, 18.0, 14.0, 8.0, 0.0, -8.0, -15.0, -20.0, -25.0, -30.0, -35.0];
        let h_m: [f64; 11] = [-270.0, 170.0, 640.0, 1130.0, 1650.0, 2200.0, 2790.0, 3420.0, 4100.0, 4830.0, 5620.0];
        let u: [f64; 11] = [2.0, 5.0, 9.0, 12.0, 15.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0];
        let v: [f64; 11] = [6.0, 12.0, 15.0, 14.0, 12.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0];
        let q = p_hpa
            .iter()
            .zip(td_c)
            .map(|(p, td)| {
                let e = 6.112 * (17.67 * td / (td + 243.5)).exp();
                0.622 * e / (p - e)
            })
            .collect();
        (p_hpa.iter().map(|p| p * 100.0).collect(), t_c.to_vec(), q, h_m.to_vec(), u.to_vec(), v.to_vec())
    }

    /// The wrfout import leaves a level below the ground missing (NaN). DCAPE, 0-3 km helicity and 0-6 km shear of
    /// such a column used to be missing everywhere the ground stands above 1000 hPa, which blanked the DCAPE, EHI
    /// and SCP maps of a wrfout frame; they now equal the values of the same column without that level.
    #[test]
    fn a_level_below_the_ground_missing_leaves_the_column_its_dcape_helicity_and_shear() {
        let (p, t, q, h, u, v) = warm_column();
        let nz = p.len();
        let grid = GridShape::new(1, 1).unwrap();
        let shape = crate::ecape::VolumeShape { grid, nz };
        let (psfc, t2, q2, u10, v10) = ([97_000.0], [301.15], [0.0158], [2.0], [6.0]);
        let surface = SurfaceInputs { psfc_pa: &psfc, t2_k: &t2, q2_kgkg: &q2, u10_ms: &u10, v10_ms: &v10 };
        let missing = |values: &[f64]| {
            let mut values = values.to_vec();
            values[0] = f64::NAN;
            values
        };
        let (t_gap, q_gap, h_gap, u_gap, v_gap) = (missing(&t), missing(&q), missing(&h), missing(&u), missing(&v));
        #[allow(clippy::too_many_arguments)]
        fn volume<'a>(
            p: &'a [f64], t: &'a [f64], q: &'a [f64], h: &'a [f64], u: &'a [f64], v: &'a [f64], nz: usize,
        ) -> EcapeVolumeInputs<'a> {
            EcapeVolumeInputs { pressure_pa: p, temperature_c: t, qvapor_kgkg: q, height_agl_m: h, u_ms: u, v_ms: v, nz }
        }
        let with_gap = volume(&p, &t_gap, &q_gap, &h_gap, &u_gap, &v_gap, nz);
        let without = volume(&p[1..], &t[1..], &q[1..], &h[1..], &u[1..], &v[1..], nz - 1);

        let dcape_gap = compute_dcape(grid, with_gap, surface).unwrap()[0];
        let dcape_without = compute_dcape(grid, without, surface).unwrap()[0];
        assert!(dcape_gap.is_finite() && dcape_gap > 100.0, "DCAPE with the level below ground missing: {dcape_gap}");
        assert_eq!(dcape_gap, dcape_without);

        let shape_without = crate::ecape::VolumeShape { grid, nz: nz - 1 };
        let wind_gap = WindGridInputs { shape, u_3d_ms: &u_gap, v_3d_ms: &v_gap, height_agl_3d_m: &h_gap };
        let wind_without =
            WindGridInputs { shape: shape_without, u_3d_ms: &u[1..], v_3d_ms: &v[1..], height_agl_3d_m: &h[1..] };
        let lat = [42.0];
        let srh_gap = compute_srh_03km_hemispheric(wind_gap, &lat).unwrap()[0];
        let shear_gap = compute_shear_06km(wind_gap).unwrap()[0];
        assert!(srh_gap.is_finite() && srh_gap > 50.0, "0-3 km SRH with the level below ground missing: {srh_gap}");
        assert!(shear_gap.is_finite() && shear_gap > 10.0, "0-6 km shear: {shear_gap}");
        assert_eq!(srh_gap, compute_srh_03km_hemispheric(wind_without, &lat).unwrap()[0]);
        assert_eq!(shear_gap, compute_shear_06km(wind_without).unwrap()[0]);
        let bundle = crate::severe::compute_wind_diagnostics_bundle(wind_gap).unwrap();
        let bundle_without = crate::severe::compute_wind_diagnostics_bundle(wind_without).unwrap();
        assert!(bundle.srh_03km_m2s2[0].is_finite());
        assert_eq!(bundle, bundle_without);
    }

    /// -10 C in a 36 km/h wind is -20.3 C (13 F in 22 mph: -5 F on the Weather Service chart).
    #[test]
    fn wind_chill_is_the_weather_services_where_it_is_defined() {
        assert_eq!(wind_chill(-20.0, 0.0), -20.0);
        assert!((wind_chill(-10.0, 10.0) + 20.3).abs() < 0.1, "{}", wind_chill(-10.0, 10.0));
        assert!(wind_chill(10.0, 1.4) <= 10.0);
        assert!(wind_chill(25.0, 10.0).is_nan());
        assert!(wind_chill(f64::NAN, 10.0).is_nan());
    }

    #[test]
    fn dewpoint_from_mixing_ratio_matches_expected_surface_value() {
        let td = dewpoint_from_mixing_ratio(1000.0, 0.014);
        assert!(td > 18.0 && td < 21.0, "dewpoint={td}");
    }

    #[test]
    fn pressure_profile_thermo_wrappers_return_finite_values() {
        let pressure_hpa = [1000.0, 850.0];
        let temperature_c = [28.0, 14.0];
        let mixing_ratio_kgkg = [0.014, 0.009];

        let dewpoint_c =
            compute_dewpoint_from_pressure_and_mixing_ratio(&pressure_hpa, &mixing_ratio_kgkg)
                .unwrap();
        let relative_humidity_pct =
            compute_relative_humidity_from_pressure_temperature_and_mixing_ratio(
                &pressure_hpa,
                &temperature_c,
                &mixing_ratio_kgkg,
            )
            .unwrap();
        let theta_e_k = compute_theta_e_from_pressure_temperature_and_mixing_ratio(
            &pressure_hpa,
            &temperature_c,
            &mixing_ratio_kgkg,
        )
        .unwrap();

        assert_eq!(dewpoint_c.len(), 2);
        assert!(dewpoint_c.iter().all(|value| value.is_finite()));
        assert!(relative_humidity_pct.iter().all(|value| value.is_finite()));
        assert!(theta_e_k.iter().all(|value| value.is_finite()));
        assert!(relative_humidity_pct.iter().all(|value| *value > 0.0));
        assert!(theta_e_k[0] > 330.0);
    }

    #[test]
    fn pressure_profile_thermo_wrappers_validate_lengths() {
        let err = compute_relative_humidity_from_pressure_temperature_and_mixing_ratio(
            &[1000.0, 850.0],
            &[20.0],
            &[0.01, 0.008],
        )
        .unwrap_err();

        assert!(matches!(
            err,
            CalcError::LengthMismatch {
                field: "temperature_c",
                expected: 2,
                actual: 1,
            }
        ));
    }

    #[test]
    fn pressure_interpolation_handles_standard_level() {
        let pressures = [1000.0, 850.0, 700.0, 500.0];
        let values = [20.0, 14.0, 8.0, -8.0];
        assert_eq!(interp_at_pressure(&pressures, &values, 700.0), Some(8.0));
        assert!(interp_at_pressure(&pressures, &values, 925.0).is_some());
    }

    #[test]
    fn dcape_grid_wrapper_returns_non_negative_values() {
        let grid = GridShape::new(1, 1).unwrap();
        let volume = EcapeVolumeInputs {
            pressure_pa: &[92500.0, 85000.0, 70000.0, 50000.0, 30000.0],
            temperature_c: &[25.0, 20.0, 5.0, -15.0, -40.0],
            qvapor_kgkg: &[0.008, 0.005, 0.003, 0.001, 0.0004],
            height_agl_m: &[700.0, 1500.0, 3000.0, 5500.0, 9000.0],
            u_ms: &[5.0, 10.0, 15.0, 20.0, 25.0],
            v_ms: &[0.0, 3.0, 8.0, 12.0, 15.0],
            nz: 5,
        };
        let surface = SurfaceInputs {
            psfc_pa: &[100000.0],
            t2_k: &[303.15],
            q2_kgkg: &[0.014],
            u10_ms: &[5.0],
            v10_ms: &[0.0],
        };

        let dcape = compute_dcape(grid, volume, surface).unwrap();
        assert_eq!(dcape.len(), 1);
        assert!(dcape[0].is_finite());
        assert!(dcape[0] >= 0.0);
    }

    #[test]
    fn height_interpolation_requires_target_inside_profile() {
        let heights = [0.0, 1500.0, 3000.0];
        let values = [25.0, 15.0, 5.0];
        assert_eq!(interp_at_height(&heights, &values, 3000.0), Some(5.0));
        assert!(interp_at_height(&heights, &values, 4000.0).is_none());
    }

    #[test]
    fn lapse_rate_700_500_uses_virtual_temperature() {
        let grid = GridShape::new(1, 1).unwrap();
        let volume = EcapeVolumeInputs {
            pressure_pa: &[70000.0, 50000.0],
            temperature_c: &[8.0, -8.0],
            qvapor_kgkg: &[0.006, 0.001],
            height_agl_m: &[3000.0, 5600.0],
            u_ms: &[10.0, 20.0],
            v_ms: &[0.0, 10.0],
            nz: 2,
        };

        let lapse_rate = compute_lapse_rate_700_500(grid, volume).unwrap();
        let td700 = dewpoint_from_mixing_ratio(700.0, 0.006);
        let td500 = dewpoint_from_mixing_ratio(500.0, 0.001);
        let tv700 = metrust::calc::thermo::virtual_temperature_from_dewpoint(8.0, td700, 700.0);
        let tv500 = metrust::calc::thermo::virtual_temperature_from_dewpoint(-8.0, td500, 500.0);
        let expected = (tv700 - tv500) / 2.6;

        assert_eq!(lapse_rate.len(), 1);
        assert!((lapse_rate[0] - expected).abs() < 1e-6);
    }

    #[test]
    fn temperature_advection_wrapper_matches_metrust_kernel() {
        let inputs = TemperatureAdvectionInputs {
            grid: GridShape::new(3, 1).unwrap(),
            temperature_2d: &[0.0, 1.0, 2.0],
            u_2d_ms: &[2.0, 2.0, 2.0],
            v_2d_ms: &[0.0, 0.0, 0.0],
            dx_m: 1000.0,
            dy_m: 1000.0,
        };
        let wrapper = compute_temperature_advection(inputs).unwrap();
        let direct = metrust::calc::kinematics::temperature_advection(
            inputs.temperature_2d,
            inputs.u_2d_ms,
            inputs.v_2d_ms,
            inputs.grid.nx,
            inputs.grid.ny,
            inputs.dx_m,
            inputs.dy_m,
        );
        assert_eq!(wrapper, direct);
    }

    /// THE BREAKAGE THIS PREVENTS (gpuwm-hex, 22 Dec 2026): the 2 m dew point depression of a round region was 0 C, dark
    /// green, over everything outside the region, the dew point -142 C and the vapour pressure deficit 0: `f64::max`
    /// takes its number over a missing value.
    #[test]
    fn a_missing_point_has_no_surface_value() {
        let missing = f64::NAN;
        let outputs = compute_surface_thermo(
            GridShape::new(2, 1).unwrap(),
            SurfaceInputs {
                psfc_pa: &[100000.0, missing],
                t2_k: &[293.15, missing],
                q2_kgkg: &[0.02, missing],
                u10_ms: &[1.0, missing],
                v10_ms: &[0.0, missing],
            },
        )
        .unwrap();
        // More vapour than the air holds: the dew point is the temperature.
        assert_eq!(outputs.dewpoint_depression_2m_c[0], 0.0);
        for (name, values) in [
            ("dew point", &outputs.dewpoint_2m_c),
            ("relative humidity", &outputs.relative_humidity_2m_pct),
            ("theta-e", &outputs.theta_e_2m_k),
            ("wet bulb", &outputs.wetbulb_2m_c),
            ("dew point depression", &outputs.dewpoint_depression_2m_c),
            ("vapour pressure deficit", &outputs.vpd_2m_hpa),
            ("fire weather", &outputs.fire_weather_composite),
            ("heat index", &outputs.heat_index_2m_c),
            ("wind chill", &outputs.wind_chill_2m_c),
            ("apparent temperature", &outputs.apparent_temperature_2m_c),
        ] {
            // Air of 20 C has no wind chill.
            assert!(values[0].is_finite() || name == "wind chill", "{name}: {values:?}");
            assert!(values[1].is_nan(), "{name}: {values:?}");
        }
    }

    #[test]
    fn surface_thermo_outputs_include_fire_weather_family() {
        let pressure_hpa = 1000.0;
        let cool_moist_q =
            metrust::calc::thermo::specific_humidity_from_dewpoint(pressure_hpa, 18.0);
        let hot_dry_q = metrust::calc::thermo::specific_humidity_from_dewpoint(pressure_hpa, 5.0);
        let outputs = compute_surface_thermo(
            GridShape::new(2, 1).unwrap(),
            SurfaceInputs {
                psfc_pa: &[100000.0, 100000.0],
                t2_k: &[293.15, 308.15],
                q2_kgkg: &[cool_moist_q, hot_dry_q],
                u10_ms: &[1.0, 12.0],
                v10_ms: &[0.0, 4.0],
            },
        )
        .unwrap();

        assert_eq!(outputs.wetbulb_2m_c.len(), 2);
        assert_eq!(outputs.dewpoint_depression_2m_c.len(), 2);
        assert_eq!(outputs.vpd_2m_hpa.len(), 2);
        assert_eq!(outputs.fire_weather_composite.len(), 2);

        for idx in 0..2 {
            let temperature_c = [20.0, 35.0][idx];
            assert!(outputs.wetbulb_2m_c[idx] <= temperature_c + 1.0e-6);
            assert!(outputs.wetbulb_2m_c[idx] >= outputs.dewpoint_2m_c[idx] - 1.0e-6);
            assert!(outputs.dewpoint_depression_2m_c[idx] >= 0.0);
            assert!(outputs.vpd_2m_hpa[idx] >= 0.0);
            assert!((0.0..=100.0).contains(&outputs.fire_weather_composite[idx]));
        }

        assert!(outputs.dewpoint_depression_2m_c[1] > outputs.dewpoint_depression_2m_c[0]);
        assert!(outputs.vpd_2m_hpa[1] > outputs.vpd_2m_hpa[0]);
        assert!(outputs.fire_weather_composite[1] > outputs.fire_weather_composite[0]);
    }

    /// An independent downdraft; nothing in it comes from wx-math or metrust. Bolton's (1980) saturation vapour
    /// pressure (eq 10), LCL temperature (eq 15) and theta-e (eq 39); the pseudo-adiabat
    /// dT/dp = (Rd T + Lv rs) / (p (cp + Lv^2 rs eps / (Rd T^2))) stepped by RK4 every 0.25 hPa; virtual temperature
    /// T (1 + r / eps) / (1 + r). The parcel starts at the wet-bulb temperature of the level of minimum theta-e in the
    /// lowest 400 hPa (its LCL brought back down the pseudo-adiabat), and DCAPE is Rd times the trapezoid in ln p of
    /// Tv_env - Tv_parcel from there to the surface: SPC's layer, MetPy's start and integral.
    mod independent_downdraft {
        const RD: f64 = 287.04749;
        const CP: f64 = 1004.6662;
        const EPS: f64 = 0.6219569;
        const LV: f64 = 2.50084e6;
        const K0: f64 = 273.15;

        fn vapour_pressure_hpa(t_c: f64) -> f64 {
            6.112 * (17.67 * t_c / (t_c + 243.5)).exp()
        }

        fn mixing_ratio(p_hpa: f64, td_c: f64) -> f64 {
            let e = vapour_pressure_hpa(td_c);
            EPS * e / (p_hpa - e)
        }

        fn virtual_k(t_k: f64, r: f64) -> f64 {
            t_k * (1.0 + r / EPS) / (1.0 + r)
        }

        fn lapse(p_hpa: f64, t_k: f64) -> f64 {
            let rs = mixing_ratio(p_hpa, t_k - K0);
            (RD * t_k + LV * rs) / (p_hpa * (CP + LV * LV * rs * EPS / (RD * t_k * t_k)))
        }

        fn pseudo_adiabat(p0: f64, t0_k: f64, p1: f64) -> f64 {
            let steps = ((p1 - p0).abs() / 0.25).ceil().max(1.0) as usize;
            let h = (p1 - p0) / steps as f64;
            let (mut p, mut t) = (p0, t0_k);
            for _ in 0..steps {
                let k1 = h * lapse(p, t);
                let k2 = h * lapse(p + h / 2.0, t + k1 / 2.0);
                let k3 = h * lapse(p + h / 2.0, t + k2 / 2.0);
                let k4 = h * lapse(p + h, t + k3);
                t += (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
                p += h;
            }
            t
        }

        fn lcl(p_hpa: f64, t_c: f64, td_c: f64) -> (f64, f64) {
            let (t, td) = (t_c + K0, td_c + K0);
            let t_lcl = 56.0 + 1.0 / (1.0 / (td - 56.0) + (t / td).ln() / 800.0);
            (p_hpa * (t_lcl / t).powf(CP / RD), t_lcl)
        }

        fn theta_e(p_hpa: f64, t_c: f64, td_c: f64) -> f64 {
            let t = t_c + K0;
            let (_, t_lcl) = lcl(p_hpa, t_c, td_c);
            let e = vapour_pressure_hpa(td_c);
            let r = EPS * e / (p_hpa - e);
            let theta_dl = t * (1000.0 / (p_hpa - e)).powf(RD / CP) * (t / t_lcl).powf(0.28 * r);
            theta_dl * ((3036.0 / t_lcl - 1.78) * r * (1.0 + 0.448 * r)).exp()
        }

        pub fn wet_bulb_c(p_hpa: f64, t_c: f64, td_c: f64) -> f64 {
            let (p_lcl, t_lcl) = lcl(p_hpa, t_c, td_c);
            pseudo_adiabat(p_lcl, t_lcl, p_hpa) - K0
        }

        /// (DCAPE J/kg, index of the start level). p hPa, t and td C, surface first.
        pub fn dcape(p: &[f64], t: &[f64], td: &[f64]) -> (f64, usize) {
            let start = (0..p.len())
                .take_while(|&i| p[i] >= p[0] - 400.0)
                .min_by(|&a, &b| theta_e(p[a], t[a], td[a]).total_cmp(&theta_e(p[b], t[b], td[b])))
                .unwrap();
            if start == 0 {
                return (0.0, 0);
            }
            let deficit = |i: usize, t_parcel_k: f64| {
                virtual_k(t[i] + K0, mixing_ratio(p[i], td[i]))
                    - virtual_k(t_parcel_k, mixing_ratio(p[i], t_parcel_k - K0))
            };
            let mut t_parcel = wet_bulb_c(p[start], t[start], td[start]) + K0;
            let mut upper = deficit(start, t_parcel);
            let mut integral = 0.0;
            for i in (0..start).rev() {
                t_parcel = pseudo_adiabat(p[i + 1], t_parcel, p[i]);
                let lower = deficit(i, t_parcel);
                integral += 0.5 * (upper + lower) * (p[i] / p[i + 1]).ln();
                upper = lower;
            }
            (RD * integral, start)
        }

        /// The mixing ratio (kg/kg) whose dewpoint, as `dewpoint_from_mixing_ratio` inverts it, is `td_c`.
        pub fn q_for_dewpoint(p_hpa: f64, td_c: f64) -> f64 {
            let e = vapour_pressure_hpa(td_c);
            0.622 * e / (p_hpa - e)
        }
    }

    /// (hPa, T C, Td C) surface first.
    type DowndraftColumn = (Vec<f64>, Vec<f64>, Vec<f64>);

    /// An inverted-V afternoon (35 C at 950 hPa under a dry 600 hPa, 2 C / -16 C) and a moist tropical column.
    fn downdraft_columns() -> Vec<DowndraftColumn> {
        vec![
            (
                vec![950.0, 925.0, 900.0, 850.0, 800.0, 750.0, 700.0, 650.0, 600.0, 550.0, 500.0, 400.0, 300.0, 200.0],
                vec![35.0, 32.0, 29.5, 25.0, 20.5, 16.0, 11.5, 7.0, 2.0, -3.0, -8.5, -21.0, -36.0, -55.0],
                vec![10.0, 9.0, 8.0, 6.0, 3.0, 0.0, -4.0, -10.0, -16.0, -20.0, -24.0, -35.0, -50.0, -70.0],
            ),
            (
                vec![1000.0, 950.0, 900.0, 850.0, 800.0, 750.0, 700.0, 650.0, 600.0, 550.0, 500.0, 400.0, 300.0, 200.0],
                vec![28.0, 25.0, 22.0, 19.0, 16.0, 13.0, 10.0, 6.0, 2.0, -2.0, -6.0, -17.0, -32.0, -52.0],
                vec![24.0, 22.0, 19.0, 16.0, 12.0, 7.0, 2.0, -3.0, -8.0, -12.0, -15.0, -27.0, -42.0, -62.0],
            ),
        ]
    }

    /// compute_dcape over a grid of the given columns (one row), each surface first; every column has as many levels.
    fn dcape_of(columns: &[DowndraftColumn]) -> Vec<f64> {
        let nxy = columns.len();
        let nz = columns[0].0.len() - 1;
        let (mut p, mut t, mut q, mut h) = (vec![0.0; nz * nxy], vec![0.0; nz * nxy], vec![0.0; nz * nxy], vec![0.0; nz * nxy]);
        let (mut psfc, mut t2, mut q2) = (Vec::new(), Vec::new(), Vec::new());
        for (ij, (cp, ct, ctd)) in columns.iter().enumerate() {
            psfc.push(cp[0] * 100.0);
            t2.push(ct[0] + 273.15);
            q2.push(independent_downdraft::q_for_dewpoint(cp[0], ctd[0]));
            for k in 0..nz {
                let idx = k * nxy + ij;
                p[idx] = cp[k + 1] * 100.0;
                t[idx] = ct[k + 1];
                q[idx] = independent_downdraft::q_for_dewpoint(cp[k + 1], ctd[k + 1]);
                h[idx] = 1000.0 * (k + 1) as f64;
            }
        }
        let wind = vec![0.0; nxy];
        let volume = EcapeVolumeInputs {
            pressure_pa: &p, temperature_c: &t, qvapor_kgkg: &q, height_agl_m: &h, u_ms: &[], v_ms: &[], nz,
        };
        let surface = SurfaceInputs { psfc_pa: &psfc, t2_k: &t2, q2_kgkg: &q2, u10_ms: &wind, v10_ms: &wind };
        compute_dcape(GridShape::new(nxy, 1).unwrap(), volume, surface).unwrap()
    }

    /// Known answers for DCAPE: compute_dcape against the independent downdraft above, within 0.5 percent, on two
    /// columns side by side (about 1,485 and 990 J/kg). The downdraft starts at the wet bulb (-4.75 C at 600 hPa,
    /// 2 C / -16 C), not at the air temperature, which gave 661 J/kg on the first column. A level whose temperature
    /// is missing is left out, as is one whose moisture is; the surface and two levels are enough for a value; the
    /// surface and one level, or a missing surface temperature or moisture, give none.
    #[test]
    fn dcape_known_answers_against_an_independent_downdraft() {
        let columns = downdraft_columns();
        let expected: Vec<(f64, usize)> =
            columns.iter().map(|(p, t, td)| independent_downdraft::dcape(p, t, td)).collect();
        assert_eq!((expected[0].1, expected[1].1), (8, 8), "both downdrafts start at 600 hPa: {expected:?}");
        let tw = independent_downdraft::wet_bulb_c(600.0, 2.0, -16.0);
        assert!((tw + 4.75).abs() < 0.05, "wet bulb at 600 hPa, 2 C / -16 C: {tw}");
        assert!(expected[0].0 > 1400.0 && expected[1].0 < 1100.0 && expected[1].0 > 900.0, "{expected:?}");
        let got = dcape_of(&columns);
        for (column, ((want, _), got)) in expected.iter().zip(&got).enumerate() {
            assert!(((got - want) / want).abs() < 0.005, "column {column}: compute_dcape {got:.1} J/kg, independent {want:.1}");
        }

        // A level with no temperature (800 hPa) or no moisture (750 hPa) is left out: the column reads as it would
        // without that level.
        let (p, t, td) = columns[0].clone();
        for (level, blank_temperature) in [(4, true), (5, false)] {
            let mut gap = (p.clone(), t.clone(), td.clone());
            if blank_temperature {
                gap.1[level] = f64::NAN;
            } else {
                gap.2[level] = f64::NAN;
            }
            let mut without = (p.clone(), t.clone(), td.clone());
            without.0.remove(level);
            without.1.remove(level);
            without.2.remove(level);
            let with_gap = dcape_of(&[gap])[0];
            assert!(with_gap.is_finite() && with_gap > 1000.0, "level {level} missing: {with_gap}");
            assert_eq!(with_gap, dcape_of(&[without])[0], "level {level} missing");
        }

        // The surface and two levels: 30 C / 22 C at 1000 hPa, 900 hPa, and a dry 700 hPa where the downdraft starts.
        let short: DowndraftColumn = (vec![1000.0, 900.0, 700.0], vec![30.0, 24.0, 12.0], vec![22.0, 19.0, -10.0]);
        let (want, start) = independent_downdraft::dcape(&short.0, &short.1, &short.2);
        assert_eq!(start, 2);
        let got = dcape_of(&[short.clone()])[0];
        assert!(((got - want) / want).abs() < 0.005, "three-point column: {got} vs {want}");
        // The surface and one level: no DCAPE.
        let two: DowndraftColumn = (vec![1000.0, 700.0], vec![30.0, 12.0], vec![22.0, -10.0]);
        assert!(dcape_of(&[two])[0].is_nan());
        // No surface temperature, or no surface moisture: no DCAPE.
        let mut no_t2 = short.clone();
        no_t2.1[0] = f64::NAN;
        assert!(dcape_of(&[no_t2])[0].is_nan());
        let mut no_q2 = short;
        no_q2.2[0] = f64::NAN;
        assert!(dcape_of(&[no_q2])[0].is_nan());
    }
}
