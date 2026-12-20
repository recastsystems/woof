//! One frame as WMO GRIB2 (FM 92 edition 2), one message per field and level.
//!
//! Grid: the history's own (templates 3.0, 3.10, 3.20, 3.30 on WRF's
//! 6,370,000 m sphere, rows south first), from the GRIB2 exporter's
//! definition.  Packing: complex with second-order spatial differences (5.3)
//! at a fixed decimal precision per field, so the largest difference a decoder
//! can see is known before the file is written.  Missing cells are a bitmap.

use chrono::NaiveDateTime;
use rayon::prelude::*;
use wx_core::grib2::{Grib2Writer, GridDefinition, MessageBuilder, PackingMethod, ProductDefinition, StatisticalInterval};

use crate::catalog::{self, Row};
use crate::{fail, Result};

/// The time part of every message of a frame.
#[derive(Clone, Copy, Debug)]
pub struct Clock {
    pub reference: NaiveDateTime,
    pub valid: NaiveDateTime,
    /// Code table 4.4 unit and value.
    pub lead: (u8, u32),
}

/// A maximum's window: unit, offset from the reference time, length.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub unit: u8,
    pub offset: u32,
    pub length: u32,
}

pub struct Plane<'a> {
    pub row: &'static Row,
    /// Fixed surface type and value.
    pub surface: (u8, f64),
    pub values: &'a [f32],
    pub window: Option<Window>,
}

fn message(p: &Plane, grid: &GridDefinition, clock: Clock) -> MessageBuilder {
    let values: Vec<f64> = p.values.iter().map(|v| if v.is_finite() { f64::from(*v) } else { f64::NAN }).collect();
    let product = ProductDefinition {
        template: if p.window.is_some() { 8 } else { 0 },
        parameter_category: p.row.category,
        parameter_number: p.row.number,
        generating_process: rw_grib2export::export::GENERATING_PROCESS,
        forecast_time: p.window.map_or(clock.lead.1, |w| w.offset),
        time_range_unit: p.window.map_or(clock.lead.0, |w| w.unit),
        level_type: p.surface.0,
        level_value: p.surface.1,
    };
    let mut m = MessageBuilder::new(0, values)
        .center(catalog::CENTRE, catalog::SUBCENTRE)
        .generating_process_identifier(catalog::PROCESS)
        .master_table_version(catalog::MASTER_TABLES)
        .local_table_version(catalog::LOCAL_TABLES)
        .reference_time(clock.reference)
        .grid(grid.clone())
        .product(product)
        .packing(PackingMethod::ComplexSpatialScaled { decimal_scale: p.row.decimal, binary_scale: 0, order: 2 })
        .earth_radius(rw_grib2export::grid::WRF_EARTH_RADIUS_M)
        .resolution_flags(0x30);
    if let Some(w) = p.window {
        m = m.statistical_interval(StatisticalInterval { end_time: clock.valid, statistical_process: 2, time_unit: w.unit, length: w.length });
    }
    m
}

/// The messages of `planes`, in order, packed on every core.
pub fn encode(planes: &[Plane], grid: &GridDefinition, clock: Clock) -> Result<Vec<Vec<u8>>> {
    planes
        .par_iter()
        .map(|p| {
            Grib2Writer::new()
                .add_message(message(p, grid, clock))
                .to_bytes()
                .map_err(|e| fail(format!("GRIB2 encoding of {} at {:?}: {e}", p.row.id, p.surface)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use wx_core::grib2::{unpack_message, Grib2File};

    /// Every catalog row survives a round trip within half its packing step,
    /// keeps its code, level, centre and missing cells.
    #[test]
    fn every_row_decodes_to_its_values_code_and_level() {
        let grid = GridDefinition { template: 30, nx: 8, ny: 6, lat1: 30.0, lon1: 260.0, lat2: 31.0, lon2: 261.0, dx: 3000.0, dy: 3000.0, lad: 38.5, lov: 262.5, latin1: 38.5, latin2: 38.5, scan_mode: 0x40, ..Default::default() };
        let t = |h| chrono::NaiveDate::from_ymd_opt(2024, 5, 6).unwrap().and_hms_opt(h, 0, 0).unwrap();
        let clock = Clock { reference: t(21), valid: t(23), lead: (1, 2) };
        for row in catalog::ROWS {
            let scale = 40.0 * 10f32.powi(-i32::from(row.decimal));
            let values: Vec<f32> = (0..48).map(|i| if i % 7 == 3 { f32::NAN } else { ((i * 37) % 29) as f32 * scale }).collect();
            let window = row.window_maximum.then_some(Window { unit: 0, offset: 90, length: 30 });
            let plane = Plane { row, surface: (102, 2750.0), values: &values, window };
            let bytes = encode(&[plane], &grid, clock).unwrap().remove(0);
            let file = Grib2File::from_bytes(&bytes).unwrap();
            let m = &file.messages[0];
            assert_eq!((m.product.parameter_category, m.product.parameter_number), (row.category, row.number));
            assert_eq!((m.product.level_type, m.product.level_value), (102, 2750.0));
            assert_eq!(m.product.template, if row.window_maximum { 8 } else { 0 });
            // Section 1 octets 6-7 and 10: centre and master tables.
            assert_eq!(&bytes[21..23], &catalog::CENTRE.to_be_bytes());
            assert_eq!(bytes[25], catalog::MASTER_TABLES);
            let back = unpack_message(m).unwrap();
            for (a, b) in values.iter().zip(&back) {
                if a.is_nan() {
                    assert!(b.is_nan(), "{}", row.id);
                } else {
                    assert!((f64::from(*a) - b).abs() <= row.half_step() * 1.001, "{}: {a} {b}", row.id);
                }
            }
        }
    }
}
