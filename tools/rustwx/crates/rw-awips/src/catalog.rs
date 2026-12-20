//! Every field this export writes: one table row each.
//!
//! PARAMETER NUMBERS.  A row takes the WMO code where WMO has one (code table
//! 4.2, WMO-No. 306 Vol. I.2 GRIB2 tables, github.com/wmo-im/GRIB2 v38, read
//! 2026-12-15).  WMO defines no differential reflectivity, specific
//! differential phase, correlation coefficient, severe hail index, probability
//! of severe hail or radar hail size.  NSSL's MRMS product table numbers some
//! of them (discipline 209: RhoHV 9.3, Zdr 9.4, MESH 3.28) for its own OBSERVED
//! mosaics under originating centre 161; a forecast written under those codes
//! would decode as an NSSL observation, and the table has no Kdp.  Those rows
//! therefore use WOOF's own local entries: discipline 0, category 16 (forecast
//! radar imagery), numbers 220 to 225, under originating centre 255.  Numbers
//! 192 to 199 are left alone because decoders fall back to NCEP's local names
//! for them.  The export writes the matching AWIPS II table beside the data.
//!
//! EVERY message of a file is written under centre 255, so one AWIPS II model
//! entry names them all and no WOOF file claims to come from another centre.

/// Originating centre (common code table C-11): 255, missing.
pub const CENTRE: u16 = 255;
pub const SUBCENTRE: u16 = 0;
/// GRIB master tables version (Section 1, octet 10).  0.1.171 needs a recent one.
pub const MASTER_TABLES: u8 = 35;
/// Local tables version (Section 1, octet 11): WOOF's radar-display table, 1.
pub const LOCAL_TABLES: u8 = 1;
/// Generating process identifier (product template octet 14), WOOF's own.
pub const PROCESS: u8 = rw_grib2export::export::GENERATING_PROCESS_ID;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// On every requested level.
    Volume,
    /// One plane: the fixed surface (code table 4.5) it is written on.
    Plane(Surface),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    Ground,
    Column,
}

impl Surface {
    pub fn code(self) -> u8 {
        match self {
            Surface::Ground => 1,
            Surface::Column => 10,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub id: &'static str,
    pub shape: Shape,
    /// Discipline 0 category and number.
    pub category: u8,
    pub number: u8,
    /// Decimal scale factor D: values are written to 10^-D of `units`.
    pub decimal: i16,
    pub units: &'static str,
    /// AWIPS II parameter abbreviation.  Where AWIPS II ships the parameter
    /// this is the abbreviation in its own table.
    pub awips: &'static str,
    /// The unit string AWIPS II's tables use for the same quantity.
    pub awips_units: &'static str,
    pub name: &'static str,
    /// CF standard name, only where the CF table has one.
    pub standard_name: Option<&'static str>,
    /// The maximum since the previous history frame (product template 4.8).
    pub window_maximum: bool,
    pub method: &'static str,
}

impl Row {
    pub fn local(&self) -> bool {
        self.number >= 192
    }
    pub fn code(&self) -> String {
        format!("0.{}.{}", self.category, self.number)
    }
    /// Half of one packing step, the largest difference a decoder may see.
    pub fn half_step(&self) -> f64 {
        0.5 * 10f64.powi(-i32::from(self.decimal))
    }
}

const fn make(
    id: &'static str,
    shape: Shape,
    code: (u8, u8),
    decimal: i16,
    units: &'static str,
    awips: (&'static str, &'static str),
    name: &'static str,
    standard_name: Option<&'static str>,
    window_maximum: bool,
    method: &'static str,
) -> Row {
    Row {
        id, shape, category: code.0, number: code.1, decimal, units,
        awips: awips.0, awips_units: awips.1, name, standard_name, window_maximum, method,
    }
}

use Shape::{Plane, Volume};
use Surface::{Column, Ground};

pub const ROWS: &[Row] = &[
    make("reflectivity", Volume, (16, 4), 2, "dBZ", ("REFD", "dBZ"), "Simulated equivalent reflectivity factor, horizontal polarisation",
        Some("equivalent_reflectivity_factor"), false,
        "the history's REFL_10CM (--reflectivity model) or the scattering operator's Zh (--reflectivity operator), interpolated in mm6 m-3"),
    make("zdr", Volume, (16, 220), 2, "dB", ("SimZDR", "dB"), "Simulated differential reflectivity", None, false,
        "10 log10(Zh/Zv) of the interpolated additive moments, horizontal incidence"),
    make("kdp", Volume, (16, 221), 3, "degree km-1", ("SimKDP", "deg/km"), "Simulated specific differential phase", None, false,
        "forward-scattering phase difference per km (one way), horizontal incidence"),
    make("rhohv", Volume, (16, 222), 4, "1", ("SimRhoHV", ""), "Simulated co-polar correlation coefficient at zero lag", None, false,
        "|covariance|/sqrt(Zh Zv) of the interpolated additive moments, horizontal incidence"),
    make("hail_diameter", Volume, (1, 171), 4, "m", ("MAXHAIL", "m"), "Estimated maximum diameter of hail", None, false,
        "diameter, as solid ice of 900 kg m-3, of the particle with 5e-4 m-3 larger than it in the scheme's size distribution (P3: ice at least half rime); 0 below 5 mm; nearest model level"),
    make("hydrometeor_type", Volume, (1, 19), 0, "1", ("PTYPE", "(Code table 4.201)"), "Hydrometeor type (GRIB2 code table 4.201)", None, false,
        "type of the largest fall flux in the cell; hail where hail_diameter reaches 5 mm; nearest model level"),
    make("composite_reflectivity", Plane(Column), (16, 5), 2, "dBZ", ("REFC", "dBZ"), "Simulated composite reflectivity",
        Some("equivalent_reflectivity_factor"), false, "column maximum of reflectivity on the model levels"),
    make("precipitation_type", Plane(Ground), (1, 19), 0, "1", ("PTYPE", "(Code table 4.201)"), "Precipitation type at the ground (GRIB2 code table 4.201)", None, false,
        "the precipitation-type map's classifier (rustwx-calc ptype) on the lowest model level, with graupel and hail named"),
    make("categorical_rain", Plane(Ground), (1, 33), 0, "1", ("CRAIN", ""), "Categorical rain (1 yes, 0 no)", None, false, "the same classifier's flag"),
    make("categorical_freezing_rain", Plane(Ground), (1, 34), 0, "1", ("CFRZR", ""), "Categorical freezing rain (1 yes, 0 no)", None, false, "the same classifier's flag"),
    make("categorical_ice_pellets", Plane(Ground), (1, 35), 0, "1", ("CICEP", ""), "Categorical ice pellets (1 yes, 0 no)", None, false, "the same classifier's flag"),
    make("categorical_snow", Plane(Ground), (1, 36), 0, "1", ("CSNOW", ""), "Categorical snow (1 yes, 0 no)", None, false, "the same classifier's flag"),
    make("mesh", Plane(Ground), (16, 223), 1, "mm", ("MESH", "mm"), "Maximum estimated size of hail from simulated reflectivity", None, false,
        "2.54 SHI^0.5 (Witt et al. 1998, Wea. Forecasting 13, 286-303)"),
    make("shi", Plane(Ground), (16, 224), 1, "J m-1 s-1", ("SHI", ""), "Severe hail index from simulated reflectivity", None, false,
        "0.1 integral of the temperature-weighted hail kinetic energy flux above the 0 C height (Witt et al. 1998)"),
    make("posh", Plane(Ground), (16, 225), 1, "%", ("POSH", "%"), "Probability of severe hail from simulated reflectivity", None, false,
        "29 ln(SHI/WT) + 50, WT = 57.5 H0 - 121 with H0 in km above ground, 0 to 100 (Witt et al. 1998)"),
    make("hail_diameter_column", Plane(Column), (1, 171), 4, "m", ("MAXHAIL", "m"), "Estimated maximum diameter of hail in the column", None, false,
        "column maximum of hail_diameter on the model levels"),
    make("hailcast_diameter", Plane(Ground), (1, 31), 4, "m", ("HAIL", "m"), "Maximum hail diameter at the ground since the previous history frame (HAILCAST)", None, true,
        "the history's HAILCAST_DIAM_MAX, mm to m"),
    make("hail_psd_ground", Plane(Ground), (1, 171), 4, "m", ("MAXHAIL", "m"), "Maximum hail diameter at the lowest model level since the previous history frame (particle size distribution)", None, true,
        "the history's HAIL_MAXK1"),
    make("hail_psd_column", Plane(Column), (1, 171), 4, "m", ("MAXHAIL", "m"), "Maximum hail diameter in the column since the previous history frame (particle size distribution)", None, true,
        "the history's HAIL_MAX2D"),
];

/// The row named `id`.
pub fn row(id: &str) -> Option<&'static Row> {
    ROWS.iter().find(|r| r.id == id)
}

/// A row this crate's own code names.
pub fn row_of(id: &'static str) -> &'static Row {
    row(id).unwrap_or_else(|| panic!("{id} is not a catalog row"))
}

/// Code table 4.201 values this export writes.
pub mod ptype_code {
    pub const NONE: f32 = 0.0;
    pub const RAIN: f32 = 1.0;
    pub const FREEZING_RAIN: f32 = 3.0;
    pub const SNOW: f32 = 5.0;
    pub const WET_SNOW: f32 = 6.0;
    pub const RAIN_AND_SNOW: f32 = 7.0;
    pub const ICE_PELLETS: f32 = 8.0;
    pub const GRAUPEL: f32 = 9.0;
    pub const HAIL: f32 = 10.0;
    pub const MEANINGS: &[(u8, &str)] = &[
        (0, "no_precipitation"), (1, "rain"), (3, "freezing_rain"), (5, "snow"), (6, "wet_snow"),
        (7, "mixture_of_rain_and_snow"), (8, "ice_pellets"), (9, "graupel"), (10, "hail"),
    ];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_rows_avoid_every_number_a_decoder_already_names() {
        for r in ROWS {
            if r.local() {
                assert_eq!(r.category, 16, "{}", r.id);
                assert!((220..=225).contains(&r.number), "{}", r.id);
            }
        }
        // WMO rows this export leans on.
        assert_eq!(row_of("reflectivity").code(), "0.16.4");
        assert_eq!(row_of("composite_reflectivity").code(), "0.16.5");
        assert_eq!(row_of("precipitation_type").code(), "0.1.19");
        assert_eq!(row_of("hailcast_diameter").code(), "0.1.31");
        assert_eq!(row_of("hail_diameter").code(), "0.1.171");
    }

    /// Two rows with one code on one surface would decode as one field.
    #[test]
    fn no_two_rows_decode_as_the_same_message() {
        for (i, a) in ROWS.iter().enumerate() {
            for b in &ROWS[..i] {
                let same = a.category == b.category && a.number == b.number && a.shape == b.shape && a.window_maximum == b.window_maximum;
                assert!(!same, "{} and {}", a.id, b.id);
                assert_ne!(a.id, b.id);
            }
        }
    }
}
