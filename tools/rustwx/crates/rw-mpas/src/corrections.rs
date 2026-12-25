//! The repairs of the start and edge programs' own source text, by name.
//!
//! The programs are word-for-word ports of NCAR's and NOAA's init_atmosphere. Where that text is wrong for the
//! forecast, the repair is a row here. A job that names none of them gets the original's bytes, which is what every
//! native replay runs; hex names all of them unless its numerics are strict (`hexcore.start_corrections`).
//! `--capabilities` of `rw_mpas_init_v831` and the usage of `rw_mpas_init` and `rw_mpas_lbc` list the names, so a caller
//! asks an older program only for what it has.

/// `(name, what a run without it has wrong)`, in the order the steps run.
pub const CORRECTIONS: [(&str, &str); 7] = [
    ("ground_pressure", "the pressure over hills is up to 0.7 hPa too low where the source has few levels"),
    ("level_humidity", "the air between the source's levels is too moist where the source has few levels"),
    ("ground_air", "the source's 2 m and 10 m values are not used: valleys too warm at dawn, afternoons too dry"),
    ("level_updraught", "the starting updraught over hills has the wrong sign"),
    ("lake_ice_share", "a lake taken as frozen starts with an ice share of 0"),
    ("tempo_graupel", "graupel starts without a number and a volume, and the first step makes all of it 5 mm"),
    ("ice_number", "cloud ice given by mass alone gets crystals three times too wide, and turns into snow within the hour"),
];

/// Those of [`CORRECTIONS`] that change an edge file. The usage of `rw_mpas_lbc` names them, and hex asks it for what it
/// names there.
pub const AT_THE_EDGES: [&str; 4] = ["ground_pressure", "level_humidity", "ground_air", "ice_number"];

/// Which of [`CORRECTIONS`] a job asks for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Corrections {
    /// Pressure between two levels follows the weight of the air there, not a line in its logarithm (`crate::source_air`).
    pub ground_pressure: bool,
    /// Vapour between two levels follows relative humidity (`crate::source_air`).
    pub level_humidity: bool,
    /// The source's 2 m and 10 m values laid along the model's ground (`crate::source_air`).
    pub ground_air: bool,
    /// `w` of air that stays on the model's levels (`crate::init::dynamics::updraught_along_levels`). Starts only: the
    /// forecast reads no `w` from an edge file.
    pub level_updraught: bool,
    /// A cell taken as ice for its skin temperature gets the ice share its class has. Starts only.
    pub lake_ice_share: bool,
    /// TEMPO's own number and volume for graupel whose source has the mass alone
    /// (`crate::rrfs_init::scalars::tempo_graupel`). Starts of the RRFS producer only; its edge files have a switch of
    /// the same name.
    pub tempo_graupel: bool,
    /// Crystals of the size HRRR's own have at that temperature for cloud ice whose source has the mass alone
    /// (`crate::rrfs_init::scalars::ice_number`).
    pub ice_number: bool,
}

impl Corrections {
    fn slot(&mut self, name: &str) -> Option<&mut bool> {
        Some(match name {
            "ground_pressure" => &mut self.ground_pressure,
            "level_humidity" => &mut self.level_humidity,
            "ground_air" => &mut self.ground_air,
            "level_updraught" => &mut self.level_updraught,
            "lake_ice_share" => &mut self.lake_ice_share,
            "tempo_graupel" => &mut self.tempo_graupel,
            "ice_number" => &mut self.ice_number,
            _ => return None,
        })
    }

    /// A comma list of names; an empty list is none of them.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut chosen = Self::default();
        for name in text.split(',').map(str::trim).filter(|name| !name.is_empty()) {
            *chosen.slot(name).ok_or_else(|| {
                format!("--corrections: {name:?} is not one of {}", Self::names().join(", "))
            })? = true;
        }
        Ok(chosen)
    }

    pub fn names() -> Vec<&'static str> {
        CORRECTIONS.iter().map(|(name, _)| *name).collect()
    }

    /// Whether any step on the source's column is asked for.
    pub fn column(&self) -> bool {
        self.ground_pressure || self.level_humidity || self.ground_air
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_is_a_name_the_list_takes_and_an_empty_list_is_the_original() {
        assert_eq!(Corrections::parse("").unwrap(), Corrections::default());
        assert_eq!(serde_json::from_str::<Corrections>("{}").unwrap(), Corrections::default());
        for name in Corrections::names() {
            let one = Corrections::parse(name).unwrap();
            assert_ne!(one, Corrections::default(), "{name}");
            assert_eq!(serde_json::from_str::<Corrections>(&format!("{{\"{name}\":true}}")).unwrap(), one, "{name}");
        }
        assert!(Corrections::parse("ground_air,upside_down").unwrap_err().contains("upside_down"));
    }
}
