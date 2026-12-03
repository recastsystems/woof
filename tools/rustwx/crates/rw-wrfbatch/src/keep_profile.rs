//! Keep profiles: which planes a store keep computes, one row of a table per profile.
//!
//! A store keep (`gpuwm-hex store` / `globe`, finished or `--follow`) imports every hour of a run into the store the
//! globe, the maps and the soundings are drawn from. Today it imports the whole plan (`--products all`): about 400
//! planes an hour, of which a third are wrf-core 2-D diagnostics no product, tile or sounding reads, the costliest
//! of the import (effective-layer STP alone was 36 % of its serial diagnostic loop on the 60 km globe).
//!
//! `--keep-profile NAME` picks a row of [`KEEP_PROFILES`]:
//! * `all` is the whole plan, byte for byte today's import. It is the importer's default, so a caller that names no
//!   profile is unchanged.
//! * `globe` keeps what a reader reads: the planes of every non-heavy product of the renderer's own catalog (each
//!   direct recipe's NEEDS selectors, each derived recipe's grid, each window's inputs, through
//!   [`crate::wrf_process::required_fields_for_products`], the same rule a named render scopes its import by), the
//!   sounding volumes, their pressure-level planes and the surface planes the sounding view reads
//!   ([`rw_ingest::ingest_profile::SOUNDING_SURFACE_FIELDS`]),
//!   and every plane the frame itself carries (the raw extras and the stored-plane sweep: the model's own `wrf_mpas_*`
//!   planes and a user's own Registry fields, read, not computed). The set is built from those tables when it is asked
//!   for, so a product added to the catalog is kept without a second edit here.
//!
//! Every plane the `globe` profile keeps holds the same values as the same plane under `all`: it is the same code on
//! the same frame, with the planes nobody reads left uncomputed (`rws_planecmp --subset`, BUILD-B.md).
//!
//! Neither profile turns the heavy (ECAPE) family on: only `--heavy` does, and `--record-all` on the hex side means
//! `--keep-profile all`, not `--heavy`. THE BREAKAGE THE NO-HEAVY TEST PREVENTS: a heavy name in a default profile
//! would put the ECAPE solves back into every keep, 2.7 times the import (60 km hour: 97.9 s against 36.4 s).

use crate::wrf_process::{self, WrfProcessOptions};

/// One keep profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeepProfile {
    /// The whole plan: today's import.
    All,
    /// What the globe's tiles, the catalog's products and the soundings read, plus the frame's own planes.
    Globe,
}

/// A row of the profile table: the name a command line gives and what the profile keeps, in a sentence.
#[derive(Debug, Clone, Copy)]
pub struct KeepProfileRow {
    pub profile: KeepProfile,
    pub name: &'static str,
    pub keeps: &'static str,
}

/// The profile table. The importer's own default is `all` ([`KeepProfile::default`]); the hex store keep passes
/// `globe`, and `--record-all` passes `all`.
pub const KEEP_PROFILES: &[KeepProfileRow] = &[
    KeepProfileRow {
        profile: KeepProfile::All,
        name: "all",
        keeps: "every plane the import can write (the whole plan; the importer's default)",
    },
    KeepProfileRow {
        profile: KeepProfile::Globe,
        name: "globe",
        keeps: "the planes of every non-heavy catalog product, the sounding volumes and surface planes, and every \
                plane the frame carries; diagnostics no reader reads are not computed",
    },
];

impl Default for KeepProfile {
    fn default() -> Self {
        KeepProfile::All
    }
}

impl KeepProfile {
    /// The profile a `--keep-profile` value names.
    pub fn parse(name: &str) -> Result<KeepProfile, String> {
        let wanted = name.trim();
        KEEP_PROFILES
            .iter()
            .find(|row| row.name == wanted)
            .map(|row| row.profile)
            .ok_or_else(|| {
                format!(
                    "--keep-profile '{wanted}' is not a keep profile; the profiles are {}",
                    KEEP_PROFILES.iter().map(|row| row.name).collect::<Vec<_>>().join(", ")
                )
            })
    }

    pub fn name(self) -> &'static str {
        self.row().name
    }

    /// What the profile keeps, in a sentence (the import prints it beside the profile's name).
    pub fn keeps(self) -> &'static str {
        self.row().keeps
    }

    fn row(self) -> &'static KeepProfileRow {
        KEEP_PROFILES.iter().find(|row| row.profile == self).expect("every profile has a row")
    }

    /// The import options of this profile, from the whole-plan options a store keep starts from. `all` returns them
    /// unchanged. `heavy_ecape` is carried as given: a profile never turns it on.
    pub fn apply(self, options: WrfProcessOptions) -> WrfProcessOptions {
        self.apply_keeping(options, &[])
    }

    /// [`Self::apply`], with `also` (store names, `--keep-planes`) kept beside the profile's own set: the planes a
    /// caller's own readers read that the renderer's catalog does not (hex: the `var:` maps its product door offers,
    /// such as `wrf_snow_level_ft` on high ground). `all` keeps every plane already, so it is unchanged. A heavy name
    /// in `also` is dropped unless `heavy_ecape` is on: `--keep-planes` never turns the ECAPE family on.
    ///
    /// THE BREAKAGE THIS PREVENTS (globe-keep values check, 27 Nov 2026): the `globe` profile left out
    /// `wrf_snow_level_ft`, so the products door's high-ground `var:wrf_snow_level_ft` map could no longer be drawn
    /// from a store kept by default ("the store's global view holds no plane wrf_snow_level_ft").
    pub fn apply_keeping(self, options: WrfProcessOptions, also: &[String]) -> WrfProcessOptions {
        match self {
            KeepProfile::All => options,
            KeepProfile::Globe => {
                let heavy = options.heavy_ecape;
                let mut names = globe_fields(heavy);
                names.extend(
                    also.iter()
                        .map(|name| name.trim().to_string())
                        .filter(|name| !name.is_empty())
                        .filter(|name| heavy || !wrf_process::is_heavy_plane_name(name)),
                );
                names.sort();
                names.dedup();
                WrfProcessOptions {
                    required_fields: Some(names),
                    keep_frame_planes: true,
                    ..options
                }
            }
        }
    }
}

/// The store names a `--keep-planes` value lists (comma-separated, repeatable).
pub fn parse_keep_planes(value: &str) -> Vec<String> {
    value.split(',').map(str::trim).filter(|name| !name.is_empty()).map(str::to_string).collect()
}

/// The store names the `globe` profile computes (the frame's own planes ride beside them, [`KeepProfile::apply`]).
///
/// The union of what every catalog product reads, from the renderer's own tables: each direct recipe
/// ([`rustwx_products::spec::direct_product_specs`]), each derived recipe of the inventory (heavy ones only with
/// `heavy`), and the windowed group, each through [`wrf_process::required_fields_for_products`]; then the sounding
/// volumes and surface planes. Without `heavy` no name of the heavy family is in it.
pub fn globe_fields(heavy: bool) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    let mut add = |term: &str| {
        if let Some(fields) = wrf_process::required_fields_for_products(term) {
            names.extend(fields);
        }
    };
    for spec in rustwx_products::spec::direct_product_specs() {
        add(&spec.slug);
    }
    for entry in rustwx_products::derived::supported_derived_recipe_inventory() {
        if heavy || !entry.heavy {
            add(entry.slug);
        }
    }
    add("windowed");
    names.extend(wrf_process::sounding_volume_names().iter().map(|name| (*name).to_string()));
    names.extend(rw_ingest::ingest_profile::SOUNDING_SURFACE_FIELDS.iter().map(|name| (*name).to_string()));
    // The pressure-level planes the sounding volumes publish (temperature, dewpoint, height, winds, humidity and
    // vorticity at the chart levels): interpolated from volumes the hour builds anyway, so they cost nothing, and a
    // reader may take a level plane where it takes a volume.
    names.extend(wrf_process::isobaric_level_plane_names());
    if heavy {
        names.extend(wrf_process::heavy_diagnostic_store_names());
    } else {
        names.retain(|name| !wrf_process::is_heavy_plane_name(name));
    }
    names.sort();
    names.dedup();
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_names_each_profile_once_and_all_is_the_default() {
        assert_eq!(KeepProfile::default(), KeepProfile::All);
        assert_eq!(KeepProfile::parse("all").unwrap(), KeepProfile::All);
        assert_eq!(KeepProfile::parse("globe").unwrap(), KeepProfile::Globe);
        assert!(KeepProfile::parse("everything").unwrap_err().contains("all, globe"));
        for row in KEEP_PROFILES {
            assert_eq!(KeepProfile::parse(row.name).unwrap(), row.profile);
            assert_eq!(row.profile.name(), row.name);
        }
    }

    /// THE BREAKAGE THIS PREVENTS: the ECAPE family back in a default keep, 2.7 times the import (60 km hour 97.9 s
    /// against 36.4 s, 858 against 173 CPU s). Neither profile turns `heavy_ecape` on, neither profile's plan holds a
    /// name of the Heavy group, and the globe set holds none.
    #[test]
    fn neither_keep_profile_holds_a_heavy_name() {
        for row in KEEP_PROFILES {
            let options = row.profile.apply(WrfProcessOptions::default());
            assert!(!options.heavy_ecape, "{} turns the heavy family on", row.name);
            let heavy: Vec<String> = options
                .planned_store_fields()
                .into_iter()
                .filter(|name| wrf_process::is_heavy_plane_name(name))
                .collect();
            assert!(heavy.is_empty(), "{} plans heavy planes: {heavy:?}", row.name);
            let selectors: Vec<String> = options
                .planned_store_selectors()
                .into_iter()
                .map(|selector| selector.key())
                .filter(|key| wrf_process::is_heavy_plane_name(key))
                .collect();
            assert!(selectors.is_empty(), "{} plans heavy selectors: {selectors:?}", row.name);
        }
        let globe = globe_fields(false);
        let heavy: Vec<&String> = globe.iter().filter(|name| wrf_process::is_heavy_plane_name(name)).collect();
        assert!(heavy.is_empty(), "the globe set holds heavy names: {heavy:?}");
        for name in ["sbecape", "mlecape", "ecape", "ncape", "ecape_scp", "ecape_ehi_0_1km", "ecape_stp"] {
            assert!(!globe.iter().any(|kept| kept == name), "the globe set holds {name}");
        }
    }

    #[test]
    fn all_is_the_whole_plan_unchanged() {
        let base = WrfProcessOptions::default();
        assert_eq!(KeepProfile::All.apply(base.clone()), base);
    }

    /// The globe set is the readers' set: every globe-tiled family is in it, and the families no reader reads are not
    /// computed (the effective-layer family, the second copies of core planes, wet-bulb zero, the untiled severe
    /// composites, cloud-top temperature, snow level).
    #[test]
    fn globe_keeps_what_readers_read_and_leaves_the_unread_diagnostics() {
        let options = KeepProfile::Globe.apply(WrfProcessOptions::default());
        let planned = options.planned_store_fields();
        let selectors: Vec<String> = options.planned_store_selectors().into_iter().map(|s| s.key()).collect();
        let kept = |name: &str| planned.iter().any(|p| p == name) || selectors.iter().any(|s| s == name);
        for name in [
            "mslp", "temperature_2m", "dewpoint_2m", "u_10m", "v_10m", "surface_pressure", "orography",
            "temperature_iso", "dewpoint_iso", "u_iso", "v_iso", "height_iso", "sbcape", "mlcape", "mucape",
            "dewpoint_500hpa", "temperature_925hpa", "geopotential_height_500hpa", "u_wind_250hpa",
            "srh_0_1km", "srh_0_3km", "stp_fixed", "ehi_0_1km",
        ] {
            assert!(kept(name), "the globe profile does not keep {name}");
        }
        for name in [
            "stp_effective", "wrf_effective_srh", "wrf_ebwd", "wrf_effective_cape", "wrf_slp", "wrf_t2", "wrf_pw",
            "wrf_wet_bulb_0", "tehi", "tts", "wrf_ship", "wrf_ctt", "wrf_snow_level_ft",
        ] {
            assert!(!kept(name), "the globe profile computes {name}, which no reader reads");
        }
        // The frame's own planes ride beside the set.
        assert!(options.keep_frame_planes);
        // `heavy` is carried, never invented.
        let heavy = KeepProfile::Globe.apply(WrfProcessOptions { heavy_ecape: true, ..WrfProcessOptions::default() });
        assert!(heavy.heavy_ecape);
        assert!(heavy.required_fields.as_ref().unwrap().iter().any(|name| wrf_process::is_heavy_plane_name(name)));
    }

    /// `--keep-planes`: a caller's own reader planes are computed under `globe` (the snow level of hex's high-ground
    /// map, left out by the profile alone), `all` is unchanged, and a heavy name is never let in without `--heavy`.
    #[test]
    fn keep_planes_adds_a_readers_planes_and_never_a_heavy_one() {
        let also = parse_keep_planes(" wrf_snow_level_ft,,ecape ,wrf_sst");
        assert_eq!(also, vec!["wrf_snow_level_ft", "ecape", "wrf_sst"]);
        let options = KeepProfile::Globe.apply_keeping(WrfProcessOptions::default(), &also);
        let planned = options.planned_store_fields();
        let selectors: Vec<String> = options.planned_store_selectors().into_iter().map(|s| s.key()).collect();
        let kept = |name: &str| planned.iter().any(|p| p == name) || selectors.iter().any(|s| s == name);
        assert!(kept("wrf_snow_level_ft"), "--keep-planes wrf_snow_level_ft is not computed under globe");
        assert!(!kept("stp_effective"), "--keep-planes widened the profile beyond what was asked");
        assert!(!options.required_fields.as_ref().unwrap().iter().any(|name| name == "ecape"));
        assert!(!options.heavy_ecape);
        let base = WrfProcessOptions::default();
        assert_eq!(KeepProfile::All.apply_keeping(base.clone(), &also), base);
        assert_eq!(KeepProfile::Globe.apply_keeping(base.clone(), &[]), KeepProfile::Globe.apply(base));
    }
}
