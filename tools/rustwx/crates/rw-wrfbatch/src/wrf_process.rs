//! Full WRF processing, updated from BowEcho v0.30.5's hardened model path.
//! Computes the model's 2D diagnostics (CAPE/severe/etc.) and isobaric
//! sounding volumes through `wrf-core::getvar`, then writes each WRF time as
//! one forecast-hour slot. Heavier than `local_import`, but produces the full
//! model field set.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{SystemTime, UNIX_EPOCH};

use rustwx_core::{
    CanonicalField, FieldSelector, GridProjection, GridShape, LatLonGrid, SelectedField2D,
};
use rw_store::{
    DerivedFieldInput, RwsExactTime, WrittenHour, write_hour_from_grid_with_derived,
    write_hour_from_grid_with_derived_exact,
};
use serde::{Deserialize, Serialize};

use crate::wrf_volumes::{
    IsoVolume, SurfaceFallback, build_iso_volumes, preflight_iso_volume_shape,
};
use wrf_core::variables::{VARS, VarDim};
use wrf_core::{ComputeOpts, VarOutput, WrfFile, getvar};
#[path = "derived_diagnostics.rs"]
mod derived_diagnostics;

#[derive(Debug)]
pub struct WrfProcessTask {
    pub label: String,
    pub rx: Receiver<WrfProcessMessage>,
}

/// Stable destination for one independently published `wrfout` from a live
/// simulation. Every frame from the same case carries the same case digest;
/// exact physical time selects a deterministic store slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveWrfTarget {
    pub case_sha256: String,
    pub storage_slot: u16,
    pub exact_time: RwsExactTime,
}

impl LiveWrfTarget {
    fn run_name(&self, options: &WrfProcessOptions) -> Result<String, String> {
        if self.case_sha256.len() != 64
            || !self
                .case_sha256
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit())
        {
            return Err("live simulation case identity must be a full SHA-256".to_string());
        }
        let origin = self.exact_time.origin_unix().ok_or_else(|| {
            "live simulation exact time cannot represent its initialization".to_string()
        })?;
        let stamp = chrono::DateTime::from_timestamp(origin, 0)
            .map(|time| time.format("%Y%m%d%H%M%S").to_string())
            .ok_or_else(|| "live simulation initialization is out of range".to_string())?;
        Ok(format!(
            "simulation_{stamp}_{}_{}_{}",
            &self.case_sha256[..16],
            processing_profile_suffix(options),
            crate::local_import::IMPORT_SCIENCE_SCHEMA_VERSION
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrfProcessOptions {
    #[serde(default = "default_true")]
    pub core_fields: bool,
    #[serde(default = "default_true")]
    pub diagnostics: bool,
    #[serde(default)]
    pub heavy_ecape: bool,
    #[serde(default = "default_true")]
    pub raw_extras: bool,
    /// Ingest every stored `(Time, south_north, west_east)` plane the file
    /// carries, including ones no catalog in this tree names.
    ///
    /// Default ON. It is what makes `--products var:wrf_<name>` able to
    /// reach a variable a user added to their own WRF Registry: without it
    /// the science route writes only its two fixed catalogs and the
    /// renderer refuses with `stored 2-D variable "wrf_<name>" does not
    /// exist`. Turning it OFF is a SPEED choice, not a correctness one —
    /// enumerating a file's variables needs the NetCDF metadata index that
    /// the wrf-core fast path otherwise never builds.
    #[serde(default = "default_true")]
    pub stored_planes: bool,
    #[serde(default)]
    pub only: Vec<String>,
    #[serde(default)]
    pub skip: Vec<String>,
    /// Explicit live-view profile: chart planes only, no sounding volumes.
    #[serde(default)]
    pub viewer_2d: bool,
    #[serde(default)]
    pub chart_selectors: Vec<FieldSelector>,
    /// Restrict diagnostic grids to the named renderer catalog. Core planes,
    /// raw input planes and sounding volumes retain their existing paths.
    #[serde(default)]
    pub named_products_only: bool,
    /// Exact snowfall baseline; absent means model initialization.
    #[serde(default)]
    pub snow_since: Option<String>,
    /// The store names the caller will read back, or `None` for the whole
    /// plan.  A render of NAMED products sets it to the union of what those
    /// products read ([`required_fields_for_products`]: every recipe's
    /// NEEDS selectors, a derived slug's own grid, a window's inputs, a
    /// `var:` plane) and every import phase then computes only those planes:
    /// the diagnostic loop, the reflectivity volume, the column planes, the
    /// isobaric volume build, the raw extras and the stored-plane sweep are
    /// each gated on it.  `orography` is always kept (a frame is never empty,
    /// and the catalog listing still answers), and the grid file carries the
    /// georeference the basemap is drawn on regardless.
    ///
    /// WHAT BREAKAGE THIS PREVENTS (gate law): `woof render RUN --products
    /// 2m_temperature` paid the whole import for one picture -- 14 s of a 15 s
    /// invocation on a 1000x1000x50 frame (open and index, 13 parcel
    /// diagnostics, the REFL_10CM volume, the isotherm and water-path columns,
    /// simulated IR, every raw 2-D field and a 442 MB store write) for 0.3 s of
    /// drawing.  `named_products_only` trims the diagnostic loop to a fixed set
    /// and leaves every other phase whole.
    #[serde(default)]
    pub required_fields: Option<Vec<String>>,
    /// With [`Self::required_fields`]: every plane the frame itself carries (the raw extras and the stored-plane
    /// sweep: a hex frame's `wrf_mpas_*` record planes, a user's own Registry fields) is kept as on the whole plan,
    /// whatever the required names, because it is read, not computed. Set by the `globe` keep profile
    /// ([`crate::keep_profile`]); off everywhere else, so no other plan changes.
    #[serde(default)]
    pub keep_frame_planes: bool,
    /// The `var:NAME@LEVEL` and `var:obs_radar_*` planes a render asks for
    /// (crate::wrf_level_planes, crate::observed_radar): computed on any
    /// plan, whole or scoped.  Empty, as on every plan that names none, no
    /// such plane is computed and the run key is unchanged.
    #[serde(default)]
    pub asked_planes: Vec<String>,
}

/// The computed-on-request planes a product list names (see
/// [`WrfProcessOptions::asked_planes`]).
pub fn asked_planes_for_products(products: &str) -> Vec<String> {
    let mut names: Vec<String> = products
        .split(',')
        .filter_map(|term| term.trim().strip_prefix("var:"))
        .filter(|name| {
            name.contains('@')
                || *name == crate::observed_radar::LOWEST_TILT
                || *name == crate::observed_radar::COMPOSITE
        })
        .map(str::to_string)
        .collect();
    names.sort();
    names.dedup();
    names
}

/// The store names a scoped import keeps whatever the products read.
const ALWAYS_REQUIRED_FIELDS: &[&str] = &["orography"];

/// How many split planes one wrf-core 2-D diagnostic may publish
/// ([`push_derived_output`]: `cloudfrac` three, the wind pairs two); the
/// required-field check asks every split name of a diagnostic, up to this.
const DIAGNOSTIC_SPLIT_LIMIT: usize = 8;

impl Default for WrfProcessOptions {
    fn default() -> Self {
        Self {
            core_fields: true,
            diagnostics: true,
            heavy_ecape: false,
            raw_extras: true,
            stored_planes: true,
            only: Vec::new(),
            skip: Vec::new(),
            viewer_2d: false,
            chart_selectors: Vec::new(),
            named_products_only: false,
            snow_since: None,
            required_fields: None,
            keep_frame_planes: false,
            asked_planes: Vec::new(),
        }
    }
}

impl WrfProcessOptions {
    fn needs_diagnostic_grid(&self, name: &str, store_name: &str) -> bool {
        !self.named_products_only
            || DIAGNOSTIC_CHART_PLANES
                .iter()
                .any(|(diagnostic, _, _)| *diagnostic == name)
            || rustwx_products::derived::store_derived_recipe_slugs().contains(&store_name)
    }

    pub fn normalized(mut self) -> Self {
        self.only = normalize_filter_tokens(self.only);
        self.skip = normalize_filter_tokens(self.skip);
        self.chart_selectors.sort_by_key(|selector| selector.key());
        self.chart_selectors.dedup();
        if let Some(required) = self.required_fields.take() {
            let mut names: Vec<String> = required
                .into_iter()
                .map(|name| name.trim().to_string())
                .filter(|name| !name.is_empty())
                .collect();
            names.extend(ALWAYS_REQUIRED_FIELDS.iter().map(|name| (*name).to_string()));
            // A canonical cloud-cover plane is a republished split of the
            // `cloudfrac` diagnostic: requiring the plane requires its source.
            for (_, derived_plane, field) in DIAGNOSTIC_CHART_PLANES {
                let key = FieldSelector::entire_atmosphere(field).key();
                if names.iter().any(|name| *name == key) {
                    names.push((*derived_plane).to_string());
                }
            }
            // Total cloud cover is the largest of the three layer planes (push_level_cloud_cover).
            let total = FieldSelector::entire_atmosphere(CanonicalField::TotalCloudCover).key();
            if names.iter().any(|name| *name == total) {
                names.extend(DIAGNOSTIC_CHART_PLANES.iter().map(|(_, derived_plane, _)| (*derived_plane).to_string()));
            }
            names.sort();
            names.dedup();
            self.required_fields = Some(names);
        }
        self
    }

    /// Whether a store name is one the caller will read: every name on a
    /// whole plan; on a scoped one the required names and the `approx_`
    /// surface fallback of a required exact plane (the fallback is written
    /// only when the exact plane cannot be).
    fn required_allows(&self, store_name: Option<&str>) -> bool {
        let Some(required) = &self.required_fields else {
            return true;
        };
        let Some(name) = store_name else {
            return true;
        };
        required.iter().any(|wanted| wanted == name)
            || name
                .strip_prefix("approx_")
                .is_some_and(|exact| required.iter().any(|wanted| wanted == exact))
    }

    /// Whether a wrf-core 2-D diagnostic is computed: the group and filter
    /// rules of [`Self::should_process`] on its unsplit store name, and on a
    /// scoped plan any store name it can publish -- its unsplit name or a
    /// split plane (`srh_0_1km` out of `srh`, `wrf_cloudfrac_low` out of
    /// `cloudfrac`).
    pub(crate) fn should_process_diagnostic(
        &self,
        wrf_name: &str,
        store_name: &str,
        group: WrfProductGroup,
    ) -> bool {
        self.filters_allow(wrf_name, Some(store_name), group)
            && (self.required_allows(Some(store_name))
                || (0..DIAGNOSTIC_SPLIT_LIMIT).any(|index| {
                    self.required_allows(Some(&derived_name(wrf_name, Some(index))))
                }))
    }

    /// Whether this hour builds the isobaric volumes: always on a whole
    /// plan; on a scoped one only when a required plane is an isobaric
    /// recipe plane, a sounding volume, or a surface plane the file cannot
    /// read directly (its lowest-model-level fallback comes out of the
    /// volume build).
    pub(crate) fn wants_isobaric_volumes(&self, file: &WrfFile) -> bool {
        let Some(required) = &self.required_fields else {
            return true;
        };
        required.iter().any(|name| {
            ISO_VOLUME_NAMES.contains(&name.as_str())
                || isobaric_recipe_selector_for_key(name).is_some()
                || surface_fallback_sources(name)
                    .is_some_and(|sources| sources.iter().any(|source| !file.has_var(source)))
        })
    }

    /// Whether the hour keeps its sounding volumes: always on a whole plan;
    /// on a scoped one only when a volume is required by name.
    pub(crate) fn keeps_sounding_volumes(&self) -> bool {
        match &self.required_fields {
            None => true,
            Some(required) => required
                .iter()
                .any(|name| ISO_VOLUME_NAMES.contains(&name.as_str())),
        }
    }

    /// Whether the 3-D fields most diagnostics start from are read up
    /// front for wrf-core's cache: always on a whole plan; on a scoped one
    /// only when a required plane needs the shared thermodynamic fields.
    /// Surface planes and geometric W skip it. A read skipped here is made by the first product that
    /// needs it, to the same values.
    pub(crate) fn wants_three_dimensional_prefetch(&self) -> bool {
        let Some(required) = &self.required_fields else {
            return true;
        };
        required.iter().any(|name| !surface_only_store_name(name)
            // W and composite reflectivity need none of the thermodynamic 3-D warm-up
            // (REFC/REFL_10CM reads its own field; fallback hydrometeor dbz still reads lazily).
            && !matches!(
                name.as_str(),
                "vertical_velocity_1km_agl"
                    | "vertical_velocity_3km_agl"
                    | COMPOSITE_REFLECTIVITY_STORE
            ))
    }

    /// Whether the stored-plane sweep (and the NetCDF index it needs) runs:
    /// the `stored_planes` option on a whole plan; on a scoped one only
    /// when a required name is one no catalog of this import publishes.
    pub(crate) fn wants_stored_planes(&self, file: &WrfFile) -> bool {
        if !self.stored_planes {
            return false;
        }
        let Some(required) = &self.required_fields else {
            return true;
        };
        if self.keep_frame_planes {
            return true;
        }
        let published = self.whole_plan_published(file);
        required.iter().any(|name| {
            !published.iter().any(|known| known == name)
                && !name.starts_with("approx_")
                && !ALWAYS_REQUIRED_FIELDS.contains(&name.as_str())
        })
    }

    /// Every store name the whole plan of these options could publish from `file` (catalog fields and selectors, and
    /// every wrf-core 2-D diagnostic name with its splits), whatever [`Self::required_fields`] says.
    pub(crate) fn whole_plan_published(&self, file: &WrfFile) -> Vec<String> {
        let whole = Self {
            required_fields: None,
            keep_frame_planes: false,
            ..self.clone()
        };
        let mut published: Vec<String> = whole.planned_store_fields_for(file);
        published.extend(
            whole
                .planned_store_selectors_for(file)
                .into_iter()
                .map(|selector| selector.key()),
        );
        for def in VARS {
            if def.dim != VarDim::TwoD {
                continue;
            }
            published.push(derived_name(def.name, None));
            published.extend((0..DIAGNOSTIC_SPLIT_LIMIT).map(|index| derived_name(def.name, Some(index))));
        }
        published
    }

    /// Whether a plane the frame itself carries (a raw extra, or a stored 2-D plane of the sweep) is kept: as
    /// [`Self::should_process`] for the Raw group, and on a scoped plan with [`Self::keep_frame_planes`] whatever the
    /// required names.
    pub(crate) fn should_keep_frame_plane(&self, wrf_name: &str, store_name: Option<&str>) -> bool {
        self.filters_allow(wrf_name, store_name, WrfProductGroup::Raw)
            && (self.keep_frame_planes || self.required_allows(store_name))
    }

    /// The store field names the current selection WOULD write, for the
    /// import UI's "what will be processed" preview. Mirrors the decisions in
    /// [`read_wrf_products`] using the same [`Self::should_process`] predicate
    /// and the same field catalogs, so the preview tracks the real output.
    /// This is a static plan (it never opens a file); a field a given `wrfout`
    /// happens not to carry is simply skipped at process time with a note.
    pub fn planned_store_fields(&self) -> Vec<String> {
        let mut names = Vec::new();
        for (wrf_name, store_name) in CORE_FIELD_CATALOG {
            if self.should_process(wrf_name, Some(store_name), WrfProductGroup::Core) {
                names.push((*store_name).to_string());
            }
        }
        // Isobaric sounding volumes ride along with the core group (they are
        // gated on `core_fields` in `read_wrf_products`).
        if self.viewer_2d {
            names.extend(self.chart_selectors.iter().map(|selector| selector.key()));
        } else if self.core_fields && self.keeps_sounding_volumes() {
            for iso in ISO_VOLUME_NAMES {
                names.push((*iso).to_string());
            }
        }
        for def in VARS {
            if def.dim != VarDim::TwoD || excluded_from_full_twod_pass(def.name) {
                continue;
            }
            let store_name = derived_name(def.name, None);
            let group = if is_heavy_wrf_diagnostic(&store_name) || is_heavy_wrf_diagnostic(def.name)
            {
                WrfProductGroup::Heavy
            } else {
                WrfProductGroup::Diagnostic
            };
            if self.needs_diagnostic_grid(def.name, &store_name)
                && self.should_process_diagnostic(def.name, &store_name, group) {
                names.push(store_name);
            }
        }
        for raw in RAW_EXTRA_CATALOG {
            let store_name = derived_name(raw, None);
            if self.should_keep_frame_plane(raw, Some(&store_name)) {
                names.push(store_name);
            }
        }
        names.extend(derived_diagnostics::planned_fields(self));
        names.extend(crate::wrf_column_planes::planned_store_fields(self));
        names.extend(crate::visibility::PRODUCTS.iter().filter(|(n,_,_)|crate::visibility::selected(self,n)).map(|(n,_,_)|n.to_string()));
        if self.should_process("SNOW_LEVEL_FT", Some("wrf_snow_level_ft"), WrfProductGroup::Raw) {
            names.push("wrf_snow_level_ft".to_string());
        }
        if self.should_process("PTYPE_RATE", Some(PRECIP_TYPE_RATE), WrfProductGroup::Raw) {
            names.push(PRECIP_TYPE_RATE.to_string());
        }
        names.extend(crate::snowfall::PRODUCTS.iter()
            .filter(|(name,field)| self.should_process(&FieldSelector::surface(*field).key(), Some(name), WrfProductGroup::Diagnostic))
            .map(|(name,_)| name.to_string()));
        names.extend(
            self.planned_store_selectors()
                .into_iter()
                .map(store_name_for_selector),
        );
        names.sort();
        names.dedup();
        names
    }

    /// The canonical SELECTORS the current selection would write: the
    /// question a product recipe asks.
    ///
    /// [`Self::planned_store_fields`] answers in store NAMES, and a
    /// recipe's requirements are selectors (`temperature_2m_agl`, not
    /// `temperature_2m`), so holding one against the other was a
    /// comparison of two vocabularies.  Measured on a real child it called
    /// `2m_temperature` and `500mb_height_winds` undrawable on a run that
    /// then drew 143 pictures of them, and that reading was retired.  This
    /// answers in the recipe's own vocabulary, from the same tables the
    /// writer reads: [`core_field_selector`] for the core planes, the
    /// isobaric recipe ladder the volumes publish,
    /// [`crate::wrf_column_planes::COLUMN_PLANE_CATALOG`], and the three
    /// layer cloud planes.  A selector a given wrfout cannot fill is
    /// skipped at process time with a note, exactly like a planned field.
    pub fn planned_store_selectors(&self) -> Vec<FieldSelector> {
        let mut selectors = Vec::new();
        selectors.extend(derived_diagnostics::planned_selectors(self));
        selectors.extend(rustwx_products::vertical::ROWS.iter().filter(|r| {
            let key = r.selector.key();
            self.should_process(&key, Some(&key), WrfProductGroup::Core)
        }).map(|r| r.selector));
        selectors.extend(winter_selectors().into_iter().filter(|(name, selector)|
            self.should_process(name, Some(&selector.key()), WrfProductGroup::Core))
            .map(|(_, selector)| selector));
        selectors.extend(crate::snowfall::PRODUCTS.iter()
            .filter(|(name,field)| self.should_process(&FieldSelector::surface(*field).key(), Some(name), WrfProductGroup::Diagnostic))
            .map(|(_,field)| FieldSelector::surface(*field)));
        for (wrf_name, store_name) in CORE_FIELD_CATALOG {
            if self.should_process(wrf_name, Some(store_name), WrfProductGroup::Core) {
                selectors.push(core_field_selector(store_name));
            }
        }
        let mut isobaric = |field: CanonicalField, level: u16| {
            let selector = FieldSelector::isobaric(field, level);
            let key = selector.key();
            if self.should_process(&key, Some(&key), WrfProductGroup::Core) {
                selectors.push(selector);
            }
        };
        if self.viewer_2d {
            for selector in &self.chart_selectors {
                if let rustwx_core::VerticalSelector::IsobaricHpa(level) = selector.vertical {
                    if ISOBARIC_RECIPE_LEVELS_HPA.contains(&level) {
                        isobaric(selector.field, level);
                    }
                }
            }
        } else if self.core_fields {
            for field in ISOBARIC_RECIPE_FIELDS {
                for level in ISOBARIC_RECIPE_LEVELS_HPA {
                    isobaric(field, level);
                }
            }
        }
        selectors.extend(crate::wrf_column_planes::planned_store_selectors(self));
        selectors.extend(crate::visibility::PRODUCTS.iter().filter(|(n,_,_)|crate::visibility::selected(self,n)).map(|(_,f,_)|FieldSelector::surface(*f)));
        for (diagnostic, _, field) in DIAGNOSTIC_CHART_PLANES {
            let source = derived_name(diagnostic, None);
            if self.needs_diagnostic_grid(diagnostic, &source)
                && self.should_process_diagnostic(diagnostic, &source, WrfProductGroup::Diagnostic)
            {
                let selector = FieldSelector::entire_atmosphere(field);
                let key = selector.key();
                if self.should_process(&key, Some(&key), WrfProductGroup::Diagnostic) {
                    selectors.push(selector);
                }
                // The total, from the same three layers (push_level_cloud_cover).
                let total = FieldSelector::entire_atmosphere(CanonicalField::TotalCloudCover);
                let key = total.key();
                if self.should_process(&key, Some(&key), WrfProductGroup::Diagnostic) {
                    selectors.push(total);
                }
            }
        }
        selectors.sort_by_key(|selector| selector.key());
        selectors.dedup();
        selectors
    }

    /// Add optional selectors only after inspecting this wrfout's variables.
    pub fn planned_store_selectors_for(&self, file: &WrfFile) -> Vec<FieldSelector> {
        let mut selectors = self.planned_store_selectors();
        selectors.extend(self.chem_rows_for(file).map(|row| row.selector));
        selectors.sort_by_key(|selector| selector.key());
        selectors.dedup();
        selectors
    }

    pub fn planned_store_fields_for(&self, file: &WrfFile) -> Vec<String> {
        let mut names = self.planned_store_fields();
        names.extend(self.chem_rows_for(file).map(|row| row.store_name.to_string()));
        names.sort();
        names.dedup();
        names
    }

    fn chem_rows_for<'a>(&'a self, file: &'a WrfFile) -> impl Iterator<Item = &'static ChemProductRow> + 'a {
        CHEM_CORE_FIELD_CATALOG.iter().chain(HAIL_CORE_FIELD_CATALOG.iter()).filter(move |row| {
            row.sources().any(|source| file.has_var(source))
                && self.should_process(row.source, Some(row.store_name), WrfProductGroup::Core)
        })
    }

    pub(crate) fn should_process(
        &self,
        wrf_name: &str,
        store_name: Option<&str>,
        group: WrfProductGroup,
    ) -> bool {
        self.filters_allow(wrf_name, store_name, group) && self.required_allows(store_name)
    }

    /// The group switches and the `only`/`skip` token grammar alone.
    fn filters_allow(
        &self,
        wrf_name: &str,
        store_name: Option<&str>,
        group: WrfProductGroup,
    ) -> bool {
        match group {
            WrfProductGroup::Core if !self.core_fields => return false,
            WrfProductGroup::Diagnostic if !self.diagnostics => return false,
            WrfProductGroup::Heavy if !self.heavy_ecape => return false,
            WrfProductGroup::Raw if !self.raw_extras => return false,
            _ => {}
        }

        let keys = product_filter_keys(wrf_name, store_name);
        if !self.only.is_empty()
            && !self
                .only
                .iter()
                .any(|token| keys.iter().any(|key| filter_token_matches(key, token)))
        {
            return false;
        }
        !self
            .skip
            .iter()
            .any(|token| keys.iter().any(|key| filter_token_matches(key, token)))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WrfProductGroup {
    Core,
    Diagnostic,
    Heavy,
    Raw,
}

/// Core 2D surface fields the heavy path writes, as `(WRF filter key, store
/// field name)`. Single source of truth for the `Core` group, shared by the
/// processor and the UI's planned-field preview so the two never drift.
/// `U10`/`V10` remain the public filter keys for compatibility, but their
/// canonical earth-relative values are split from one `uvmet10` diagnostic;
/// raw WRF U10/V10 are grid-relative and must never be published under the
/// canonical component names. `PSFC`/`apcp` are pushed by dedicated blocks but
/// still belong to the `Core` group (they check `should_process(.., Core)`).
const CORE_FIELD_CATALOG: &[(&str, &str)] = &[
    ("terrain", "orography"),
    ("t2", "temperature_2m"),
    ("dp2m", "dewpoint_2m"),
    ("rh2m", "relative_humidity_2m"),
    ("U10", "u_10m"),
    ("V10", "v_10m"),
    ("wspd10", "wind_speed_10m"),
    ("slp", "mslp"),
    ("PSFC", "surface_pressure"),
    ("pw", "pwat"),
    (COMPOSITE_REFLECTIVITY_FILTER, COMPOSITE_REFLECTIVITY_STORE),
    (REFLECTIVITY_1KM_FILTER, REFLECTIVITY_1KM_STORE),
    ("wa", "vertical_velocity_1km_agl"),
    ("wa", "vertical_velocity_3km_agl"),
    ("UP_HELI_MAX", "updraft_helicity_2to5km"),
    ("UP_HELI_MAX01", "updraft_helicity_0to1km"),
    ("UP_HELI_MAX02", "updraft_helicity_0to2km"),
    ("UP_HELI_MAX03", "updraft_helicity_0to3km"),
    ("apcp", "apcp"),
];

/// The low-level interval-max UH layers (`UP_HELI_MAX01/02/03`, HRRR/RRFS
/// names; WOOF uh-layers, 2026-11-02): (WRF variable, store name, bottom
/// m AGL, top m AGL). Read only from a file that carries the variable, so a
/// frame without them imports exactly as before, with no note.
const UH_LAYER_ROWS: [(&str, &str, u16, u16); 3] = [
    ("UP_HELI_MAX01", "updraft_helicity_0to1km", 0, 1000),
    ("UP_HELI_MAX02", "updraft_helicity_0to2km", 0, 2000),
    ("UP_HELI_MAX03", "updraft_helicity_0to3km", 0, 3000),
];

/// Optional core planes. The source-presence gate keeps chem-off plans and
/// selectors identical to the meteorological catalog. WRF-Chem writes PM2_5_DRY
/// and o3 on mass levels (Registry/registry.chem:1136,1584); level 1 is
/// the first plane, not a vertically interpolated 2 m value.
#[derive(Debug, Clone, Copy)]
pub struct ChemProductRow {
    pub source: &'static str,
    /// Further sources of the same quantity in the same units, summed with
    /// `source` where present: the coupled fire's bulk smoke
    /// (`SFIRE_SMOKE_SFC`, `SFIRE_SMOKE_COLUMN`) is smoke as much as the
    /// transported AQ row, so a fire run's smoke draws on the same map and
    /// a run carrying both draws their total.
    pub also: &'static [&'static str],
    pub store_name: &'static str,
    pub selector: FieldSelector,
    pub lowest_level: bool,
    pub scale: f32,
}

impl ChemProductRow {
    /// Every source this row reads, `source` first.
    pub fn sources(&self) -> impl Iterator<Item = &'static str> + '_ {
        std::iter::once(self.source).chain(self.also.iter().copied())
    }
}

pub const HAIL_CORE_FIELD_CATALOG: &[ChemProductRow] = &[
    ChemProductRow { source: "HAIL_MAXK1", also: &[], store_name: "hail_max_surface",
        selector: FieldSelector::surface(CanonicalField::HailMaxSurface), lowest_level: false, scale: 1000.0 },
    ChemProductRow { source: "HAIL_MAX2D", also: &[], store_name: "hail_max_column",
        selector: FieldSelector::surface(CanonicalField::HailMaxColumn), lowest_level: false, scale: 1000.0 },
    ChemProductRow { source: "HAIL_MAXK1_RUN", also: &[], store_name: "hail_max_surface_run",
        selector: FieldSelector::surface(CanonicalField::HailMaxSurfaceRun), lowest_level: false, scale: 1000.0 },
    ChemProductRow { source: "HAIL_MAX2D_RUN", also: &[], store_name: "hail_max_column_run",
        selector: FieldSelector::surface(CanonicalField::HailMaxColumnRun), lowest_level: false, scale: 1000.0 },
    ChemProductRow { source: "HAILCAST_DIAM_MAX", also: &[], store_name: "hail_max_hailcast",
        selector: FieldSelector::surface(CanonicalField::HailcastMax), lowest_level: false, scale: 1.0 },
    ChemProductRow { source: "HAILCAST_DIAM_MEAN", also: &[], store_name: "hail_max_hailcast_mean",
        selector: FieldSelector::surface(CanonicalField::HailcastMean), lowest_level: false, scale: 1.0 },
    ChemProductRow { source: "HAILCAST_DIAM_STD", also: &[], store_name: "hail_max_hailcast_std",
        selector: FieldSelector::surface(CanonicalField::HailcastStd), lowest_level: false, scale: 1.0 },
    ChemProductRow { source: "HAILCAST_RUNMAX", also: &[], store_name: "hail_max_hailcast_run",
        selector: FieldSelector::surface(CanonicalField::HailcastRun), lowest_level: false, scale: 1.0 },
];

pub const CHEM_CORE_FIELD_CATALOG: &[ChemProductRow] = &[
    ChemProductRow { source: "SMOKE_SFC", also: &["SFIRE_SMOKE_SFC"], store_name: "smoke_near_surface",
        selector: FieldSelector::height_agl(CanonicalField::SmokeMassDensity, 8),
        lowest_level: false, scale: 1.0e-9 },
    ChemProductRow { source: "SMOKE_COLUMN", also: &["SFIRE_SMOKE_COLUMN"], store_name: "smoke_column",
        selector: FieldSelector::entire_atmosphere(CanonicalField::ColumnIntegratedSmoke),
        lowest_level: false, scale: 1.0e-6 },
    ChemProductRow { source: "PM2_5_DRY", also: &[], store_name: "pm25_near_surface",
        selector: FieldSelector::surface(CanonicalField::Pm25Dry),
        lowest_level: true, scale: 1.0 },
    ChemProductRow { source: "AOD5502D", also: &[], store_name: "aod_550",
        selector: FieldSelector::entire_atmosphere(CanonicalField::AerosolOpticalDepth550),
        lowest_level: false, scale: 1.0 },
    ChemProductRow { source: "DUST_SFC", also: &[], store_name: "dust_near_surface",
        selector: FieldSelector::surface(CanonicalField::DustMassConcentration),
        lowest_level: false, scale: 1.0 },
    ChemProductRow { source: "o3", also: &[], store_name: "ozone_near_surface",
        selector: FieldSelector::surface(CanonicalField::OzoneConcentration),
        lowest_level: true, scale: 1000.0 },
];

/// The canonical selector each [`CORE_FIELD_CATALOG`] row is written under.
///
/// ONE declaration for the writer and the plan: [`read_wrf_products`]
/// writes every core plane under the selector this returns, and
/// [`WrfProcessOptions::planned_store_selectors`] plans the same one, so a
/// plan review and the store it predicts cannot name two different
/// selectors for one plane.  Every catalog row has an arm; the
/// `every_core_row_has_one_selector` test holds the two tables together.
pub(crate) fn core_field_selector(store_name: &str) -> FieldSelector {
    if let Some(row) = CHEM_CORE_FIELD_CATALOG.iter().chain(HAIL_CORE_FIELD_CATALOG.iter()).find(|row| row.store_name == store_name) {
        return row.selector;
    }
    match store_name {
        "orography" => FieldSelector::surface(CanonicalField::GeopotentialHeight),
        "temperature_2m" => FieldSelector::height_agl(CanonicalField::Temperature, 2),
        "dewpoint_2m" => FieldSelector::height_agl(CanonicalField::Dewpoint, 2),
        "relative_humidity_2m" => FieldSelector::height_agl(CanonicalField::RelativeHumidity, 2),
        "u_10m" => FieldSelector::height_agl(CanonicalField::UWind, 10),
        "v_10m" => FieldSelector::height_agl(CanonicalField::VWind, 10),
        "wind_speed_10m" => FieldSelector::height_agl(CanonicalField::WindSpeed, 10),
        "mslp" => FieldSelector::mean_sea_level(CanonicalField::PressureReducedToMeanSeaLevel),
        "surface_pressure" => FieldSelector::surface(CanonicalField::Pressure),
        "pwat" => FieldSelector::entire_atmosphere(CanonicalField::PrecipitableWater),
        COMPOSITE_REFLECTIVITY_STORE => composite_reflectivity_selector(),
        REFLECTIVITY_1KM_STORE => reflectivity_1km_selector(),
        "vertical_velocity_1km_agl" => FieldSelector::height_agl(CanonicalField::GeometricVerticalVelocity, 1000),
        "vertical_velocity_3km_agl" => FieldSelector::height_agl(CanonicalField::GeometricVerticalVelocity, 3000),
        "updraft_helicity_2to5km" => {
            FieldSelector::height_layer_agl(CanonicalField::UpdraftHelicity, 2000, 5000)
        }
        name if UH_LAYER_ROWS.iter().any(|(_, store, _, _)| *store == name) => {
            let (_, _, bottom, top) = UH_LAYER_ROWS
                .iter()
                .find(|(_, store, _, _)| *store == name)
                .copied()
                .unwrap();
            FieldSelector::height_layer_agl(CanonicalField::UpdraftHelicity, bottom, top)
        }
        "apcp" => FieldSelector::surface(CanonicalField::TotalPrecipitation),
        other => panic!("core store field {other:?} has no row in core_field_selector"),
    }
}

/// Chart planes use selector keys unless a shared writer table assigns a
/// public store name to that selector.
pub fn store_name_for_selector(selector: FieldSelector) -> String {
    if let Some((name,_)) = derived_diagnostics::PRODUCTS.iter().find(|(_,field)| FieldSelector::surface(*field)==selector) {
        return name.to_string();
    }
    if let Some((name,_)) = crate::snowfall::PRODUCTS.iter().find(|(_,field)| FieldSelector::surface(*field)==selector) {
        return name.to_string();
    }
    if let Some(row) = CHEM_CORE_FIELD_CATALOG.iter().chain(HAIL_CORE_FIELD_CATALOG.iter()).find(|row| row.selector == selector) {
        return row.store_name.to_string();
    }
    CORE_FIELD_CATALOG
        .iter()
        .find(|(_, name)| core_field_selector(name) == selector)
        .map(|(_, name)| *name)
        .or_else(|| {
            crate::wrf_column_planes::COLUMN_PLANE_CATALOG
                .iter()
                .find(|plane| plane.selector() == selector)
                .map(|plane| plane.store_name)
        })
        .map(str::to_string)
        .unwrap_or_else(|| selector.key())
}

/// The raw WRF variables a core surface plane is read from, for the planes
/// whose absence the volume build fills from the lowest model level
/// ([`fill_missing_surface`]); `None` for every other store name.
fn surface_fallback_sources(store_name: &str) -> Option<&'static [&'static str]> {
    let exact = store_name.strip_prefix("approx_").unwrap_or(store_name);
    match exact {
        "surface_pressure" => Some(&["PSFC"]),
        "temperature_2m" => Some(&["T2"]),
        "dewpoint_2m" => Some(&["T2", "Q2", "PSFC"]),
        "u_10m" => Some(&["U10"]),
        "v_10m" => Some(&["V10"]),
        _ => None,
    }
}

/// Whether a store name is a surface plane wrf-core reads straight off the
/// file's own 2-D variables, needing no 3-D field: the 2 m and 10 m planes,
/// the surface pressure, the rain totals, the raw extras.  Everything else
/// (sea-level pressure, precipitable water, reflectivity, every parcel
/// diagnostic, every column and isobaric plane) starts from a 3-D field.
fn surface_only_store_name(store_name: &str) -> bool {
    matches!(
        store_name,
        "orography"
            | "temperature_2m"
            | "dewpoint_2m"
            | "relative_humidity_2m"
            | "u_10m"
            | "v_10m"
            | "wind_speed_10m"
            | "surface_pressure"
            | "apcp"
            | "updraft_helicity_2to5km"
            | "updraft_helicity_0to1km"
            | "updraft_helicity_0to2km"
            | "updraft_helicity_0to3km"
            | "heat_index_2m"
            | "wind_chill_2m"
            | "apparent_temperature_2m"
            | "wetbulb_2m"
            | "fire_weather_composite"
            | "vpd_2m"
    ) || RAW_EXTRA_CATALOG
        .iter()
        .any(|raw| derived_name(raw, None) == store_name)
}

/// The store names a render of these products reads, or `None` when the
/// request cannot be scoped: a group keyword (`all`, `direct`, `derived`,
/// `windowed`), or a term no lane of this build classifies.
///
/// One rule, in the recipe's own vocabulary: a direct recipe's NEEDS
/// selectors ([`rustwx_models::plot_recipe_store_requirements`]) through
/// [`store_name_for_selector`], the writer's own naming; a derived recipe
/// its slug-named grid (and `theta_e_2m_10m_winds` the 10 m wind planes its
/// barb overlay fetches); a window its input selectors; a `var:` request the
/// plane it names.  A requirement with no canonical selector is left out:
/// no store can resolve it, so the recipe skips whatever is imported.
pub fn required_fields_for_products(products: &str) -> Option<Vec<String>> {
    use rustwx_products::windowed::HrrrWindowedProduct;

    let mut derived = rustwx_products::derived::store_derived_recipe_slugs();
    derived.extend(rustwx_products::derived::store_heavy_recipe_slugs());
    let mut names = Vec::new();
    // The standard maps are a closed set too: their import holds what those maps read, not the whole plan.
    let standard = |term: &str, windows: bool| -> Vec<&'static str> {
        use rustwx_products::standard_maps::{STANDARD_KEYWORD, STANDARD_MAPS, STANDARD_WINDOWS_KEYWORD};
        let wanted = term == if windows { STANDARD_WINDOWS_KEYWORD } else { STANDARD_KEYWORD };
        let is_window = |slug: &str| HrrrWindowedProduct::from_slug(slug).is_some();
        let mut maps: Vec<&'static str> =
            STANDARD_MAPS.iter().copied().filter(|slug| wanted && (!windows || is_window(slug))).collect();
        // The type map of the set is drawn from the one plane of type and rate, which its slug does not name.
        if maps.contains(&"precipitation_type") {
            maps.push("var:wrf_precip_type_rate");
        }
        maps
    };
    let terms: Vec<&str> = products
        .split(',')
        .map(str::trim)
        .filter(|term| !term.is_empty())
        .flat_map(|term| {
            let maps = [standard(term, false), standard(term, true)].concat();
            if maps.is_empty() { vec![term] } else { maps }
        })
        .collect();
    for term in terms {
        // The windowed group is a closed set of windows: it scopes to what
        // every one of them reads, so the end-of-run windowed pass imports
        // a handful of 2-D planes per frame, not the whole frame.
        if term == "windowed" {
            for product in HrrrWindowedProduct::supported_products() {
                names.extend(window_input_names(*product));
            }
            continue;
        }
        if matches!(term, "all" | "direct" | "derived" | "heavy") {
            return None;
        }
        if let Some(name) = term.strip_prefix("var:") {
            names.push(name.to_string());
        } else if let Ok(requirements) = rustwx_models::plot_recipe_store_requirements(term) {
            names.extend(
                requirements
                    .into_iter()
                    .filter_map(|requirement| requirement.selector)
                    .map(store_name_for_selector),
            );
        } else if shared_light_recipe_slugs().contains(&term) {
            // The shared recipe lane reads the hour's volumes and surface planes: the whole hour.
            return None;
        } else if derived.iter().any(|slug| *slug == term) {
            names.push(term.to_string());
            if term == "theta_e_2m_10m_winds" {
                names.push("u_10m".to_string());
                names.push("v_10m".to_string());
            }
        } else if let Some(product) = HrrrWindowedProduct::from_slug(term) {
            names.extend(window_input_names(product));
        } else {
            return None;
        }
    }
    names.sort();
    names.dedup();
    Some(names)
}

/// The store names one window reads: its recipe selectors and every plane
/// the windowed store may read for it, fallbacks included
/// ([`rusty_weather::render_all::windowed_store::window_store_reads`]).
fn window_input_names(product: rustwx_products::windowed::HrrrWindowedProduct) -> Vec<String> {
    let mut names: Vec<String> = product
        .input_selectors()
        .into_iter()
        .map(store_name_for_selector)
        .collect();
    names.extend(
        rusty_weather::render_all::windowed_store::window_store_reads(product)
            .into_iter()
            .map(str::to_string),
    );
    names
}

/// The interpolated volumes whose recipe levels are published as
/// isobaric selector planes, and the canonical field each one is.  Read
/// by the writer ([`push_isobaric_recipe_planes`]) and the plan alike.
const ISOBARIC_RECIPE_VOLUMES: [(&str, CanonicalField); 7] = [
    ("temperature_iso", CanonicalField::Temperature),
    ("dewpoint_iso", CanonicalField::Dewpoint),
    ("u_iso", CanonicalField::UWind),
    ("v_iso", CanonicalField::VWind),
    ("height_iso", CanonicalField::GeopotentialHeight),
    ("rh_chart_levels", CanonicalField::RelativeHumidity),
    ("avo_chart_levels", CanonicalField::AbsoluteVorticity),
];

/// The chart-level selector whose store name is `key`, among the fields
/// and levels [`push_isobaric_recipe_planes`] publishes; `None` for any
/// other name. A `var:` request names a plane by its store name, and the
/// 2-D viewer builds isobaric planes only for the selectors it is handed.
pub(crate) fn isobaric_recipe_selector_for_key(key: &str) -> Option<FieldSelector> {
    ISOBARIC_RECIPE_FIELDS
        .iter()
        .flat_map(|field| {
            ISOBARIC_RECIPE_LEVELS_HPA
                .iter()
                .map(|level| FieldSelector::isobaric(*field, *level))
        })
        .find(|selector| selector.key() == key)
}

/// The canonical fields [`ISOBARIC_RECIPE_VOLUMES`] publishes.
const ISOBARIC_RECIPE_FIELDS: [CanonicalField; 7] = [
    ISOBARIC_RECIPE_VOLUMES[0].1,
    ISOBARIC_RECIPE_VOLUMES[1].1,
    ISOBARIC_RECIPE_VOLUMES[2].1,
    ISOBARIC_RECIPE_VOLUMES[3].1,
    ISOBARIC_RECIPE_VOLUMES[4].1,
    ISOBARIC_RECIPE_VOLUMES[5].1,
    ISOBARIC_RECIPE_VOLUMES[6].1,
];

/// Diagnostic outputs republished under canonical entire-atmosphere
/// selectors: (source diagnostic, split store plane, canonical field).
/// The named import, field plan and writer share these dependency rows.
/// Total cloud cover has no row of its own: it is the largest of the three
/// (`push_level_cloud_cover`).
const DIAGNOSTIC_CHART_PLANES: [(&str, &str, CanonicalField); 3] = [
    (
        "cloudfrac",
        "wrf_cloudfrac_low",
        CanonicalField::LowCloudCover,
    ),
    (
        "cloudfrac",
        "wrf_cloudfrac_mid",
        CanonicalField::MiddleCloudCover,
    ),
    (
        "cloudfrac",
        "wrf_cloudfrac_high",
        CanonicalField::HighCloudCover,
    ),
];

/// The model's own layer cloud fractions (0 to 1) that stand in for the cloud-cover chart planes on a frame with no
/// 3-D state to diagnose them from: (canonical field, the record planes that carry it, first present wins).
/// `MPAS_CLDFRAC_*_UPP` are MPAS's own cloud-layer diagnostics, where a model's diag stream writes them;
/// `MPAS_CLDFRAC_BL_*` are the layer maxima of the boundary-layer scheme's cloud fraction (`cldfrac_bl`, the one
/// model-level cloud fraction a hex diag stream carries today), written beside the diag fields by the keeper:
/// total = the column, low = below 2 km above the ground, middle = 2 to 6 km, high = above 6 km.
/// A new source of the same four fields is a name in a row here.
const MODEL_OWN_CLOUD_COVER: [(CanonicalField, [&str; 2]); 4] = [
    (CanonicalField::TotalCloudCover, ["MPAS_CLDFRAC_TOT_UPP", "MPAS_CLDFRAC_BL_TOT"]),
    (CanonicalField::LowCloudCover, ["MPAS_CLDFRAC_LOW_UPP", "MPAS_CLDFRAC_BL_LOW"]),
    (CanonicalField::MiddleCloudCover, ["MPAS_CLDFRAC_MID_UPP", "MPAS_CLDFRAC_BL_MID"]),
    (CanonicalField::HighCloudCover, ["MPAS_CLDFRAC_HIGH_UPP", "MPAS_CLDFRAC_BL_HIGH"]),
];

/// The cloud layers of the four cloud-cover planes, in metres above the ground at a model level's mass point: low
/// below 2 km, middle 2 to 6 km, high above (the globe cloud layer's bounds, 25 Nov 2026).
pub(crate) const CLOUD_LAYER_TOPS_AGL_M: [f64; 2] = [2000.0, 6000.0];

/// Diagnosed cloud fraction (0 to 1) at one model level, Xu and Randall (1996), J. Atmos. Sci. 53, 3084-3102:
/// RH^0.25 (1 - exp(-100 l / ((1 - RH) r_s)^0.49)), l = cloud water + cloud ice (kg/kg), RH = r / r_s over water at
/// or above 0 C and over ice below (Magnus). The same statements and constants as the Regional route's post,
/// `rw_post::group_d::column::cloud_fraction` (its diagnosed fraction when a history has no CLDFRA), from the paper.
/// Missing input gives missing.
pub(crate) fn xu_randall_cloud_fraction(p_pa: f64, t_k: f64, qv: f64, qc: f64, qi: f64) -> f64 {
    const EPS: f64 = 287.0 / 461.6;
    if !(p_pa.is_finite() && t_k.is_finite() && qv.is_finite() && qc.is_finite() && qi.is_finite()) {
        return f64::NAN;
    }
    let l = qc.max(0.0) + qi.max(0.0);
    let tc = t_k - 273.15;
    let es = if tc >= 0.0 {
        610.94 * (17.625 * tc / (tc + 243.04)).exp()
    } else {
        611.21 * (22.587 * tc / (tc + 273.86)).exp()
    };
    if !(p_pa > es) {
        return if l > 0.0 { 1.0 } else { 0.0 };
    }
    let rs = EPS * es / (p_pa - es);
    let rh = qv / rs;
    if rh >= 1.0 {
        return 1.0;
    }
    if !(rh > 0.0) || !(l > 0.0) {
        return 0.0;
    }
    let arg = 100.0 * l / ((1.0 - rh) * rs).powf(0.49);
    (rh.powf(0.25) * (1.0 - (-arg).exp())).clamp(0.0, 1.0)
}

/// One level's cloud fraction (0 to 1) for the cloud-cover planes: the model's own (CLDFRA) where the frame carries
/// it, as it is (clamped to 0..1); else the larger of the diagnosed fraction and the boundary-layer scheme's
/// (CLDFRA_BL) where that is carried; else the diagnosed fraction; missing when there is none.
///
/// The cover a map shows is the cloud the model's own radiation saw, and on every route that writes both fields the
/// written CLDFRA already is the radiation's combination of the grid-scale and boundary-layer fractions, so it is
/// used as written and CLDFRA_BL is never combined with it again (doing so would mix the radiation call's fraction
/// with the boundary layer's later state):
/// - gpuwm (ArWen, WRF physics), MYNN with icloud_bl=1: `gpuwm/core/mynn_radiation.py:94-96` (and `:144` for
///   gsd_41) sets the radiation's fraction to CLDFRA_BL after the first step (WRF `module_radiation_driver.F:1403-1414`,
///   `CLDFRA(i,k,j)=CLDFRA_BL(i,k,j)` at :1410), and `gpuwm/io/history_layout.py:861-867` writes that array as CLDFRA;
/// - hex MPAS-A v8.4.2 with `config_hex_icloud_bl` (the hrrr-like profiles): `hexcore/mpasphys/radshared_v842.py:36`
///   (`merge_mynn_bl_clouds`, the same WRF lines) inside `cloudiness_slot`, which writes the merged fraction to
///   `diag_physics.cldfrac` at `radshared_v842.py:753`, the history's `cldfrac`;
/// - hex RRFS physics, `cld_fraction_mynn`: the `cloud_from` kernel (`hexcore/mpasphys/rrfs/radiation_rrfs.py:59-75`;
///   `:66` takes CLDFRA_BL where above 0.001 after the first step, then the Grell-Freitas-Li convective fraction is
///   added, capped at 1), written to `diag.cldfrac` at `radiation_rrfs.py:350`.
///
/// Routes whose radiation does not use CLDFRA_BL keep their own CLDFRA as it is too: hex MPAS-A v8.4.2 suites without
/// `config_hex_icloud_bl` (convection_permitting, mesoscale_reference: `cld_fraction` or `cld_fraction_thompson`
/// alone). A frame that carries CLDFRA_BL without CLDFRA (a history asked for `cldfrac_bl` alone on such a route)
/// keeps the diagnosis raised to it.
pub(crate) fn level_cloud_fraction(model_own: Option<f64>, boundary_layer: Option<f64>, diagnosed: Option<f64>) -> f64 {
    match (model_own, diagnosed) {
        (Some(own), _) => if own.is_finite() { own.clamp(0.0, 1.0) } else { f64::NAN },
        (None, Some(d)) => match boundary_layer {
            Some(bl) if bl.is_finite() => d.max(bl.clamp(0.0, 1.0)),
            _ => d,
        },
        (None, None) => f64::NAN,
    }
}

/// Low, middle, high and total cloud cover of one column, in percent, from its levels' cloud fractions (0 to 1) and
/// heights above the ground: each layer the largest fraction of its levels (maximum overlap within a layer), the total
/// the three combined by random overlap, 1 - (1 - L)(1 - M)(1 - H) (maximum-random overlap). A column with any level
/// missing is missing.
pub(crate) fn column_cloud_cover(levels: usize, fraction: impl Fn(usize) -> f64, height_agl: impl Fn(usize) -> f64) -> [f32; 4] {
    let mut layer = [0.0_f64; 3];
    for k in 0..levels {
        let (f, z) = (fraction(k), height_agl(k));
        if !f.is_finite() || !z.is_finite() {
            return [f32::NAN; 4];
        }
        let i = if z < CLOUD_LAYER_TOPS_AGL_M[0] { 0 } else if z < CLOUD_LAYER_TOPS_AGL_M[1] { 1 } else { 2 };
        layer[i] = layer[i].max(f.clamp(0.0, 1.0));
    }
    let total = 1.0 - (1.0 - layer[0]) * (1.0 - layer[1]) * (1.0 - layer[2]);
    [layer[0], layer[1], layer[2], total].map(|v| (100.0 * v) as f32)
}

/// Low, middle, high and total "cloud" of one column as yes/no, 100 or 0: a layer is 100 where any of its levels
/// holds cloud water or ice above 1e-6 kg/kg (the threshold of the Regional post's cloud base and wrf-core's cloud
/// diagnostics), the total 100 where any layer is. A column with any level missing is missing.
pub(crate) fn column_condensate_presence(levels: usize, condensate: impl Fn(usize) -> f64, height_agl: impl Fn(usize) -> f64) -> [f32; 4] {
    let mut layer = [false; 3];
    for k in 0..levels {
        let (c, z) = (condensate(k), height_agl(k));
        if !c.is_finite() || !z.is_finite() {
            return [f32::NAN; 4];
        }
        let i = if z < CLOUD_LAYER_TOPS_AGL_M[0] { 0 } else if z < CLOUD_LAYER_TOPS_AGL_M[1] { 1 } else { 2 };
        layer[i] |= c > 1.0e-6;
    }
    let total = layer.iter().any(|l| *l);
    [layer[0], layer[1], layer[2], total].map(|v| if v { 100.0 } else { 0.0 })
}

/// Low, middle, high and total cloud cover from the frame's model levels, stored as the four cloud-cover chart planes
/// (each only where the import wrote none). The cloud fraction of a level is the model's own when the frame carries it
/// (CLDFRA: MPAS `cldfrac`, WRF CLDFRA), else the larger of the Xu and Randall (1996) diagnosis and the boundary-layer
/// scheme's fraction (CLDFRA_BL, MPAS `cldfrac_bl`) where the frame carries that, else the diagnosis alone
/// ([`xu_randall_cloud_fraction`], [`column_cloud_cover`]). A frame that carries the model's own layer covers
/// (MPAS_CLDFRAC_*_UPP) or no 3-D state is left to [`push_model_own_planes`].
/// THE BREAKAGE THIS PREVENTS (globe, fresh 6 h hex run, 26 Nov 2026): the cloud products were wrf-core `cloudfrac`'s
/// 0 or 100 per layer (cloud water or ice anywhere in it), so Cloud Cover was a hard-edged mask under a 10-100 %
/// legend; the run's history carries no cloud fraction of its own.
fn push_level_cloud_cover(
    fields: &mut WrfHourFields,
    file: &WrfFile,
    timeidx: usize,
    grid: &LatLonGrid,
    projection: Option<GridProjection>,
    options: &WrfProcessOptions,
) {
    use rayon::prelude::*;
    let fields_out = [
        CanonicalField::LowCloudCover,
        CanonicalField::MiddleCloudCover,
        CanonicalField::HighCloudCover,
        CanonicalField::TotalCloudCover,
    ];
    let wanted: Vec<bool> = fields_out
        .iter()
        .map(|field| {
            let key = FieldSelector::entire_atmosphere(*field).key();
            !fields.canonical.iter().any(|(stored, _)| *stored == key)
                && options.should_process(&key, Some(&key), WrfProductGroup::Diagnostic)
        })
        .collect();
    if !wanted.iter().any(|w| *w) {
        return;
    }
    if ["MPAS_CLDFRAC_LOW_UPP", "MPAS_CLDFRAC_MID_UPP", "MPAS_CLDFRAC_HIGH_UPP"].iter().all(|v| file.has_var(v)) {
        return;
    }
    let cells = grid.lat_deg.len();
    let nz = file.nz;
    let volume = |name: &str, units: Option<&str>| -> Result<Vec<f64>, String> {
        let out = compute_var(file, name, timeidx, units)?;
        if out.shape != [nz, file.ny, file.nx] || out.data.len() != nz * cells {
            return Err(format!("{name}: expected [{nz}, {}, {}], got {:?}", file.ny, file.nx, out.shape));
        }
        Ok(out.data)
    };
    let model_own = file.has_var("CLDFRA").then(|| volume("CLDFRA", None)).transpose();
    let boundary_layer = file.has_var("CLDFRA_BL").then(|| volume("CLDFRA_BL", None)).transpose();
    let inputs = (|| -> Result<_, String> {
        Ok((
            volume("height_agl", Some("m"))?,
            model_own?,
            boundary_layer?,
        ))
    })();
    let (height, model_own, boundary_layer) = match inputs {
        Ok(v) => v,
        Err(why) => {
            fields.notes.push(format!("cloud cover from the model levels unavailable: {why}"));
            return;
        }
    };
    // (diagnosed fraction, condensate qc + qi) on every level, when the frame has no cloud fraction of its own.
    let diagnosed = if model_own.is_none() {
        let read = (|| -> Result<_, String> {
            Ok((
                volume("pres", Some("Pa"))?,
                volume("temp", Some("K"))?,
                volume("QVAPOR", None)?,
                volume("QCLOUD", None)?,
                cloud_ice_or_none(file.has_var("QICE"), nz * cells, || volume("QICE", None))?,
            ))
        })();
        match read {
            Ok((p, t, qv, qc, qi)) => {
                let fraction = (0..nz * cells)
                    .into_par_iter()
                    .map(|j| xu_randall_cloud_fraction(p[j], t[j], qv[j], qc[j], qi[j]))
                    .collect::<Vec<f64>>();
                let condensate = qc.iter().zip(&qi).map(|(c, i)| c.max(0.0) + i.max(0.0)).collect::<Vec<f64>>();
                Some((fraction, condensate))
            }
            Err(why) => {
                fields.notes.push(format!("cloud cover from the model levels unavailable: {why}"));
                return;
            }
        }
    } else {
        None
    };
    let source = match (&model_own, &boundary_layer) {
        (Some(_), _) => "the model's own cloud fraction (CLDFRA)",
        (None, Some(_)) => {
            "the larger of the Xu and Randall (1996) fraction from humidity and cloud water and ice, and the \
             boundary-layer scheme's (CLDFRA_BL)"
        }
        (None, None) => "the Xu and Randall (1996) fraction from humidity and cloud water and ice (no model cloud fraction in the frame)",
    };
    let fraction_at = |j: usize| -> f64 {
        level_cloud_fraction(
            model_own.as_ref().map(|own| own[j]),
            boundary_layer.as_ref().map(|bl| bl[j]),
            diagnosed.as_ref().map(|(d, _)| d[j]),
        )
    };
    let mut columns: Vec<[f32; 4]> = (0..cells)
        .into_par_iter()
        .map(|i| column_cloud_cover(nz, |k| fraction_at(k * cells + i), |k| height[k * cells + i]))
        .collect();
    let mut how = format!(
        "cloud cover (low, middle, high, total) from the model levels: {source}; low below 2 km above the ground, \
         middle 2 to 6 km, high above, each the largest level fraction in it; total by maximum-random overlap, \
         1 - (1 - L)(1 - M)(1 - H)"
    );
    // A frame with no cloud fraction of its own (neither CLDFRA nor CLDFRA_BL) is stored as yes/no: cloud water or
    // ice in the layer, 100, or none, 0 (column_condensate_presence); the maps then say "yes/no", not a percentage
    // (rustwx_products::plot_design::cloud_plane_is_yes_no). On such a run the Xu and Randall diagnosis is a mask from
    // the first forecast hour (cloudy levels saturated: 0.2 % of cloudy columns graded at F001 and 1.5 % at F006 on the
    // fresh 6 h hex run); only its analysis hour was graded (30 %). Every hour takes the same form, so a run's maps
    // and their one legend agree. The planes say which form they are in their units (cloud_cover_units): the
    // renderer draws yes/no from that, never from the values.
    let units = cloud_cover_units(model_own.is_some(), boundary_layer.is_some());
    if let (None, None, Some((_, condensate))) = (&model_own, &boundary_layer, &diagnosed) {
        columns = (0..cells)
            .into_par_iter()
            .map(|i| column_condensate_presence(nz, |k| condensate[k * cells + i], |k| height[k * cells + i]))
            .collect();
        how = "cloud (low, middle, high, total) as yes/no: this frame carries no cloud fraction (no CLDFRA or \
               CLDFRA_BL), so each plane is 100 where its layer holds cloud water or ice (qc + qi > 1e-6 kg/kg) and 0 \
               where it holds none; low below 2 km above the ground, middle 2 to 6 km, high above, total any"
            .to_string();
    }
    for (n, field) in fields_out.iter().enumerate() {
        if !wanted[n] {
            continue;
        }
        let selector = FieldSelector::entire_atmosphere(*field);
        let values: Vec<f32> = columns.iter().map(|c| c[n]).collect();
        push_canonical_values(fields, grid, projection.clone(), &selector.key(), selector, units, values);
    }
    fields.notes.push(how);
}

/// The cloud ice of a frame's levels: QICE where the frame carries it, else zero on every level. A microphysics
/// scheme with no ice category (WRF Kessler, mp_physics=1; a warm-rain history) writes no QICE, and its cloud is its
/// cloud water alone, as wrf-core's cloud diagnostics read it (`diag/cloud.rs`: an absent QICE is zeros).
/// THE BREAKAGE THIS PREVENTS: the cloud cover read QICE as required, so a frame without it lost all four cloud-cover
/// maps (low, middle, high, total) with only an import note, where the release before drew them from its cloud water.
pub(crate) fn cloud_ice_or_none(
    has_qice: bool,
    len: usize,
    read: impl FnOnce() -> Result<Vec<f64>, String>,
) -> Result<Vec<f64>, String> {
    if has_qice { read() } else { Ok(vec![0.0; len]) }
}

/// The units of the four cloud-cover planes, by what the frame carries: a fraction ("%") when it has the model's own
/// cloud fraction (CLDFRA) or the boundary-layer scheme's (CLDFRA_BL), else yes/no
/// ([`rustwx_models::CLOUD_YES_NO_UNITS`]). It is decided by the frame's fields, which every hour of a run shares,
/// never by the values.
/// THE BREAKAGE THIS PREVENTS (globe, 60 km hex run with `--history-field cldfrac --history-field cldfrac_bl`, 27 Nov
/// 2026): F000's cloud fraction is 0 everywhere (radiation has not run), the renderer took the all-0 plane for a mask
/// and drew F000 yes/no, and the globe served that style for every hour: graded cover read as yes/no.
pub(crate) fn cloud_cover_units(model_own: bool, boundary_layer: bool) -> &'static str {
    if model_own || boundary_layer { "%" } else { rustwx_models::CLOUD_YES_NO_UNITS }
}

/// A model's convective inhibition as the CIN planes hold it: negative (or zero), whichever sign the model wrote it
/// with. A missing value stays missing.
fn model_cin_negative(value: f32) -> f32 {
    if value.is_finite() { -value.abs() } else { f32::NAN }
}

/// A layer cloud fraction (0 to 1) as the cloud-cover planes hold it: percent, 0 to 100. A missing value stays
/// missing.
fn cloud_fraction_percent(values: Vec<f32>) -> Vec<f32> {
    values.into_iter().map(|v| if v.is_finite() { (v * 100.0).clamp(0.0, 100.0) } else { f32::NAN }).collect()
}

/// Isobaric sounding volumes written alongside the `Core` group (skew-T
/// columns). 3D `pressure3d` store variables, not 2D fields.
const ISO_VOLUME_NAMES: &[&str] = &[
    "temperature_iso",
    "dewpoint_iso",
    "u_iso",
    "v_iso",
    "height_iso",
];

/// Raw WRF model outputs pulled verbatim (no `getvar` diagnostic) for the
/// `Raw` extras group. Single source of truth shared by the processor loop and
/// the planned-field preview.
///
/// Public so `tests/engine_precipitation_catalog.rs` can hold it to the
/// engine's own precipitation inventory
/// (gpuwm/physics_consumer_export_v1.json).
pub const RAW_EXTRA_CATALOG: &[&str] = &[
    "ALBEDO",
    // The live albedo of a run with the sun-angle albedo (alb_sol = 1, the
    // HRRR suite), whose ALBEDO stays at the start's value.
    "ALBSOL",
    "PBLH",
    "HFX",
    "LH",
    "SWDOWN",
    "SWDDNI",
    "SWDDIR",
    "SWDDIF",
    "GLW",
    "OLR",
    "TSK",
    "SST",
    "SNOWNC",
    "GRAUPELNC",
    // Hail accumulator. The engine writes HAILNC for every run
    // (gpuwm/io/wrf_output_schema.py PRECIPITATION_OUTPUT_FIELDS) and two
    // shipped schemes fill it -- Milbrandt-Yau mp=9 and NSSL-2 mp=18 --
    // but it had no catalog row, so it was absent from the planned-field
    // preview and reached a panel only through the stored-plane fallback
    // on the generic ramp (audit R-053). `engine_precipitation_catalog.rs`
    // holds this list to the engine's own inventory.
    //
    // Its unit comes from the file (the raw-extras loop in
    // `read_wrf_products` reads the units attribute), not from wrf-core's
    // raw-name fallback table: WRF's Registry declares HAILNC in mm
    // (Registry.EM_COMMON:1592) and every wrfout this renderer reads --
    // stock WRF's and ArWen's alike -- carries that attribute, which is
    // what the viewer's QPF palette arm matches on. The fallback table
    // lives under `vendor/crates-io`, which VENDOR.md forbids editing
    // (each crate carries a `.cargo-checksum.json` cargo validates at
    // build time), so the row that would have been added there is
    // deliberately not.
    "HAILNC",
    "WSPD10MAX",
    "UP_HELI_MAX",
    // Column extremes of vertical velocity. The same family as the two
    // above -- WRF Registry column/period maxima carried verbatim -- and
    // the only way a SURFACE snapshot's updraft reaches a panel at all,
    // since such a file has no profile to take a maximum over. gpuwm's
    // tile-streamed lane publishes its own instantaneous column extremes
    // under these names and states the window divergence in a global
    // attribute of its own.
    "W_UP_MAX",
    "W_DN_MAX",
];

const PROFILE_FNV64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const PROFILE_FNV64_PRIME: u64 = 0x0000_0100_0000_01b3;
/// WRF-specific science marker. Keep this in the processing profile and the
/// writer provenance so a reflectivity-method change cannot silently replace
/// an older imported run. v5: raw extras carry the file's own units, so an
/// import that stored HAILNC or UP_HELI_MAX with no unit is not reused.
/// v7 (two lines, merged in 2.9.4): hail extras and fixed-height W planes,
/// including to a full import. v8 carries both, so an import made by
/// either v7 alone is not reused. v9: a frame whose REFC holds more than its
/// volume draws its composite from REFC (`composite_draws_refc`), so an import
/// that took such a frame's composite from the volume is not reused.
/// v10: a frame with no cloud fraction stores its four cloud planes in [`rustwx_models::CLOUD_YES_NO_UNITS`], not
/// "%" ([`cloud_cover_units`]); a store whose run manifest names an older writer may hold yes/no cloud stored as "%"
/// ([`old_store_cloud_mask`]).
/// v11 (3.0.20): the satellite picture sees snow, graupel and thin cloud, the gust is the GRIB2 file's, and wet-bulb
/// globe temperature takes a gusty wind, so an import that stored the old planes is not reused.
const WRF_PROCESS_SCIENCE_MARKER: &str = "wrf_science_v11_satellite_gust_wbgt";

/// The first science version whose import stores yes/no cloud planes in their own units.
pub const CLOUD_UNITS_SCIENCE_VERSION: u32 = 10;

/// The `wrf_science_vN` version a store's writer build names (its run manifest's `writer.build`), if any.
pub fn writer_science_version(writer_build: &str) -> Option<u32> {
    let at = writer_build.find("wrf_science_v")? + "wrf_science_v".len();
    let digits: String = writer_build[at..].chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Whether a kept cloud-cover plane is a yes/no mask stored as a percentage by an importer older than
/// [`CLOUD_UNITS_SCIENCE_VERSION`]: its writer predates the units rule, it is stored in "%", and every value is 0 or
/// 100 with at least one 100. Such a plane cannot be told from a fraction by its units, so a draw from that store is
/// refused and the run is to be kept again (a store this build keeps says yes/no in its units and is never refused).
/// An all-0 plane is not refused: it draws nothing under either title. A small view of an old fraction store that is
/// all overcast is refused too; keeping the run again clears it.
/// THE BREAKAGE THIS PREVENTS: a no-fraction run kept before the units rule, retiled by this build, drew its cloud
/// mask as "Cloud Cover (%)" under the 10-100 % legend (the 26 Nov globe defect back again).
pub fn old_store_cloud_mask(writer_build: &str, units: &str, values: &[f32]) -> bool {
    if writer_science_version(writer_build).is_some_and(|v| v >= CLOUD_UNITS_SCIENCE_VERSION) || units != "%" {
        return false;
    }
    let mut cloud = false;
    for v in values.iter().filter(|v| v.is_finite()) {
        if *v == 100.0 {
            cloud = true;
        } else if *v != 0.0 {
            return false;
        }
    }
    cloud
}
const COMPOSITE_REFLECTIVITY_FILTER: &str = "maxdbz";
const COMPOSITE_REFLECTIVITY_STORE: &str = "composite_reflectivity";
const REFLECTIVITY_1KM_FILTER: &str = "reflectivity_1km";
const REFLECTIVITY_1KM_STORE: &str = "reflectivity_1km";
/// The model's own 1 km AGL reflectivity on a converted MPAS frame (rw_mpas_convert's record plane of `refl10cm_1km`).
const MODEL_REFLECTIVITY_1KM: &str = "MPAS_REFL10CM_1KM";
// The reflectivity range and the composite live in rustwx-calc (shared with the any-point column store).
use rustwx_calc::surface::{
    MAX_VALID_REFLECTIVITY_DBZ, MIN_VALID_REFLECTIVITY_DBZ, composite_reflectivity_from_dbz, valid_reflectivity_dbz,
};

#[derive(Debug)]
pub enum WrfProcessMessage {
    Progress(String),
    Done(Result<WrfProcessSummary, String>),
}

#[derive(Debug, Clone)]
pub struct WrfProcessSummary {
    pub store_root: PathBuf,
    pub model: String,
    pub run: String,
    pub files_seen: usize,
    pub hours_written: usize,
    pub variables: Vec<String>,
    pub notes: Vec<String>,
    /// Which input file each stored slot was read from, `(slot, file)`.
    /// What lets a per-frame event name the FILE it is about: a series
    /// import has many inputs and a slot is not a filename.
    pub frame_sources: Vec<(u16, PathBuf)>,
    /// What this import's preflight recorded in the process-wide render
    /// context (initial-condition disclosure and model label).
    pub run_context: WrfRunContext,
}

/// The render-context values one import's preflight sets process-wide
/// ([`rustwx_products::shared_context`]). A caller that runs several
/// imports at once (rw_ensbatch's members) re-applies the context of the
/// import that would have run LAST one after another, so the pictures carry
/// the same labels as a sequential run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WrfRunContext {
    disclosure: Option<Option<String>>,
    model_label: Option<String>,
    /// The outer rows the run's lateral boundary holds, as its files state
    /// them ([`BOUNDARY_ROWS_ATTRIBUTE`]); 0 when they state none.
    boundary_rows: usize,
}

/// The global attribute a limited-area run states the width of its lateral
/// boundary in: the outer rows on each side that are blended toward the model
/// that drives it (`gpuwm/io/wrfout.py` `BOUNDARY_ROWS_ATTR`).
pub const BOUNDARY_ROWS_ATTRIBUTE: &str = "GPUWM_BOUNDARY_ROWS";

impl WrfRunContext {
    /// The context as JSON, for a draw served from a saved import (`--save-import`).
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "disclosure_recorded": self.disclosure.is_some(),
            "disclosure": self.disclosure.clone().flatten(),
            "model_label": self.model_label,
            "boundary_rows": self.boundary_rows,
        })
    }

    /// The context [`Self::to_json`] wrote.
    pub fn from_json(value: &serde_json::Value) -> Self {
        let text = |key: &str| value.get(key).and_then(serde_json::Value::as_str).map(str::to_string);
        let recorded = value
            .get("disclosure_recorded")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        WrfRunContext {
            disclosure: recorded.then(|| text("disclosure")),
            model_label: text("model_label"),
            boundary_rows: value.get("boundary_rows").and_then(serde_json::Value::as_u64).unwrap_or(0) as usize,
        }
    }

    /// Have every map of the stored run `run` drawn without the rows its
    /// boundary holds.
    pub fn state_boundary_rows(&self, run: &str) {
        rusty_weather::render_all::set_boundary_rows(run, self.boundary_rows);
    }

    pub fn apply(&self) {
        if let Some(disclosure) = &self.disclosure {
            rustwx_products::shared_context::set_initial_condition_disclosure(disclosure.clone());
        }
        rustwx_products::shared_context::set_model_label(self.model_label.clone());
    }
}

/// Frames of one import computed at once, each on its own lane, within a
/// memory budget. A frame's working set, with its products computed at once,
/// is about 270 to 350 bytes per 3-D grid point (measured peak RSS of a
/// one-frame import: 1.5 GB for a 300x300x49 wrfout, 15.2 GB for a
/// 1440x721x55 converted hex frame); 352 is budgeted
/// (`row_bands::FRAME_BYTES_PER_POINT`). A frame imported in bands of rows
/// (`row_bands`) is budgeted its band and its planes instead.
/// Levels assumed for a post-processed source, whose level count the
/// preflight does not read.
const POSTPROCESSED_BUDGET_LEVELS: usize = 64;

/// The process-wide memory budget for frames being computed at once: three
/// quarters of the memory available when the first frame asked, so a
/// frame's own 3-D volume preflight (which reads the host's available
/// memory) still finds room. One frame is always admitted when none is in
/// flight, which is the sequential import every host ran before.
struct FrameBudget {
    total: u64,
    state: std::sync::Mutex<(u64, usize)>,
    freed: std::sync::Condvar,
}

fn frame_budget() -> &'static FrameBudget {
    static BUDGET: std::sync::OnceLock<FrameBudget> = std::sync::OnceLock::new();
    BUDGET.get_or_init(|| FrameBudget {
        total: rusty_weather::host_memory::available_bytes()
            .map(|bytes| bytes / 4 * 3)
            .unwrap_or(4 << 30),
        state: std::sync::Mutex::new((0, 0)),
        freed: std::sync::Condvar::new(),
    })
}

struct FramePermit {
    bytes: u64,
}

impl FramePermit {
    fn acquire(bytes: u64) -> Self {
        let budget = frame_budget();
        let mut state = budget.state.lock().unwrap_or_else(|poison| poison.into_inner());
        while state.1 > 0 && state.0.saturating_add(bytes) > budget.total {
            state = budget
                .freed
                .wait(state)
                .unwrap_or_else(|poison| poison.into_inner());
        }
        state.0 = state.0.saturating_add(bytes);
        state.1 += 1;
        Self { bytes }
    }
}

impl Drop for FramePermit {
    fn drop(&mut self) {
        let budget = frame_budget();
        let mut state = budget.state.lock().unwrap_or_else(|poison| poison.into_inner());
        state.0 = state.0.saturating_sub(self.bytes);
        state.1 = state.1.saturating_sub(1);
        budget.freed.notify_all();
    }
}

/// What one lane of frames wrote.
struct LaneOutcome {
    written: Vec<WrittenHour>,
    all_vars: Vec<String>,
    all_notes: Vec<String>,
}

fn plan_frame_bytes(plan: &WrfSourcePlan) -> u64 {
    crate::row_bands::import_bytes(plan.cells, plan.levels.unwrap_or(POSTPROCESSED_BUDGET_LEVELS), plan.banded)
}

/// How many lanes one import runs its frames on: one per frame, no more
/// than the host has threads or the budget has room for the largest frame.
/// Frames imported in bands go one at a time: each band is computed on every
/// thread, so a second frame beside it adds its memory and no speed.
fn frame_lane_count(plans: &[WrfSourcePlan], jobs: usize) -> usize {
    if jobs <= 1 || plans.iter().any(|plan| plan.banded) {
        return 1;
    }
    let threads = std::thread::available_parallelism()
        .map(|threads| threads.get())
        .unwrap_or(1);
    let largest = plans.iter().map(plan_frame_bytes).max().unwrap_or(1).max(1);
    let by_memory = (frame_budget().total / largest).max(1) as usize;
    jobs.min(threads).min(by_memory).max(1)
}

/// Wall time of one import stage, reported as a progress line when
/// `RUSTWX_IMPORT_TIMINGS` is set (one `Instant` per stage otherwise, and
/// no line), so a slow frame says which stage held it.
struct ImportStageTimer<'a> {
    name: &'static str,
    started: std::time::Instant,
    report: Option<&'a (dyn Fn(String) + Sync)>,
}

impl<'a> ImportStageTimer<'a> {
    fn new(name: &'static str, report: &'a (dyn Fn(String) + Sync)) -> Self {
        let report = std::env::var_os("RUSTWX_IMPORT_TIMINGS").map(|_| report);
        Self { name, started: std::time::Instant::now(), report }
    }
}

impl Drop for ImportStageTimer<'_> {
    fn drop(&mut self) {
        if let Some(report) = self.report {
            report(format!(
                "IMPORT_STAGE {} {:.3}s",
                self.name,
                self.started.elapsed().as_secs_f64()
            ));
        }
    }
}

pub(crate) struct WrfHourFields {
    grid: LatLonGrid,
    projection: Option<GridProjection>,
    canonical: Vec<(String, SelectedField2D)>,
    derived: Vec<OwnedDerivedField>,
    volumes: Vec<IsoVolume>,
    pub(crate) notes: Vec<String>,
}

impl WrfHourFields {
    fn mark(&self) -> HourMark {
        HourMark { canonical: self.canonical.len(), derived: self.derived.len() }
    }
}

struct OwnedDerivedField {
    name: String,
    units: String,
    values: Vec<f32>,
}

fn volume_omission_note(retained_2d_products: usize, error: &str) -> String {
    let suffix = if retained_2d_products == 1 { "" } else { "s" };
    format!(
        "WRF 3-D pressure-volume products omitted; retained {retained_2d_products} independently available 2-D product{suffix}: {error}"
    )
}

/// The run key of a kept store fed one hour at a time (`RUSTWX_INCREMENTAL_RUN`), when one is set.
fn kept_store_run_key() -> Option<String> {
    std::env::var("RUSTWX_INCREMENTAL_RUN").ok().map(|key| key.trim().to_string()).filter(|key| !key.is_empty())
}

pub fn spawn_process_paths(
    paths: Vec<PathBuf>,
    store_root: PathBuf,
    options: WrfProcessOptions,
) -> WrfProcessTask {
    spawn_process_paths_inner(paths, store_root, options, None, false, None)
}

/// [`spawn_process_paths`] over a column sample of raw wrfouts
/// (`wrf_core::file::ColumnSample`, `points_per_side` columns on each
/// horizontal axis): the same plan, the same code and the same planes, on
/// the sampled columns.  For a caller that asks which planes an import
/// writes (`rw_wrfbatch --list-products`), never for one that draws them,
/// so `store_root` should be a store no render reads.  A source the raw
/// reader does not own (a post-processed archive) is imported whole.
pub fn spawn_process_column_sample(
    paths: Vec<PathBuf>,
    store_root: PathBuf,
    options: WrfProcessOptions,
    points_per_side: usize,
) -> WrfProcessTask {
    spawn_process_paths_inner(paths, store_root, options, None, false, Some(points_per_side))
}

/// Append immutable single-frame sources to a persistent store. Source
/// revisions and this executable are checked before any hour is reused.
pub fn spawn_process_incremental_paths(paths: Vec<PathBuf>, store_root: PathBuf,
    options: WrfProcessOptions) -> WrfProcessTask {
    spawn_process_paths_inner(paths, store_root, options, None, true, None)
}

pub fn spawn_process_live_path(
    path: PathBuf,
    store_root: PathBuf,
    options: WrfProcessOptions,
    target: LiveWrfTarget,
) -> WrfProcessTask {
    spawn_process_paths_inner(vec![path], store_root, options, Some(target), false, None)
}

fn spawn_process_paths_inner(
    paths: Vec<PathBuf>,
    store_root: PathBuf,
    options: WrfProcessOptions,
    live_target: Option<LiveWrfTarget>,
    incremental: bool,
    column_sample: Option<usize>,
) -> WrfProcessTask {
    let options = options.normalized();
    let label = if paths.len() == 1 {
        format!("Process WRF {}", display_name(&paths[0]))
    } else {
        format!("Process {} WRF files", paths.len())
    };
    let (tx, rx) = channel();
    let worker_tx = tx.clone();
    let spawn_result = rustwx_render::threads::builder()
        .name("rw-ui-wrf-process".to_string())
        .spawn({
            let label = label.clone();
            move || {
                let result = isolate_panics("WRF processing worker", || {
                    lower_import_thread_priority();
                    process_paths_with_target(
                        &paths,
                        &store_root,
                        &options,
                        &worker_tx,
                        live_target.as_ref(),
                        incremental,
                        column_sample,
                    )
                    .map_err(|err| {
                        if err.trim().is_empty() {
                            format!("{label} failed")
                        } else {
                            err
                        }
                    })
                });
                let _ = worker_tx.send(WrfProcessMessage::Done(result));
            }
        });
    if let Err(err) = spawn_result {
        let _ = tx.send(WrfProcessMessage::Done(Err(format!(
            "could not start WRF processing worker: {err}"
        ))));
    }
    WrfProcessTask { label, rx }
}

/// Large-grid imports grind for minutes with heavy allocation churn; run the
/// worker below normal priority so the desktop stays responsive. The shared
/// throttle helper is Windows-specific and a no-op on other platforms.
pub(crate) fn lower_import_thread_priority() {
    rw_ingest::throttle::set_current_thread_background_priority();
}

pub fn is_supported_wrf_file(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    name.starts_with("wrfout")
        || matches!(
            path.extension()
                .and_then(|value| value.to_str())
                .map(|value| value.to_ascii_lowercase())
                .as_deref(),
            Some("wrf" | "nc" | "nc4" | "cdf")
        )
}

pub fn wrf_files_in_folder(folder: &Path) -> Vec<PathBuf> {
    const MAX_DEPTH: usize = 8;
    const MAX_FILES: usize = 10_000;

    let mut paths = Vec::new();
    let mut stack = vec![(folder.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file() && is_supported_wrf_file(&path) {
                paths.push(path);
                if paths.len() >= MAX_FILES {
                    paths.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
                    return paths;
                }
            } else if depth < MAX_DEPTH && path.is_dir() {
                stack.push((path, depth + 1));
            }
        }
    }
    paths.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    paths
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WrfSourceKind {
    Raw,
    Postprocessed,
}

#[derive(Debug, Clone)]
struct WrfSourcePlan {
    path: PathBuf,
    kind: WrfSourceKind,
    records: Vec<crate::local_import::PlannedSourceTime>,
    /// Where the file's grid sits in its parent (raw wrfouts only): a
    /// moving nest's frames record different places ([`crate::nest_move`]).
    placement: Option<crate::nest_move::NestPlacement>,
    /// The file's grid spacing (`DX`, metres), which scales how closely two
    /// places' coordinates must agree on shared ground.
    dx_m: Option<f64>,
    /// The ground under the file's first and last mass cells, `(lat, lon)`
    /// each (raw wrfouts only): a nest fixed in a parent that moved keeps
    /// its recorded place and changes only this ([`plan_nest_moves`]).
    ground: Option<[(f32, f32); 2]>,
    /// Grid cells and (raw wrfouts only) levels, for the frame budget, and
    /// whether the frame is imported in bands of rows (`row_bands`).
    cells: usize,
    levels: Option<usize>,
    banded: bool,
}

/// A series whose frames sit at more than one place of one moving nest: the
/// place every frame is stored on (the LAST frame's, the one the pictures
/// are drawn for), its grid, and each source's move onto it.
struct NestMoves {
    target: crate::nest_move::NestPlacement,
    target_path: PathBuf,
    target_grid: LatLonGrid,
    tolerance_deg: f64,
    /// Per plan: the move onto the target, `None` for a source already there.
    shifts: Vec<Option<crate::nest_move::NestShift>>,
    union: Option<(LatLonGrid, (usize, usize))>,
}

/// Plan how a series that spans a nest's moves lands on one grid, or `None`
/// when every source sits at one place (the store's ordinary case, left
/// byte for byte as it was).  Sources that do not all record a placement of
/// one nest are also left alone: the store then refuses their grids by name,
/// as it always has.
fn plan_nest_moves(plans: &[WrfSourcePlan]) -> Result<Option<NestMoves>, String> {
    use crate::nest_move::{NestShift, coordinate_tolerance_deg};

    if plans.len() < 2 || plans.iter().any(|plan| plan.kind != WrfSourceKind::Raw) {
        return Ok(None);
    }
    let Some(placements) = plans
        .iter()
        .map(|plan| plan.placement)
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let last_valid = |plan: &WrfSourcePlan| plan.records.iter().map(|r| r.valid_unix).max();
    let target_index = (0..plans.len())
        .max_by_key(|&index| last_valid(&plans[index]))
        .ok_or("a series with no source cannot move")?;
    let target = placements[target_index];
    // A nest fixed in a parent that moves (a cyclone run's 1 km d03 in its
    // following 3 km d02) records one place in that parent for the whole
    // run while its ground moves with the parent: its earlier frames sit
    // on other ground at the SAME recorded place, and are moved by the
    // whole-cell move their coordinates give ([`move_hour_fields`]).
    // Planned by recorded place alone, every hour in which the parent
    // moved had no earlier frame on its grid and drew no 1 h rain
    // (the recorded run: 10 of 12 hours).
    let target_ground = plans[target_index].ground;
    let rode = |plan: &WrfSourcePlan| {
        crate::nest_move::ground_differs(plan.ground, target_ground, plan.dx_m)
    };
    if placements.iter().all(|placement| *placement == placements[0])
        && !plans.iter().any(|plan| rode(plan))
    {
        return Ok(None);
    }
    let Some(mut shifts) = placements
        .iter()
        .zip(plans)
        .map(|(placement, plan)| {
            NestShift::between(*placement, target)
                .map(|shift| (!shift.is_null() || rode(plan)).then_some(shift))
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let target_plan = &plans[target_index];
    let record = target_plan
        .records
        .last()
        .ok_or_else(|| format!("{} plans no time", target_plan.path.display()))?;
    let file = isolate_panics("open WRF file", || {
        WrfFile::open(&target_plan.path).map_err(|err| err.to_string())
    })
    .map_err(|err| format!("Open WRF {} failed: {err}", target_plan.path.display()))?;
    let shape = GridShape::new(file.nx, file.ny).map_err(|err| err.to_string())?;
    let lat = file
        .xlat(record.time_index)
        .map_err(|err| format!("Read XLAT from {} failed: {err}", target_plan.path.display()))?;
    let lon = file
        .xlong(record.time_index)
        .map_err(|err| format!("Read XLONG from {} failed: {err}", target_plan.path.display()))?;
    let target_grid = LatLonGrid::new(
        shape,
        lat.iter().map(|value| *value as f32).collect(),
        lon.iter().map(|value| *value as f32).collect(),
    )
    .map_err(|err| err.to_string())?;
    let tolerance = coordinate_tolerance_deg(target_plan.dx_m.unwrap_or(f64::NAN));
    let union = nest_union_grid(plans, &placements, target, tolerance)?;
    if union.is_some() {
        // Even the final placement must be embedded in the larger fixed grid.
        for shift in &mut shifts {
            if shift.is_none() { *shift = Some(NestShift { dx: 0, dy: 0 }); }
        }
    }
    Ok(Some(NestMoves {
        target,
        target_path: target_plan.path.clone(),
        target_grid,
        tolerance_deg: coordinate_tolerance_deg(target_plan.dx_m.unwrap_or(f64::NAN)),
        shifts,
        union,
    }))
}

fn nest_union_grid(plans: &[WrfSourcePlan], placements: &[crate::nest_move::NestPlacement],
                   target: crate::nest_move::NestPlacement, tolerance: f64)
                   -> Result<Option<(LatLonGrid, (usize, usize))>, String> {
    let min_i = placements.iter().map(|p| p.i_parent_start).min().unwrap();
    let min_j = placements.iter().map(|p| p.j_parent_start).min().unwrap();
    let ratio = i64::from(target.parent_grid_ratio);
    let offsets: Vec<_> = placements.iter().map(|p|
        (((i64::from(p.i_parent_start)-i64::from(min_i))*ratio) as usize,
         ((i64::from(p.j_parent_start)-i64::from(min_j))*ratio) as usize)).collect();
    let mut coordinates = Vec::new();
    let (mut nx, mut ny) = (0, 0);
    for (plan, &(x,y)) in plans.iter().zip(&offsets) {
        let file = WrfFile::open(&plan.path).map_err(|e| e.to_string())?;
        let t = plan.records.last().ok_or("nest source has no record")?.time_index;
        nx = nx.max(x.checked_add(file.nx).ok_or("nest union width overflow")?);
        ny = ny.max(y.checked_add(file.ny).ok_or("nest union height overflow")?);
        coordinates.push((file.nx, file.ny,
            file.xlat(t).map_err(|e| e.to_string())?, file.xlong(t).map_err(|e| e.to_string())?));
    }
    let cells = nx.checked_mul(ny).ok_or("nest union cells overflow")?;
    if cells > 16_777_216 { return Err("moving nest fixed frame exceeds 16 million cells".into()); }
    let mut lat = vec![f32::NAN; cells];
    let mut lon = vec![f32::NAN; cells];
    for ((sx, sy, source_lat, source_lon), &(x,y)) in coordinates.iter().zip(&offsets) {
        for j in 0..*sy { for i in 0..*sx {
            let dst = (j+y)*nx+i+x;
            let src = j*sx+i;
            let a = source_lat[src] as f32;
            let b = source_lon[src] as f32;
            if lat[dst].is_finite() && ((lat[dst]-a).abs() as f64 > tolerance
                || ((lon[dst]-b+180.).rem_euclid(360.)-180.).abs() as f64 > tolerance) {
                // An ancestor moved. Keep the existing coordinate-verified
                // alignment route, rather than inventing a fixed parent.
                return Ok(None);
            }
            lat[dst] = a; lon[dst] = b;
        }}
    }
    let last_offset = (((i64::from(target.i_parent_start)-i64::from(min_i))*ratio) as usize,
                       ((i64::from(target.j_parent_start)-i64::from(min_j))*ratio) as usize);
    Ok(Some((LatLonGrid::new(GridShape::new(nx, ny).map_err(|e| e.to_string())?, lat, lon)
        .map_err(|e| e.to_string())?, last_offset)))
}

/// Move one hour's fields from a place the nest has since left onto the
/// series' target place: every plane shifts by whole cells and holds NaN
/// on ground the earlier place did not cover.  Checked against the hour's
/// own coordinates first ([`crate::nest_move::verify_shift`]).
///
/// A place the nest has travelled a whole width away from shares no cell
/// with the target: its recorded move leaves nothing in common and no
/// whole-cell move lands its coordinates there.  Its frame is stored as
/// missing everywhere, which is what it holds on the target's ground, and
/// the series goes on; refusing it refused every product of every later
/// place of the run (a storm-following nest leaves its first footprint
/// within a day).  A frame whose recorded move DOES leave shared cells but
/// whose coordinates disagree is still refused by name.
fn move_hour_fields(
    fields: &mut WrfHourFields,
    moves: &NestMoves,
    shift: crate::nest_move::NestShift,
    path: &Path,
    placement: Option<crate::nest_move::NestPlacement>,
    label: &str,
) -> Result<(), String> {
    use crate::nest_move::{locate_shift, shift_plane, verify_shift};

    if let Some((grid, (last_x, last_y))) = &moves.union {
        use crate::nest_move::embed_plane;
        let source = (fields.grid.shape.nx, fields.grid.shape.ny);
        let target = (grid.shape.nx, grid.shape.ny);
        let offset = (usize::try_from(*last_x as i64-shift.dx).map_err(|e| e.to_string())?,
                      usize::try_from(*last_y as i64-shift.dy).map_err(|e| e.to_string())?);
        for (_, field) in fields.canonical.iter_mut() {
            field.values = embed_plane(&field.values, source, target, offset)?;
            field.grid = grid.clone();
        }
        for field in fields.derived.iter_mut() {
            field.values = embed_plane(&field.values, source, target, offset)?;
        }
        for volume in fields.volumes.iter_mut() {
            for (_, plane) in volume.levels.iter_mut() {
                *plane = embed_plane(plane, source, target, offset)?;
            }
        }
        let footprint = embed_plane(&vec![1.; source.0*source.1], source, target, offset)?;
        fields.derived.push(OwnedDerivedField {name: "nest_sample_coverage".into(), units: "1".into(),
            values: footprint.into_iter().map(|v| if v.is_finite() {1.} else {0.}).collect()});
        fields.grid = grid.clone();
        fields.notes.push(format!("{} ({label}): native nest placement on the fixed union of visited footprints; unvisited cells missing", display_name(path)));
        return Ok(());
    }

    let (nx, ny) = (moves.target_grid.shape.nx, moves.target_grid.shape.ny);
    let (shift, shared, read_from) =
        match verify_shift(&fields.grid, &moves.target_grid, shift, moves.tolerance_deg) {
            Ok(shared) => (shift, shared, "its recorded place"),
            Err(err) => match locate_shift(&fields.grid, &moves.target_grid, moves.tolerance_deg)
            {
                Some((located, shared)) => (
                    located,
                    shared,
                    "its coordinates (its recorded place is in a parent that moved too)",
                ),
                None if !shift.shares_cell(nx, ny) => (
                    shift,
                    0,
                    "its recorded place, a whole nest width from the series' place",
                ),
                // The same recorded place on other ground: a nest fixed
                // in a parent that moved.  Ground that shares no cell
                // with the series' place holds nothing there; it is
                // stored missing, as a place a whole width away is.  So
                // is ground no whole-cell move lands on the series'
                // place: no value of it is put on this place's cells,
                // which is the breakage the refusal below prevents.
                None if shift.is_null() => (
                    crate::nest_move::NestShift::NOWHERE,
                    0,
                    if crate::nest_move::grids_disjoint(&fields.grid, &moves.target_grid) {
                        "its coordinates, ground the series' place does not share (its \
                         recorded place is in a parent that moved)"
                    } else {
                        "its coordinates, which no whole-cell move lands on the series' place"
                    },
                ),
                None => {
                    return Err(format!(
                        "WRF {} ({label}) cannot be moved onto {}'s place: {err}, and no \
                         whole-cell move lands its coordinates there; storing it there would \
                         put the values of different ground on this place's cells",
                        path.display(),
                        moves.target_path.display()
                    ));
                }
            },
        };
    for (_, field) in fields.canonical.iter_mut() {
        field.values = shift_plane(&field.values, nx, ny, shift);
        field.grid = moves.target_grid.clone();
    }
    for field in fields.derived.iter_mut() {
        field.values = shift_plane(&field.values, nx, ny, shift);
    }
    for volume in fields.volumes.iter_mut() {
        for (_, plane) in volume.levels.iter_mut() {
            *plane = shift_plane(plane, nx, ny, shift);
        }
    }
    fields.grid = moves.target_grid.clone();
    let from = placement
        .map(|p| format!("({}, {})", p.i_parent_start, p.j_parent_start))
        .unwrap_or_else(|| "?".to_string());
    let by = if shift == crate::nest_move::NestShift::NOWHERE {
        "stored missing".to_string()
    } else {
        format!("by ({}, {}) nest cells", shift.dx, shift.dy)
    };
    fields.notes.push(format!(
        "{} ({label}): a moving nest's earlier place {from} in its parent, moved onto the \
         place ({}, {}) of the series' last frame {by} read from {read_from}; \
         {} of {} cells are shared ground and the rest are missing for this frame",
        display_name(path),
        moves.target.i_parent_start,
        moves.target.j_parent_start,
        shared,
        nx * ny
    ));
    Ok(())
}

/// A model label the metadata row cannot take is said once and dropped:
/// the plots keep the store identity rather than the import failing over
/// a name.
fn unusable_model_label(
    tx: &Sender<WrfProcessMessage>,
    path: &Path,
    reason: &str,
) -> Option<String> {
    let _ = tx.send(WrfProcessMessage::Progress(format!(
        "{}: {reason}; the plots keep the store identity",
        display_name(path)
    )));
    None
}

fn preflight_wrf_sources(
    files: &[PathBuf],
    source_identity: &str,
    processing_profile: &str,
    tx: &Sender<WrfProcessMessage>,
) -> Result<(Vec<WrfSourcePlan>, String, WrfRunContext), String> {
    let mut expected_shape = None::<(usize, usize)>;
    let mut sources = Vec::with_capacity(files.len());
    let mut kinds = Vec::with_capacity(files.len());
    let mut places = Vec::with_capacity(files.len());
    let mut sizes = Vec::<(usize, Option<usize>, bool)>::with_capacity(files.len());
    let mut model_labels = Vec::<Option<String>>::with_capacity(files.len());
    let mut context = WrfRunContext::default();
    for path in files {
        let _ = tx.send(WrfProcessMessage::Progress(format!(
            "Preflighting WRF {}",
            display_name(path)
        )));
        let raw = isolate_panics("preflight WRF file", || {
            WrfFile::open(path).map_err(|err| err.to_string())
        });
        let (kind, source_times, shape) = match raw {
            Ok(file) => {
                // Every source of one invocation belongs to one run (the
                // timeline planner refuses sources whose reference times
                // disagree), so what that run was initialized from is
                // recorded once, here, where the file is already open.  Both
                // reader arms must answer this: a wrfout that falls back to
                // netcrust carries the same provenance, and a lead disclosed
                // under one reader and hidden under the other would make the
                // label depend on the file's encoding rather than on the run.
                let disclosure = crate::local_import::initial_condition_disclosure(&file);
                rustwx_products::shared_context::set_initial_condition_disclosure(
                    disclosure.clone(),
                );
                context.disclosure = Some(disclosure);
                model_labels.push(
                    crate::local_import::model_label(&file)
                        .unwrap_or_else(|reason| unusable_model_label(tx, path, &reason)),
                );
                let rows = file.global_attr_i32(BOUNDARY_ROWS_ATTRIBUTE).unwrap_or(0);
                context.boundary_rows = context.boundary_rows.max(usize::try_from(rows).unwrap_or(0));
                let times = crate::local_import::wrf_source_times(&file, path)?;
                places.push((
                    crate::nest_move::NestPlacement::of(&file),
                    file.global_attr_f64("DX").ok(),
                    crate::nest_move::corner_ground(&file),
                ));
                sizes.push((file.nx * file.ny, Some(file.nz), crate::row_bands::of(&file).is_some()));
                (WrfSourceKind::Raw, times, (file.nx, file.ny))
            }
            Err(_) => {
                let nc = netcrust::open(path).map_err(|err| {
                    format!("Open post-processed WRF {} failed: {err}", path.display())
                })?;
                let disclosure = crate::local_import::netcdf_initial_condition_disclosure(&nc);
                rustwx_products::shared_context::set_initial_condition_disclosure(
                    disclosure.clone(),
                );
                context.disclosure = Some(disclosure);
                model_labels.push(
                    crate::local_import::netcdf_model_label(&nc)
                        .unwrap_or_else(|reason| unusable_model_label(tx, path, &reason)),
                );
                let rows = nc.attribute(BOUNDARY_ROWS_ATTRIBUTE).and_then(|attr| attr.as_f64()).unwrap_or(0.0);
                context.boundary_rows = context.boundary_rows.max(rows.max(0.0) as usize);
                let times = crate::local_import::netcdf_source_times(&nc, path)
                    .map_err(|err| format!("Read times from {} failed: {err}", path.display()))?;
                let shape = crate::local_import::netcdf_grid_shape(&nc, path).map_err(|err| {
                    format!("Read grid shape from {} failed: {err}", path.display())
                })?;
                places.push((None, None, None));
                sizes.push((shape.0 * shape.1, None, false));
                (WrfSourceKind::Postprocessed, times, shape)
            }
        };
        crate::local_import::merge_preflight_grid_shape(&mut expected_shape, shape, path)?;
        sources.push((path.clone(), source_times));
        kinds.push(kind);
    }
    // The model the files name (a mesh or global model's frames import as
    // `wrf` like any wrfout) is the run's, when every file names the same
    // one; recorded once, beside the disclosure.
    context.model_label = rustwx_products::shared_context::agreed_model_label(&model_labels);
    rustwx_products::shared_context::set_model_label(context.model_label.clone());
    let timeline = crate::local_import::ForecastHourTimeline::plan_all(&sources)?;
    let mut plans = Vec::with_capacity(sources.len());
    for (index, ((((path, _), kind), (placement, dx_m, ground)), (cells, levels, banded))) in
        sources.into_iter().zip(kinds).zip(places).zip(sizes).enumerate()
    {
        let records = timeline
            .records_for_source(index)
            .ok_or_else(|| {
                format!(
                    "internal error: WRF forecast timeline omitted source {}",
                    path.display()
                )
            })?
            .to_vec();
        plans.push(WrfSourcePlan {
            path,
            kind,
            records,
            placement,
            dx_m,
            ground,
            cells,
            levels,
            banded,
        });
    }
    let run = timeline.run_name(source_identity, processing_profile);
    Ok((plans, run, context))
}

fn process_paths(
    paths: &[PathBuf],
    store_root: &Path,
    options: &WrfProcessOptions,
    tx: &Sender<WrfProcessMessage>,
) -> Result<WrfProcessSummary, String> {
    process_paths_with_target(paths, store_root, options, tx, None, false, None)
}

/// The column sample of every file opened while it lives
/// ([`spawn_process_column_sample`]); dropped, files open whole again.
struct ColumnSampleGuard;

impl ColumnSampleGuard {
    fn engage(points_per_side: usize) -> Self {
        wrf_core::file::set_column_sample(points_per_side);
        Self
    }
}

impl Drop for ColumnSampleGuard {
    fn drop(&mut self) {
        wrf_core::file::set_column_sample(0);
    }
}

fn process_paths_with_target(
    paths: &[PathBuf],
    store_root: &Path,
    options: &WrfProcessOptions,
    tx: &Sender<WrfProcessMessage>,
    live_target: Option<&LiveWrfTarget>,
    incremental: bool,
    column_sample: Option<usize>,
) -> Result<WrfProcessSummary, String> {
    if paths.is_empty() {
        return Err("No WRF files selected".to_string());
    }
    // `spawn_process_paths` normalizes at the public boundary, but keeping the
    // worker itself canonical makes direct/internal callers obey the same
    // filtering semantics and guarantees the profile key describes the plan
    // actually executed.
    let mut normalized_options = options.clone().normalized();
    // A kept store fed one hour at a time (RUSTWX_INCREMENTAL_RUN) holds one frame per call, so the snowfall
    // windows, which this import integrates over the run's consecutive frames, cannot be made here: they are left
    // out by name (their inputs, the model's own snow accumulations, are stored planes), never drawn from one frame.
    if incremental && kept_store_run_key().is_some() {
        let windows = crate::snowfall::integrated_products();
        normalized_options.skip.extend(windows.iter().map(|name| (*name).to_string()));
        normalized_options = normalized_options.normalized();
        let _ = tx.send(WrfProcessMessage::Progress(format!(
            "KEPT-STORE not imported: {}: each is integrated over the run's consecutive frames at import, and an \
             hour-by-hour store is handed one frame a call",
            windows.join(", ")
        )));
    }
    let options = &normalized_options;

    let mut files = paths
        .iter()
        .filter(|path| is_supported_wrf_file(path))
        .cloned()
        .collect::<Vec<_>>();
    files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    if files.is_empty() {
        return Err("No supported WRF files selected".to_string());
    }
    crate::snowfall::hand_history(&files);

    // The snowfall integration reads neighboring history records too.
    // Include them in both cache identity and the end-of-import mutation
    // check, so a revised intermediate frame cannot reuse an old total.
    let mut dependencies = files.clone();
    let mut history = Vec::new();
    // Only the integrated products read them: the standing depth is one frame's own (snowfall::integrated_products).
    if crate::snowfall::PRODUCTS.iter().filter(|(_, field)| crate::snowfall::is_integrated(*field)).any(|(name,field)|
        options.should_process(&FieldSelector::surface(*field).key(), Some(name), WrfProductGroup::Diagnostic)) {
        for path in &files { history.extend(crate::snowfall::history_paths(path)?); }
        history.sort(); history.dedup();
        dependencies.extend(history.iter().cloned());
        dependencies.sort(); dependencies.dedup();
    }
    let hash_started = std::time::Instant::now();
    let source_snapshot = crate::local_import::capture_source_set_identity_with_history(&files, &history)?;
    if std::env::var_os("RUSTWX_IMPORT_TIMINGS").is_some() {
        let _ = tx.send(WrfProcessMessage::Progress(format!(
            "IMPORT_STAGE source-identity files={} {:.3}s",
            dependencies.len(),
            hash_started.elapsed().as_secs_f64()
        )));
    }
    let source_identity = &source_snapshot.identity;
    // A store hour is replaced as a unit. Keep every full-processing plan in
    // its own run so a later core-only/custom import cannot erase fields from
    // an earlier default or heavy import of the exact same source files.
    let processing_profile = processing_profile_suffix(options);
    let model = "wrf".to_string();
    let (mut plans, discovered_run, run_context) =
        preflight_wrf_sources(&files, source_identity, &processing_profile, tx)?;
    // Engaged after the preflight, which reads each frame's whole
    // dimensions, and before any frame is opened for its fields.  Only
    // where every source is a raw wrfout: the post-processed reader reads
    // through netcrust, which the sample does not cover.
    let _column_sample = match column_sample {
        Some(points)
            if live_target.is_none()
                && !incremental
                && plans.iter().all(|plan| plan.kind == WrfSourceKind::Raw) =>
        {
            let _ = tx.send(WrfProcessMessage::Progress(format!(
                "LIST_SAMPLE importing a column sample of at most {points} columns per horizontal axis \
                 of each frame (which planes this plan writes, not the maps a render draws)"
            )));
            Some(ColumnSampleGuard::engage(points))
        }
        Some(_) => {
            let _ = tx.send(WrfProcessMessage::Progress(
                "LIST_SAMPLE not engaged: a source is not a raw wrfout, so the whole grid is imported"
                    .to_string(),
            ));
            None
        }
        None => None,
    };
    let run = if let Some(target) = live_target {
        if plans.len() != 1 || plans[0].records.len() != 1 {
            return Err(
                "a live wrfout publication must contain exactly one source time".to_string(),
            );
        }
        let record = &mut plans[0].records[0];
        let source_lead = record
            .exact_time
            .map(|time| time.lead_seconds)
            .unwrap_or_else(|| u64::from(record.storage_slot) * 3_600);
        if record.valid_unix != target.exact_time.valid_unix
            || source_lead != target.exact_time.lead_seconds
        {
            return Err(format!(
                "live wrfout physical time does not match its supervised case target: source lead={} valid={}, target lead={} valid={}",
                source_lead,
                record.valid_unix,
                target.exact_time.lead_seconds,
                target.exact_time.valid_unix
            ));
        }
        record.storage_slot = target.storage_slot;
        record.exact_time = Some(target.exact_time);
        target.run_name(options)?
    } else if incremental {
        if plans.iter().any(|p| p.kind != WrfSourceKind::Raw || p.records.len() != 1) || !history.is_empty() {
            return Err("incremental imports require one raw frame per file and no snowfall replay".into());
        }
        use sha2::{Digest, Sha256};
        let first = crate::local_import::capture_source_set_identity_with_history(&files[..1], &[])?;
        let writer = import_writer_identity().ok_or("cannot identify incremental import executable")?;
        let digest = Sha256::digest(format!("{}:{writer}:{processing_profile}", first.identity).as_bytes());
        let stamp = discovered_run.split('_').nth(1).ok_or("incremental import has no initialization stamp")?;
        // A kept store fed one hour at a time (`RUSTWX_INCREMENTAL_RUN=KEY`): every hour of the run lands in the
        // one run `local_<stamp>_incremental_<KEY>`, so a call that names only the newest frame appends it and the
        // frames before it may already be gone. Without the key the run is keyed by the series' first frame, so
        // each call must name every frame from the first. THE BREAKAGE THIS PREVENTS: a forecast's kept store
        // could grow only while every converted frame of the run stayed on disk (a 2.25 km hex run's frames are
        // about 1 GB an hour), so no store was kept at all.
        match kept_store_run_key() {
            Some(key) => {
                if key.len() > 64 || !key.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit()) {
                    return Err(format!(
                        "RUSTWX_INCREMENTAL_RUN '{key}' must be 1-64 lower-case letters and digits"
                    ));
                }
                format!("local_{stamp}_incremental_{key}")
            }
            None => format!("local_{stamp}_incremental_{digest:x}"),
        }
    } else {
        discovered_run
    };
    // The run name keys every byte of the sources and the processing plan, so
    // a complete run already published under it, by this same binary, is the
    // import this call would write.  It is answered from the store.
    run_context.state_boundary_rows(&run);
    if live_target.is_none() && !incremental {
        if let Some(record) = published_import_record(store_root, &model, &run, &plans) {
            let _ = tx.send(WrfProcessMessage::Progress(format!(
                "{REUSED_IMPORT_PROGRESS} {model}/{run}: this store already holds these \
                 sources imported under this plan by this build"
            )));
            return Ok(WrfProcessSummary {
                store_root: store_root.to_path_buf(),
                model,
                run,
                files_seen: files.len(),
                hours_written: record.hours_written,
                variables: record.variables,
                notes: record.notes,
                frame_sources: plan_frame_sources(&plans),
                run_context,
            });
        }
    }
    // Whole selected-file imports publish one complete run directory. A live
    // simulation instead appends one independently validated hour to a stable
    // case run; rw-store's per-run lock, atomic hour writer, grid identity,
    // exact-time remap guard, and manifest-last publication own that seam.
    let publisher = if live_target.is_some() || incremental {
        None
    } else {
        Some(crate::local_import::RunStagingPublisher::new(
            store_root, &model, &run,
        )?)
    };
    let staging_store_root = publisher
        .as_ref()
        .map(|publisher| publisher.staging_store_root().to_path_buf())
        .unwrap_or_else(|| store_root.to_path_buf());
    // A series that spans a moving nest's moves is stored on its last
    // frame's place ([`crate::nest_move`]); `None` for every other series.
    let moves = if live_target.is_none() {
        plan_nest_moves(&plans)?
    } else {
        None
    };

    if incremental && moves.is_some() {
        return Err("incremental imports require a fixed grid".into());
    }
    // A kept store's hour is reused when its record names the same source. A scoped plan (a keep profile) keys its
    // record by its plan as well, so an hour kept with one plan is never reused for another. THE BREAKAGE THIS
    // PREVENTS: `--record-all` over a store kept with the `globe` profile reused each globe hour and kept none of
    // the whole plan's planes. A whole plan keys by the source alone, as before, so every store kept today still
    // reuses its hours.
    let source_keys: Vec<Option<String>> = plans.iter().map(|plan| {
        if incremental {
            crate::local_import::capture_source_set_identity_with_history(&[plan.path.clone()], &[])
                .map(|s| Some(if options.required_fields.is_some() {
                    format!("{}#plan={processing_profile}", s.identity)
                } else {
                    s.identity
                }))
        } else { Ok(None) }
    }).collect::<Result<_, String>>()?;

    // Frames are computed on lanes at once (bounded by the host's threads
    // and the frame budget) and written one at a time; the store's hour
    // files and its BTreeMap manifest do not depend on write order.
    let offsets = plans
        .iter()
        .scan(0usize, |next, plan| {
            let first = *next;
            *next += plan.records.len();
            Some(first)
        })
        .collect::<Vec<_>>();
    let jobs = plans.iter().map(|plan| plan.records.len()).sum::<usize>();
    let write_lock = std::sync::Mutex::new(());
    let moves = &moves;
    let staging_store_root = &staging_store_root;
    let run_lane = |start: usize, end: usize| -> Result<LaneOutcome, String> {
    let mut written = Vec::<WrittenHour>::new();
    let mut all_vars = Vec::<String>::new();
    let mut all_notes = Vec::<String>::new();
    let mut snowfall_cache = crate::snowfall::WindowCache::default();
    for (plan_index, plan) in plans.iter().enumerate() {
        let first = offsets[plan_index];
        let (lo, hi) = (start.max(first), end.min(first + plan.records.len()));
        if lo >= hi {
            continue;
        }
        let lane_records = &plan.records[lo - first..hi - first];
        // Where this frame's own variables and notes start in the lane's lists: its incremental record names those
        // alone (`write_incremental_record` below).
        let (own_vars, own_notes) = (all_vars.len(), all_notes.len());
        if let Some(key) = &source_keys[plan_index] {
            if let Some(record) = incremental_record(store_root, &model, &run, plan, key) {
                let _ = tx.send(WrfProcessMessage::Progress(format!(
                    "Reusing imported frame {}", display_name(&plan.path))));
                all_vars.extend(record.variables);
                all_notes.extend(record.notes);
                continue;
            }
        }
        let _permit = FramePermit::acquire(plan_frame_bytes(plan));
        let shift = moves
            .as_ref()
            .and_then(|moves| moves.shifts.get(plan_index).copied().flatten());
        let path = &plan.path;
        let _ = tx.send(WrfProcessMessage::Progress(format!(
            "Opening WRF {}",
            display_name(path)
        )));
        // Probe the raw wrf-core reader FIRST: raw wrfouts are the common
        // wrench-flow case and the probe fails fast on post-processed files
        // (they carry no raw T). The previous order ran netcrust::open's
        // eager NetCDF-4 metadata indexing (~57 s on a 2 GB compressed
        // wrfout, docs/wrf-import-large-grids.md) on EVERY raw file just to
        // conclude "not post-processed". The two detectors cannot overlap:
        // raw files have T (wrf-core opens), post-processed have TK/Z/P and
        // no PB (netcrust path claims them).
        if plan.kind == WrfSourceKind::Postprocessed {
            let nc = netcrust::open(path).map_err(|err| {
                format!("Open post-processed WRF {} failed: {err}", path.display())
            })?;
            let compute_postproc_severe =
                crate::postproc_severe::APPROX_SEVERE_SLUGS
                    .iter()
                    .any(|slug| {
                        let slug = *slug;
                        options.should_process(slug, Some(slug), WrfProductGroup::Diagnostic)
                    });
            for record in lane_records {
                let storage_slot = record.storage_slot;
                // Post-processed climate wrfout (CONUS-I/II, GDEX: derived
                // TK/Z/P, no raw T/PB) — wrf-core can't open these, so route
                // them through the netcrust-based reader before reporting the
                // raw open error below.
                match crate::local_import::try_postprocessed_wrf_shared(
                    &nc,
                    path,
                    record.time_index,
                    compute_postproc_severe,
                    &mut |message: String| {
                        let _ = tx.send(WrfProcessMessage::Progress(message));
                    },
                ) {
                    Ok(Some((canonical, severe, volumes, raw_2d, hour_notes))) => {
                        all_notes.extend(hour_notes);
                        let _ = tx.send(WrfProcessMessage::Progress(format!(
                            "Reading post-processed WRF {} time {} ({}) -> {}",
                            display_name(path),
                            record.time_index,
                            record.label,
                            record.display_key()
                        )));
                        let Some((_, grid_field)) = canonical.first() else {
                            return Err(format!(
                                "Post-processed WRF {} did not provide a grid-bearing field",
                                path.display()
                            ));
                        };
                        let refs = canonical
                            .iter()
                            .filter(|(name, _)| {
                                options.should_process(name, Some(name), WrfProductGroup::Core)
                            })
                            .map(|(name, field)| (name.as_str(), field))
                            .collect::<Vec<_>>();
                        // Approximate post-processed severe/thermo suite. Its
                        // `approx_*` namespace deliberately cannot masquerade as
                        // the raw-wrfout getvar diagnostics.
                        let mut derived_refs = severe
                            .iter()
                            .filter(|field| {
                                options.should_process(
                                    field.name,
                                    Some(field.name),
                                    WrfProductGroup::Diagnostic,
                                )
                            })
                            .map(|field| DerivedFieldInput {
                                name: field.name,
                                units: field.units,
                                values: field.values.as_slice(),
                            })
                            .collect::<Vec<_>>();
                        // Raw `wrf_*` planes from the 2-D wrf2d route (empty on
                        // the 3-D route) — the wrench flow imports pure surface
                        // archives the same way the light import does.
                        derived_refs.extend(
                            raw_2d
                                .iter()
                                .filter(|field| {
                                    options.should_keep_frame_plane(
                                        field.name.as_str(),
                                        Some(field.name.as_str()),
                                    )
                                })
                                .map(|field| DerivedFieldInput {
                                    name: field.name.as_str(),
                                    units: field.units.as_str(),
                                    values: field.values.as_slice(),
                                }),
                        );
                        let volume_inputs = if options.core_fields && !options.viewer_2d {
                            volumes.iter().map(IsoVolume::as_input).collect::<Vec<_>>()
                        } else {
                            Vec::new()
                        };
                        if refs.is_empty() && derived_refs.is_empty() && volume_inputs.is_empty() {
                            return Err(format!(
                                "Post-processed WRF {} produced no fields for the selected processing options",
                                path.display()
                            ));
                        }
                        let _writing = write_lock.lock().unwrap_or_else(|poison| poison.into_inner());
                        let result = match record.exact_time {
                            Some(exact_time) => write_hour_from_grid_with_derived_exact(
                                &staging_store_root,
                                &model,
                                &run,
                                storage_slot,
                                exact_time,
                                &grid_field.grid,
                                grid_field.projection.as_ref(),
                                &refs,
                                &derived_refs,
                                &volume_inputs,
                                writer_build(),
                                now_unix(),
                            ),
                            None => write_hour_from_grid_with_derived(
                                &staging_store_root,
                                &model,
                                &run,
                                storage_slot,
                                &grid_field.grid,
                                grid_field.projection.as_ref(),
                                &refs,
                                &derived_refs,
                                &volume_inputs,
                                writer_build(),
                                now_unix(),
                            ),
                        }
                        .map_err(|err| {
                            format!("Write WRF {} failed: {err}", record.display_key())
                        })?;
                        all_vars.extend(result.vars.iter().cloned());
                        written.push(result);
                        continue;
                    }
                    Ok(None) => {
                        return Err(format!(
                            "Open WRF {} failed and the file is not a supported post-processed WRF archive",
                            path.display()
                        ));
                    }
                    Err(err) => {
                        return Err(format!("Process WRF {} failed: {err}", path.display()));
                    }
                }
            }
            continue;
        }

        let file = isolate_panics("open WRF file", || {
            WrfFile::open(path).map_err(|err| err.to_string())
        })
        .map_err(|err| format!("Open WRF {} failed after preflight: {err}", path.display()))?;
        // The wrf-core reader answers by NAME; it cannot LIST what a file
        // carries, and listing is the whole question a user-added plane
        // asks. netcrust's index answers it. Built once per file, only
        // when the stored-plane pass is on or a raw extra is selected, and
        // only for enumeration and units -- every plane's values still come
        // off the wrf-core fast path through `PlaneSource`. It is the
        // metadata indexing the post-processed probe was reordered to avoid
        // paying on raw files, so turning off both of those is the way back
        // to that cost profile.
        //
        // A raw extra needs the index for its UNITS: wrf-core's raw-name
        // fallback table has no row for HAILNC, UP_HELI_MAX, WSPD10MAX,
        // W_UP_MAX or W_DN_MAX and stored them with no unit at all, so
        // hail was drawn as a unitless -1..1 field instead of in inches on
        // the precipitation palette, although the file declares `mm`.
        let raw_extras_selected = RAW_EXTRA_CATALOG.iter().any(|raw| {
            options.should_keep_frame_plane(raw, Some(&derived_name(raw, None)))
        });
        // A scoped plan builds the index only when a required name is one
        // no catalog of this import publishes (a user's own Registry plane).
        let stored_planes_wanted = options.wants_stored_planes(&file);
        let stored_plane_index = if stored_planes_wanted || raw_extras_selected {
            let _ = tx.send(WrfProcessMessage::Progress(format!(
                "Indexing {} for {}",
                display_name(path),
                if stored_planes_wanted {
                    "stored 2-D planes"
                } else {
                    "raw field units"
                }
            )));
            match netcrust::open(path) {
                Ok(index) => Some(index),
                Err(err) => {
                    all_notes.push(if options.stored_planes {
                        format!(
                            "{}: stored 2-D planes unavailable: {err}; a variable \
                             this file carries but no product catalog names will \
                             not render through var:<name>, and raw fields keep \
                             the reader's own units",
                            display_name(path)
                        )
                    } else {
                        format!(
                            "{}: file units unavailable: {err}; raw fields keep \
                             the reader's own units",
                            display_name(path)
                        )
                    });
                    None
                }
            }
        } else {
            None
        };
        for record in lane_records {
            let timeidx = record.time_index;
            let storage_slot = record.storage_slot;
            let _ = tx.send(WrfProcessMessage::Progress(format!(
                "Computing WRF {} time {} ({}) -> {}",
                display_name(path),
                timeidx,
                record.label,
                record.display_key()
            )));
            let mut progress = |message: String| {
                let _ = tx.send(WrfProcessMessage::Progress(message));
            };
            let hour_started = std::time::Instant::now();
            let mut fields = read_wrf_products(
                &file,
                path,
                timeidx,
                options,
                stored_plane_index.as_ref(),
                &mut progress,
                &mut snowfall_cache,
            )?;
            if let (Some(moves), Some(shift)) = (moves.as_ref(), shift) {
                move_hour_fields(
                    &mut fields,
                    moves,
                    shift,
                    path,
                    plan.placement,
                    &record.label,
                )?;
            }
            if fields.canonical.is_empty() && fields.derived.is_empty() && fields.volumes.is_empty()
            {
                return Err(format!(
                    "WRF {} time {} produced no fields for the selected processing options",
                    path.display(),
                    timeidx
                ));
            }

            let refs = fields
                .canonical
                .iter()
                .map(|(name, field)| (name.as_str(), field))
                .collect::<Vec<_>>();
            let derived_refs = fields
                .derived
                .iter()
                .map(|field| DerivedFieldInput {
                    name: field.name.as_str(),
                    units: field.units.as_str(),
                    values: field.values.as_slice(),
                })
                .collect::<Vec<_>>();
            let volume_inputs = fields
                .volumes
                .iter()
                .map(IsoVolume::as_input)
                .collect::<Vec<_>>();
            let write_started = std::time::Instant::now();
            if std::env::var_os("RUSTWX_IMPORT_TIMINGS").is_some() {
                let _ = tx.send(WrfProcessMessage::Progress(format!(
                    "IMPORT_STAGE hour-fields {} {:.3}s",
                    display_name(path),
                    hour_started.elapsed().as_secs_f64()
                )));
            }
            let _writing = write_lock.lock().unwrap_or_else(|poison| poison.into_inner());
            let result = match record.exact_time {
                Some(exact_time) => write_hour_from_grid_with_derived_exact(
                    &staging_store_root,
                    &model,
                    &run,
                    storage_slot,
                    exact_time,
                    &fields.grid,
                    fields.projection.as_ref(),
                    &refs,
                    &derived_refs,
                    &volume_inputs,
                    writer_build(),
                    now_unix(),
                ),
                None => write_hour_from_grid_with_derived(
                    &staging_store_root,
                    &model,
                    &run,
                    storage_slot,
                    &fields.grid,
                    fields.projection.as_ref(),
                    &refs,
                    &derived_refs,
                    &volume_inputs,
                    writer_build(),
                    now_unix(),
                ),
            }
            .map_err(|err| format!("Write WRF {} failed: {err}", record.display_key()))?;
            if std::env::var_os("RUSTWX_IMPORT_TIMINGS").is_some() {
                let _ = tx.send(WrfProcessMessage::Progress(format!(
                    "IMPORT_STAGE store-write {} {:.3}s",
                    display_name(path),
                    write_started.elapsed().as_secs_f64()
                )));
            }
            all_vars.extend(result.vars.iter().cloned());
            all_notes.extend(fields.notes);
            written.push(result);
        }
        // The record names this frame's variables and notes, never the lane's.  THE BREAKAGE THIS PREVENTS
        // (gpuwm-hex 0.7.8 zoom globe, 18 Dec 2026): the record took the whole lane's lists,
        // which held every earlier frame of the lane read back from ITS record, so once a lane held several frames
        // each new record was about the sum of the records before it.  The windowed catalog of each live hour
        // (every frame so far, one new) read them all back: its peak held at 0.2-0.7 GiB to F044, then doubled
        // every hour to 116 GiB at F068 and the host ran out of memory.
        if let Some(key) = &source_keys[plan_index] {
            write_incremental_record(store_root, &model, &run, plan, key, &all_vars[own_vars..], &all_notes[own_notes..])?;
        }
    }
        Ok(LaneOutcome { written, all_vars, all_notes })
    };

    // Lanes take contiguous runs of frames, so a lane's snowfall window
    // cache still carries one frame's total to the next; a lane's first
    // frame replays the window from its baseline, which sums the same
    // frames in the same order and so gives the same bytes.
    let lanes = frame_lane_count(&plans, jobs);
    let outcomes: Vec<Result<LaneOutcome, String>> = if lanes <= 1 {
        vec![run_lane(0, jobs)]
    } else {
        std::thread::scope(|scope| {
            let run_lane = &run_lane;
            let handles = (0..lanes)
                .map(|lane| {
                    let (start, end) = (jobs * lane / lanes, jobs * (lane + 1) / lanes);
                    rustwx_render::threads::spawn_scoped(scope, move || {
                        isolate_panics("WRF processing worker", || run_lane(start, end))
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| Err("WRF frame lane panicked".to_string()))
                })
                .collect()
        })
    };
    // The first failing lane holds the earliest failing frame: the error a
    // one-after-another import would have stopped on.
    let mut written = Vec::<WrittenHour>::new();
    let mut all_vars = Vec::<String>::new();
    let mut all_notes = Vec::<String>::new();
    for outcome in outcomes {
        let outcome = outcome?;
        written.extend(outcome.written);
        all_vars.extend(outcome.all_vars);
        all_notes.extend(outcome.all_notes);
    }
    for gone in source_snapshot.gone() {
        all_notes.push(format!(
            "snowfall history frame {} was removed before this render read it",
            display_name(gone)
        ));
    }

    all_vars.sort();
    all_vars.dedup();
    all_notes.sort();
    all_notes.dedup();
    crate::local_import::verify_source_set_unchanged(&source_snapshot)?;
    if let Some(publisher) = publisher {
        // Inside the staged run, so it is published with the run it
        // describes or not at all.
        write_import_record(
            &publisher.staging_store_root().join(&model).join(&run),
            written.len(),
            &all_vars,
            &all_notes,
        )?;
        let _ = tx.send(WrfProcessMessage::Progress(format!(
            "Publishing complete WRF run {model}/{run}"
        )));
        publisher.publish()?;
    } else {
        let _ = tx.send(WrfProcessMessage::Progress(format!(
            "Published live WRF timestep into {model}/{run}"
        )));
    }
    let frame_sources = plan_frame_sources(&plans);
    Ok(WrfProcessSummary {
        store_root: store_root.to_path_buf(),
        model,
        run,
        files_seen: files.len(),
        hours_written: if incremental { jobs } else { written.len() },
        variables: all_vars,
        notes: all_notes,
        frame_sources,
        run_context,
    })
}

/// Which input file each stored slot was read from, from the source plans.
fn plan_frame_sources(plans: &[WrfSourcePlan]) -> Vec<(u16, PathBuf)> {
    plans
        .iter()
        .flat_map(|plan| {
            plan.records
                .iter()
                .map(|record| (record.storage_slot, plan.path.clone()))
        })
        .collect()
}

/// The progress word a reused import is reported with.
pub const REUSED_IMPORT_PROGRESS: &str = "Reusing the imported WRF run";

/// The file a complete import keeps inside its published run directory.
///
/// WHAT BREAKAGE THIS PREVENTS (gate law): `woof render` asks the catalog
/// what a set of frames can draw (`--list-products`) and then renders them,
/// two launches into one store, and each launch imported every frame.  Nine
/// long windows over four 750 m frames cost 219 CPU-s through the door
/// against 11 CPU-s in the renderer alone (about 20 to 25 min per 36 h run),
/// and the listing was about 26 of the 34.7 CPU-s of every live frame.  The
/// run name already keys every byte of the sources and the processing plan;
/// this record adds what the name cannot key, the binary that executed the
/// plan and what that import reported, so the second launch answers from
/// the store and still reports the same notes.
const IMPORT_RECORD_FILE: &str = "import-record.json";
const IMPORT_RECORD_SCHEMA: &str = "rw-wrfbatch-import-record-v1";
/// A record is a few notes and variable names; anything larger is not one.
const IMPORT_RECORD_MAX_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Serialize, Deserialize)]
struct ImportRecord {
    schema: String,
    /// The executable that wrote the run.  The run name keys the sources and
    /// the plan, not the code that executed the plan, so a store kept across
    /// an upgrade is imported again by the new build instead of being
    /// answered with the old build's fields.
    writer: String,
    hours_written: usize,
    variables: Vec<String>,
    notes: Vec<String>,
}

/// This executable's identity: its build line and the SHA-256 of its bytes,
/// read once per process.  `None` when the executable cannot be read, which
/// writes no record and so reuses nothing.
fn import_writer_identity() -> Option<&'static str> {
    use sha2::{Digest, Sha256};
    static IDENTITY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    IDENTITY
        .get_or_init(|| {
            use std::io::Read;
            let exe = std::env::current_exe().ok()?;
            let mut file = std::fs::File::open(exe).ok()?;
            let mut hasher = Sha256::new();
            let mut buffer = vec![0u8; 1 << 20];
            loop {
                let read = file.read(&mut buffer).ok()?;
                if read == 0 {
                    break;
                }
                hasher.update(&buffer[..read]);
            }
            let digest = hasher.finalize();
            let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
            Some(format!("{} {hex}", writer_build()))
        })
        .as_deref()
}

fn write_import_record(
    staged_run_dir: &Path,
    hours_written: usize,
    variables: &[String],
    notes: &[String],
) -> Result<(), String> {
    let Some(writer) = import_writer_identity() else {
        return Ok(());
    };
    let record = ImportRecord {
        schema: IMPORT_RECORD_SCHEMA.to_string(),
        writer: writer.to_string(),
        hours_written,
        variables: variables.to_vec(),
        notes: notes.to_vec(),
    };
    let path = staged_run_dir.join(IMPORT_RECORD_FILE);
    let bytes = serde_json::to_vec(&record)
        .map_err(|err| format!("encode import record {}: {err}", path.display()))?;
    std::fs::write(&path, bytes)
        .map_err(|err| format!("write import record {}: {err}", path.display()))
}

/// The record of a complete run this store already holds under `run`,
/// written by this executable and covering exactly the slots `plans` store,
/// or `None`, and the sources are imported.  Every doubt is a `None`: an
/// import is always correct, and a reuse is only a saving.
fn published_import_record(
    store_root: &Path,
    model: &str,
    run: &str,
    plans: &[WrfSourcePlan],
) -> Option<ImportRecord> {
    let writer = import_writer_identity()?;
    let run_dir = store_root.join(model).join(run);
    let real_dir = std::fs::symlink_metadata(&run_dir).ok()?;
    if real_dir.file_type().is_symlink() || !real_dir.is_dir() {
        return None;
    }
    let record_path = run_dir.join(IMPORT_RECORD_FILE);
    let metadata = std::fs::symlink_metadata(&record_path).ok()?;
    if !metadata.is_file() || metadata.len() > IMPORT_RECORD_MAX_BYTES {
        return None;
    }
    let record: ImportRecord = serde_json::from_slice(&std::fs::read(&record_path).ok()?).ok()?;
    if record.schema != IMPORT_RECORD_SCHEMA || record.writer != writer {
        return None;
    }
    let manifest =
        rw_store::run::RwsRunManifest::load_for_run(&run_dir.join("run.json"), model, run).ok()?;
    let planned: std::collections::BTreeSet<u16> = plans
        .iter()
        .flat_map(|plan| plan.records.iter().map(|record| record.storage_slot))
        .collect();
    let stored: std::collections::BTreeSet<u16> = manifest.hours.keys().copied().collect();
    if planned != stored || !run_dir.join("grid.rwg").is_file() {
        return None;
    }
    // The checks a publish makes of its staged run, so a store kept across
    // renders (the desktop importer's) imports a damaged grid or hour file
    // again instead of answering from it: the grid, and every hour's slot,
    // identity, grid and time against the manifest.
    let grid = rw_store::grid::GridFile::open(&run_dir.join("grid.rwg")).ok()?;
    manifest.validate_grid(&grid.hash, grid.nx, grid.ny).ok()?;
    for (&slot, entry) in &manifest.hours {
        let hour_path = run_dir.join(&entry.file);
        if !hour_path.is_file() {
            return None;
        }
        let reader = rw_store::reader::HourReader::open(&hour_path).ok()?;
        manifest.validate_hour_meta(slot, reader.meta()).ok()?;
    }
    Some(record)
}

// A cache entry is published only after the hour and run manifest. The
// source digest includes every source byte; metadata of the stored hour
// detects replacement, while the normal store validators check its binding.
#[derive(Serialize, Deserialize)]
struct IncrementalRecord {
    source: String,
    bytes: u64,
    modified_ns: u128,
    variables: Vec<String>,
    notes: Vec<String>,
}
fn incremental_hour(store: &Path, model: &str, run: &str, plan: &WrfSourcePlan)
    -> Option<(PathBuf, u64, u128)> {
    let dir = store.join(model).join(run);
    let manifest = rw_store::run::RwsRunManifest::load_for_run(&dir.join("run.json"), model, run).ok()?;
    let slot = plan.records[0].storage_slot;
    let path = dir.join(&manifest.hours.get(&slot)?.file);
    let grid = rw_store::grid::GridFile::open(&dir.join("grid.rwg")).ok()?;
    manifest.validate_grid(&grid.hash, grid.nx, grid.ny).ok()?;
    let reader = rw_store::reader::HourReader::open(&path).ok()?;
    manifest.validate_hour_meta(slot, reader.meta()).ok()?;
    let stat = std::fs::metadata(path).ok()?;
    // `frame-source-NNNNN.json`, not the `source-NNNNN.json` earlier builds wrote: theirs named every
    // earlier frame of its lane (see `write_incremental_record`'s caller), grew to gigabytes, and are not read, so a
    // store such a build kept imports each frame again, once.
    Some((dir.join(format!("frame-source-{slot:05}.json")), stat.len(),
        stat.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_nanos()))
}
fn incremental_record(store: &Path, model: &str, run: &str, plan: &WrfSourcePlan, source: &str)
    -> Option<IncrementalRecord> {
    let (path, bytes, modified_ns) = incremental_hour(store, model, run, plan)?;
    let record: IncrementalRecord = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    (record.source == source && record.bytes == bytes && record.modified_ns == modified_ns).then_some(record)
}
fn write_incremental_record(store: &Path, model: &str, run: &str, plan: &WrfSourcePlan,
    source: &str, variables: &[String], notes: &[String]) -> Result<(), String> {
    let (path, bytes, modified_ns) = incremental_hour(store, model, run, plan)
        .ok_or("incremental import did not publish a valid hour")?;
    let record = IncrementalRecord { source: source.into(), bytes, modified_ns,
        variables: variables.to_vec(), notes: notes.to_vec() };
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&temporary, serde_json::to_vec(&record).map_err(|e| e.to_string())?)
        .and_then(|_| std::fs::rename(&temporary, &path)).map_err(|e| e.to_string())
}

/// One frame's hour: whole, or, for a frame too large to hold ([`crate::row_bands`]), band by band. The same fields in
/// the same order with the same values either way.
fn read_wrf_products(
    file: &WrfFile,
    path: &Path,
    timeidx: usize,
    options: &WrfProcessOptions,
    stored_plane_index: Option<&netcrust::File>,
    progress: &mut (impl FnMut(String) + Send),
    snowfall_cache: &mut crate::snowfall::WindowCache,
) -> Result<WrfHourFields, String> {
    if let Some(bands) = crate::row_bands::of(file) {
        match read_frame_in_bands(file, path, timeidx, options, stored_plane_index, progress, snowfall_cache, &bands)? {
            Ok(fields) => return Ok(fields),
            Err(difference) => progress(format!(
                "{}: its bands of rows gave different fields ({difference}), so the frame is read whole and needs the \
                 memory of all its 3-D fields",
                display_name(path)
            )),
        }
    }
    read_frame(file, path, timeidx, options, stored_plane_index, progress, snowfall_cache, None).map(|(fields, _)| fields)
}

/// How many fields an hour held where a part that is computed on the whole frame joins it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct HourMark {
    canonical: usize,
    derived: usize,
}

/// What a band leaves to the whole frame.
#[derive(Default)]
struct BandParts {
    marks: BandMarks,
    /// What its columns give the PR92 flash rate, which is a rate of the whole domain.
    pr92: Option<rustwx_calc::lightning_threat::Pr92Columns>,
}

/// Where the parts a band leaves to the whole frame join the hour.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct BandMarks {
    precipitation: HourMark,
    snowfall: HourMark,
    observed_radar: HourMark,
}

/// The fields of a frame's bands so far, each plane the rows read so far.
struct JoinedBands {
    canonical: Vec<(String, FieldSelector, String, Vec<f32>)>,
    derived: Vec<OwnedDerivedField>,
    volumes: Vec<IsoVolume>,
    notes: Vec<String>,
    marks: BandMarks,
    pr92: Option<rustwx_calc::lightning_threat::Pr92Columns>,
    cells: usize,
}

impl JoinedBands {
    /// Add the rows of a band. `Err` names what this band has and the bands before it do not.
    fn add(&mut self, first: bool, band: WrfHourFields, parts: BandParts, kept: std::ops::Range<usize>) -> Result<(), String> {
        let cells = self.cells;
        let marks = parts.marks;
        if let Some(columns) = &parts.pr92 {
            self.pr92.get_or_insert_with(Default::default).join(columns, kept.clone())?;
        }
        let plane = || Vec::with_capacity(cells);
        if first {
            self.marks = marks;
            self.canonical = band.canonical.iter()
                .map(|(name, field)| (name.clone(), field.selector.clone(), field.units.clone(), plane())).collect();
            self.derived = band.derived.iter()
                .map(|field| OwnedDerivedField { name: field.name.clone(), units: field.units.clone(), values: plane() })
                .collect();
            self.volumes = band.volumes.iter()
                .map(|volume| IsoVolume {
                    name: volume.name.clone(),
                    units: volume.units.clone(),
                    levels: volume.levels.iter().map(|(level, _)| (*level, plane())).collect(),
                })
                .collect();
        }
        for note in band.notes {
            if !self.notes.contains(&note) {
                self.notes.push(note);
            }
        }
        if marks != self.marks || band.canonical.len() != self.canonical.len() || band.derived.len() != self.derived.len()
            || band.volumes.len() != self.volumes.len()
        {
            return Err(format!(
                "{} + {} + {} fields against {} + {} + {}",
                band.canonical.len(), band.derived.len(), band.volumes.len(),
                self.canonical.len(), self.derived.len(), self.volumes.len()
            ));
        }
        for ((name, field), joined) in band.canonical.into_iter().zip(&mut self.canonical) {
            if name != joined.0 || field.selector != joined.1 || field.units != joined.2 {
                return Err(format!("{name} [{}] against {} [{}]", field.units, joined.0, joined.2));
            }
            joined.3.extend_from_slice(&field.values[kept.clone()]);
        }
        for (field, joined) in band.derived.into_iter().zip(&mut self.derived) {
            if field.name != joined.name || field.units != joined.units {
                return Err(format!("{} [{}] against {} [{}]", field.name, field.units, joined.name, joined.units));
            }
            joined.values.extend_from_slice(&field.values[kept.clone()]);
        }
        for (volume, joined) in band.volumes.into_iter().zip(&mut self.volumes) {
            if volume.name != joined.name || volume.units != joined.units || volume.levels.len() != joined.levels.len() {
                return Err(format!("volume {} against {}", volume.name, joined.name));
            }
            for ((level, values), (joined_level, joined_values)) in volume.levels.into_iter().zip(&mut joined.levels) {
                if level != *joined_level {
                    return Err(format!("volume {} at {level} hPa against {joined_level}", volume.name));
                }
                joined_values.extend_from_slice(&values[kept.clone()]);
            }
        }
        Ok(())
    }
}

/// The hour of a frame computed band by band ([`crate::row_bands`]). What needs the whole grid (the sea-level pressure's
/// smoothing, the precipitation total with a moved nest's carry, the snowfall windows, observed radar) or finished
/// planes alone (the model's own planes, the shared recipes) is computed on the joined hour, each where it stands in
/// a whole import. The inner `Err` says how two bands differed in what they hold.
#[allow(clippy::too_many_arguments)]
fn read_frame_in_bands(
    file: &WrfFile,
    path: &Path,
    timeidx: usize,
    options: &WrfProcessOptions,
    stored_plane_index: Option<&netcrust::File>,
    progress: &mut (impl FnMut(String) + Send),
    snowfall_cache: &mut crate::snowfall::WindowCache,
    bands: &[crate::row_bands::Band],
) -> Result<Result<WrfHourFields, String>, String> {
    let shape = GridShape::new(file.nx, file.ny).map_err(|err| err.to_string())?;
    let (grid, projection) = wrf_horizontal_grid(file, path, timeidx, shape)?;
    let nx = file.nx;
    let mut joined = JoinedBands {
        canonical: Vec::new(),
        derived: Vec::new(),
        volumes: Vec::new(),
        notes: Vec::new(),
        marks: BandMarks::default(),
        pr92: None,
        cells: shape.len(),
    };
    for (index, band) in bands.iter().enumerate() {
        progress(format!(
            "Computing rows {} to {} of {} ({} of {} bands)",
            band.keep.start + 1, band.keep.end, file.ny, index + 1, bands.len()
        ));
        let part = file.open_band(band.read.clone()).map_err(|err| format!("{}: {err}", path.display()))?;
        let read = band.read.start * nx..band.read.end * nx;
        let part_grid = LatLonGrid::new(
            GridShape::new(nx, band.read.len()).map_err(|err| err.to_string())?,
            grid.lat_deg[read.clone()].to_vec(),
            grid.lon_deg[read].to_vec(),
        )
        .map_err(|err| err.to_string())?;
        // Every band says the same things; the first one's are passed on.
        let mut said = |message: String| if index == 0 { progress(message) };
        let (fields, parts) = read_frame(&part, path, timeidx, options, stored_plane_index, &mut said, snowfall_cache,
                                         Some((part_grid, projection.clone())))?;
        drop(part);
        if let Err(difference) = joined.add(index == 0, fields, parts, band.kept_cells(nx)) {
            return Ok(Err(difference));
        }
    }

    let part = || WrfHourFields {
        grid: grid.clone(),
        projection: projection.clone(),
        canonical: Vec::new(),
        derived: Vec::new(),
        volumes: Vec::new(),
        notes: Vec::new(),
    };
    let (mut precipitation, mut snowfall, mut radar) = (part(), part(), part());
    push_total_precipitation(&mut precipitation, file, timeidx, &grid, projection.clone(), options);
    crate::snowfall::push(&mut snowfall, file, path, timeidx, options, &grid, projection.clone(), snowfall_cache);
    push_observed_radar(&mut radar, file, timeidx, shape, options, progress);
    let mut whole_parts = [
        (joined.marks.precipitation, precipitation),
        (joined.marks.snowfall, snowfall),
        (joined.marks.observed_radar, radar),
    ];

    if let Some(columns) = joined.pr92 {
        let rates: Vec<f32> = columns.rates().into_iter().map(|rate| rate as f32).collect();
        for plane in joined.canonical.iter_mut().filter(|plane| plane.0 == derived_diagnostics::PR92) {
            plane.3.clone_from(&rates);
        }
    }

    let mut fields = part();
    fields.notes = joined.notes;
    fields.volumes = joined.volumes;
    let mut canonical = joined.canonical.into_iter();
    let mut derived = joined.derived.into_iter();
    let (mut canonical_taken, mut derived_taken) = (0, 0);
    let smoothed = |name: &str, mut values: Vec<f32>| {
        if name == "mslp" {
            smooth_mslp(&mut values, file, timeidx, &grid, projection.as_ref());
        }
        values
    };
    for (mark, whole) in whole_parts.iter_mut() {
        for (name, selector, units, values) in canonical.by_ref().take(mark.canonical - canonical_taken) {
            let values = smoothed(&name, values);
            push_canonical_values(&mut fields, &grid, projection.clone(), &name, selector, &units, values);
        }
        fields.derived.extend(derived.by_ref().take(mark.derived - derived_taken));
        (canonical_taken, derived_taken) = (mark.canonical, mark.derived);
        fields.canonical.append(&mut whole.canonical);
        fields.derived.append(&mut whole.derived);
        fields.notes.append(&mut whole.notes);
    }
    for (name, selector, units, values) in canonical {
        push_canonical_values(&mut fields, &grid, projection.clone(), &name, selector, &units, values);
    }
    fields.derived.extend(derived);
    push_model_own_planes(&mut fields, file, timeidx, &grid, projection.clone(), options);
    file.clear_cache();
    push_shared_light_recipe_grids(&mut fields, options, progress);
    if options.heavy_ecape {
        push_shared_heavy_recipe_grids(&mut fields, options, progress);
    }
    Ok(Ok(fields))
}

/// Sea-level pressure smoothed over high ground, over the frame's own terrain ([`display_mslp_on_grid`]).
fn smooth_mslp(values: &mut [f32], file: &WrfFile, timeidx: usize, grid: &LatLonGrid, projection: Option<&GridProjection>) {
    if let Ok(terrain) = file.terrain(timeidx) {
        if terrain.len() == values.len() {
            let terrain: Vec<f32> = terrain.iter().map(|&z| z as f32).collect();
            display_mslp_on_grid(values, &terrain, grid, projection);
        }
    }
}

/// Precipitation since the run began ([`total_precip`]).
fn push_total_precipitation(
    fields: &mut WrfHourFields,
    file: &WrfFile,
    timeidx: usize,
    grid: &LatLonGrid,
    projection: Option<GridProjection>,
    options: &WrfProcessOptions,
) {
    if options.should_process("apcp", Some("apcp"), WrfProductGroup::Core) {
        if let Some(values) = total_precip(file, timeidx, grid.lat_deg.len()) {
            push_canonical_values(fields, grid, projection, "apcp", core_field_selector("apcp"), "kg/m^2", values);
        }
    }
}

/// The planes a render names that no catalog publishes (`var:NAME@LEVEL`, observed radar).
fn asked_planes(options: &WrfProcessOptions) -> Vec<String> {
    let mut asked: Vec<String> =
        options.asked_planes.iter().chain(options.required_fields.iter().flatten()).cloned().collect();
    asked.sort();
    asked.dedup();
    asked
}

/// `var:obs_radar_lowest_tilt` / `var:obs_radar_composite`: observed radar gridded onto this frame
/// (crate::observed_radar), where a render asks for it.
fn push_observed_radar(
    fields: &mut WrfHourFields,
    file: &WrfFile,
    timeidx: usize,
    shape: GridShape,
    options: &WrfProcessOptions,
    progress: &mut (impl FnMut(String) + Send),
) {
    let required = &asked_planes(options);
    if !required.iter().any(|name| name == crate::observed_radar::LOWEST_TILT || name == crate::observed_radar::COMPOSITE) {
        return;
    }
    let valid = file
        .times()
        .ok()
        .and_then(|times| times.get(timeidx).cloned())
        .and_then(|stamp| crate::observed_radar::parse_valid(&stamp));
    match (valid, file.xlat(timeidx), file.xlong(timeidx)) {
        (Some(valid), Ok(lat), Ok(lon)) if lat.len() == shape.len() && lon.len() == shape.len() => {
            let spec = std::env::var(crate::observed_radar::VOLUMES_ENV).ok();
            let (planes, notes) = crate::observed_radar::planes(&lat, &lon, valid, required, spec.as_deref());
            for (name, values) in planes {
                fields.derived.push(OwnedDerivedField { name, units: "dBZ".to_string(), values });
            }
            for note in notes {
                progress(String::clone(&note));
                fields.notes.push(note);
            }
        }
        _ => fields.notes.push("observed radar: the frame's valid time or coordinates could not be read".into()),
    }
}

/// The hour of the columns `file` reads: a whole frame, or (`band`: its grid and the frame's projection) a band of rows,
/// which leaves out what [`read_frame_in_bands`] computes on the whole frame and says where it belongs.
#[allow(clippy::too_many_arguments)]
fn read_frame(
    file: &WrfFile,
    path: &Path,
    timeidx: usize,
    options: &WrfProcessOptions,
    stored_plane_index: Option<&netcrust::File>,
    progress: &mut (impl FnMut(String) + Send),
    snowfall_cache: &mut crate::snowfall::WindowCache,
    band: Option<(LatLonGrid, Option<GridProjection>)>,
) -> Result<(WrfHourFields, BandParts), String> {
    // Validate hostile/corrupt dimensions before xlat/xlong can allocate
    // coordinate planes. GridShape owns the shared desktop cell ceiling.
    let shape = GridShape::new(file.nx, file.ny).map_err(|err| err.to_string())?;
    let whole = band.is_none();
    let mut marks = BandMarks::default();
    let (grid, projection) = match band {
        Some(band) => band,
        None => wrf_horizontal_grid(file, path, timeidx, shape)?,
    };

    let mut fields = WrfHourFields {
        grid: grid.clone(),
        projection: projection.clone(),
        canonical: Vec::new(),
        derived: Vec::new(),
        volumes: Vec::new(),
        notes: Vec::new(),
    };

    // Every product below reads the file and the grid and nothing another
    // one wrote, so they are computed at once, each into its own part
    // and the parts are joined in this order:
    // the hour holds the same fields in the same order as one after
    // another. wrf-core's per-time cache is shared and thread-safe.
    //
    // The 3-D fields most of them start from are read first, so the groups
    // find them in wrf-core's cache instead of each building its own copy.
    // A field the file lacks is left for the product that needs it to note.
    // A scoped plan of surface planes alone (2 m temperature, 10 m winds)
    // reads no 3-D field at all, so it skips the warm-up.
    let timings = std::env::var_os("RUSTWX_IMPORT_TIMINGS").is_some();
    let prefetch_started = std::time::Instant::now();
    if options.wants_three_dimensional_prefetch() {
        // Only prefetch 3-D fields whose backing WRF variables actually exist in
        // this file; otherwise `full_pressure`/`full_geopotential` decompress
        // hundreds of megabytes of `P`/`PH` only to error out when `PB`/`PHB` are absent.
        let has_pres = file.has_var("P") && file.has_var("PB");
        let has_theta = file.has_var("T");
        let has_geop = file.has_var("PH") && file.has_var("PHB");
        let has_hgt = file.has_var("HGT");
        let has_qv = file.has_var("QVAPOR");
        if has_pres || has_theta || has_geop || has_hgt || has_qv {
            rayon::join(
                || {
                    rayon::join(
                        || {
                            rayon::join(
                                || if has_pres { let _ = file.full_pressure(timeidx); },
                                || if has_theta { let _ = file.full_theta(timeidx); },
                            );
                            if has_pres && has_theta {
                                let _ = file.temperature(timeidx);
                            }
                        },
                        || {
                            rayon::join(
                                || if has_geop { let _ = file.full_geopotential(timeidx); },
                                || if has_hgt { let _ = file.terrain(timeidx); },
                            );
                            if has_geop && has_hgt {
                                let _ = file.height_agl(timeidx);
                            }
                        },
                    )
                },
                || {
                    rayon::join(
                        || if has_qv { let _ = file.qvapor(timeidx); },
                        || if has_geop { let _ = file.geopotential_stag(timeidx); },
                    );
                },
            );
        }
    }
    if timings {
        progress(format!("IMPORT_STAGE prefetch-3d {:.3}s", prefetch_started.elapsed().as_secs_f64()));
    }
    let part = || WrfHourFields {
        grid: grid.clone(),
        projection: projection.clone(),
        canonical: Vec::new(),
        derived: Vec::new(),
        volumes: Vec::new(),
        notes: Vec::new(),
    };
    let mut parts: [WrfHourFields; 12] = std::array::from_fn(|_| part());
    // The stored-plane sweep reads the frame alone (2-D planes, a few hundred
    // MB at 60 km), so it is read beside the groups and joined where it always
    // was (push_stored_planes).
    let mut stored_read: Option<Result<Vec<crate::local_import::RawField2D>, String>> = None;
    // The index may exist for a raw extra's units alone; the sweep
    // runs only when a required plane is one no catalog publishes.
    let sweep_index = if options.wants_stored_planes(file) { stored_plane_index } else { None };
    {
        let progress_lock = std::sync::Mutex::new(&mut *progress);
        let report = &|message: String| {
            let mut sink = progress_lock.lock().unwrap_or_else(|poison| poison.into_inner());
            (*sink)(message);
        };
        let [ga, gb, gc, gd, ge, gf, gg, gh, gi, gj, gk, gl] = &mut parts;
        let grid = &grid;
        let projection = &projection;
        let snowfall_cache = &mut *snowfall_cache;
        let stored_slot = &mut stored_read;
        rayon::scope(|scope| {
        scope.spawn(move |_| {
            let _timer = ImportStageTimer::new("gn-stored-planes", report);
            let progress = &mut |message: String| report(message);
            *stored_slot = read_stored_planes(file, sweep_index, timeidx, shape, options, progress);
        });
        scope.spawn(move |_| {
            let _timer = ImportStageTimer::new("ga-core", report);
            #[allow(unused_mut)]
            let mut fields = ga;
            macro_rules! push_core {
                ($wrf:expr, $store:expr, $selector:expr, $units:expr) => {
                    if options.should_process($wrf, Some($store), WrfProductGroup::Core) {
                        push_canonical(
                            &mut fields,
                            file,
                            timeidx,
                            &grid,
                            projection.clone(),
                            $wrf,
                            $store,
                            $selector,
                            $units,
                        );
                    }
                };
            }

            push_core!(
                "terrain",
                "orography",
                core_field_selector("orography"),
                None
            );
            push_core!(
                "t2",
                "temperature_2m",
                core_field_selector("temperature_2m"),
                Some("K")
            );
            push_core!(
                "dp2m",
                "dewpoint_2m",
                core_field_selector("dewpoint_2m"),
                Some("K")
            );
            push_core!(
                "rh2m",
                "relative_humidity_2m",
                core_field_selector("relative_humidity_2m"),
                Some("%")
            );
            // WRF's raw U10/V10 components are grid-relative. Ask wrf-core for
            // `uvmet10` once, then split its [u_earth, v_earth] planes so the canonical
            // store names and sounding wind barbs are genuinely earth-relative. Keep
            // U10/V10 as the option-filter keys so saved `only`/`skip` profiles retain
            // their existing meaning.
            let want_u10 = options.should_process("U10", Some("u_10m"), WrfProductGroup::Core);
            let want_v10 = options.should_process("V10", Some("v_10m"), WrfProductGroup::Core);
            if want_u10 || want_v10 {
                match compute_var(file, "uvmet10", timeidx, Some("m/s"))
                    .and_then(|output| split_uvmet10(output, shape.len()))
                {
                    Ok((u_earth, v_earth, units)) => {
                        if want_u10 {
                            push_canonical_values(
                                &mut fields,
                                &grid,
                                projection.clone(),
                                "u_10m",
                                core_field_selector("u_10m"),
                                &units,
                                u_earth,
                            );
                        }
                        if want_v10 {
                            push_canonical_values(
                                &mut fields,
                                &grid,
                                projection.clone(),
                                "v_10m",
                                core_field_selector("v_10m"),
                                &units,
                                v_earth,
                            );
                        }
                    }
                    Err(err) => {
                        if want_u10 {
                            fields
                                .notes
                                .push(format!("u_10m unavailable: earth-rotated uvmet10: {err}"));
                        }
                        if want_v10 {
                            fields
                                .notes
                                .push(format!("v_10m unavailable: earth-rotated uvmet10: {err}"));
                        }
                    }
                }
            }
            push_core!(
                "wspd10",
                "wind_speed_10m",
                core_field_selector("wind_speed_10m"),
                Some("m/s")
            );
            // Sea-level pressure: every frame, WRF-shaped or converted from an MPAS mesh, is reduced the way the
            // analyses it is compared with are reduced, NCEP's Shuell method (rw_mpas::mslp).  wrf-core's `slp`
            // (wrf-python's DCOMPUTESEAPRS) warms every cold column toward 290.66 K: it read hex's pressure up to
            // 54 hPa low over Antarctica, Greenland and high terrain against the GFS analysis on the 120 km mesh, and
            // an ArWen start over northern Japan (2026-12-20 12Z, 3 km) 4.1 hPa low over land above 300 m against the
            // ECMWF analysis it was started from, by up to 18 hPa, with the state's own surface pressure right.
            // The reduction is then smoothed over rough ground the way operational graphics draw it
            // (crate::mslp_smoothing): at 3 km the raw reduction over hills was a tangle of closed isobars.
            if options.should_process("slp", Some("mslp"), WrfProductGroup::Core) {
                let reduced = shuell_mslp(file, timeidx, shape.len());
                match reduced {
                    Ok(mut values) => {
                        if whole {
                            smooth_mslp(&mut values, file, timeidx, grid, projection.as_ref());
                        }
                        push_canonical_values(
                            &mut fields,
                            &grid,
                            projection.clone(),
                            "mslp",
                            core_field_selector("mslp"),
                            "Pa",
                            values,
                        )
                    }
                    Err(err) => fields.notes.push(format!("mslp unavailable: {err}")),
                }
            }
            // Surface pressure (Pa) — required by the skew-T column builder. WRF PSFC
            // is a raw field (no `getvar` diagnostic), so push it explicitly with a
            // forced "Pa" unit rather than through `push_core!`.
            if options.should_process("PSFC", Some("surface_pressure"), WrfProductGroup::Core) {
                match compute_var(file, "PSFC", timeidx, Some("Pa")) {
                    Ok(output) => match single_plane(output, shape.len()) {
                        Ok((values, _units)) => push_canonical_values(
                            &mut fields,
                            &grid,
                            projection.clone(),
                            "surface_pressure",
                            core_field_selector("surface_pressure"),
                            "Pa",
                            values,
                        ),
                        Err(err) => fields.notes.push(format!("PSFC skipped: {err}")),
                    },
                    Err(err) => fields.notes.push(format!("PSFC unavailable: {err}")),
                }
            }
            push_core!(
                "pw",
                "pwat",
                core_field_selector("pwat"),
                None
            );
        });
        scope.spawn(move |_| {
            let _timer = ImportStageTimer::new("gb-reflectivity", report);
            #[allow(unused_mut)]
            let mut fields = gb;
            let progress = &mut |message: String| report(message);
            push_reflectivity_products(
                &mut fields,
                file,
                timeidx,
                &grid,
                projection.clone(),
                options,
                progress,
            );
        });
        scope.spawn(move |_| {
            let _timer = ImportStageTimer::new("gc-uh", report);
            #[allow(unused_mut)]
            let mut fields = gc;
            macro_rules! push_core {
                ($wrf:expr, $store:expr, $selector:expr, $units:expr) => {
                    if options.should_process($wrf, Some($store), WrfProductGroup::Core) {
                        push_canonical(
                            &mut fields,
                            file,
                            timeidx,
                            &grid,
                            projection.clone(),
                            $wrf,
                            $store,
                            $selector,
                            $units,
                        );
                    }
                };
            }

            if file.has_var("TKE") && options.should_process("TKE", Some("tke_lowest"), WrfProductGroup::Core) {
                match file.read_var("TKE", timeidx) {
                    Ok(values) if values.len() == file.nz * grid.shape.len() && file.nz > 0 => {
                        fields.derived.push(OwnedDerivedField {
                            name: "tke_lowest".to_string(), units: "m2 s-2".to_string(),
                            values: values[..grid.shape.len()].iter().map(|v| *v as f32).collect(),
                        });
                    },
                    result => fields.notes.push(format!("TKE lowest mass level unavailable: {:?}", result.err())),
                }
            }
            crate::wrf_vertical_velocity::push(
                &mut fields, file, timeidx, &grid, projection.clone(), options,
            );
            push_core!(
                "UP_HELI_MAX",
                "updraft_helicity_2to5km",
                core_field_selector("updraft_helicity_2to5km"),
                Some("m2/s2")
            );
            for (wrf_name, store_name, _, _) in UH_LAYER_ROWS {
                if file.has_var(wrf_name) {
                    push_core!(
                        wrf_name,
                        store_name,
                        core_field_selector(store_name),
                        Some("m2/s2")
                    );
                }
            }
        });
        scope.spawn(move |_| {
            let _timer = ImportStageTimer::new("gd-visibility-columns", report);
            #[allow(unused_mut)]
            let mut fields = gd;
            let progress = &mut |message: String| report(message);
            crate::visibility::push(&mut fields,file,timeidx,&grid,projection.clone(),options,progress);
            crate::wrf_column_planes::push_column_planes(
                &mut fields,
                file,
                timeidx,
                &grid,
                projection.clone(),
                options,
                progress,
            );
        });
        scope.spawn(move |_| {
            let _timer = ImportStageTimer::new("ge-apcp", report);
            if whole {
                push_total_precipitation(ge, file, timeidx, grid, projection.clone(), options);
            }
        });
        scope.spawn(move |_| {
            let _timer = ImportStageTimer::new("gf-chem-vertical", report);
            #[allow(unused_mut)]
            let mut fields = gf;
            push_chem_products(&mut fields, file, timeidx, &grid, projection.clone(), options);
            push_vertical_products(&mut fields, file, timeidx, &grid, projection.clone(), options);
        });
        scope.spawn(move |_| {
            let _timer = ImportStageTimer::new("gg-gust", report);
            #[allow(unused_mut)]
            let mut fields = gg;
            push_gust_10m(&mut fields, file, timeidx, &grid, projection.clone(), shape.len(), options);
        });
        scope.spawn(move |_| {
            let _timer = ImportStageTimer::new("gh-ptype", report);
            #[allow(unused_mut)]
            let mut fields = gh;
            push_precip_type(&mut fields, file, timeidx, &grid, projection.clone(), shape.len(), options);
        });
        scope.spawn(move |_| {
            let _timer = ImportStageTimer::new("gi-snowlevel", report);
            #[allow(unused_mut)]
            let mut fields = gi;
            push_snow_level_ft(&mut fields, file, timeidx, shape.len(), options);
        });
        scope.spawn(move |_| {
            let _timer = ImportStageTimer::new("gj-snowfall", report);
            if whole {
                crate::snowfall::push(gj, file, path, timeidx, options, grid, projection.clone(), snowfall_cache);
            }
        });
        scope.spawn(move |_| {
            let _timer = ImportStageTimer::new("gk-diagnostics", report);
            let total_twod = VARS
                .iter()
                .filter(|def| def.dim == VarDim::TwoD && !excluded_from_full_twod_pass(def.name))
                .count();
            let selected = VARS
                .iter()
                .filter(|def| {
                    if def.dim != VarDim::TwoD || excluded_from_full_twod_pass(def.name) {
                        return false;
                    }
                    let store_name = derived_name(def.name, None);
                    let group = if is_heavy_wrf_diagnostic(&store_name)
                        || is_heavy_wrf_diagnostic(def.name)
                    {
                        WrfProductGroup::Heavy
                    } else {
                        WrfProductGroup::Diagnostic
                    };
                    options.needs_diagnostic_grid(def.name, &store_name)
                        && options.should_process_diagnostic(def.name, &store_name, group)
                })
                .collect::<Vec<_>>();
            // In two waves, each wave's diagnostics at once. wrf-core keeps a
            // stacked result that the rest of its family reuses (CAPE with CIN,
            // LCL and LFC per parcel; the storm-motion stack under both
            // helicity depths, the shears and the Bunkers motions; the
            // effective layer) and the composites read. Computed all at once
            // each member of a family built the same stack itself (measured:
            // 1.7x the frame's peak memory for no shorter frame), so the loop
            // ran one after another and was the import's long pole: 15.4 s of
            // a 25.1 s 60 km import on 6.5 of 16 cores, every other group done
            // by 7.5 s. The first wave builds each stack once, one after
            // another ([`GK_STACK_LEADERS`]); the second computes the rest at
            // once from the warm cache. A cached stack is the value its builder computes
            // whoever asks first, so every plane holds the values the serial
            // loop wrote, and the parts are joined in the plan's order, so the
            // hour holds the same planes in the same order.
            let cells = shape.len();
            let mut slots: Vec<(Vec<OwnedDerivedField>, Vec<String>)> =
                (0..selected.len()).map(|_| (Vec::new(), Vec::new())).collect();
            let run_one = |index: usize, slot: &mut (Vec<OwnedDerivedField>, Vec<String>)| {
                let def = selected[index];
                report(format!(
                    "Computing WRF diagnostic {}/{total_twod}: {}",
                    index + 1,
                    def.name
                ));
                match compute_var_cyclonic(file, def.name, timeidx) {
                    Ok(output) => push_derived_output_into(&mut slot.0, &mut slot.1, def.name, output, cells),
                    Err(err) => slot.1.push(format!("{} unavailable: {err}", def.name)),
                }
            };
            {
                use rayon::prelude::*;
                let leader = |index: usize| GK_STACK_LEADERS.contains(&selected[index].name);
                // One stack at a time: each is parallel over its columns inside wrf-core, and the stacks side by
                // side put three parcels' temporaries on top of every other group's (60 km: 8.7 GB against 6.4).
                for (index, slot) in slots.iter_mut().enumerate().filter(|(index, _)| leader(*index)) {
                    run_one(index, slot);
                }
                // The rest from the warm cache, GK_SIDE_BY_SIDE at a time: a helicity or shear call builds its own
                // earth-rotated wind columns (two 3-D f64 copies), so the whole wave at once spiked the 60 km hour's
                // peak from 6.4 to 9.4 GB for under a second of loop.
                let mut rest: Vec<(usize, &mut (Vec<OwnedDerivedField>, Vec<String>))> =
                    slots.iter_mut().enumerate().filter(|(index, _)| !leader(*index)).collect();
                for wave in rest.chunks_mut(GK_SIDE_BY_SIDE) {
                    wave.par_iter_mut().for_each(|(index, slot)| run_one(*index, slot));
                }
            }
            for (derived, notes) in slots {
                gk.derived.extend(derived);
                gk.notes.extend(notes);
            }
        });
        scope.spawn(move |_| {
            let _timer = ImportStageTimer::new("gl-raw-extra", report);
            #[allow(unused_mut)]
            let mut fields = gl;
            for raw in RAW_EXTRA_CATALOG {
                let store_name = derived_name(raw, None);
                if !options.should_keep_frame_plane(raw, Some(&store_name)) {
                    continue;
                }
                if let Ok(mut output) = compute_var(file, raw, timeidx, None) {
                    // Native WRF can emit ALBEDO=-9999 at night without a
                    // fill attribute. Albedo outside its physical interval
                    // is missing, so it must not enter maps or differences.
                    if matches!(*raw, "ALBEDO" | "ALBSOL") {
                        for value in &mut output.data {
                            if !(0.0..=1.0).contains(value) { *value = f64::NAN; }
                        }
                    }
                    // A raw extra is the file's own variable, read without any
                    // conversion, so the file's units attribute is what its values
                    // are in. wrf-core's fallback table is only a guess at WRF's
                    // conventions and is kept only where the file names no unit.
                    if let Some(units) = stored_plane_index
                        .and_then(|index| crate::local_import::variable_units(index, raw))
                        .filter(|units| !units.trim().is_empty())
                    {
                        output.units = units;
                    }
                    // Native WRF uses "-" and the GPU writer uses an empty
                    // attribute for this dimensionless fraction. Publish the
                    // same unit so comparison panels accept either producer.
                    if matches!(*raw, "ALBEDO" | "ALBSOL") {
                        output.units = "1".to_owned();
                    }
                    push_derived_output(&mut fields, raw, output, shape.len());
                }
            }
        });
        });
    }
    // The parts in the order above: `ge`, the precipitation total, is the fifth and `gj`, the snowfall, the tenth.
    for (index, part) in parts.into_iter().enumerate() {
        match index {
            4 => marks.precipitation = fields.mark(),
            9 => marks.snowfall = fields.mark(),
            _ => {}
        }
        fields.canonical.extend(part.canonical);
        fields.derived.extend(part.derived);
        fields.notes.extend(part.notes);
    }

    let tail_started = std::time::Instant::now();
    let tail_stage = |progress: &mut (dyn FnMut(String) + Send), name: &str, since: &mut std::time::Instant| {
        if timings {
            progress(format!("IMPORT_STAGE tail-{name} {:.3}s", since.elapsed().as_secs_f64()));
        }
        *since = std::time::Instant::now();
    };
    let mut since = tail_started;
    push_stored_planes(&mut fields, stored_read, shape, progress);
    // `var:NAME@LEVEL`: a 3-D field on a height, pressure or model level a
    // render names (crate::wrf_level_planes).  Only on request.
    let asked = asked_planes(options);
    if !asked.is_empty() {
        let (planes, notes) = crate::wrf_level_planes::planes(file, timeidx, &asked);
        for plane in planes {
            if plane.values.len() == shape.len() {
                fields.derived.push(OwnedDerivedField { name: plane.name, units: plane.units, values: plane.values });
            }
        }
        fields.notes.extend(notes);
    }
    marks.observed_radar = fields.mark();
    if whole {
        push_observed_radar(&mut fields, file, timeidx, shape, options, progress);
    }

    tail_stage(&mut *progress, "stored-planes", &mut since);
    // Cloud cover, low, middle, high and total, from the model levels (push_level_cloud_cover): the model's own
    // cloud fraction where the frame carries one, else the fraction diagnosed from humidity and cloud condensate.
    push_level_cloud_cover(&mut fields, file, timeidx, &grid, projection.clone(), options);
    tail_stage(&mut *progress, "cloud-cover", &mut since);

    // The named derived heat, fire and lightning products read wrf-core's
    // memoized 3-D fields (temp, pres, QVAPOR, height_agl, PH, PHB, ua, va,
    // wa, dbz). They are computed here, while the diagnostics above have left
    // that cache warm, not after the volume build below has released it:
    // after the release each of their reads rebuilt its whole chain (7.5 s of
    // a 1400x981x59 hex window frame's 30 s import, 2026-11-15). Their part
    // joins the hour where it always joined, after the volumes, so the hour
    // holds the same fields in the same order. (Computed beside the groups
    // instead, the 60 km hour's peak rose from 6.9 to 9.1-9.4 GB.)
    let mut derived_part = WrfHourFields {
        grid: fields.grid.clone(),
        projection: fields.projection.clone(),
        canonical: Vec::new(),
        derived: Vec::new(),
        volumes: Vec::new(),
        notes: Vec::new(),
    };
    let pr92 = derived_diagnostics::compute(&mut derived_part, file, timeidx, &grid, projection.clone(), options);
    tail_stage(&mut *progress, "derived", &mut since);


    // Isobaric sounding volumes (temperature_iso/dewpoint_iso/u_iso/v_iso/
    // height_iso) so imported WRF runs produce skew-T soundings like the
    // downloaded models. Failure here never fails the hour — the 2D fields
    // still write; only the sounding is unavailable.
    //
    // NOTE: wrf-core's per-timestep intermediate cache must stay WARM into
    // this block. The volume build re-getvars pressure/temp/td/height/uvmet;
    // with the cache populated by the diagnostics above those are cheap
    // copies (measured peak 8.85 GB on the 800x800x79 Enderlin grid).
    // Clearing the cache first was measured to more than DOUBLE the peak
    // (18.3 GB): every read then recomputes its whole dependency chain
    // (staggered reads, destaggering, theta->T, …) with multi-hundred-MB
    // transients stacking on the re-growing cache. `build_iso_volumes` itself
    // clears the cache right after its LAST getvar (the hour's last), so the
    // interpolation loop and the store write below run without the ~5 GB of
    // dead intermediates.
    if options.viewer_2d {
        match isolate_panics("selected isobaric chart planes", || {
            crate::wrf_chart_planes::build_chart_planes(
                file,
                timeidx,
                shape.len(),
                &options.chart_selectors,
                progress,
            )
        }) {
            Ok((planes, height_note)) => {
                push_isobaric_recipe_planes(
                    &mut fields,
                    &grid,
                    projection.clone(),
                    planes.iter(),
                    options,
                );
                // The heights took the named mass-level fallback: the
                // run's notes say which heights its charts are.
                fields.notes.extend(height_note);
            }
            Err(error) => fields.notes.push(format!(
                "Selected isobaric chart planes unavailable: {error}"
            )),
        }
    } else if options.core_fields && options.wants_isobaric_volumes(file) {
        // Isolated for the same reason as `compute_var`: the volume builder's
        // `getvar` reads must degrade to a note, not kill the hour.
        // Preflight outside the isolated builder as well as inside it so this
        // process layer explicitly chooses the 2-D-only degradation before the
        // first volume getvar. The builder repeats the check to protect every
        // other caller.
        // Asked of the whole grid on a column sample, so a frame too large
        // for this host's memory is refused its volumes exactly as an
        // import of the whole frame is.
        // A band of rows holds its own columns alone.
        let volume_cells = match file.column_sample() {
            Some(sample) if whole => sample.full_cells(),
            _ => shape.len(),
        };
        let volumes_result = match preflight_iso_volume_shape(file.nz, volume_cells) {
            Ok(_) => isolate_panics("isobaric volumes", || {
                build_iso_volumes(file, timeidx, shape.len(), progress)
            }),
            Err(err) => Err(err),
        };
        match volumes_result {
            Ok((volumes, chart_volumes, surface, height_note)) => {
                fields.notes.extend(height_note);
                // The production isobaric chart recipes (500mb heights,
                // 700/850mb temperature/dewpoint, upper-level winds, RH,
                // absolute vorticity, ...) resolve per-level canonical
                // selector planes.  The sounding volumes' recipe levels are
                // published as selector planes (same interpolated bytes
                // serving both the skew-T columns and the chart lane), and
                // the chart-only rh/avo level planes ride alongside without
                // ever being persisted as store volumes.
                push_isobaric_recipe_planes(
                    &mut fields,
                    &grid,
                    projection.clone(),
                    volumes.iter().chain(chart_volumes.iter()),
                    options,
                );
                // A scoped plan that needed the build for its chart planes
                // alone writes no sounding volume: no 2-D picture reads one.
                if options.keeps_sounding_volumes() {
                    fields.volumes = volumes;
                }
                // Split wrf3d files (CONUS404 / GDEX CONUS-II) omit PSFC (and
                // sometimes T2/Td2/winds). Preserve their lowest-model-level
                // substitutes under explicit `approx_*` names so they remain
                // usable for a sounding without pretending to be true 2 m/10 m
                // observations or diagnostics.
                fill_missing_surface(&mut fields, &grid, projection.clone(), surface, options);
            }
            Err(err) => {
                let retained_2d_products = fields.canonical.len() + fields.derived.len();
                let note = volume_omission_note(retained_2d_products, &err);
                progress(note.clone());
                fields.notes.push(note);
            }
        }
    }

    tail_stage(&mut *progress, "volumes", &mut since);
    fields.canonical.extend(derived_part.canonical);
    fields.derived.extend(derived_part.derived);
    fields.notes.extend(derived_part.notes);

    if whole {
        push_model_own_planes(&mut fields, file, timeidx, &grid, projection.clone(), options);
    }
    tail_stage(&mut *progress, "model-planes", &mut since);

    // Release wrf-core's per-timestep intermediate cache before the caller
    // writes the hour to the store. `getvar` memoizes every 3-D f64
    // intermediate (pressure, theta, temperature, geopotential, heights,
    // QVAPOR, destaggered winds, …) inside `WrfFile` and only evicts when the
    // *timestep changes* (`prepare_cache_for_time`); its `clear_cache` is
    // never invoked upstream despite its doc comment. On a 250 m Enderlin
    // grid (800x800x79 ≈ 50.5 M cells, ~400 MB per cached field) that cache
    // holds ~5 GB. Dropping it here — after the hour's last `getvar`, before
    // `write_hour_from_fields_with_derived` — releases that memory for the
    // write phase and beyond at zero recompute cost (measured: working set
    // fell 8.8 GB -> 1.3 GB at this point instead of riding the write).
    // Usually a no-op now that `build_iso_volumes` clears after its last
    // getvar, but still essential when `core_fields` is off (no volume
    // build) or the volume build failed partway. catch_unwind: if a caught
    // diagnostic panic above poisoned the cache mutex, clearing would
    // re-panic; a stuck cache must not fail the hour.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| file.clear_cache()));
    tail_stage(&mut *progress, "clear-cache", &mut since);

    // wrf-core has no ml/mu parcel ECAPE diagnostic (`wrf_product_slug`
    // leaves those variants unmapped) and no ECAPE / derived-CAPE ratio at
    // all, so with `--heavy` on those grids are computed here through the
    // SAME shared recipe lane the GRIB heavy ingest calls: this hour's own
    // surface planes and `*_iso` volumes are assembled into the products-side
    // input pair and handed to `compute_store_heavy_grids`. Runs after the
    // wrf-core cache is released, so the f64 input volumes do not stack on
    // top of it.
    // The catalog recipes wrf-core has no diagnostic for come from the same shared recipe lane the GRIB ingest
    // calls, on this hour's surface planes and `*_iso` volumes ([`shared_light_recipe_slugs`]).
    if whole {
        push_shared_light_recipe_grids(&mut fields, options, progress);
        if options.heavy_ecape {
            push_shared_heavy_recipe_grids(&mut fields, options, progress);
        }
    }

    Ok((fields, BandParts { marks, pr92 }))
}

/// The model's own 2-D fields standing in for the planes this import computes from 3-D state, when a frame carries
/// no 3-D state to compute them and does carry the model's own (a hex frame converted from MPAS diag files alone,
/// whose record planes are `MPAS_<NAME>`, rw-mpas record field set).
///
/// Each row is used only when the import wrote no plane of that name, so a frame with its 3-D state imports exactly
/// as before. Each plane taken this way is named in the hour's notes with the field it came from.
///
/// THE BREAKAGE THIS PREVENTS (store-is-the-record proof, 24 Nov 2026): the 23 Nov 18Z live cycle was kept from its
/// diag files (its history files were not kept). Its store held the model's own sea-level pressure,
/// precipitable water, 1 km reflectivity and 50 to 925 hPa height, temperature, dewpoint, humidity and winds, yet
/// about 25 styled maps (MSLP and winds, the 250 to 925 mb charts, precipitable water, 2 m dewpoint and humidity,
/// 1 km reflectivity) were refused "not stored", drawable only as generic `var:` maps.
fn push_model_own_planes(
    fields: &mut WrfHourFields,
    file: &WrfFile,
    timeidx: usize,
    grid: &LatLonGrid,
    projection: Option<GridProjection>,
    options: &WrfProcessOptions,
) {
    let cells = grid.lat_deg.len();
    let have = |fields: &WrfHourFields, name: &str| fields.canonical.iter().any(|(stored, _)| stored == name);
    let read = |source: &str| -> Option<Vec<f32>> {
        compute_var(file, source, timeidx, None)
            .ok()
            .and_then(|output| single_plane(output, cells).ok())
            .map(|(values, _units)| values)
    };
    let mut taken: Vec<String> = Vec::new();
    let mut take = |fields: &mut WrfHourFields, store: &str, selector: FieldSelector, units: &str, sources: &[String],
                    adjust: &dyn Fn(Vec<f32>) -> Vec<f32>| {
        if have(fields, store) || !options.should_process(store, Some(store), WrfProductGroup::Core) {
            return;
        }
        for source in sources {
            if let Some(values) = read(source) {
                push_canonical_values(fields, grid, projection.clone(), store, selector, units, adjust(values));
                taken.push(format!("{store} <- {source}"));
                return;
            }
        }
    };
    let same = |values: Vec<f32>| values;
    // The model's own CAPE and CIN (MPAS-A's diagnostics write them as `cape` and `cin`; a hex or MPAS frame carries
    // them as the record planes MPAS_CAPE and MPAS_CIN) and top-of-atmosphere outgoing longwave (OLR, the field map's
    // row from `olrtoa`). CIN is held negative, as every CIN chart is: MPAS-A writes its magnitude.
    // THE BREAKAGE THIS PREVENTS (globe card gate, 26 Nov 2026): these were in every hex store yet drawable only as
    // generic `var:` maps (OLR with the generic ramp's colours), which the globe does not tile, so a fresh hex run's
    // globe had no CAPE, CIN or OLR of the model's own.
    let negative = |values: Vec<f32>| values.into_iter().map(model_cin_negative).collect::<Vec<f32>>();
    take(fields, &FieldSelector::surface(CanonicalField::ModelCape).key(),
         FieldSelector::surface(CanonicalField::ModelCape), "J/kg", &["MPAS_CAPE".to_string()], &same);
    take(fields, &FieldSelector::surface(CanonicalField::ModelCin).key(),
         FieldSelector::surface(CanonicalField::ModelCin), "J/kg", &["MPAS_CIN".to_string()], &negative);
    {
        let selector = FieldSelector::nominal_top(CanonicalField::OutgoingLongwaveRadiationFlux);
        take(fields, &selector.key(), selector, "W/m^2", &["OLR".to_string(), "MPAS_OLRTOA".to_string()], &same);
    }
    // The model's own grid-scale snow since the run began (SNOWNC, the field map's row from `snownc`), liquid
    // equivalent in mm: one frame's own value, so a store kept hour by hour has it (the snowfall windows, which
    // integrate frames, do not). THE BREAKAGE THIS PREVENTS (globe 6 h card run, 26 Nov 2026): a history written with
    // `--history-field snownc` carried it, yet the globe's `nc` was "not in the renderer's catalog".
    {
        let selector = FieldSelector::surface(CanonicalField::GridScaleSnowAccumulation);
        take(fields, &selector.key(), selector, "mm", &["SNOWNC".to_string(), "MPAS_SNOWNC".to_string()], &same);
    }
    let terrain: Option<Vec<f32>> = file
        .terrain(timeidx)
        .ok()
        .filter(|z| z.len() == cells)
        .map(|z| z.iter().map(|&v| v as f32).collect());
    // Sea-level pressure, smoothed over high ground exactly as the computed one is (crate::mslp_smoothing).
    let smoothed = |mut values: Vec<f32>| {
        if let Some(terrain) = &terrain {
            display_mslp_on_grid(&mut values, terrain, grid, projection.as_ref());
        }
        values
    };
    take(fields, "pwat", core_field_selector("pwat"), "mm", &["MPAS_PRECIPW".to_string()], &same);
    take(
        fields,
        REFLECTIVITY_1KM_STORE,
        reflectivity_1km_selector(),
        "dBZ",
        &["MPAS_REFL10CM_1KM".to_string()],
        &same,
    );
    // Cloud cover, total and by layer, from the model's own layer cloud fractions (MODEL_OWN_CLOUD_COVER).
    // THE BREAKAGE THIS PREVENTS (the globe's Cloud layer, 25 Nov 2026): a run kept from its diag files had no cloud
    // map at all. The cloud-cover charts are diagnosed from 3-D humidity, which such a frame does not carry, so the
    // only cloud plane in its store was outgoing longwave as a generic `var:` map with a placeholder colour band.
    for (field, sources) in MODEL_OWN_CLOUD_COVER {
        let selector = FieldSelector::entire_atmosphere(field);
        let store = selector.key();
        let sources: Vec<String> = sources.iter().map(|name| (*name).to_string()).collect();
        take(fields, &store, selector, "%", &sources, &cloud_fraction_percent);
    }
    // The chart levels, from the model's own isobaric diagnostics (and its z/t_isobaric levels for height and
    // temperature where the named levels stop). Absolute vorticity is the relative vorticity the model writes on its
    // vertices (the record set's cell mean of each cell's corners) plus the Coriolis parameter.
    let coriolis: Vec<f32> = grid
        .lat_deg
        .iter()
        .map(|&lat| (2.0 * 7.292_115e-5 * (lat as f64).to_radians().sin()) as f32)
        .collect();
    let plus_f = |values: Vec<f32>| values.iter().zip(&coriolis).map(|(v, f)| v + f).collect::<Vec<f32>>();
    for level in ISOBARIC_RECIPE_LEVELS_HPA {
        let rows: [(CanonicalField, &str, Vec<String>); 6] = [
            (
                CanonicalField::GeopotentialHeight,
                "gpm",
                vec![format!("MPAS_HEIGHT_{level}HPA"), format!("MPAS_Z_ISOBARIC_{level}HPA")],
            ),
            (
                CanonicalField::Temperature,
                "K",
                vec![format!("MPAS_TEMPERATURE_{level}HPA"), format!("MPAS_T_ISOBARIC_{level}HPA")],
            ),
            (CanonicalField::Dewpoint, "K", vec![format!("MPAS_DEWPOINT_{level}HPA")]),
            (CanonicalField::UWind, "m/s", vec![format!("MPAS_UZONAL_{level}HPA")]),
            (CanonicalField::VWind, "m/s", vec![format!("MPAS_UMERIDIONAL_{level}HPA")]),
            (CanonicalField::AbsoluteVorticity, "s-1", vec![format!("MPAS_VORTICITY_{level}HPA")]),
        ];
        for (field, units, sources) in rows {
            let selector = FieldSelector::isobaric(field, level);
            let store = selector.key();
            if field == CanonicalField::AbsoluteVorticity {
                take(fields, &store, selector, units, &sources, &plus_f);
            } else {
                take(fields, &store, selector, units, &sources, &same);
            }
        }
    }
    // 2 m dewpoint and humidity from the frame's own Q2 and T2, as wrf-core computes them (dp2m, rh2m), with the
    // surface pressure the frame lacks from the hypsometric equation, down from the lowest of the model's own isobaric
    // levels at least 250 m clear of the ground (its height and temperature; the layer's mean virtual temperature from
    // that level and T2). A level below the ground is the model's extrapolation and is not used: interpolating through
    // them read the surface pressure 15 % high at 1.5 to 2.5 km and 39 % high above (California run, F006, against the
    // model's own surface pressure); this way the error is 0.21 % at the 99th percentile and the dewpoint's 0.03 K
    // (0.14 K at worst). The surface pressure itself is not stored: the soundings read that plane as the model's.
    // Where the frame carries the model's 2 m potential temperature (TH2M), the surface pressure is exact:
    // p = 1e5 (T2 / TH2M)^(cp/Rd), as the model's surface layer relates the two (0.65 Pa at the 99th percentile on
    // the California run against its own surface pressure); the hypsometric estimate below is the fallback.
    let th2m = read("MPAS_TH2M");
    // The surface pressure both stand-ins below start from (stand_in_surface_pressure): the frame's own PSFC where it
    // carries one, else T2 / TH2M, never T2 / TH2M at the run's initial time.
    // Read only when a stand-in below will run: a frame with its 3-D state (every WRF frame) reads nothing more.
    let stand_in = !have(fields, "mslp") || !have(fields, "dewpoint_2m") || !have(fields, "relative_humidity_2m");
    let psfc = stand_in
        .then(|| read("PSFC"))
        .flatten()
        .filter(|plane| plane.iter().any(|&p| surface_pressure_usable(p as f64)));
    let at_start = stand_in && frame_at_initial_time(file, timeidx);
    let surface_pressure = |c: usize, t2_k: Option<f64>| {
        stand_in_surface_pressure(
            psfc.as_ref().map(|plane| plane[c] as f64),
            t2_k,
            th2m.as_ref().map(|plane| plane[c] as f64),
            at_start,
        )
    };
    if !have(fields, "dewpoint_2m") || !have(fields, "relative_humidity_2m") {
        let q2 = read("Q2");
        let t2 = read("T2");
        let mut levels: Vec<(f64, Vec<f32>, Vec<f32>)> = Vec::new();
        for level in [1000u16, 925, 850, 700, 500, 250, 200, 100, 50] {
            if let (Some(height), Some(temperature)) =
                (read(&format!("MPAS_HEIGHT_{level}HPA")), read(&format!("MPAS_TEMPERATURE_{level}HPA")))
            {
                levels.push((f64::from(level) * 100.0, height, temperature));
            }
        }
        if let (Some(q2), Some(t2), Some(terrain)) = (q2, t2, terrain.as_ref()) {
            if !levels.is_empty() || th2m.is_some() || psfc.is_some() {
                let mut dew = vec![f32::NAN; cells];
                let mut rh = vec![f32::NAN; cells];
                for c in 0..cells {
                    let ground = terrain[c] as f64;
                    let q = q2[c] as f64;
                    let t_k = t2[c] as f64;
                    if !ground.is_finite() || !q.is_finite() || !t_k.is_finite() {
                        continue;
                    }
                    let exact = surface_pressure(c, Some(t_k)).map(|(p, _)| p);
                    let Some(p_pa) = exact.or_else(|| levels.iter().find_map(|(p, z, t)| {
                        let (z, t) = (z[c] as f64, t[c] as f64);
                        (z.is_finite() && t.is_finite() && z - ground >= 250.0).then(|| {
                            let virtual_mean = 0.5 * (t_k + t) * (1.0 + 0.61 * q);
                            p * (9.80665 * (z - ground) / (287.04 * virtual_mean)).exp()
                        })
                    })) else {
                        continue;
                    };
                    let t_c = t_k - 273.15;
                    dew[c] = (wrf_core::diag::moisture::at_most_temperature(
                        wrf_core::diag::moisture::dewpoint_2m_c(q, p_pa),
                        t_c,
                    ) + 273.15) as f32;
                    let e = q * (p_pa / 100.0) / (0.622 + q);
                    let es = 6.112 * (17.67 * t_c / (t_c + 243.5)).exp();
                    rh[c] = (e / es * 100.0).clamp(0.0, 100.0) as f32;
                }
                let source = if psfc.is_some() {
                    "Q2, T2 and the frame's own surface pressure (PSFC)"
                } else if th2m.is_some() && !at_start {
                    "Q2, T2 and the surface pressure from T2 and TH2M"
                } else {
                    "Q2, T2 and a hypsometric surface pressure (MPAS isobaric level 250 m clear of the ground)"
                };
                for (store, units, values) in [("dewpoint_2m", "K", dew), ("relative_humidity_2m", "%", rh)] {
                    if !have(fields, store) && options.should_process(store, Some(store), WrfProductGroup::Core) {
                        push_canonical_values(fields, grid, projection.clone(), store, core_field_selector(store), units, values);
                        taken.push(format!("{store} <- {source}"));
                    }
                }
            }
        }
    }
    // Sea-level pressure by the history route's own reduction (NCEP Shuell, rw_mpas::mslp, as shuell_mslp reduces
    // a frame with its 3-D state), from the diag stream's fields: the exact surface pressure (T2 / TH2M), the lowest
    // model level's temperature (MPAS temperature_surface IS that level's) and vapour (from dewpoint_surface), at the
    // terrain. THE BREAKAGE THIS PREVENTS (store-is-the-record proof 2, 24 Nov 2026): the model's own mslp (the
    // DCOMPUTESEAPRS reduction, which warms cold columns) stood in, and over high ground it read 2.0 hPa low on
    // average at 500 to 1,500 m and 2.9 hPa above (7 at the 99th percentile) against the history route. This way, on
    // the California run's native cells: 0.02 hPa at 500 to 1,500 m, 0.06 above (0.12 at the 99th percentile; the
    // rest is the lowest level's height above the ground, which a diag file does not carry). Over the sea it is the
    // surface pressure itself, as before. The model's own mslp is the fallback for a frame without these fields, and
    // is named so in the notes.
    // The surface pressure the reduction starts from is the frame's own PSFC where it carries one, else T2 / TH2M,
    // and never T2 / TH2M at the run's initial time (stand_in_surface_pressure). THE BREAKAGE THIS PREVENTS (globe
    // card gate, 26 Nov 2026): at the initial time the model has not run its surface layer, so its T2 and TH2M are
    // the start file's pair, not related by the surface pressure. On the 18Z mesh (705,794 cells) the pressure they
    // give at F000 was 17.9 hPa RMS off the model's surface_pressure, 229 hPa at worst (F001: 0.009 RMS), and a
    // frame kept without 3-D heights drew sea-level pressure from 936 to 1072 hPa: a tangle of closed isobars over
    // every range, 16.5 hPa high on average over the sea, and a 1085.6 hPa high on the globe. A frame converted from
    // a history carries the model's surface pressure itself as PSFC; a diag-only frame at its initial time has no
    // surface pressure to start from and draws the model's own mslp, named so in the notes.
    if !have(fields, "mslp") && options.should_process("mslp", Some("mslp"), WrfProductGroup::Core) {
        let mut reduced: Option<(Vec<f32>, String)> = None;
        let t2 = read("T2");
        let start = (0..cells).find_map(|c| surface_pressure(c, t2.as_ref().map(|t| t[c] as f64))).map(|(_, from)| from);
        if let (Some(from), Some(t1), Some(td1), Some(terrain)) =
            (start, read("MPAS_TEMPERATURE_SURFACE"), read("MPAS_DEWPOINT_SURFACE"), terrain.as_ref())
        {
            let values = (0..cells)
                .map(|c| {
                    let (t, td, z) = (t1[c] as f64, td1[c] as f64, terrain[c] as f64);
                    match surface_pressure(c, t2.as_ref().map(|t| t[c] as f64)) {
                        Some((ps, _)) if t.is_finite() && td.is_finite() && z.is_finite() => {
                            rw_mpas::mslp::shuell_mslp_pa(ps, z, t, mixing_ratio_from_dewpoint(td, ps), z) as f32
                        }
                        _ => f32::NAN,
                    }
                })
                .collect::<Vec<f32>>();
            reduced = Some((
                values,
                format!(
                    "NCEP Shuell, the history route's reduction, from {} and the lowest level's temperature_surface \
                     and dewpoint_surface",
                    from.describe()
                ),
            ));
        } else if let Some(values) = read("MPAS_MSLP") {
            let why = if at_start && th2m.is_some() && psfc.is_none() {
                "at the run's initial time T2 and TH2M are the start file's pair, not the surface pressure, and this \
                 frame carries no PSFC"
            } else {
                "this frame has no surface pressure, TH2M or temperature_surface for the history route's"
            };
            reduced = Some((values, format!("MPAS_MSLP, the model's own reduction (it reads low over high ground; {why})")));
        }
        if let Some((values, source)) = reduced {
            push_canonical_values(fields, grid, projection.clone(), "mslp", core_field_selector("mslp"), "Pa",
                                  smoothed(values));
            taken.push(format!("mslp <- {source}"));
        }
    }
    // The chart humidity over water, from the level's own temperature and dewpoint, as the history route computes it
    // (wrf-core rh: e / es over water, Bolton, clamped 0 to 100 %; the model's dewpoint is Bolton's inverse of the
    // same e). THE BREAKAGE THIS PREVENTS (store-is-the-record proof 2): the model's relhum, taken over ice in cold
    // air, stood in: 10.5 % higher on average at 500 hPa than the history route, up to 165 % at 200 hPa. A level with
    // no dewpoint gets no humidity plane (its maps are refused by name), never the model's relhum.
    for level in ISOBARIC_RECIPE_LEVELS_HPA {
        let selector = FieldSelector::isobaric(CanonicalField::RelativeHumidity, level);
        let store = selector.key();
        if have(fields, &store) || !options.should_process(&store, Some(&store), WrfProductGroup::Core) {
            continue;
        }
        let temperature = read(&format!("MPAS_TEMPERATURE_{level}HPA"))
            .or_else(|| read(&format!("MPAS_T_ISOBARIC_{level}HPA")));
        let (Some(temperature), Some(dewpoint)) = (temperature, read(&format!("MPAS_DEWPOINT_{level}HPA"))) else {
            continue;
        };
        let values = temperature
            .iter()
            .zip(&dewpoint)
            .map(|(&t, &td)| {
                if t.is_finite() && td.is_finite() {
                    rh_over_water_from_dewpoint(t as f64, td as f64)
                } else {
                    f32::NAN
                }
            })
            .collect::<Vec<f32>>();
        push_canonical_values(fields, grid, projection.clone(), &store, selector, "%", values);
        taken.push(format!(
            "{store} <- MPAS_TEMPERATURE_{level}HPA and MPAS_DEWPOINT_{level}HPA, over water as the history route"
        ));
    }
    if !taken.is_empty() {
        fields.notes.push(format!(
            "model's own fields stand in for planes the frame has no 3-D state to compute: {}",
            taken.join("; ")
        ));
    }
}

/// Add every heavy (ECAPE-class) recipe grid the shared lane realizes and
/// this hour does not already carry under that slug, so wrf-core's own
/// authoritative diagnostics keep their names and only the gaps are filled.
/// A missing input degrades to a note: the 2-D fields and the soundings
/// still write.
/// The non-heavy catalog recipes the wrfout import's core computes no plane for (lifted index, DCAPE, 0-3 km EHI,
/// the virtual-temperature lapse rates, the surface LCL, ...): the shared recipe lane computes them.
/// THE BREAKAGE THIS PREVENTS (a 3 km Iowa frame, 20 Dec 2026): each was refused by name, "not stored: ingest did
/// not realize this recipe grid", though every input it reads was in the hour.
pub(crate) fn shared_light_recipe_slugs() -> Vec<&'static str> {
    // The heat, fire and lightning planes the import computes itself (`derived_diagnostics`) are not the lane's.
    let own = |slug: &str| {
        derived_diagnostics::SURFACE.contains(&slug) || derived_diagnostics::PRODUCTS.iter().any(|(name, _)| *name == slug)
    };
    rustwx_products::derived::store_derived_recipe_slugs()
        .into_iter()
        .filter(|slug| wrf_core_diagnostic_for_store_name(slug).is_none() && !own(slug))
        .collect()
}

fn push_shared_light_recipe_grids(
    fields: &mut WrfHourFields,
    options: &WrfProcessOptions,
    progress: &mut impl FnMut(String),
) {
    let wanted: Vec<&'static str> = shared_light_recipe_slugs()
        .into_iter()
        .filter(|slug| options.should_process(slug, Some(slug), WrfProductGroup::Diagnostic))
        .filter(|slug| {
            !fields.canonical.iter().any(|(name, _)| name == slug)
                && !fields.derived.iter().any(|field| field.name == *slug)
        })
        .collect();
    if wanted.is_empty() {
        return;
    }
    if fields.volumes.is_empty() {
        fields.notes.push(format!(
            "recipe grids {} unavailable: this hour has no isobaric sounding volumes for their columns",
            wanted.join(", ")
        ));
        return;
    }
    progress(format!("computing the shared recipe grids wrf-core carries no diagnostic for: {}", wanted.join(", ")));
    let grid = fields.grid.clone();
    let projection = fields.projection.clone();
    let outcome = {
        let canonical = &fields.canonical;
        let volumes = &fields.volumes;
        isolate_panics("shared recipe grids", || {
            let (surface, pressure, basis) =
                crate::local_import::wrf_heavy_compute_inputs(&grid, projection.clone(), canonical, volumes)?;
            rustwx_products::derived::compute_store_derived_grids_for(&surface, &pressure, &wanted)
                .map(|grids| (grids, basis))
                .map_err(|err| format!("shared recipe lane: {err}"))
        })
    };
    let (grids, basis) = match outcome {
        Ok(value) => value,
        Err(err) => {
            fields.notes.push(format!("recipe grids {} unavailable: {err}", wanted.join(", ")));
            return;
        }
    };
    if !basis.substituted.is_empty() {
        fields.notes.push(format!(
            "shared recipe grids computed from lowest-model-level surface stand-ins for {}: this file carries no \
             true 2 m / 10 m plane for them",
            basis.substituted.join(", ")
        ));
    }
    let mut added = Vec::new();
    for grid_values in grids {
        fields.derived.push(OwnedDerivedField {
            name: grid_values.slug.to_string(),
            units: grid_values.units,
            values: grid_values.values.into_iter().map(|value| value as f32).collect(),
        });
        added.push(grid_values.slug);
    }
    fields.notes.push(format!(
        "shared recipe grids added from {} isobaric levels: {}",
        basis.levels,
        added.join(", ")
    ));
}

fn push_shared_heavy_recipe_grids(
    fields: &mut WrfHourFields,
    options: &WrfProcessOptions,
    progress: &mut impl FnMut(String),
) {
    if fields.volumes.is_empty() {
        fields.notes.push(
            "shared heavy (ECAPE) recipe grids unavailable: this hour has no isobaric \
             sounding volumes for the parcel columns"
                .to_string(),
        );
        return;
    }
    progress(
        "computing the shared heavy (ECAPE) recipe grids wrf-core carries no diagnostic for"
            .to_string(),
    );
    let grid = fields.grid.clone();
    let projection = fields.projection.clone();
    let outcome = {
        let canonical = &fields.canonical;
        let volumes = &fields.volumes;
        isolate_panics("shared heavy recipe grids", || {
            crate::local_import::compute_wrf_heavy_store_grids(
                &grid,
                projection.clone(),
                canonical,
                volumes,
            )
        })
    };
    let (heavy, basis) = match outcome {
        Ok(value) => value,
        Err(err) => {
            fields
                .notes
                .push(format!("shared heavy (ECAPE) recipe grids unavailable: {err}"));
            return;
        }
    };
    if let Some(note) = basis.note() {
        fields.notes.push(note);
    }
    let mut added = Vec::new();
    for grid_values in heavy.grids {
        let slug = grid_values.slug;
        if !options.should_process(slug, Some(slug), WrfProductGroup::Heavy) {
            continue;
        }
        let already = fields
            .canonical
            .iter()
            .any(|(name, _)| name == slug)
            || fields.derived.iter().any(|field| field.name == slug);
        if already {
            continue;
        }
        fields.derived.push(OwnedDerivedField {
            name: slug.to_string(),
            units: grid_values.units,
            values: grid_values
                .values
                .into_iter()
                .map(|value| value as f32)
                .collect(),
        });
        added.push(slug);
    }
    if !added.is_empty() {
        fields.notes.push(format!(
            "shared heavy (ECAPE) recipe grids added from {} isobaric levels: {}",
            basis.levels,
            added.join(", ")
        ));
    }
    for skip in heavy.skipped {
        fields.notes.push(format!(
            "heavy recipe '{}' skipped: {}",
            skip.slug, skip.reason
        ));
    }
    if heavy.ecape_failure_count > 0 {
        fields.notes.push(format!(
            "shared heavy (ECAPE) recipe grids: {} column(s) whose parcel ascent failed carry NaN",
            heavy.ecape_failure_count
        ));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReflectivityVolumeSource {
    NativeRefl10cm,
    GenericDbzFallback,
}

/// Keep source selection separate from decoding so the fail-closed rule is
/// explicit and directly testable: a present-but-broken native field is an
/// error, never permission to substitute a different reflectivity formula.
fn select_reflectivity_volume<T>(
    native_present: bool,
    read_native: impl FnOnce() -> Result<T, String>,
    compute_fallback: impl FnOnce() -> Result<T, String>,
) -> Result<(T, ReflectivityVolumeSource), String> {
    if native_present {
        read_native().map(|volume| (volume, ReflectivityVolumeSource::NativeRefl10cm))
    } else {
        compute_fallback().map(|volume| (volume, ReflectivityVolumeSource::GenericDbzFallback))
    }
}

/// The global attribute a converted mesh frame says what its `REFC` holds in
/// (`rw_mpas::convert::REFC_NOTE_ATTRIBUTE` writes it, on a frame carrying the
/// cumulus scheme's rain rate; `main.rs` puts it on the composite map's title).
const REFC_NOTE_ATTRIBUTE: &str = "GPUWM_REFC_NOTE";

/// Whether the composite reflectivity is the frame's own `REFC`, not the
/// column maximum of its volume: when there is no volume, or when the frame
/// says its `REFC` holds more than the volume does.
///
/// THE BREAKAGE THIS PREVENTS (hrrrv5 + Grell-Freitas-Li zoom globe, f006 over
/// 2,700 km, 2026-10-31; a recorded run): rw_mpas_convert
/// adds the cumulus scheme's rain to `REFC` and says so, but a frame that also
/// has a `REFL_10CM` volume was drawn from the volume, which holds only the
/// microphysics. The map read "incl. parameterised convection" and showed
/// 1.2 % of the area above 10 dBZ against the same frame's REFC 27.4 %, missing
/// rain bands its own rain map showed. A frame with no note (a WRF or ArWen
/// file, a run with no cumulus scheme) still draws its volume, bit for bit.
fn composite_draws_refc(refc_present: bool, volume_present: bool, refc_holds_more: bool) -> bool {
    refc_present && (!volume_present || refc_holds_more)
}

fn checked_volume_cells(nz: usize, ny: usize, nx: usize) -> Result<usize, String> {
    checked_horizontal_cells(ny, nx)?
        .checked_mul(nz)
        .ok_or_else(|| {
            format!("3-D dimensions [{nz}, {ny}, {nx}] overflow the platform address space")
        })
}

fn validate_native_reflectivity_volume(
    values: Vec<f64>,
    actual_shape: &[usize],
    nz: usize,
    ny: usize,
    nx: usize,
) -> Result<Vec<f64>, String> {
    let expected = checked_volume_cells(nz, ny, nx)?;
    if actual_shape != [nz, ny, nx] {
        return Err(format!(
            "native REFL_10CM shape/order mismatch: expected [{nz},{ny},{nx}], got {actual_shape:?}"
        ));
    }
    if values.len() != expected {
        return Err(format!(
            "native REFL_10CM shape/length mismatch: expected [{nz},{ny},{nx}] ({expected} values), got {} values",
            values.len()
        ));
    }
    Ok(values)
}

fn take_three_dimensional_output(
    name: &str,
    output: VarOutput,
    nz: usize,
    ny: usize,
    nx: usize,
) -> Result<Vec<f64>, String> {
    let expected = checked_volume_cells(nz, ny, nx)?;
    let [actual_nz, actual_ny, actual_nx] = output.shape.as_slice() else {
        return Err(format!(
            "{name} expected shape [{nz},{ny},{nx}], got {:?}",
            output.shape
        ));
    };
    if (*actual_nz, *actual_ny, *actual_nx) != (nz, ny, nx) || output.data.len() != expected {
        return Err(format!(
            "{name} expected shape [{nz},{ny},{nx}] with {expected} values, got {:?} with {} values",
            output.shape,
            output.data.len()
        ));
    }
    Ok(output.data)
}

fn read_reflectivity_volume(
    file: &WrfFile,
    timeidx: usize,
) -> Result<(Vec<f64>, ReflectivityVolumeSource), String> {
    let native_present = file.has_var("REFL_10CM");
    select_reflectivity_volume(
        native_present,
        || {
            isolate_panics("native REFL_10CM", || {
                let shape = file
                    .var_shape_no_time("REFL_10CM")
                    .map_err(|err| err.to_string())?;
                let values = file
                    .read_var("REFL_10CM", timeidx)
                    .map_err(|err| err.to_string())?;
                validate_native_reflectivity_volume(values, &shape, file.nz, file.ny, file.nx)
            })
        },
        || {
            compute_var(file, "dbz", timeidx, Some("dBZ")).and_then(|output| {
                take_three_dimensional_output("generic dbz", output, file.nz, file.ny, file.nx)
            })
        },
    )
}

fn interpolate_dbz_in_linear_z(lower_dbz: f64, upper_dbz: f64, fraction: f64) -> f64 {
    let lower_z = 10.0_f64.powf(lower_dbz / 10.0);
    let upper_z = 10.0_f64.powf(upper_dbz / 10.0);
    let interpolated_z = lower_z + fraction * (upper_z - lower_z);
    if interpolated_z.is_finite() && interpolated_z > 0.0 {
        10.0 * interpolated_z.log10()
    } else {
        f64::NAN
    }
}

/// Interpolate each model column to a geometric AGL height. Reflectivity is
/// logarithmic, so interpolation occurs in linear Z and converts back to dBZ.
/// Targets outside the valid model-height bracket are deliberately missing;
/// no vertical extrapolation is scientifically implied.
fn reflectivity_at_height_agl(
    dbz_3d: &[f64],
    height_agl_3d: &[f64],
    nz: usize,
    cells: usize,
    target_m: f64,
) -> Result<Vec<f64>, String> {
    let expected = nz
        .checked_mul(cells)
        .ok_or_else(|| "reflectivity interpolation volume length overflow".to_string())?;
    if dbz_3d.len() != expected || height_agl_3d.len() != expected {
        return Err(format!(
            "reflectivity interpolation requires {expected} values per volume, got reflectivity {} and height {}",
            dbz_3d.len(),
            height_agl_3d.len()
        ));
    }
    if !target_m.is_finite() {
        return Err("reflectivity interpolation target must be finite".to_string());
    }

    let mut result = vec![f64::NAN; cells];
    for ij in 0..cells {
        // An exact model-level hit must not be perturbed by interpolation.
        for k in 0..nz {
            let index = k * cells + ij;
            if height_agl_3d[index] == target_m && valid_reflectivity_dbz(dbz_3d[index]) {
                result[ij] = dbz_3d[index];
                break;
            }
        }
        if result[ij].is_finite() {
            continue;
        }

        for k in 0..nz.saturating_sub(1) {
            let lower = k * cells + ij;
            let upper = (k + 1) * cells + ij;
            let h0 = height_agl_3d[lower];
            let h1 = height_agl_3d[upper];
            let dbz0 = dbz_3d[lower];
            let dbz1 = dbz_3d[upper];
            if !h0.is_finite()
                || !h1.is_finite()
                || !valid_reflectivity_dbz(dbz0)
                || !valid_reflectivity_dbz(dbz1)
            {
                continue;
            }
            let bracketed = (h0 < target_m && target_m < h1) || (h1 < target_m && target_m < h0);
            if !bracketed {
                continue;
            }
            let fraction = (target_m - h0) / (h1 - h0);
            result[ij] = interpolate_dbz_in_linear_z(dbz0, dbz1, fraction);
            break;
        }
    }
    Ok(result)
}

fn composite_reflectivity_selector() -> FieldSelector {
    FieldSelector::entire_atmosphere(CanonicalField::CompositeReflectivity)
}

fn reflectivity_1km_selector() -> FieldSelector {
    FieldSelector::height_agl(CanonicalField::RadarReflectivity, 1000)
}

#[allow(clippy::too_many_arguments)]
fn push_reflectivity_products(
    fields: &mut WrfHourFields,
    file: &WrfFile,
    timeidx: usize,
    grid: &LatLonGrid,
    projection: Option<GridProjection>,
    options: &WrfProcessOptions,
    progress: &mut impl FnMut(String),
) {
    let mut want_composite = options.should_process(
        COMPOSITE_REFLECTIVITY_FILTER,
        Some(COMPOSITE_REFLECTIVITY_STORE),
        WrfProductGroup::Core,
    );
    let want_1km = options.should_process(
        REFLECTIVITY_1KM_FILTER,
        Some(REFLECTIVITY_1KM_STORE),
        WrfProductGroup::Core,
    );
    if !want_composite && !want_1km {
        return;
    }

    // A frame with no 3-D REFL_10CM but the model's own column-maximum
    // reflectivity (REFD_MAX: WRF's diagnostic, and hex's MPAS diag
    // refl10cm_max carried by rw_mpas_convert) draws composite reflectivity
    // from that diagnostic, not from the renderer's hydrometeor fallback.
    // THE BREAKAGE THIS PREVENTS: hex's 72 h TC run keeps only the diag
    // plane, and its composite maps were the fallback's guess at the model.
    let mut want_composite = want_composite;
    if want_composite && !file.has_var("REFL_10CM") && file.has_var("REFD_MAX") {
        match compute_var(file, "REFD_MAX", timeidx, None)
            .and_then(|output| single_plane(output, grid.shape.len()))
        {
            Ok((values, _units)) => {
                progress("Reading the model's column-maximum reflectivity REFD_MAX".to_string());
                push_canonical_values(
                    fields,
                    grid,
                    projection.clone(),
                    COMPOSITE_REFLECTIVITY_STORE,
                    composite_reflectivity_selector(),
                    "dBZ",
                    values,
                );
                want_composite = false;
            }
            Err(err) => fields.notes.push(format!("REFD_MAX unreadable, using the fallback: {err}")),
        }
        if !want_1km {
            return;
        }
    }

    // The same for the 1 km reflectivity: a frame with no 3-D REFL_10CM that carries the model's own reflectivity at
    // 1 km above ground (hex's MPAS diagnostic refl10cm_1km, the record plane MPAS_REFL10CM_1KM rw_mpas_convert writes)
    // draws the 1 km map from it, not from the renderer's hydrometeor estimate. THE BREAKAGE THIS PREVENTS (globe store
    // profile, 27 Nov 2026): the 60 km and variable-mesh globes drew 1 km reflectivity from a generic dBZ volume
    // built for it alone (4.2 s an hour at 60 km), while the composite on the same globe was the model's own and the
    // model's own 1 km plane sat unused in the same store, so the two maps disagreed about what the model said.
    let mut want_1km = want_1km;
    if want_1km && !file.has_var("REFL_10CM") && file.has_var(MODEL_REFLECTIVITY_1KM) {
        match compute_var(file, MODEL_REFLECTIVITY_1KM, timeidx, None)
            .and_then(|output| single_plane(output, grid.shape.len()))
        {
            Ok((values, _units)) => {
                progress(format!("Reading the model's own 1 km reflectivity {MODEL_REFLECTIVITY_1KM}"));
                push_canonical_values(
                    fields,
                    grid,
                    projection.clone(),
                    REFLECTIVITY_1KM_STORE,
                    reflectivity_1km_selector(),
                    "dBZ",
                    values,
                );
                want_1km = false;
            }
            Err(err) => fields.notes.push(format!("{MODEL_REFLECTIVITY_1KM} unreadable, using the fallback: {err}")),
        }
    }
    if !want_composite && !want_1km {
        return;
    }

    let native_present = file.has_var("REFL_10CM");
    // The model's own column maximum (REFC: an MPAS run's refl10cm_max from
    // its diagnostics stream, carried by rw_mpas_convert) draws the composite
    // when there is no REFL_10CM volume, instead of the hydrometeor fallback.
    // THE BREAKAGE THIS PREVENTS (case study 2025-05-19, H2, 2026-10-24): the
    // hex MPAS-physics route writes no 3-D refl10cm, so its composite maps
    // were the renderer's estimate, not the model's diagnostic.
    let refc_holds_more = file
        .global_attr_str(REFC_NOTE_ATTRIBUTE)
        .is_ok_and(|note| !note.trim().is_empty());
    if want_composite && composite_draws_refc(file.has_var("REFC"), native_present, refc_holds_more) {
        let read = isolate_panics("native REFC", || {
            let values = file.read_var("REFC", timeidx).map_err(|err| err.to_string())?;
            if values.len() != grid.shape.len() {
                return Err(format!(
                    "native REFC has {} values, the grid {}",
                    values.len(),
                    grid.shape.len()
                ));
            }
            Ok(values
                .into_iter()
                .map(|v| if valid_reflectivity_dbz(v) { v } else { f64::NAN })
                .collect::<Vec<f64>>())
        });
        match read {
            Ok(values) => {
                progress("Reading native column-maximum reflectivity REFC".to_string());
                push_canonical_values(
                    fields,
                    grid,
                    projection.clone(),
                    COMPOSITE_REFLECTIVITY_STORE,
                    composite_reflectivity_selector(),
                    "dBZ",
                    clean_values(&values),
                );
                if !want_1km {
                    return;
                }
                // The 1 km product still needs a volume: read it below.
                want_composite = false;
            }
            Err(err) => fields.notes.push(format!(
                "native REFC unreadable ({err}); composite falls back to the volume or the hydrometeor dbz"
            )),
        }
    }
    progress(if native_present {
        "Reading native WRF REFL_10CM reflectivity volume".to_string()
    } else {
        "REFL_10CM absent; computing generic hydrometeor dbz fallback".to_string()
    });
    let (dbz_3d, source) = match read_reflectivity_volume(file, timeidx) {
        Ok(result) => result,
        Err(err) => {
            let detail = if native_present {
                format!(
                    "native REFL_10CM failed; generic dbz fallback was not used because the native variable is present: {err}"
                )
            } else {
                format!("generic dbz fallback failed after native REFL_10CM was absent: {err}")
            };
            if want_composite {
                fields.notes.push(format!(
                    "{COMPOSITE_REFLECTIVITY_STORE} unavailable: {detail}"
                ));
            }
            if want_1km {
                fields
                    .notes
                    .push(format!("{REFLECTIVITY_1KM_STORE} unavailable: {detail}"));
            }
            return;
        }
    };
    if source == ReflectivityVolumeSource::GenericDbzFallback {
        fields.notes.push(
            "REFL_10CM absent; reflectivity products use the generic hydrometeor dbz fallback"
                .to_string(),
        );
    }

    if want_composite {
        match composite_reflectivity_from_dbz(&dbz_3d, file.nz, grid.shape.len()) {
            Ok(values) => push_canonical_values(
                fields,
                grid,
                projection.clone(),
                COMPOSITE_REFLECTIVITY_STORE,
                composite_reflectivity_selector(),
                "dBZ",
                clean_values(&values),
            ),
            Err(err) => fields
                .notes
                .push(format!("{COMPOSITE_REFLECTIVITY_STORE} unavailable: {err}")),
        }
    }

    if want_1km {
        let height_result =
            compute_var(file, "height_agl", timeidx, Some("m")).and_then(|output| {
                take_three_dimensional_output("height_agl", output, file.nz, file.ny, file.nx)
            });
        match height_result.and_then(|height_agl| {
            reflectivity_at_height_agl(&dbz_3d, &height_agl, file.nz, grid.shape.len(), 1_000.0)
        }) {
            Ok(values) => push_canonical_values(
                fields,
                grid,
                projection,
                REFLECTIVITY_1KM_STORE,
                reflectivity_1km_selector(),
                "dBZ",
                clean_values(&values),
            ),
            Err(err) => fields
                .notes
                .push(format!("{REFLECTIVITY_1KM_STORE} unavailable: {err}")),
        }
    }
}

/// Every stored `(Time, south_north, west_east)` plane the file carries
/// that this import has not already produced under some other name.
///
/// The concrete breakage this prevents: a variable a user added to their
/// own WRF Registry — `MSLP_ANOM`, a bespoke tracer, an in-house
/// diagnostic — is in the wrfout but in neither of this route's two fixed
/// catalogs, so it never reached the store and the generic
/// `--products var:wrf_mslp_anom` answered
/// `stored 2-D variable "wrf_mslp_anom" does not exist`. The remedy is
/// metadata-level on purpose: the plane is carried through under the same
/// `wrf_<sanitized>` name the light import already gives it, so nothing
/// about a new user variable needs new product code.
///
/// Two rules keep it additive. A name this import already produced is
/// skipped, so the canonical, unit-checked, earth-relative fields win over
/// the raw plane behind them (`T2` stays `temperature_2m` AND keeps its
/// existing `wrf_t2` browse plane from the diagnostic registry). And the
/// planes answer the same `--only`/`--skip` token grammar under the Raw
/// group as the rest of the import.
/// The stored-plane sweep, read half: every stored 2-D plane of the frame its options keep, read beside the import's
/// groups (it reads the frame alone). `None` when the sweep does not run. [`push_stored_planes`] then leaves out each
/// plane a product of the hour already wrote under the same name, which is the order the sweep always decided in.
fn read_stored_planes(
    file: &WrfFile,
    index: Option<&netcrust::File>,
    timeidx: usize,
    shape: GridShape,
    options: &WrfProcessOptions,
    progress: &mut dyn FnMut(String),
) -> Option<Result<Vec<crate::local_import::RawField2D>, String>> {
    if !options.stored_planes {
        return None;
    }
    // `None` only when the caller could not build the metadata index; it
    // already reported why, and the science suite is unaffected, so this is
    // a note-free no-op rather than a refusal.
    let index = index?;
    // A scoped plan that keeps the frame's own planes (the `globe` keep profile) leaves some of the whole plan's
    // planes uncomputed. A stored plane of the same name must not take their place: the store would hold the
    // frame's raw variable under a name the whole plan gives a diagnostic (raw PW under `wrf_pw`). Every name the
    // whole plan could publish is therefore left to the whole plan.
    let whole_plan: std::collections::HashSet<String> = if options.keep_frame_planes && options.required_fields.is_some() {
        options.whole_plan_published(file).into_iter().collect()
    } else {
        std::collections::HashSet::new()
    };
    let source = crate::local_import::PlaneSource::new(index, Some(file), timeidx);
    Some(
        crate::local_import::read_raw_wrf_mass_grid_fields_where(
            &source,
            shape.nx,
            shape.ny,
            progress,
            &mut |wrf_name, store_name| {
                !whole_plan.contains(store_name) && options.should_keep_frame_plane(wrf_name, Some(store_name))
            },
        )
        .map_err(|err| err.to_string()),
    )
}

/// The stored-plane sweep, write half: the planes [`read_stored_planes`] read, less each one a product of the hour
/// already wrote under the same name, carried into the hour.
fn push_stored_planes(
    fields: &mut WrfHourFields,
    read: Option<Result<Vec<crate::local_import::RawField2D>, String>>,
    shape: GridShape,
    progress: &mut impl FnMut(String),
) {
    let Some(planes) = read else {
        return;
    };
    let mut produced = fields
        .canonical
        .iter()
        .map(|(name, _)| name.clone())
        .collect::<std::collections::HashSet<_>>();
    produced.extend(fields.derived.iter().map(|field| field.name.clone()));
    match planes.map(|planes| planes.into_iter().filter(|plane| !produced.contains(&plane.name)).collect::<Vec<_>>()) {
        Ok(planes) => {
            if !planes.is_empty() {
                progress(format!(
                    "carried {} stored 2-D plane(s) no product catalog names: {}",
                    planes.len(),
                    planes
                        .iter()
                        .map(|field| field.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            for plane in planes {
                if plane.values.len() != shape.len() {
                    fields.notes.push(format!(
                        "{} skipped: carries {} values; expected {}",
                        plane.name,
                        plane.values.len(),
                        shape.len()
                    ));
                    continue;
                }
                fields.derived.push(OwnedDerivedField {
                    name: plane.name,
                    units: plane.units,
                    values: plane.values,
                });
            }
        }
        // A failed sweep costs the user's own planes, not the hour: the
        // science suite above is already built and independently valid.
        Err(err) => fields.notes.push(format!(
            "stored 2-D planes unavailable: {err}; a variable this file \
             carries but no product catalog names will not render through \
             var:<name>"
        )),
    }
}

/// `maxdbz` is intentionally omitted here: the dedicated reflectivity path
/// derives the canonical composite from the same preferred 3-D volume used by
/// the 1-km product. Running the registry's generic `maxdbz` would both repeat
/// expensive work and publish a contradictory `wrf_maxdbz` field.
fn excluded_from_full_twod_pass(name: &str) -> bool {
    matches!(
        name,
        "lat" | "lon" | "cape2d" | "cape2d_wrfpython" | "maxdbz"
    )
}

/// Add lowest-model-level [`SurfaceFallback`] values for skew-T use when the
/// file did not provide the real surface product. These are approximations,
/// not true PSFC/T2/Td2/U10/V10 values, so they stay under explicit
/// `approx_*` store names and surface selectors; an exact counterpart always
/// wins.
fn fill_missing_surface(
    fields: &mut WrfHourFields,
    grid: &LatLonGrid,
    projection: Option<GridProjection>,
    surface: SurfaceFallback,
    options: &WrfProcessOptions,
) {
    let entries: [(&str, &str, &str, FieldSelector, &str, Vec<f32>); 5] = [
        (
            "PSFC",
            "surface_pressure",
            "approx_surface_pressure",
            FieldSelector::surface(CanonicalField::Pressure),
            "Pa",
            surface.surface_pressure_pa,
        ),
        (
            "t2",
            "temperature_2m",
            "approx_temperature_2m",
            FieldSelector::surface(CanonicalField::Temperature),
            "K",
            surface.temperature_2m_k,
        ),
        (
            "dp2m",
            "dewpoint_2m",
            "approx_dewpoint_2m",
            FieldSelector::surface(CanonicalField::Dewpoint),
            "K",
            surface.dewpoint_2m_k,
        ),
        (
            "U10",
            "u_10m",
            "approx_u_10m",
            FieldSelector::surface(CanonicalField::UWind),
            "m/s",
            surface.u_10m,
        ),
        (
            "V10",
            "v_10m",
            "approx_v_10m",
            FieldSelector::surface(CanonicalField::VWind),
            "m/s",
            surface.v_10m,
        ),
    ];
    for (source_name, exact_name, approx_name, selector, units, values) in entries {
        if !options.should_process(source_name, Some(approx_name), WrfProductGroup::Core) {
            continue;
        }
        let exact_exists = fields
            .canonical
            .iter()
            .any(|(existing, _)| existing == exact_name);
        if !exact_exists {
            let previous_len = fields.canonical.len();
            push_canonical_values(
                fields,
                grid,
                projection.clone(),
                approx_name,
                selector,
                units,
                values,
            );
            if fields.canonical.len() > previous_len {
                fields.notes.push(format!(
                    "{approx_name} synthesized from the lowest WRF model level because {exact_name} was unavailable"
                ));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_canonical(
    fields: &mut WrfHourFields,
    file: &WrfFile,
    timeidx: usize,
    grid: &LatLonGrid,
    projection: Option<GridProjection>,
    wrf_name: &str,
    store_name: &str,
    selector: FieldSelector,
    units: Option<&str>,
) {
    match compute_var(file, wrf_name, timeidx, units) {
        Ok(output) => match single_plane(output, grid.shape.len()) {
            Ok((values, actual_units)) => push_canonical_values(
                fields,
                grid,
                projection,
                store_name,
                selector,
                &actual_units,
                values,
            ),
            Err(err) => fields.notes.push(format!("{wrf_name} skipped: {err}")),
        },
        Err(err) => fields.notes.push(format!("{wrf_name} unavailable: {err}")),
    }
}

/// The isobaric levels the production direct chart recipes plot. A subset
/// of the canonical 37-level ladder the volumes interpolate, so publishing
/// them is a copy of existing certified planes, never a second
/// interpolation.
const ISOBARIC_RECIPE_LEVELS_HPA: [u16; 8] = [200, 250, 300, 500, 600, 700, 850, 925];

/// Publish the chart-recipe levels of the interpolated `*_iso` volumes as
/// canonical selector planes (`geopotential_height_500hpa`, ...).  Values
/// are byte-identical to the corresponding volume level; cells outside a
/// column's model pressure range stay NaN exactly as the sounding path
/// leaves them.  Store names are the selector keys, and each plane honors
/// the same only/skip filters as every other product.
fn push_isobaric_recipe_planes<'a>(
    fields: &mut WrfHourFields,
    grid: &LatLonGrid,
    projection: Option<GridProjection>,
    volumes: impl Iterator<Item = &'a crate::wrf_volumes::IsoVolume>,
    options: &WrfProcessOptions,
) {
    let canonical_field = |volume_name: &str| -> Option<CanonicalField> {
        ISOBARIC_RECIPE_VOLUMES
            .iter()
            .find(|(name, _)| *name == volume_name)
            .map(|(_, field)| *field)
    };
    for volume in volumes {
        let Some(field) = canonical_field(&volume.name) else {
            continue;
        };
        for (level_hpa, plane) in &volume.levels {
            if !ISOBARIC_RECIPE_LEVELS_HPA.contains(level_hpa) {
                continue;
            }
            let selector = FieldSelector::isobaric(field, *level_hpa);
            let store_name = selector.key();
            if !options.should_process(&store_name, Some(&store_name), WrfProductGroup::Core) {
                continue;
            }
            push_canonical_values(
                fields,
                grid,
                projection.clone(),
                &store_name,
                selector,
                &volume.units,
                plane.clone(),
            );
        }
    }
}

pub(crate) fn push_canonical_values(
    fields: &mut WrfHourFields,
    grid: &LatLonGrid,
    projection: Option<GridProjection>,
    store_name: &str,
    selector: FieldSelector,
    units: &str,
    values: Vec<f32>,
) {
    match SelectedField2D::new(selector, units, grid.clone(), values) {
        Ok(field) => {
            let field = if let Some(projection) = projection {
                field.with_projection(projection)
            } else {
                field
            };
            fields.canonical.push((store_name.to_string(), field));
        }
        Err(err) => fields
            .notes
            .push(format!("{store_name} skipped: invalid field: {err}")),
    }
}

fn push_derived_output(
    fields: &mut WrfHourFields,
    wrf_name: &str,
    output: VarOutput,
    cells: usize,
) {
    push_derived_output_into(&mut fields.derived, &mut fields.notes, wrf_name, output, cells);
}

/// [`push_derived_output`] into the two lists alone, for a worker that holds no hour of its own (the diagnostic
/// loop's families, which run at once and are joined in the plan's order).
fn push_derived_output_into(
    derived: &mut Vec<OwnedDerivedField>,
    notes: &mut Vec<String>,
    wrf_name: &str,
    output: VarOutput,
    cells: usize,
) {
    let units = output.units.clone();
    match output.shape.as_slice() {
        [ny, nx] => {
            let plane_cells = match checked_horizontal_cells(*ny, *nx) {
                Ok(value) => value,
                Err(err) => {
                    notes.push(format!("{wrf_name} skipped: {err}"));
                    return;
                }
            };
            if plane_cells != cells || output.data.len() != cells {
                notes.push(format!(
                    "{wrf_name} skipped: shape {:?} describes {plane_cells} cells and carries {} values; expected {cells}",
                    output.shape,
                    output.data.len()
                ));
                return;
            }
            derived.push(OwnedDerivedField {
                name: derived_name(wrf_name, None),
                units,
                values: clean_values(&output.data),
            });
        }
        [count, ny, nx] => {
            let plane_cells = match checked_horizontal_cells(*ny, *nx) {
                Ok(value) => value,
                Err(err) => {
                    notes.push(format!("{wrf_name} skipped: {err}"));
                    return;
                }
            };
            if plane_cells != cells {
                notes.push(format!(
                    "{wrf_name} skipped: shape {:?} describes {plane_cells} cells per plane; expected {cells}",
                    output.shape
                ));
                return;
            }
            let expected_values = match count.checked_mul(cells) {
                Some(value) => value,
                None => {
                    notes.push(format!(
                        "{wrf_name} skipped: component count {count} times {cells} cells overflows the platform address space"
                    ));
                    return;
                }
            };
            if output.data.len() != expected_values {
                notes.push(format!(
                    "{wrf_name} skipped: shape {:?} requires {expected_values} values, got {}",
                    output.shape,
                    output.data.len()
                ));
                return;
            }
            for index in 0..*count {
                let Some(start) = index.checked_mul(cells) else {
                    notes.push(format!(
                        "{wrf_name} skipped split {index}: component offset overflow"
                    ));
                    return;
                };
                let Some(end) = start.checked_add(cells) else {
                    notes.push(format!(
                        "{wrf_name} skipped split {index}: component end offset overflow"
                    ));
                    return;
                };
                let Some(values) = output.data.get(start..end) else {
                    notes.push(format!(
                        "{wrf_name} skipped split {index}: offsets {start}..{end} exceeded data length {}",
                        output.data.len()
                    ));
                    return;
                };
                derived.push(OwnedDerivedField {
                    name: derived_name(wrf_name, Some(index)),
                    units: units.clone(),
                    values: clean_values(values),
                });
            }
        }
        other => notes.push(format!(
            "{wrf_name} skipped: unsupported shape {:?} for 2D store",
            other
        )),
    }
}

/// Read the first mass-level plane without getvar's diagnostic dispatch.
/// Source spelling is exact, including lower-case o3. Validate dimensions so
/// a staggered or transposed array cannot masquerade as a surface product.
fn chem_plane(file: &WrfFile, row: &ChemProductRow, timeidx: usize) -> Result<Vec<f32>, String> {
    // The row's present sources, summed plane by plane (one quantity, one unit).
    let mut total: Option<Vec<f32>> = None;
    for source in row.sources().filter(|source| file.has_var(source)) {
        let plane = chem_source_plane(file, row, source, timeidx)?;
        total = Some(match total {
            None => plane,
            Some(mut sum) => {
                for (into, value) in sum.iter_mut().zip(plane) {
                    *into += value;
                }
                sum
            }
        });
    }
    total.ok_or_else(|| format!("none of {:?} is in this wrfout", row.sources().collect::<Vec<_>>()))
}

fn chem_source_plane(file: &WrfFile, row: &ChemProductRow, source: &str, timeidx: usize) -> Result<Vec<f32>, String> {
    if row.lowest_level && file.nz == 0 {
        return Err(format!("{} has no first mass level; refusing an empty surface plane", source));
    }
    let dims = file.var_shape_no_time(source).map_err(|err| err.to_string())?;
    let cells = file.nx.checked_mul(file.ny).ok_or("chem plane cell count overflow")?;
    let expected = if row.lowest_level { vec![file.nz, file.ny, file.nx] }
                   else { vec![file.ny, file.nx] };
    if dims != expected {
        return Err(format!("{} dimensions {dims:?}, expected {expected:?}; refusing a misplaced surface plane", source));
    }
    let values = file.read_var(source, timeidx).map_err(|err| err.to_string())?;
    let count = if row.lowest_level { cells.checked_mul(file.nz).ok_or("chem volume cell count overflow")? }
                else { cells };
    if values.len() != count {
        return Err(format!("{} has {} values, expected {count}; refusing an incomplete surface plane", source, values.len()));
    }
    Ok(values[..cells].iter().map(|value| {
        let value = *value as f32;
        if !value.is_finite() || value.abs() > 1.0e30 { f32::NAN }
        else { value * row.scale }
    }).collect())
}

fn push_chem_products(
    fields: &mut WrfHourFields, file: &WrfFile, timeidx: usize,
    grid: &LatLonGrid, projection: Option<GridProjection>, options: &WrfProcessOptions,
) {
    for row in options.chem_rows_for(file) {
        match chem_plane(file, row, timeidx) {
            Ok(values) => push_canonical_values(fields, grid, projection.clone(), row.store_name,
                                                row.selector, row.selector.native_units(), values),
            Err(err) => fields.notes.push(format!("{} skipped: {err}", row.store_name)),
        }
    }
}

fn single_plane(output: VarOutput, cells: usize) -> Result<(Vec<f32>, String), String> {
    single_plane_raw(output, cells).map(|(values, units)| (clean_values(&values), units))
}

/// [`single_plane`]'s shape checks, the values as wrf-core gave them.
fn single_plane_raw(output: VarOutput, cells: usize) -> Result<(Vec<f64>, String), String> {
    let (ny, nx) = match output.shape.as_slice() {
        [ny, nx] | [1, ny, nx] => (*ny, *nx),
        other => return Err(format!("expected [ny,nx], got {other:?}")),
    };
    let plane_cells = checked_horizontal_cells(ny, nx)?;
    if plane_cells != cells {
        return Err(format!(
            "shape {:?} describes {plane_cells} cells, expected {cells}",
            output.shape
        ));
    }
    if output.data.len() != cells {
        return Err(format!(
            "shape {:?} requires {cells} values, got {}",
            output.shape,
            output.data.len()
        ));
    }
    Ok((output.data, output.units))
}

/// Split wrf-core's earth-rotated `uvmet10` result into canonical 2-D planes.
/// The diagnostic contract is `[2, ny, nx]`; validating both the advertised
/// shape and backing length keeps malformed output from being mistaken for a
/// pair of surface components.
fn split_uvmet10(output: VarOutput, cells: usize) -> Result<(Vec<f32>, Vec<f32>, String), String> {
    let [components, ny, nx] = output.shape.as_slice() else {
        return Err(format!(
            "expected uvmet10 shape [2,ny,nx], got {:?}",
            output.shape
        ));
    };
    if *components != 2 {
        return Err(format!(
            "expected two uvmet10 components, got shape {:?}",
            output.shape
        ));
    }
    let plane_cells = checked_horizontal_cells(*ny, *nx)?;
    if plane_cells != cells {
        return Err(format!(
            "uvmet10 shape {:?} describes {plane_cells} cells per component, expected {cells}",
            output.shape
        ));
    }
    let expected_values = (*components).checked_mul(cells).ok_or_else(|| {
        "uvmet10 component length overflows the platform address space".to_string()
    })?;
    if output.data.len() != expected_values {
        return Err(format!(
            "uvmet10 shape {:?} requires {expected_values} values, got {}",
            output.shape,
            output.data.len()
        ));
    }
    let (u, v) = output.data.split_at(cells);
    Ok((clean_values(u), clean_values(v), output.units))
}

fn checked_horizontal_cells(ny: usize, nx: usize) -> Result<usize, String> {
    ny.checked_mul(nx).ok_or_else(|| {
        format!("horizontal dimensions [{ny}, {nx}] overflow the platform address space")
    })
}

/// Sea-level pressure (Pa) of a frame by the NCEP Shuell
/// reduction ([`rw_mpas::mslp`]) from the frame's own fields: the lowest
/// model level's temperature, vapour and height, the surface pressure and the
/// terrain.  Layout: wrf-core's planes, level-major, `cells` per level.
pub(crate) fn shuell_mslp(
    file: &WrfFile,
    timeidx: usize,
    cells: usize,
) -> Result<Vec<f32>, String> {
    let temperature = file.temperature(timeidx).map_err(|e| format!("temperature: {e}"))?;
    let qvapor = file.qvapor(timeidx).map_err(|e| format!("QVAPOR: {e}"))?;
    let height = file.height_msl(timeidx).map_err(|e| format!("height: {e}"))?;
    let psfc = file.psfc(timeidx).map_err(|e| format!("PSFC: {e}"))?;
    let terrain = file.terrain(timeidx).map_err(|e| format!("HGT: {e}"))?;
    for (name, len) in [
        ("temperature", temperature.len()),
        ("QVAPOR", qvapor.len()),
        ("height", height.len()),
    ] {
        if len < cells {
            return Err(format!("{name} carries {len} values, fewer than one level of {cells}"));
        }
    }
    if psfc.len() != cells || terrain.len() != cells {
        return Err(format!(
            "PSFC/HGT carry {}/{} values for {cells} columns",
            psfc.len(),
            terrain.len()
        ));
    }
    Ok((0..cells)
        .map(|ij| {
            rw_mpas::mslp::shuell_mslp_pa(psfc[ij], terrain[ij], temperature[ij], qvapor[ij], height[ij])
                as f32
        })
        .collect())
}

/// One plane as the map store holds it: what a map of this frame draws.
#[derive(Debug, Clone)]
pub struct MapPlane {
    pub units: String,
    pub values: Vec<f32>,
}

/// The map store's own planes of one frame, by store name (`names`), with
/// the import's notes: the very import a render runs, scoped to these
/// names, so whoever reads a plane here reads the numbers on the map.
///
/// WHAT BREAKAGE THIS PREVENTS (item 178, 20 Dec 2026): the GRIB2 option
/// that promises the maps' numbers asked wrf-core for `cloudfrac` and
/// `maxdbz`, while the maps had moved to the model's own cloud fraction and
/// REFL_10CM: 0 % high cloud in the file where the map was overcast, and
/// reflectivity up to 36 dBZ apart.
pub fn map_planes(
    file: &WrfFile,
    path: &Path,
    timeidx: usize,
    names: &[&str],
) -> Result<(std::collections::BTreeMap<String, MapPlane>, Vec<String>), String> {
    let options = WrfProcessOptions {
        required_fields: Some(names.iter().map(|name| (*name).to_string()).collect()),
        ..WrfProcessOptions::default()
    }
    .normalized();
    let fields = read_wrf_products(file, path, timeidx, &options, None, &mut |_| {},
                                   &mut crate::snowfall::WindowCache::default())?;
    let mut planes = std::collections::BTreeMap::new();
    for (name, field) in fields.canonical {
        planes.entry(name).or_insert(MapPlane { units: field.units, values: field.values });
    }
    for field in fields.derived {
        planes.entry(field.name).or_insert(MapPlane { units: field.units, values: field.values });
    }
    Ok((planes, fields.notes))
}

pub fn compute_var(
    file: &WrfFile,
    name: &str,
    timeidx: usize,
    units: Option<&str>,
) -> Result<VarOutput, String> {
    let opts = ComputeOpts {
        units: units.map(str::to_string),
        ..ComputeOpts::default()
    };
    // Isolate each diagnostic: a panic inside wrf-core (or a crate it calls
    // into, e.g. ecape-rs) on a pathological grid/profile must cost that ONE
    // field — recorded as a note — not the whole multi-minute import. Without
    // this, the unwind kills the rw-ui-wrf-process worker and the entire
    // import dies with "WRF worker stopped unexpectedly".
    isolate_panics(name, || {
        getvar(file, name, Some(timeidx), &opts).map_err(|err| err.to_string())
    })
}

/// Helicity-family diagnostics drawn the CYCLONIC way in either hemisphere (render-anywhere items 14 and 46).
const CYCLONIC_HELICITY_FAMILY: &[&str] = &["srh1", "srh3", "srh", "ehi"];

/// `compute_var` for every diagnostic, with the helicity family drawn the cyclonic way in either hemisphere: north of
/// the equator exactly as before (Bunkers right mover), south of it about the Bunkers LEFT mover with the sign turned,
/// so cyclonic helicity is positive everywhere and the maps' tables (0 up) colour the dangerous kind in both
/// hemispheres. EHI follows the helicity's sign; the fixed-layer STP is made from its own five terms with the
/// cyclonic 0-1 km helicity ([`cyclonic_stp_fixed`]). A grid with no southern point is computed exactly as before.
///
/// THE BREAKAGE THIS PREVENTS (render-anywhere items 14 and 46, the Western Cape, GFS 2026-11-22 12Z): the 0-3 km
/// helicity map read +100 to +200 m2/s2 around Matroosberg about the right mover, the harmless (anticyclonic) kind
/// south of the equator, while the sounding there read -307 about the left mover; a southern supercell's helicity
/// would never be coloured on any SRH, EHI or STP map. Any longitude: the rule reads only each point's latitude.
pub(crate) fn compute_var_cyclonic(file: &WrfFile, name: &str, timeidx: usize) -> Result<VarOutput, String> {
    if matches!(name, "stp" | "stp_fixed") {
        return cyclonic_stp_fixed(file, timeidx);
    }
    let mut output = compute_var(file, name, timeidx, None)?;
    if !CYCLONIC_HELICITY_FAMILY.contains(&name) {
        return Ok(output);
    }
    let Ok(lat) = compute_var(file, "lat", timeidx, None) else {
        return Ok(output);
    };
    let cells = lat.data.len();
    let southern: Vec<usize> = (0..cells).filter(|&ij| lat.data[ij] < 0.0).collect();
    if southern.is_empty() || output.data.len() != cells {
        return Ok(output);
    }
    let rm = compute_var(file, "bunkers_rm", timeidx, None)?;
    let lm = compute_var(file, "bunkers_lm", timeidx, None)?;
    if rm.data.len() != 2 * cells || lm.data.len() != 2 * cells {
        return Ok(output);
    }
    let (mut storm_u, mut storm_v) = (rm.data[..cells].to_vec(), rm.data[cells..].to_vec());
    for &ij in &southern {
        storm_u[ij] = lm.data[ij];
        storm_v[ij] = lm.data[cells + ij];
    }
    let left_opts = ComputeOpts {
        storm_motion: Some(wrf_core::StormMotion::Grid { u: storm_u, v: storm_v }),
        ..ComputeOpts::default()
    };
    let left = |var: &str| -> Result<Vec<f64>, String> {
        isolate_panics(var, || {
            getvar(file, var, Some(timeidx), &left_opts)
                .map(|out| out.data)
                .map_err(|err| err.to_string())
        })
    };
    let values = left(name)?;
    if values.len() == cells {
        for &ij in &southern {
            output.data[ij] = -values[ij];
        }
    }
    Ok(output)
}

/// The fixed-layer STP of a frame: the surface parcel, the cyclonic 0-1 km helicity and the 0-6 km shear of the maps of
/// those names, put together by the one function the sounding window, the ensembles and the GRIB2 file use
/// ([`rustwx_calc::compute_stp_fixed`]).
fn cyclonic_stp_fixed(file: &WrfFile, timeidx: usize) -> Result<VarOutput, String> {
    let srh1 = compute_var_cyclonic(file, "srh1", timeidx)?;
    let term = |name: &str, units: Option<&str>| compute_var(file, name, timeidx, units).map(|out| out.data);
    let (cape, cin, lcl) = (term("sbcape", None)?, term("sbcin", None)?, term("lcl", None)?);
    let shear = term("shear_0_6km", Some("m/s"))?;
    let data = rustwx_calc::compute_stp_fixed(rustwx_calc::FixedStpInputs {
        grid: GridShape::new(file.nx, file.ny).map_err(|err| err.to_string())?,
        sbcape_jkg: &cape,
        sbcin_jkg: &cin,
        lcl_m: &lcl,
        srh_1km_m2s2: &srh1.data,
        shear_6km_ms: &shear,
    })
    .map_err(|err| err.to_string())?;
    Ok(VarOutput {
        data,
        shape: srh1.shape,
        units: "dimensionless".into(),
        description: "Significant tornado parameter, fixed layer (Storm Prediction Center)".into(),
    })
}

/// Run `f`, converting a panic into an `Err` naming `what`, so one failing
/// field computation degrades to a per-field note instead of unwinding the
/// import worker thread (shared with `local_import`'s volume build, which
/// needs the same guarantee). Inputs are shared references plus `WrfFile`'s
/// internal mutex (which poisons — and is then handled — rather than being
/// observed broken) and progress closures that only append/send messages,
/// so `AssertUnwindSafe` is sound here.
pub(crate) fn isolate_panics<T>(
    what: &str,
    f: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|payload| {
        let message = payload
            .downcast_ref::<&str>()
            .map(|msg| (*msg).to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".to_string());
        Err(format!("panicked computing {what}: {message}"))
    })
}

/// The run's total precipitation (`apcp`): RAINC + RAINNC + RAINSH, each plane that exists, by the shared sum
/// ([`rustwx_calc::surface::total_precip`]) the any-point column store also writes, so a point forecast's
/// precipitation is the map's.
///
/// A parent frame whose two-way child has moved carries [`RAIN_RELOCATION_CARRY`]: what each move's first feedback
/// replaced in its totals there (the parent's own minus the nest's, WRF's "avg" rule), summed per cell. It is added
/// back, so the run total and every window differenced from it are the rain that fell rather than the replacement.
/// The counters in the file stay as WRF writes them.
///
/// Rain a run emptied into its bucket counters (`bucket_mm`) is added back plane by plane
/// ([`rustwx_calc::buckets`]); a frame that emptied a bucket and does not say its size draws no total.
fn total_precip(file: &WrfFile, timeidx: usize, cells: usize) -> Option<Vec<f32>> {
    let mut planes: Vec<Vec<f64>> = Vec::new();
    for name in ["RAINC", "RAINNC", "RAINSH"] {
        let Some((mut values, _)) =
            compute_var(file, name, timeidx, None).ok().and_then(|output| single_plane_raw(output, cells).ok())
        else {
            continue;
        };
        if let Err(error) = rustwx_calc::buckets::refill_from(file, name, timeidx, &mut values) {
            eprintln!("apcp: no precipitation total from this frame: {error}");
            return None;
        }
        planes.push(values);
    }
    let refs: Vec<&[f64]> = planes.iter().map(Vec::as_slice).collect();
    let mut values = rustwx_calc::surface::total_precip(&refs, cells)?;
    if let Ok(head) = file.global_attr_str(RAIN_RELOCATION_CARRY) {
        // A carry this frame cannot apply is a defect in the writer: the map would show the replacement as rain
        // lost, so no total is drawn from this frame and the reason is printed.
        let chunk = |number: usize| file.global_attr_str(&format!("{RAIN_RELOCATION_CARRY}_{number:04}")).ok();
        if let Err(error) = add_rain_relocation_carry(&head, chunk, &mut values) {
            eprintln!("apcp: {RAIN_RELOCATION_CARRY} refused, no precipitation total from this frame: {error}");
            return None;
        }
    }
    Some(values)
}

/// The global attribute of a parent frame whose two-way child moved (gpuwm.core.nest_rain_relocation): a JSON head;
/// the cells follow in `GPUWM_RAIN_RELOCATION_CARRY_0001`, `_0002`, ... as hex of little-endian (u32 flat cell, f32
/// mm) records, so no attribute passes HDF5's 65,535-byte compact-message limit however many moves a run makes.
pub const RAIN_RELOCATION_CARRY: &str = "GPUWM_RAIN_RELOCATION_CARRY";
const RAIN_RELOCATION_CARRY_SCHEMA: &str = "gpuwm.rain-relocation-carry.v2";

#[derive(Deserialize)]
struct RainRelocationCarry {
    schema: String,
    ny: usize,
    nx: usize,
    cells: usize,
    chunks: usize,
}

fn hex_bytes(text: &str) -> Result<Vec<u8>, String> {
    if text.len() % 2 != 0 {
        return Err("odd-length hex".to_string());
    }
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).map_err(|error| error.to_string()))
        .collect()
}

/// Add a frame's carry to its precipitation total (row-major cells of the mass grid, mm). `chunk(n)` reads the
/// frame's `GPUWM_RAIN_RELOCATION_CARRY_000n` attribute.
fn add_rain_relocation_carry(
    head: &str,
    chunk: impl Fn(usize) -> Option<String>,
    values: &mut [f32],
) -> Result<(), String> {
    let carry: RainRelocationCarry = serde_json::from_str(head).map_err(|error| error.to_string())?;
    if carry.schema != RAIN_RELOCATION_CARRY_SCHEMA {
        return Err(format!("schema {} is not {RAIN_RELOCATION_CARRY_SCHEMA}", carry.schema));
    }
    if carry.ny * carry.nx != values.len() {
        return Err(format!("{}x{} grid against a {}-cell plane", carry.ny, carry.nx, values.len()));
    }
    let mut raw = Vec::with_capacity(carry.cells * 8);
    for number in 1..=carry.chunks {
        let text = chunk(number).ok_or_else(|| format!("{RAIN_RELOCATION_CARRY}_{number:04} is missing"))?;
        raw.extend(hex_bytes(&text)?);
    }
    if raw.len() != carry.cells * 8 {
        return Err(format!("{} cells named, {} bytes carried", carry.cells, raw.len()));
    }
    for record in raw.chunks_exact(8) {
        let cell = u32::from_le_bytes(record[..4].try_into().unwrap()) as usize;
        let mm = f32::from_le_bytes(record[4..].try_into().unwrap());
        let value = values.get_mut(cell).ok_or_else(|| format!("cell {cell} is off the plane"))?;
        if value.is_finite() {
            *value = (f64::from(*value) + f64::from(mm)) as f32;
        }
    }
    Ok(())
}

fn clean_values(values: &[f64]) -> Vec<f32> {
    rustwx_calc::surface::clean_values(values)
}

fn derived_name(wrf_name: &str, split_index: Option<usize>) -> String {
    let base = match (wrf_name.to_ascii_lowercase().as_str(), split_index) {
        ("uvmet10", Some(0)) => "uvmet10_u".to_string(),
        ("uvmet10", Some(1)) => "uvmet10_v".to_string(),
        ("cloudfrac", Some(0)) => "cloudfrac_low".to_string(),
        ("cloudfrac", Some(1)) => "cloudfrac_mid".to_string(),
        ("cloudfrac", Some(2)) => "cloudfrac_high".to_string(),
        ("bunkers_rm", Some(0)) => "bunkers_rm_u".to_string(),
        ("bunkers_rm", Some(1)) => "bunkers_rm_v".to_string(),
        ("bunkers_lm", Some(0)) => "bunkers_lm_u".to_string(),
        ("bunkers_lm", Some(1)) => "bunkers_lm_v".to_string(),
        ("effective_inflow", Some(0)) => "effective_inflow_base".to_string(),
        ("effective_inflow", Some(1)) => "effective_inflow_top".to_string(),
        (_, Some(index)) => format!("{wrf_name}_{}", index + 1),
        (_, None) => wrf_name.to_string(),
    };
    let base = slug(&base);
    wrf_product_slug(&base)
        .map(str::to_string)
        .unwrap_or_else(|| format!("wrf_{base}"))
}

/// The wrf-core diagnostic whose 2-D result the wrfout import stores under the plane `store_name` (a derived recipe's
/// slug: `sbcape` is wrf-core `sbcape`), or `None` when the import writes no such plane at all. The product list
/// names the plane a derived recipe lacks with it.
pub fn wrf_core_diagnostic_for_store_name(store_name: &str) -> Option<&'static str> {
    VARS.iter()
        .filter(|def| def.dim == VarDim::TwoD)
        .find(|def| derived_name(def.name, None) == store_name)
        .map(|def| def.name)
}

/// Canonical store names for authoritative raw-wrfout diagnostics. The
/// post-processed approximation tests strip their mandatory `approx_` prefix
/// and verify the remaining diagnostic family against this map.
pub(crate) fn wrf_product_slug(base: &str) -> Option<&'static str> {
    match base {
        "sbcape" => Some("sbcape"),
        "sbcin" => Some("sbcin"),
        "mlcape" => Some("mlcape"),
        "mlcin" => Some("mlcin"),
        "mucape" => Some("mucape"),
        "mucin" => Some("mucin"),
        "dcape" => Some("dcape"),
        "sbecape" => Some("sbecape"),
        "mlecape" => Some("mlecape"),
        "muecape" => Some("muecape"),
        "sbncape" => Some("sbncape"),
        "sbecin" => Some("sbecin"),
        "mlecin" => Some("mlecin"),
        // wrf-core's heavy ECAPE stack wraps the SAME ecape-rs solver the
        // GRIB heavy lane uses, with parcel_type defaulting to "sb"
        // (diag/ecape.rs::resolve_ecape_opts), so its plain `ecape`,
        // `ncape`, and `ecape_cin` outputs ARE the surface-based recipe
        // quantities and store under those recipe slugs.  wrf-core exposes
        // no ml/mu variant to map, so those grids are not missing: with
        // `--heavy` on they come from the SHARED recipe lane instead
        // (`push_shared_heavy_recipe_grids`), which solves all three
        // parcels from this hour's own planes and volumes.
        "ecape" => Some("sbecape"),
        "ncape" => Some("sbncape"),
        "ecape_cin" => Some("sbecin"),
        "ecape_scp" => Some("ecape_scp"),
        // compute_ecape_ehi is SB ECAPE x 0-1 km SRH / 160000 (depth_m
        // defaults to 1000), the recipe catalog's ecape_ehi_0_1km --
        // DerivedRecipe::parse declares the same equivalence.
        "ecape_ehi" => Some("ecape_ehi_0_1km"),
        "ecape_ehi_0_1km" => Some("ecape_ehi_0_1km"),
        "ecape_ehi_0_3km" => Some("ecape_ehi_0_3km"),
        "ecape_stp" => Some("ecape_stp"),
        "lcl" => Some("lcl"),
        "lfc" => Some("lfc"),
        "el" => Some("el"),
        "ecape_lfc" => Some("ecape_lfc"),
        "ecape_el" => Some("ecape_el"),
        "srh1" => Some("srh_0_1km"),
        "srh3" => Some("srh_0_3km"),
        "srh_0_1km" => Some("srh_0_1km"),
        "srh_0_3km" => Some("srh_0_3km"),
        "shear_0_1km" => Some("bulk_shear_0_1km"),
        "shear_0_6km" => Some("bulk_shear_0_6km"),
        "bulk_shear_0_1km" => Some("bulk_shear_0_1km"),
        "bulk_shear_0_6km" => Some("bulk_shear_0_6km"),
        "stp" => Some("stp"),
        "stp_fixed" => Some("stp_fixed"),
        "stp_effective" => Some("stp_effective"),
        "scp" => Some("scp"),
        // compute_ehi is SBCAPE x 0-1 km SRH / 160000 (depth_m defaults
        // to 1000) -- exactly the catalog's ehi_0_1km "sb proxy" recipe.
        "ehi" => Some("ehi_0_1km"),
        "ehi_0_1km" => Some("ehi_0_1km"),
        // NOT mapped: wrf-core's lapse_rate_700_500 / lapse_rate_0_3km
        // default to PLAIN-temperature lapse rates, while the recipe
        // catalog's grids are VIRTUAL-temperature lapse rates
        // (rustwx-calc::compute_lapse_rate_700_500).  They stay under
        // wrf_* browse names until the import passes use_virtual=true
        // and the kernel equivalence is verified.
        "tehi" => Some("tehi"),
        "tts" => Some("tts"),
        "vtp_mod" => Some("vtp_mod"),
        "uhel" => Some("uhel"),
        _ => None,
    }
}

pub(crate) fn wrf_projection(file: &WrfFile) -> Option<GridProjection> {
    let map_proj = file.global_attr_i32("MAP_PROJ").ok()?;
    projection_from_attributes(map_proj, |name| file.global_attr_f64(name).ok())
}

/// Sea-level pressure smoothed over high ground for display
/// ([`crate::mslp_smoothing`]), on the grid's own spacing: a Cartesian
/// model plane's coordinates are kilometres, which the latitude-longitude
/// smoother would read as degrees.
fn display_mslp_on_grid(
    values: &mut [f32],
    terrain: &[f32],
    grid: &LatLonGrid,
    projection: Option<&GridProjection>,
) {
    match projection {
        Some(GridProjection::Cartesian { dx_m, dy_m }) => {
            crate::mslp_smoothing::display_mslp_on_plane(
                values,
                terrain,
                grid.shape.nx,
                grid.shape.ny,
                dx_m.min(*dy_m),
            );
        }
        _ => {
            crate::mslp_smoothing::display_mslp(
                values,
                terrain,
                &grid.lat_deg,
                &grid.lon_deg,
                grid.shape.nx,
                grid.shape.ny,
            );
        }
    }
}

/// The horizontal grid of one WRF-shaped frame and the projection it is
/// drawn in: the file's own XLAT/XLONG on its map projection, or, for a
/// Cartesian model plane, the plane itself ([`wrf_cartesian_plane`]).
pub(crate) fn wrf_horizontal_grid(
    file: &WrfFile,
    path: &Path,
    timeidx: usize,
    shape: GridShape,
) -> Result<(LatLonGrid, Option<GridProjection>), String> {
    if let Some(plane) = wrf_cartesian_plane(file, timeidx) {
        let plane = plane.map_err(|err| format!("WRF {}: {err}", path.display()))?;
        let grid = cartesian_plane_grid(shape, &plane)?;
        return Ok((grid, Some(plane)));
    }
    let lat = file
        .xlat(timeidx)
        .map_err(|err| format!("Read XLAT from {} failed: {err}", path.display()))?;
    let lon = file
        .xlong(timeidx)
        .map_err(|err| format!("Read XLONG from {} failed: {err}", path.display()))?;
    if lat.len() != shape.len() || lon.len() != shape.len() {
        return Err(format!(
            "WRF {} grid mismatch: expected {} cells, got lat {} lon {}",
            path.display(),
            shape.len(),
            lat.len(),
            lon.len()
        ));
    }
    let grid = LatLonGrid::new(
        shape,
        lat.iter().map(|value| *value as f32).collect(),
        lon.iter().map(|value| *value as f32).collect(),
    )
    .map_err(|err| err.to_string())?;
    Ok((grid, wrf_projection(file)))
}

/// `Some` when the frame is a Cartesian model plane: WRF's `MAP_PROJ = 0`
/// with coordinates that place nothing on the earth.  That is every
/// idealized case: `gpuwm les-batch` writes no XLAT/XLONG at all, and WRF's
/// own em_les / em_quarter_ss write `MAP_PROJ = 0` and never set them, so
/// their XLAT and XLONG are zero everywhere (WRF 4.6.1
/// `dyn_em/module_initialize_ideal.F`, `ideal_landmap`; a few cases set one
/// constant value instead).  The plane is `DX` by `DY` metres.
///
/// A `MAP_PROJ = 0` file whose XLAT/XLONG DO span the grid (ArWen's global
/// ideal history labels its lat-lon grid this way) keeps its coordinates
/// and its earlier behaviour: `None`.  The inner `Err` names a plane that
/// cannot be drawn (no usable `DX`/`DY`).
///
/// THE BREAKAGE THIS PREVENTS (gpuwm 3.0.11 user runs, 4 Dec 2026): `gpuwm
/// render` refused every `gpuwm les-batch` history with "variable not
/// found in WRF file: XLAT", and a WRF em_les history would have been
/// framed on a grid collapsed to the point (0, 0).
pub(crate) fn wrf_cartesian_plane(
    file: &WrfFile,
    timeidx: usize,
) -> Option<Result<GridProjection, String>> {
    if file.global_attr_i32("MAP_PROJ").ok()? != 0 {
        return None;
    }
    let spans_the_grid = |values: &[f64]| {
        let (lo, hi) = values
            .iter()
            .filter(|value| value.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &value| {
                (lo.min(value), hi.max(value))
            });
        lo.is_finite() && hi > lo
    };
    if file.has_var("XLAT") && file.has_var("XLONG") {
        if let (Ok(lat), Ok(lon)) = (file.xlat(timeidx), file.xlong(timeidx)) {
            if spans_the_grid(&lat) && spans_the_grid(&lon) {
                return None;
            }
        }
    }
    let spacing = |name: &str| {
        file.global_attr_f64(name)
            .ok()
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or_else(|| {
                format!(
                    "MAP_PROJ = 0 marks a Cartesian model plane with no latitude/longitude, \
                     and its grid spacing global attribute {name} is missing or not positive, \
                     so the plane's x/y axes cannot be drawn"
                )
            })
    };
    Some(spacing("DX").and_then(|dx_m| {
        spacing("DY").map(|dy_m| GridProjection::Cartesian { dx_m, dy_m })
    }))
}

/// A Cartesian plane's mass points as the grid's coordinates: kilometres
/// north (`lat_deg`) and east (`lon_deg`) of the domain's south-west
/// staggered corner, so mass point `(i, j)` sits at
/// `((i + 1/2) DX, (j + 1/2) DY)` as in WRF's C grid.
pub(crate) fn cartesian_plane_grid(
    shape: GridShape,
    plane: &GridProjection,
) -> Result<LatLonGrid, String> {
    let GridProjection::Cartesian { dx_m, dy_m } = *plane else {
        return Err("internal: a plane grid needs a Cartesian projection".to_string());
    };
    let (nx, ny) = (shape.nx, shape.ny);
    let mut north_km = Vec::with_capacity(shape.len());
    let mut east_km = Vec::with_capacity(shape.len());
    for j in 0..ny {
        let y = (j as f64 + 0.5) * dy_m / 1000.0;
        for i in 0..nx {
            north_km.push(y as f32);
            east_km.push(((i as f64 + 0.5) * dx_m / 1000.0) as f32);
        }
    }
    LatLonGrid::new(shape, north_km, east_km).map_err(|err| err.to_string())
}

pub(crate) fn netcdf_projection(file: &netcrust::File) -> Option<GridProjection> {
    let map_proj = match file.attribute("MAP_PROJ")?.as_f64()? {
        1.0 => 1,
        2.0 => 2,
        3.0 => 3,
        6.0 => 6,
        _ => return None,
    };
    projection_from_attributes(map_proj, |name| file.attribute(name).and_then(|attr| attr.as_f64()))
}

fn projection_from_attributes(
    map_proj: i32,
    read: impl Fn(&str) -> Option<f64>,
) -> Option<GridProjection> {
    match map_proj {
        1 => {
            let truelat1 = read("TRUELAT1")?;
            let truelat2 = crate::local_import::normalize_lambert_truelat2(
                truelat1,
                read("TRUELAT2"),
            );
            let stand_lon = read("STAND_LON").or_else(|| read("CEN_LON"))?;
            Some(GridProjection::LambertConformal {
                standard_parallel_1_deg: truelat1,
                standard_parallel_2_deg: truelat2,
                central_meridian_deg: stand_lon,
            })
        }
        2 => {
            let truelat1 = read("TRUELAT1")?;
            let stand_lon = read("STAND_LON").or_else(|| read("CEN_LON"))?;
            Some(GridProjection::PolarStereographic {
                true_latitude_deg: truelat1,
                central_meridian_deg: stand_lon,
                // wrf-python chooses the pole from TRUELAT1. CEN_LAT can have
                // the opposite sign for a nested domain and is not authoritative.
                south_pole_on_projection_plane: crate::local_import::wrf_polar_uses_south_pole(
                    truelat1,
                ),
            })
        }
        3 => Some(GridProjection::Mercator {
            latitude_of_true_scale_deg: read("TRUELAT1").unwrap_or(0.0),
            central_meridian_deg: crate::local_import::wrf_mercator_central_longitude(
                read("STAND_LON"),
            ),
        }),
        6 if crate::local_import::wrf_latlon_is_unrotated(
            read("POLE_LAT"),
            read("POLE_LON"),
        ) =>
        {
            Some(GridProjection::Geographic)
        }
        // GridProjection has no rotated-pole representation. The caller still
        // supplies the exact curvilinear XLAT/XLONG grid, so None is accurate.
        6 => None,
        _ => None,
    }
}

/// Extract a sortable `YYYYMMDDHHMMSS` stamp from a wrfout-style filename
/// (`wrfout_d03_2025-06-21_01_30_00` / `..._01:30:00`). Shared with
/// `wrf_radar`'s multi-file loop ordering, which must sort frames by model
/// time rather than raw filename.
pub(crate) fn parse_wrf_timestamp(name: &str) -> Option<String> {
    for token in name.split(['.', '/', '\\']) {
        let bytes = token.as_bytes();
        if bytes.len() < 19 {
            continue;
        }
        for start in 0..=bytes.len().saturating_sub(19) {
            let slice = &token[start..start + 19];
            let chars = slice.as_bytes();
            let timestampish = chars[4] == b'-'
                && chars[7] == b'-'
                && chars[10] == b'_'
                && matches!(chars[13], b':' | b'_')
                && matches!(chars[16], b':' | b'_')
                && chars.iter().enumerate().all(|(index, byte)| {
                    matches!(index, 4 | 7 | 10 | 13 | 16) || byte.is_ascii_digit()
                });
            if timestampish {
                return Some(
                    slice
                        .replace('-', "")
                        .replace([':', '_'], "")
                        .chars()
                        .take(14)
                        .collect(),
                );
            }
        }
    }
    None
}

fn slug(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    let mut last_was_underscore = false;
    for ch in value.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() {
            output.push(lower);
            last_was_underscore = false;
        } else if !last_was_underscore {
            output.push('_');
            last_was_underscore = true;
        }
    }
    output.trim_matches('_').to_string()
}

fn default_true() -> bool {
    true
}

fn normalize_filter_tokens(tokens: Vec<String>) -> Vec<String> {
    let mut normalized = tokens
        .into_iter()
        .flat_map(|token| {
            token
                .split([',', ';', '\n', '\r', '\t', ' '])
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .map(|token| slug(&token))
        .filter(|token| !token.is_empty())
        .collect::<Vec<_>>();
    normalized.sort();
    normalized.dedup();
    normalized
}

/// Stable store-key suffix for a full WRF processing plan. Hash the normalized
/// option contract (rather than caller order or formatting) so semantically
/// equivalent filter lists share a run while any option capable of changing
/// the realized field set gets a distinct run. FNV-1a is explicit here because
/// the standard library's hash implementation is not a persistent-format API.
fn processing_profile_suffix(options: &WrfProcessOptions) -> String {
    let normalized = options.clone().normalized();
    let mut hash = profile_hash_update(PROFILE_FNV64_OFFSET, b"rw-wrf-profile-v2\0");
    hash = profile_hash_update(hash, WRF_PROCESS_SCIENCE_MARKER.as_bytes());
    hash = profile_hash_update(hash, b"snowfall-window-v2\0");
    if let Some(since) = &normalized.snow_since {
        hash = profile_hash_update(hash, since.replace(':', "_").as_bytes());
    }
    hash = profile_hash_update(
        hash,
        &[
            u8::from(normalized.core_fields),
            u8::from(normalized.diagnostics),
            u8::from(normalized.heavy_ecape),
            u8::from(normalized.raw_extras),
            u8::from(normalized.stored_planes),
        ],
    );
    for (label, tokens) in [
        (b"only".as_slice(), normalized.only.as_slice()),
        (b"skip".as_slice(), normalized.skip.as_slice()),
    ] {
        hash = profile_hash_update(hash, label);
        hash = profile_hash_update(hash, &(tokens.len() as u64).to_le_bytes());
        for token in tokens {
            hash = profile_hash_update(hash, &(token.len() as u64).to_le_bytes());
            hash = profile_hash_update(hash, token.as_bytes());
        }
    }
    // A scoped plan never shares a run with the whole plan of the same
    // sources: the store it publishes holds only what its products read.
    if let Some(required) = &normalized.required_fields {
        hash = profile_hash_update(hash, b"required-fields-v1\0");
        hash = profile_hash_update(hash, &(required.len() as u64).to_le_bytes());
        for name in required {
            hash = profile_hash_update(hash, &(name.len() as u64).to_le_bytes());
            hash = profile_hash_update(hash, name.as_bytes());
        }
        // Hashed only when set, so every plan without it keeps its run key.
        if normalized.keep_frame_planes {
            hash = profile_hash_update(hash, b"keep-frame-planes-v1\0");
        }
    }
    // Hashed only when set, so every plan that asks for none keeps its run key.
    if !normalized.asked_planes.is_empty() {
        hash = profile_hash_update(hash, b"asked-planes-v1\0");
        for name in &normalized.asked_planes {
            hash = profile_hash_update(hash, &(name.len() as u64).to_le_bytes());
            hash = profile_hash_update(hash, name.as_bytes());
        }
    }
    if normalized.viewer_2d {
        hash = profile_hash_update(hash, b"viewer-2d-v1\0");
        for selector in &normalized.chart_selectors {
            hash = profile_hash_update(hash, selector.key().as_bytes());
            hash = profile_hash_update(hash, b"\0");
        }
        format!("viewer2d_{WRF_PROCESS_SCIENCE_MARKER}_{hash:016x}")
    } else if normalized.required_fields.is_some() {
        format!("scoped_{WRF_PROCESS_SCIENCE_MARKER}_{hash:016x}")
    } else if normalized.named_products_only {
        hash = profile_hash_update(hash, b"named-products-v1\0");
        format!("named_{WRF_PROCESS_SCIENCE_MARKER}_{hash:016x}")
    } else {
        format!("full_{WRF_PROCESS_SCIENCE_MARKER}_{hash:016x}")
    }
}

fn profile_hash_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(PROFILE_FNV64_PRIME);
    }
    hash
}

fn product_filter_keys(wrf_name: &str, store_name: Option<&str>) -> Vec<String> {
    let mut keys = Vec::new();
    push_filter_key(&mut keys, wrf_name);
    if let Some(store_name) = store_name {
        push_filter_key(&mut keys, store_name);
    }
    if let Some(mapped) = wrf_product_slug(&slug(wrf_name)) {
        push_filter_key(&mut keys, mapped);
    }
    if let Some(store_name) = store_name.and_then(|name| name.strip_prefix("wrf_")) {
        push_filter_key(&mut keys, store_name);
    }
    keys
}

fn push_filter_key(keys: &mut Vec<String>, value: &str) {
    let key = slug(value);
    if !key.is_empty() && !keys.contains(&key) {
        keys.push(key);
    }
}

fn filter_token_matches(key: &str, token: &str) -> bool {
    key == token || key.contains(token)
}

/// Surface pressure (Pa) from the 2 m temperature and 2 m potential temperature (K), as the model's surface layer
/// relates them: theta = T (p0 / p)^(Rd/cp), Rd/cp = 2/7, p0 = 1000 hPa. `None` for a value that is not a temperature.
pub(crate) fn surface_pressure_from_t2_th2m(t2_k: f64, th2m_k: f64) -> Option<f64> {
    (t2_k.is_finite() && th2m_k.is_finite() && t2_k > 100.0 && th2m_k > 100.0)
        .then(|| 100_000.0 * (t2_k / th2m_k).powf(3.5))
}

/// Where a stand-in's surface pressure came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SurfacePressureFrom {
    /// The frame's own PSFC: the model's surface pressure itself.
    Psfc,
    /// 1e5 (T2 / TH2M)^(cp/Rd), as the model's surface layer relates the two.
    T2Th2m,
}

impl SurfacePressureFrom {
    pub(crate) fn describe(self) -> &'static str {
        match self {
            SurfacePressureFrom::Psfc => "the frame's own surface pressure (PSFC)",
            SurfacePressureFrom::T2Th2m => "the T2/TH2M surface pressure",
        }
    }
}

/// A surface pressure (Pa) a stand-in may start from: finite and above 100 hPa.
pub(crate) fn surface_pressure_usable(p_pa: f64) -> bool {
    p_pa.is_finite() && p_pa > 10_000.0
}

/// The surface pressure (Pa) of one column of a frame with no 3-D heights, for the stand-in reductions: the frame's
/// own PSFC when it carries a usable one; else the T2 / TH2M pair's, except at the run's initial time (`at_start`),
/// where the model has not yet run its surface layer and the pair is the start file's, not related by the surface
/// pressure (the 18Z mesh's F000: 17.9 hPa RMS off the model's surface_pressure, 229 hPa at worst); else none.
pub(crate) fn stand_in_surface_pressure(
    psfc_pa: Option<f64>,
    t2_k: Option<f64>,
    th2m_k: Option<f64>,
    at_start: bool,
) -> Option<(f64, SurfacePressureFrom)> {
    if let Some(p) = psfc_pa.filter(|&p| surface_pressure_usable(p)) {
        return Some((p, SurfacePressureFrom::Psfc));
    }
    if at_start {
        return None;
    }
    surface_pressure_from_t2_th2m(t2_k?, th2m_k?).map(|p| (p, SurfacePressureFrom::T2Th2m))
}

/// True when record `timeidx` of the frame is its run's initial time: its `Times` entry is the frame's
/// `SIMULATION_START_DATE` (rw_mpas_convert writes both). A frame that names no start is not taken for one.
pub(crate) fn frame_at_initial_time(file: &WrfFile, timeidx: usize) -> bool {
    let Ok(start) = file.global_attr_str("SIMULATION_START_DATE") else {
        return false;
    };
    file.times()
        .ok()
        .and_then(|times| times.get(timeidx).cloned())
        .is_some_and(|time| is_same_wrf_time(&time, &start))
}

/// Two WRF time labels name the same time: equal once trimmed of padding (NUL or blank) and with `T` or `_` alike
/// between the date and the time.
pub(crate) fn is_same_wrf_time(a: &str, b: &str) -> bool {
    let norm = |s: &str| s.trim_matches(|c: char| c == '\0' || c.is_whitespace()).replace('T', "_");
    let (a, b) = (norm(a), norm(b));
    !a.is_empty() && a == b
}

/// Water-vapour mixing ratio (kg/kg) at pressure `p_pa` from the dewpoint (K): Bolton's vapour pressure over water,
/// of which the model's dewpoint is the inverse.
pub(crate) fn mixing_ratio_from_dewpoint(td_k: f64, p_pa: f64) -> f64 {
    let e = 611.2 * (17.67 * (td_k - 273.15) / (td_k - 29.65)).exp();
    (0.622 * e / (p_pa - e).max(1.0)).max(0.0)
}

/// Relative humidity (%) over water from temperature and dewpoint (K): wrf-core's rh (e / es, Bolton over water,
/// clamped to 0..100) with e the dewpoint's vapour pressure.
pub(crate) fn rh_over_water_from_dewpoint(t_k: f64, td_k: f64) -> f32 {
    let es = |k: f64| 6.112 * (17.67 * (k - 273.15) / (k - 29.65)).exp();
    (es(td_k) / es(t_k) * 100.0).clamp(0.0, 100.0) as f32
}

/// Whether a stored plane or a product (`var:` and the store's `wrf_` prefix allowed) is of the heavy (ECAPE-class)
/// family, by [`is_heavy_wrf_diagnostic`]. The catalog lists such a raw plane as kind "heavy", so no door draws it by
/// default. THE BREAKAGE THIS PREVENTS (store-is-the-record proof 2, 24 Nov 2026): from a store kept with --heavy,
/// `redraw --products all` drew var:ecape_el, var:ecape_lfc and var:wrf_ecape_cape without --heavy.
pub fn is_heavy_plane_name(name: &str) -> bool {
    let trimmed = name.strip_prefix("var:").unwrap_or(name);
    let base = trimmed.strip_prefix("wrf_").unwrap_or(trimmed);
    is_heavy_wrf_diagnostic(trimmed) || is_heavy_wrf_diagnostic(base)
}

/// The wrf-core 2-D diagnostics that build a stack the rest of their family reads from wrf-core's cache: one per
/// parcel's CAPE stack (wrf-core `cape_stack_{sb,ml,mu}`: CAPE, CIN, LCL, LFC, read again by every composite), the
/// Bunkers storm-motion stack (`bunkers_stack_*`: right and left movers, mean wind), the effective layer
/// (`effective_layer_stack_*`) and, with `--heavy`, the ECAPE stack. The diagnostic loop computes these first, one after
/// another, so no two members of a family build the same stack at once.
const GK_STACK_LEADERS: &[&str] = &["sbcape", "mlcape", "mucape", "bunkers_rm", "effective_inflow", "ecape"];

/// How many of the diagnostic loop's second wave run at once.
const GK_SIDE_BY_SIDE: usize = 2;

/// The pressure-level planes the hour's sounding volumes publish ([`push_isobaric_recipe_planes`]: every recipe field
/// at every chart level), by store name, for the keep profiles.
pub fn isobaric_level_plane_names() -> Vec<String> {
    let mut names = Vec::new();
    for field in ISOBARIC_RECIPE_FIELDS {
        for level in ISOBARIC_RECIPE_LEVELS_HPA {
            names.push(store_name_for_selector(FieldSelector::isobaric(field, level)));
        }
    }
    names
}

/// The sounding volumes an hour keeps (`temperature_iso` ... `height_iso`), for the keep profiles.
pub fn sounding_volume_names() -> &'static [&'static str] {
    ISO_VOLUME_NAMES
}

/// The store names of every wrf-core 2-D diagnostic of the heavy (ECAPE) family, with their split planes: what a keep
/// profile adds when `--heavy` asks for the family.
pub fn heavy_diagnostic_store_names() -> Vec<String> {
    let mut names = Vec::new();
    for def in VARS {
        if def.dim != VarDim::TwoD || excluded_from_full_twod_pass(def.name) {
            continue;
        }
        let store_name = derived_name(def.name, None);
        if is_heavy_wrf_diagnostic(&store_name) || is_heavy_wrf_diagnostic(def.name) {
            names.push(store_name);
            names.extend((0..DIAGNOSTIC_SPLIT_LIMIT).map(|index| derived_name(def.name, Some(index))));
        }
    }
    let mut derived = rustwx_products::derived::store_heavy_recipe_slugs();
    derived.sort_unstable();
    names.extend(derived.into_iter().map(str::to_string));
    names
}

fn is_heavy_wrf_diagnostic(name: &str) -> bool {
    let key = slug(name);
    // "ncape" is a full ecape-rs solve (normalized CAPE) but does not
    // literally contain "ecape", so without the explicit match it leaks
    // into the default pass at ~10 s/file on an 800x800x79 grid; in the
    // Heavy group it rides the ecape stack cache for milliseconds.
    key.contains("ecape")
        || matches!(
            key.as_str(),
            "ncape"
                | "sbecape"
                | "mlecape"
                | "muecape"
                | "sbncape"
                | "sbecin"
                | "mlecin"
                | "muecin"
                | "ecape_scp"
                | "ecape_ehi"
                | "ecape_ehi_0_1km"
                | "ecape_ehi_0_3km"
                | "ecape_stp"
                | "ecape_lfc"
                | "ecape_el"
        )
}

fn display_name(path: &Path) -> String {
    path.file_name()
        .and_then(|value| value.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| path.display().to_string())
}

fn writer_build() -> &'static str {
    concat!(
        env!("CARGO_PKG_NAME"),
        " ",
        env!("CARGO_PKG_VERSION"),
        " wrf_science_v11_satellite_gust_wbgt"
    )
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every chart recipe a local run may draw has its pressure-level planes written by the wrfout import: the recipe
    /// table and this level list are one surface. THE BREAKAGE THIS PREVENTS (hex 0.7.6 products door, 8 Dec 2026):
    /// every global products view asked for `600mb_temperature_height_winds`, which no renderer through 3.0.14 had a
    /// recipe for, and a recipe added without its level here would be listed and never drawable.
    #[test]
    fn every_local_run_chart_recipe_level_is_written_by_the_import() {
        let mut checked = 0;
        for recipe in rustwx_models::built_in_plot_recipes() {
            let blocked = rustwx_models::plot_recipe_fetch_blockers(recipe.slug, rustwx_core::ModelId::WrfGdex)
                .map(|blockers| !blockers.is_empty())
                .unwrap_or(true);
            if blocked {
                continue;
            }
            let specs = [Some(&recipe.filled), recipe.contours.as_ref(), recipe.barbs_u.as_ref(), recipe.barbs_v.as_ref()];
            for selector in specs.iter().flatten().filter_map(|spec| spec.selector) {
                let rustwx_core::VerticalSelector::IsobaricHpa(level) = selector.vertical else {
                    continue;
                };
                if !selector.product.is_default() || !ISOBARIC_RECIPE_FIELDS.contains(&selector.field) {
                    continue;
                }
                checked += 1;
                assert!(
                    isobaric_recipe_selector_for_key(&selector.key()).is_some(),
                    "{} needs {} at {level} hPa, which the wrfout import does not write",
                    recipe.slug,
                    selector.key()
                );
            }
        }
        assert!(checked > 0);
        for key in ["temperature_600hpa", "geopotential_height_600hpa", "u_wind_600hpa", "v_wind_600hpa"] {
            let selector = isobaric_recipe_selector_for_key(key);
            assert!(selector.is_some(), "{key}");
            assert_eq!(selector.unwrap().vertical, rustwx_core::VerticalSelector::IsobaricHpa(600));
        }
    }

    #[test]
    fn live_run_identity_is_case_stable_and_profile_scoped() {
        let first = LiveWrfTarget {
            case_sha256: "a".repeat(64),
            storage_slot: 0,
            exact_time: RwsExactTime::new(0, 1_700_000_000),
        };
        let later = LiveWrfTarget {
            case_sha256: first.case_sha256.clone(),
            storage_slot: 3,
            exact_time: RwsExactTime::new(900, 1_700_000_900),
        };
        let options = WrfProcessOptions::default();
        assert_eq!(first.run_name(&options), later.run_name(&options));
        let mut core_only = options.clone();
        core_only.diagnostics = false;
        assert_ne!(first.run_name(&options), first.run_name(&core_only));
        let mut different_case = first.clone();
        different_case.case_sha256 = "b".repeat(64);
        assert_ne!(first.run_name(&options), different_case.run_name(&options));
    }

    #[test]
    fn volume_omission_note_reports_only_the_actual_retained_2d_count() {
        let none = volume_omission_note(0, "working set too large");
        assert!(none.contains("retained 0 independently available 2-D products"));
        assert!(!none.contains("preserved"));

        let one = volume_omission_note(1, "bad native shape");
        assert!(one.contains("retained 1 independently available 2-D product:"));

        let several = volume_omission_note(7, "allocation failed");
        assert!(several.contains("retained 7 independently available 2-D products:"));
    }

    #[test]
    fn parses_wrf_timestamp_with_colons_or_underscores() {
        assert_eq!(
            parse_wrf_timestamp("wrfout_d02_1974-04-03_09:00:00"),
            Some("19740403090000".to_string())
        );
        assert_eq!(
            parse_wrf_timestamp("wrfout_d02_1974-04-03_09_00_00"),
            Some("19740403090000".to_string())
        );
    }

    #[test]
    fn derived_split_names_are_stable() {
        assert_eq!(derived_name("uvmet10", Some(0)), "wrf_uvmet10_u");
        assert_eq!(derived_name("cloudfrac", Some(2)), "wrf_cloudfrac_high");
        assert_eq!(derived_name("sbcape", None), "sbcape");
        assert_eq!(derived_name("srh1", None), "srh_0_1km");
        assert_eq!(derived_name("shear_0_6km", None), "bulk_shear_0_6km");
    }

    #[test]
    fn uvmet10_split_requires_two_complete_earth_relative_planes() {
        let output = VarOutput {
            data: vec![1.0, 2.0, 3.0, 4.0],
            shape: vec![2, 1, 2],
            units: "m/s".to_string(),
            description: "earth-relative 10 m wind".to_string(),
        };
        let (u, v, units) = split_uvmet10(output, 2).expect("valid uvmet10 split");
        assert_eq!(u, vec![1.0, 2.0]);
        assert_eq!(v, vec![3.0, 4.0]);
        assert_eq!(units, "m/s");

        let malformed = VarOutput {
            data: vec![1.0, 2.0, 3.0, 4.0],
            shape: vec![1, 2, 2],
            units: "m/s".to_string(),
            description: "malformed wind".to_string(),
        };
        assert!(
            split_uvmet10(malformed, 4)
                .expect_err("one component must fail")
                .contains("two uvmet10 components")
        );

        let truncated = VarOutput {
            data: vec![1.0, 2.0, 3.0],
            shape: vec![2, 1, 2],
            units: "m/s".to_string(),
            description: "truncated wind".to_string(),
        };
        assert!(
            split_uvmet10(truncated, 2)
                .expect_err("a truncated second component must fail")
                .contains("requires 4 values")
        );
    }

    #[test]
    fn native_reflectivity_is_authoritative_and_fallback_is_absence_only() {
        let fallback_calls = std::cell::Cell::new(0_u32);
        let error = select_reflectivity_volume::<Vec<f64>>(
            true,
            || Err("native shape mismatch".to_string()),
            || {
                fallback_calls.set(fallback_calls.get() + 1);
                Ok(vec![99.0])
            },
        )
        .expect_err("a present native read error must fail closed");
        assert!(error.contains("native shape mismatch"));
        assert_eq!(
            fallback_calls.get(),
            0,
            "generic dbz must not replace a present-but-invalid native field"
        );

        let native_calls = std::cell::Cell::new(0_u32);
        let (values, source) = select_reflectivity_volume(
            false,
            || {
                native_calls.set(native_calls.get() + 1);
                Ok(vec![-1.0])
            },
            || Ok(vec![12.0]),
        )
        .expect("an absent native field permits the generic fallback");
        assert_eq!(native_calls.get(), 0);
        assert_eq!(values, vec![12.0]);
        assert_eq!(source, ReflectivityVolumeSource::GenericDbzFallback);
    }

    #[test]
    fn composite_draws_refc_only_without_a_volume_or_when_the_frame_says_it_holds_more() {
        // A frame with no note and a volume: every WRF and ArWen file, and a hex run with no
        // cumulus scheme. It keeps its volume.
        assert!(!composite_draws_refc(true, true, false));
        assert!(!composite_draws_refc(false, true, false));
        // hrrrv5 + a cumulus scheme: the volume holds only the microphysics, REFC the scheme's rain too.
        assert!(composite_draws_refc(true, true, true));
        // MPAS physics: no volume in the frame, with or without a cumulus scheme.
        assert!(composite_draws_refc(true, false, true));
        assert!(composite_draws_refc(true, false, false));
        // No REFC to draw: the note alone changes nothing.
        assert!(!composite_draws_refc(false, true, true));
        assert!(!composite_draws_refc(false, false, true));
        // rw_mpas::convert::REFC_NOTE_ATTRIBUTE and main.rs pin the same literal.
        assert_eq!(REFC_NOTE_ATTRIBUTE, "GPUWM_REFC_NOTE");
    }

    #[test]
    fn native_reflectivity_rejects_same_length_permuted_shape() {
        assert_eq!(
            validate_native_reflectivity_volume(vec![1.0; 24], &[2, 3, 4], 2, 3, 4)
                .expect("canonical [nz,ny,nx] shape"),
            vec![1.0; 24]
        );
        let error = validate_native_reflectivity_volume(vec![1.0; 24], &[3, 2, 4], 2, 3, 4)
            .expect_err("permuted native dimensions must fail closed");
        assert!(error.contains("shape/order mismatch"));
    }

    #[test]
    fn one_km_reflectivity_interpolates_linear_z_and_handles_bounds() {
        // Three columns: exact 1-km model level, a 0/20 dBZ midpoint, and a
        // profile whose lowest model level is already above 1 km.
        let dbz = vec![7.0, 0.0, 5.0, 9.0, 20.0, 10.0];
        let height_agl = vec![1_000.0, 0.0, 1_500.0, 2_000.0, 2_000.0, 2_500.0];
        let values =
            reflectivity_at_height_agl(&dbz, &height_agl, 2, 3, 1_000.0).expect("valid columns");
        assert_eq!(values[0], 7.0, "an exact level must remain exact");
        assert!(
            (values[1] - 17.032_913_781_187).abs() < 1.0e-12,
            "0/20 dBZ halfway in linear Z should be 17.032913781187 dBZ, got {}",
            values[1]
        );
        assert!(
            values[2].is_nan(),
            "a target outside the model-height range must not extrapolate"
        );
    }

    #[test]
    fn composite_reflectivity_is_the_vertical_max_of_the_shared_volume() {
        let dbz = vec![0.0, 20.0, 15.0, f64::NAN, 10.0, 25.0];
        let composite =
            composite_reflectivity_from_dbz(&dbz, 3, 2).expect("complete reflectivity volume");
        assert_eq!(composite, vec![15.0, 25.0]);
        assert!(
            composite_reflectivity_from_dbz(&dbz[..5], 3, 2)
                .expect_err("a truncated volume must fail")
                .contains("requires 6 values")
        );
    }

    #[test]
    fn reflectivity_fill_sentinels_are_not_published_or_interpolated() {
        let sentinels = [-999.0, -8888.0, -9999.0, 9999.0];
        for sentinel in sentinels {
            assert!(!valid_reflectivity_dbz(sentinel));
            let interpolated =
                reflectivity_at_height_agl(&[sentinel, 20.0], &[0.0, 2_000.0], 2, 1, 1_000.0)
                    .expect("shape-valid sentinel column");
            assert!(
                interpolated[0].is_nan(),
                "sentinel {sentinel} must not synthesize a 1-km echo"
            );
        }

        let composite =
            composite_reflectivity_from_dbz(&[-999.0, 10.0, -8888.0, 20.0, 9999.0, 15.0], 3, 2)
                .expect("shape-valid sentinel volume");
        assert!(composite[0].is_nan());
        assert_eq!(composite[1], 20.0);
        assert!(valid_reflectivity_dbz(MIN_VALID_REFLECTIVITY_DBZ));
        assert!(valid_reflectivity_dbz(MAX_VALID_REFLECTIVITY_DBZ));
    }

    #[test]
    fn reflectivity_selection_and_field_plan_are_product_specific() {
        let default_plan = WrfProcessOptions::default().planned_store_fields();
        assert!(
            default_plan
                .iter()
                .any(|name| name == COMPOSITE_REFLECTIVITY_STORE)
        );
        assert!(
            default_plan
                .iter()
                .any(|name| name == REFLECTIVITY_1KM_STORE)
        );
        assert!(
            !default_plan.iter().any(|name| name == "wrf_maxdbz"),
            "the full VARS pass must not plan a conflicting generic maxdbz"
        );

        let only_composite = WrfProcessOptions {
            only: vec![COMPOSITE_REFLECTIVITY_FILTER.to_string()],
            ..WrfProcessOptions::default()
        }
        .normalized()
        .planned_store_fields();
        assert!(
            only_composite
                .iter()
                .any(|name| name == COMPOSITE_REFLECTIVITY_STORE)
        );
        assert!(
            !only_composite
                .iter()
                .any(|name| name == REFLECTIVITY_1KM_STORE)
        );

        let only_one_km = WrfProcessOptions {
            only: vec![REFLECTIVITY_1KM_STORE.to_string()],
            ..WrfProcessOptions::default()
        }
        .normalized()
        .planned_store_fields();
        assert!(
            !only_one_km
                .iter()
                .any(|name| name == COMPOSITE_REFLECTIVITY_STORE)
        );
        assert!(
            only_one_km
                .iter()
                .any(|name| name == REFLECTIVITY_1KM_STORE)
        );

        let reflectivity_family = WrfProcessOptions {
            only: vec!["reflectivity".to_string()],
            ..WrfProcessOptions::default()
        }
        .normalized()
        .planned_store_fields();
        assert!(
            reflectivity_family
                .iter()
                .any(|name| name == COMPOSITE_REFLECTIVITY_STORE)
        );
        assert!(
            reflectivity_family
                .iter()
                .any(|name| name == REFLECTIVITY_1KM_STORE)
        );

        assert_eq!(
            composite_reflectivity_selector(),
            FieldSelector::entire_atmosphere(CanonicalField::CompositeReflectivity)
        );
        assert_eq!(
            reflectivity_1km_selector(),
            FieldSelector::height_agl(CanonicalField::RadarReflectivity, 1000)
        );
    }

    #[test]
    fn wrf_science_marker_scopes_profile_and_writer_provenance() {
        let profile = processing_profile_suffix(&WrfProcessOptions::default());
        assert!(profile.contains(WRF_PROCESS_SCIENCE_MARKER));
        assert!(writer_build().contains(WRF_PROCESS_SCIENCE_MARKER));
    }

    #[test]
    fn lowest_model_level_fallbacks_are_explicit_surface_approximations() {
        let shape = GridShape::new(1, 1).expect("test shape");
        let grid = LatLonGrid::new(shape, vec![35.0], vec![-97.0]).expect("test grid");
        let mut fields = WrfHourFields {
            grid: grid.clone(),
            projection: None,
            canonical: Vec::new(),
            derived: Vec::new(),
            volumes: Vec::new(),
            notes: Vec::new(),
        };
        push_canonical_values(
            &mut fields,
            &grid,
            None,
            "temperature_2m",
            FieldSelector::height_agl(CanonicalField::Temperature, 2),
            "K",
            vec![290.0],
        );

        fill_missing_surface(
            &mut fields,
            &grid,
            None,
            SurfaceFallback {
                surface_pressure_pa: vec![95_000.0],
                temperature_2m_k: vec![285.0],
                dewpoint_2m_k: vec![280.0],
                u_10m: vec![5.0],
                v_10m: vec![-2.0],
            },
            &WrfProcessOptions::default(),
        );

        for exact_name in ["surface_pressure", "dewpoint_2m", "u_10m", "v_10m"] {
            assert!(
                !fields.canonical.iter().any(|(name, _)| name == exact_name),
                "fallback must not masquerade as {exact_name}"
            );
        }
        assert!(
            !fields
                .canonical
                .iter()
                .any(|(name, _)| name == "approx_temperature_2m"),
            "an exact 2 m temperature must suppress its approximation"
        );

        for (name, expected_selector) in [
            (
                "approx_surface_pressure",
                FieldSelector::surface(CanonicalField::Pressure),
            ),
            (
                "approx_dewpoint_2m",
                FieldSelector::surface(CanonicalField::Dewpoint),
            ),
            (
                "approx_u_10m",
                FieldSelector::surface(CanonicalField::UWind),
            ),
            (
                "approx_v_10m",
                FieldSelector::surface(CanonicalField::VWind),
            ),
        ] {
            let field = fields
                .canonical
                .iter()
                .find_map(|(stored_name, field)| (stored_name == name).then_some(field))
                .unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!(field.selector, expected_selector);
        }
    }

    #[test]
    fn optional_real_fixture_processes_wrf_products() {
        let Some(path) = std::env::var_os("RW_WRF_PROCESS_FIXTURE") else {
            return;
        };
        let store =
            std::env::temp_dir().join(format!("rw-wrf-process-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&store);
        let (tx, _rx) = channel();
        let summary = process_paths(
            &[PathBuf::from(path)],
            &store,
            &WrfProcessOptions {
                heavy_ecape: true,
                ..WrfProcessOptions::default()
            },
            &tx,
        )
        .expect("real WRF fixture should process");
        assert!(summary.hours_written >= 1);
        assert!(
            summary
                .variables
                .iter()
                .any(|name| name == "temperature_2m")
        );
        assert!(summary.variables.iter().any(|name| name == "sbcape"));
        assert!(summary.variables.iter().any(|name| name == "wrf_wspd10"));
        let _ = std::fs::remove_dir_all(&store);
    }

    /// End-to-end guard for the sounding fix: a real WRF file must land the
    /// `*_iso` isobaric volumes (as `pressure3d`) plus `surface_pressure`, and
    /// an interior column pull must carry real mid-tropospheric data. Gated on
    /// `RW_WRF_PROCESS_FIXTURE` (a `wrfout_*` path) like the sibling test.
    #[test]
    fn real_fixture_writes_isobaric_sounding_volumes() {
        let Some(path) = std::env::var_os("RW_WRF_PROCESS_FIXTURE") else {
            return;
        };
        let store =
            std::env::temp_dir().join(format!("rw-wrf-sounding-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&store);
        let (tx, _rx) = channel();
        // Sounding-focused: skip the heavy 2D diagnostics (CAPE/severe) so this
        // stays fast even on a ~2M-cell CONUS grid; core fields + volumes +
        // surface fallback are what matter here.
        let summary = process_paths(
            &[PathBuf::from(path)],
            &store,
            &WrfProcessOptions {
                diagnostics: false,
                raw_extras: false,
                heavy_ecape: false,
                ..WrfProcessOptions::default()
            },
            &tx,
        )
        .expect("real WRF fixture should process");

        let hour_path = store
            .join(&summary.model)
            .join(&summary.run)
            .join("f000.rws");
        let reader = rw_store::reader::HourReader::open(&hour_path).expect("open hour file");

        for name in [
            "temperature_iso",
            "dewpoint_iso",
            "u_iso",
            "v_iso",
            "height_iso",
        ] {
            let var = reader
                .variable(name)
                .unwrap_or_else(|| panic!("{name} missing from store"));
            assert_eq!(var.kind, "pressure3d", "{name} should be a 3D volume");
            assert!(!var.levels_hpa.is_empty(), "{name} has no isobaric levels");
        }
        assert!(
            reader.variable("surface_pressure").is_some(),
            "surface_pressure missing — the skew-T column builder needs it"
        );

        // An interior column pull carries real, physical data: temperatures
        // in a sane Kelvin band and geopotential height increasing as pressure
        // decreases (store levels are descending, so 1000 hPa is index 0).
        // This catches the unit/ordering regressions a finite check misses.
        let levels = reader
            .variable("temperature_iso")
            .expect("temperature_iso")
            .levels_hpa
            .clone();
        let temps = reader
            .read_profile_3d("temperature_iso", 5.0, 5.0)
            .expect("read temperature_iso profile");
        let heights = reader
            .read_profile_3d("height_iso", 5.0, 5.0)
            .expect("read height_iso profile");
        assert_eq!(temps.len(), levels.len());
        assert_eq!(heights.len(), levels.len());

        let finite_temps = temps.iter().filter(|value| value.is_finite()).count();
        assert!(
            finite_temps >= 5,
            "expected several finite isobaric temperatures, got {finite_temps} of {}",
            temps.len()
        );
        for (level, temp) in levels.iter().zip(&temps) {
            if temp.is_finite() {
                assert!(
                    (180.0..=330.0).contains(temp),
                    "{level} hPa temperature {temp} K is non-physical (unit bug?)"
                );
            }
        }
        let mut last_height = f32::NEG_INFINITY;
        for height in &heights {
            if height.is_finite() {
                assert!(
                    *height > last_height,
                    "height must increase as pressure decreases, got {height} after {last_height}"
                );
                last_height = *height;
            }
        }

        let _ = std::fs::remove_dir_all(&store);
    }

    /// Instrumented harness for the large-grid full-diagnostics "crash"
    /// (FABLE_BACKLOG #9): runs the DEFAULT full-diagnostics import — the
    /// exact path the "Process WRF" dock button drives, including the same
    /// `spawn_process_paths` worker-thread configuration — on the wrfout named
    /// by `RW_WRF_CRASH_FIXTURE`, forwarding every Progress message to stderr
    /// with a timestamp so any abort pinpoints WHICH diagnostic died. Run with
    /// `--nocapture` and stderr captured to a file. Env-gated like the sibling
    /// fixtures; heavy — release builds only on large grids.
    ///
    /// Findings from the 2026-07-06 investigation (Enderlin 250 m,
    /// 800x800x79): the import COMPLETES in optimized builds (~275 s,
    /// 117 variables) — the reported `0xffffffff` abort was an external
    /// kill (only `process::exit(-1)`-style termination yields that code on
    /// this toolchain; a Rust abort/alloc-failure is 0xC0000409, a stack
    /// overflow 0xC00000FD, a panic 101), i.e. a tool-timeout kill of a
    /// 20-40x-slower debug run — not an in-process bug. See
    /// docs/wrf-import-large-grids.md.
    #[test]
    fn optional_real_fixture_default_import_instrumented() {
        let Some(fixture) = std::env::var_os("RW_WRF_CRASH_FIXTURE") else {
            return;
        };
        let store = std::env::temp_dir().join(format!("rw-wrf-crash-repro-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&store);
        let start = std::time::Instant::now();
        let task = spawn_process_paths(
            vec![PathBuf::from(fixture)],
            store.clone(),
            WrfProcessOptions::default(),
        );
        loop {
            match task.rx.recv() {
                Ok(WrfProcessMessage::Progress(line)) => {
                    eprintln!("[{:9.2?}] {line}", start.elapsed());
                }
                Ok(WrfProcessMessage::Done(result)) => {
                    let summary = result.expect("default full-diagnostics import should succeed");
                    eprintln!(
                        "[{:9.2?}] DONE: {} hour(s), {} variables: {}",
                        start.elapsed(),
                        summary.hours_written,
                        summary.variables.len(),
                        summary.variables.join(", ")
                    );
                    for note in &summary.notes {
                        eprintln!("[note] {note}");
                    }
                    assert!(summary.hours_written >= 1);
                    assert!(summary.variables.iter().any(|name| name == "sbcape"));
                    break;
                }
                // Disconnected without Done == the worker thread panicked
                // (a process-fatal abort never reaches this arm).
                Err(err) => panic!(
                    "[{:9.2?}] worker died without Done (panic in worker): {err}",
                    start.elapsed()
                ),
            }
        }
        let _ = std::fs::remove_dir_all(&store);
    }

    #[test]
    fn isolate_panics_converts_panic_to_error_and_passes_results_through() {
        assert_eq!(
            isolate_panics("field_ok", || Ok::<_, String>(7)),
            Ok(7),
            "successful computations must pass through untouched"
        );
        assert_eq!(
            isolate_panics("field_err", || Err::<(), _>("no such var".to_string())),
            Err("no such var".to_string()),
            "ordinary errors must pass through untouched"
        );
        let caught = isolate_panics::<()>("sbcape", || panic!("index out of bounds: 42"));
        assert_eq!(
            caught,
            Err("panicked computing sbcape: index out of bounds: 42".to_string()),
            "a panicking diagnostic must degrade to a named per-field error"
        );
        let caught_string =
            isolate_panics::<()>("srh3", || std::panic::panic_any("boom".to_string()));
        assert_eq!(
            caught_string,
            Err("panicked computing srh3: boom".to_string()),
            "String payloads must be extracted too"
        );
    }

    #[test]
    fn wrf_options_filter_heavy_and_names() {
        let default_options = WrfProcessOptions::default().normalized();
        assert!(!default_options.should_process(
            "sbecape",
            Some("sbecape"),
            WrfProductGroup::Heavy
        ));
        assert!(default_options.should_process(
            "srh1",
            Some("srh_0_1km"),
            WrfProductGroup::Diagnostic
        ));

        let filtered = WrfProcessOptions {
            only: vec!["srh".to_string()],
            skip: vec!["srh_0_3km".to_string()],
            ..WrfProcessOptions::default()
        }
        .normalized();
        assert!(filtered.should_process("srh1", Some("srh_0_1km"), WrfProductGroup::Diagnostic));
        assert!(!filtered.should_process("srh3", Some("srh_0_3km"), WrfProductGroup::Diagnostic));
        assert!(!filtered.should_process("t2", Some("temperature_2m"), WrfProductGroup::Core));
    }

    #[test]
    fn ncape_is_classified_with_the_heavy_ecape_group() {
        // ncape is a full ecape-rs solve; misclassified as Diagnostic it cost
        // ~10 s per 800x800x79 file in the default pass (perf audit
        // 2026-07-09). In the Heavy group it rides the ecape stack cache.
        assert!(is_heavy_wrf_diagnostic("ncape"));
        assert!(is_heavy_wrf_diagnostic("sbncape"));
        assert!(!is_heavy_wrf_diagnostic("sbcape"));
        assert!(!is_heavy_wrf_diagnostic("stp"));
    }

    /// Real-data proof for the UI field selector: the SAME wrfout processed
    /// with a narrowed selection (core fields only — no diagnostics, raw, or
    /// heavy eCAPE) must write ONLY the selected fields into the store hour — a
    /// strict, strictly-smaller subset of the full default set. This exercises
    /// the exact path the "WRF full diagnostics…" import drives. Gated on
    /// `RW_WRF_PROCESS_FIXTURE` (a `wrfout_*` path) like the sibling fixtures.
    #[test]
    fn real_fixture_selection_narrows_written_fields() {
        let Some(fixture) = std::env::var_os("RW_WRF_PROCESS_FIXTURE") else {
            return;
        };
        let path = PathBuf::from(fixture);

        // Process `path` once under `options`, returning the store hour's
        // authoritative on-disk variable-name set (sorted, deduped).
        let written_fields = |options: WrfProcessOptions, tag: &str| -> Vec<String> {
            let store =
                std::env::temp_dir().join(format!("rw-wrf-select-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&store);
            let (tx, _rx) = channel();
            let summary = process_paths(std::slice::from_ref(&path), &store, &options, &tx)
                .unwrap_or_else(|err| panic!("process ({tag}) failed: {err}"));
            let hour_path = store
                .join(&summary.model)
                .join(&summary.run)
                .join("f000.rws");
            let reader = rw_store::reader::HourReader::open(&hour_path).expect("open hour file");
            let mut names: Vec<String> = reader
                .meta()
                .variables
                .iter()
                .map(|var| var.name.clone())
                .collect();
            names.sort();
            names.dedup();
            let _ = std::fs::remove_dir_all(&store);
            names
        };

        let narrowed = written_fields(
            WrfProcessOptions {
                diagnostics: false,
                raw_extras: false,
                heavy_ecape: false,
                ..WrfProcessOptions::default()
            }
            .normalized(),
            "narrow",
        );
        let default = written_fields(WrfProcessOptions::default().normalized(), "default");

        eprintln!(
            "NARROWED core-only ({} fields): {}",
            narrowed.len(),
            narrowed.join(", ")
        );
        eprintln!(
            "DEFAULT full set ({} fields): {}",
            default.len(),
            default.join(", ")
        );

        // Narrowed keeps the core surface fields + isobaric sounding volumes…
        assert!(
            narrowed.iter().any(|name| name == "temperature_2m"),
            "narrowed selection must still write the core surface fields"
        );
        assert!(
            narrowed.iter().any(|name| name == "temperature_iso"),
            "narrowed selection must still write the sounding volumes"
        );
        // …but drops the severe diagnostics and raw extras the default writes.
        assert!(
            !narrowed.iter().any(|name| name == "sbcape"),
            "narrowed (diagnostics off) must NOT write CAPE and friends"
        );
        assert!(
            default.iter().any(|name| name == "sbcape"),
            "default set must include the severe diagnostics"
        );
        // Strict subset, strictly smaller: the selection genuinely narrowed the
        // written store hour rather than falling back to the full default set.
        assert!(
            narrowed.iter().all(|name| default.contains(name)),
            "narrowed field set must be a subset of the default field set"
        );
        assert!(
            narrowed.len() < default.len(),
            "narrowed selection must write fewer fields ({}) than the default ({})",
            narrowed.len(),
            default.len()
        );
    }

    #[test]
    fn every_direct_product_supported_by_full_import_is_planned_in_named_mode() {
        let full = WrfProcessOptions::default();
        let selectors = full.planned_store_selectors();
        let named = WrfProcessOptions {
            named_products_only: true,
            ..full
        };
        let fields = named.planned_store_fields();
        let mut covered = 0;
        for slug in rustwx_products::direct::store_direct_recipe_slugs() {
            let requirements = rustwx_models::plot_recipe_store_requirements(&slug).unwrap();
            // The full import defines which direct charts this source format
            // can supply; unsupported fields must not become new promises.
            if !requirements.iter().all(|row| {
                row.selector
                    .is_some_and(|selector| selectors.contains(&selector))
            }) {
                continue;
            }
            covered += 1;
            for requirement in requirements {
                let selector = requirement.selector.unwrap();
                // The writer's own selector -> store-name table, so every
                // shared catalog (diagnostics, snowfall, chem, hail, core,
                // column planes) names its planes here exactly as the
                // planner and writer do.
                let store_name = store_name_for_selector(selector);
                assert!(fields.contains(&store_name), "{slug} needs {store_name}");
            }
        }
        assert!(covered > 20, "the full import must cover a direct gallery");
    }

    /// The scoped plan of one surface product is that product's planes and
    /// the terrain, nothing else: no diagnostic, no column, no volume, and
    /// no 3-D warm-up.
    #[test]
    fn scoped_plan_of_a_surface_product_is_its_planes_and_the_terrain() {
        let required = required_fields_for_products("2m_temperature")
            .expect("a named direct product scopes the import");
        let options = WrfProcessOptions {
            named_products_only: true,
            required_fields: Some(required),
            ..WrfProcessOptions::default()
        }
        .normalized();
        let fields = options.planned_store_fields();
        assert_eq!(fields, vec!["orography".to_string(), "temperature_2m".to_string()]);
        assert!(!options.keeps_sounding_volumes());
        assert!(!options.wants_three_dimensional_prefetch());
        let whole = WrfProcessOptions::default().normalized();
        assert!(whole.wants_three_dimensional_prefetch());
        assert!(whole.keeps_sounding_volumes());
    }

    /// Every direct and derived product the whole import can draw is still
    /// planned by the scoped import of that product alone, in the recipe's
    /// own selector vocabulary -- so scoping drops nothing a picture reads.
    #[test]
    fn scoped_plan_covers_every_product_the_whole_plan_covers() {
        let whole = WrfProcessOptions::default().normalized();
        let whole_selectors = whole.planned_store_selectors();
        let whole_fields = whole.planned_store_fields();
        let mut covered = 0;
        for slug in rustwx_products::direct::store_direct_recipe_slugs() {
            let requirements = rustwx_models::plot_recipe_store_requirements(&slug).unwrap();
            if !requirements.iter().all(|row| {
                row.selector.is_some_and(|selector| whole_selectors.contains(&selector))
            }) {
                continue;
            }
            covered += 1;
            let scoped = WrfProcessOptions {
                named_products_only: true,
                required_fields: required_fields_for_products(&slug),
                ..WrfProcessOptions::default()
            }
            .normalized();
            assert!(scoped.required_fields.is_some(), "{slug} must scope");
            let planned = scoped.planned_store_selectors();
            for requirement in requirements {
                let selector = requirement.selector.unwrap();
                assert!(planned.contains(&selector), "{slug} needs {}", selector.key());
            }
        }
        assert!(covered > 20, "the whole import must cover a direct gallery");
        for slug in rustwx_products::derived::store_derived_recipe_slugs() {
            if !whole_fields.iter().any(|name| name == slug) {
                continue;
            }
            let scoped = WrfProcessOptions {
                named_products_only: true,
                required_fields: required_fields_for_products(slug),
                ..WrfProcessOptions::default()
            }
            .normalized();
            let planned = scoped.planned_store_fields();
            assert!(planned.iter().any(|name| name == slug), "{slug} grid must be planned");
        }
    }

    /// A required canonical cloud plane pulls in its `cloudfrac` source, and
    /// a split diagnostic is planned for any of its split names.
    #[test]
    fn scoped_plan_follows_a_split_diagnostic_to_its_source() {
        let key = FieldSelector::entire_atmosphere(CanonicalField::LowCloudCover).key();
        let options = WrfProcessOptions {
            required_fields: Some(vec![key.clone(), "srh_0_1km".to_string()]),
            ..WrfProcessOptions::default()
        }
        .normalized();
        let required = options.required_fields.clone().unwrap();
        assert!(required.iter().any(|name| name == "wrf_cloudfrac_low"));
        assert!(required.iter().any(|name| name == "orography"));
        assert!(options.should_process_diagnostic("cloudfrac", "wrf_cloudfrac", WrfProductGroup::Diagnostic));
        assert!(!options.should_process_diagnostic("sbcape", "sbcape", WrfProductGroup::Diagnostic));
        let selectors = options.planned_store_selectors();
        assert!(selectors.iter().any(|selector| selector.key() == key));
    }

    /// A group keyword other than `windowed`, or an unknown term, keeps the
    /// import whole.
    #[test]
    fn a_keyword_or_unknown_term_does_not_scope() {
        assert!(required_fields_for_products("all").is_none());
        assert!(required_fields_for_products("2m_temperature,direct").is_none());
        assert!(required_fields_for_products("no_such_product").is_none());
        let both = required_fields_for_products("2m_temperature,composite_reflectivity").unwrap();
        assert!(both.iter().any(|name| name == "temperature_2m"));
        assert!(both.iter().any(|name| name == COMPOSITE_REFLECTIVITY_STORE));
        let stored = required_fields_for_products("var:wrf_my_plane").unwrap();
        assert_eq!(stored, vec!["wrf_my_plane".to_string()]);
    }

    /// The windowed group scopes to every plane its windows read, the
    /// fallbacks included: a 10 m wind window reads WRF WSPD10MAX
    /// (`wrf_wspd10max`) or top-of-hour `u_10m`/`v_10m`, a QPF window the run
    /// total `apcp` on the wrfout lane.
    #[test]
    fn the_windowed_group_scopes_to_what_its_windows_read() {
        let windowed = required_fields_for_products("windowed").unwrap();
        for name in ["wrf_wspd10max", "u_10m", "v_10m", "apcp", "updraft_helicity_2to5km",
                     "temperature_2m", "dewpoint_2m", "relative_humidity_2m"] {
            assert!(windowed.iter().any(|wanted| wanted == name), "windowed must keep {name}");
        }
        let wind = required_fields_for_products("10m_wind_1h_max").unwrap();
        for name in ["wind_speed_10m_max_1h", "wrf_wspd10max", "u_10m", "v_10m"] {
            assert!(wind.iter().any(|wanted| wanted == name), "10m_wind_1h_max must keep {name}");
        }
        let mixed = required_fields_for_products("2m_temperature,windowed").unwrap();
        assert!(mixed.iter().any(|name| name == "temperature_2m"));
        assert!(mixed.iter().any(|name| name == "wrf_wspd10max"));
    }

    /// A scoped run never aliases the whole or the named run of the same
    /// sources, and two scopes with different names never alias each other.
    #[test]
    fn scoped_profile_has_its_own_run_name() {
        let whole = processing_profile_suffix(&WrfProcessOptions::default());
        let named = processing_profile_suffix(&WrfProcessOptions {
            named_products_only: true,
            ..WrfProcessOptions::default()
        });
        let scoped = |products: &str| {
            processing_profile_suffix(&WrfProcessOptions {
                named_products_only: true,
                required_fields: required_fields_for_products(products),
                ..WrfProcessOptions::default()
            })
        };
        let temperature = scoped("2m_temperature");
        assert!(temperature.starts_with("scoped_"), "{temperature}");
        assert_ne!(temperature, whole);
        assert_ne!(temperature, named);
        assert_ne!(temperature, scoped("2m_dewpoint"));
        assert_eq!(temperature, scoped("2m_temperature"));
    }

    #[test]
    fn planned_store_fields_track_the_group_selection() {
        // Default: core + diagnostics + raw (no heavy eCAPE).
        let default_plan = WrfProcessOptions::default()
            .normalized()
            .planned_store_fields();
        assert!(default_plan.iter().any(|name| name == "temperature_2m"));
        assert!(default_plan.iter().any(|name| name == "temperature_iso"));
        assert!(default_plan.iter().any(|name| name == "sbcape"));
        // Heavy eCAPE (any entrainment-CAPE field) is off by default.
        assert!(!default_plan.iter().any(|name| name.contains("ecape")));

        // Core-only, heavy off: drops every diagnostic and raw field but keeps
        // the core surface fields and the isobaric sounding volumes.
        let core_only = WrfProcessOptions {
            diagnostics: false,
            raw_extras: false,
            heavy_ecape: false,
            ..WrfProcessOptions::default()
        }
        .normalized()
        .planned_store_fields();
        assert!(core_only.iter().any(|name| name == "temperature_2m"));
        assert!(core_only.iter().any(|name| name == "height_iso"));
        assert!(!core_only.iter().any(|name| name == "sbcape"));

        // Enabling heavy eCAPE adds the entrainment-CAPE family (e.g.
        // ecape_scp / ecape_ehi from wrf-core's VARS).
        let heavy = WrfProcessOptions {
            heavy_ecape: true,
            ..WrfProcessOptions::default()
        }
        .normalized()
        .planned_store_fields();
        assert!(heavy.iter().any(|name| name.contains("ecape")));
        assert!(heavy.len() > default_plan.len());

        // An only-list narrows the plan to the matching fields (plus the iso
        // volumes, which ride with the core group toggle, not the name filter).
        let only_cape = WrfProcessOptions {
            only: vec!["sbcape".to_string()],
            ..WrfProcessOptions::default()
        }
        .normalized()
        .planned_store_fields();
        assert!(only_cape.iter().any(|name| name == "sbcape"));
        assert!(!only_cape.iter().any(|name| name == "temperature_2m"));

        // Legacy U10/V10 filter keys still select the corresponding canonical
        // earth-relative component even though both are computed via uvmet10.
        let only_u10 = WrfProcessOptions {
            only: vec!["U10".to_string()],
            ..WrfProcessOptions::default()
        }
        .normalized()
        .planned_store_fields();
        assert!(only_u10.iter().any(|name| name == "u_10m"));
        assert!(!only_u10.iter().any(|name| name == "v_10m"));
    }

    #[test]
    fn processing_profile_is_order_independent_and_separates_field_plans() {
        let reordered_a = WrfProcessOptions {
            only: vec!["SBCAPE".to_string(), "temperature_2m".to_string()],
            skip: vec!["raw".to_string(), "ecape".to_string()],
            ..WrfProcessOptions::default()
        };
        let reordered_b = WrfProcessOptions {
            only: vec![" temperature_2m, sbcape ".to_string()],
            skip: vec!["ECAPE;raw;raw".to_string()],
            ..WrfProcessOptions::default()
        };
        assert_eq!(
            processing_profile_suffix(&reordered_a),
            processing_profile_suffix(&reordered_b),
            "equivalent normalized filters must reuse the same run"
        );

        let core_only = WrfProcessOptions {
            diagnostics: false,
            raw_extras: false,
            ..WrfProcessOptions::default()
        };
        assert_ne!(
            processing_profile_suffix(&WrfProcessOptions::default()),
            processing_profile_suffix(&core_only),
            "a different realized field plan must not replace the default run"
        );
        assert!(
            processing_profile_suffix(&core_only).starts_with("full_"),
            "full-processing profiles use a recognizable persistent suffix"
        );
    }

    #[test]
    fn malformed_horizontal_dimension_product_returns_an_error() {
        let error = checked_horizontal_cells(usize::MAX, 2)
            .expect_err("oversized file dimensions must fail closed");
        assert!(error.contains("overflow"));
        assert_eq!(checked_horizontal_cells(3, 4), Ok(12));
    }
}

fn winter_selectors() -> Vec<(&'static str, FieldSelector)> {
    let mut rows = vec![("GUST", FieldSelector::height_agl(CanonicalField::WindGust, 10))];
    rows.extend([CanonicalField::CategoricalRain, CanonicalField::CategoricalFreezingRain,
        CanonicalField::CategoricalIcePellets, CanonicalField::CategoricalSnow]
        .into_iter().map(|field| ("PTYPE", FieldSelector::surface(field))));
    rows
}

/// 10 m wind gust: rw-post's gust, the one formula of the map, the GRIB2 file, the column store and the ensembles.
///
/// Where the history carries turbulence (QKE, or TKE_PBL) it is the mixed-layer TKE gust (Brasseur, Mon. Wea. Rev.
/// 129 (2001) 5-25): the strongest wind of the boundary layer that the turbulence below it can carry to the ground
/// against the stability. Where it carries none (YSU, ACM2, MRF, Shin-Hong, and every run's initial frame) the same
/// formula takes the surface layer's turbulence, from the friction velocity and the fluxes (`gust::surface_energy`; the
/// engine works those out for the initial frame, gpuwm/core/start_surface.py). Never below the 10 m wind, and at most
/// the surface-layer similarity gust (the 10 m wind and 7.71 times the surface layer's turbulent wind): on a windy day the
/// map drew 15 m/s at three quarters of the airport reports where one in eight had it.
/// Breakage it prevents: the wind at the boundary-layer top was mixed down whatever the stability, so a calm summer
/// night under a low-level jet was drawn with 25 kt gusts (15-16 Jul 2024, 3 km: 18.7 kt mean at 03-06Z over 98
/// one-minute ASOS sites whose own peaks averaged 11.6).
/// Published on the canonical 10 m WindGust selector, so the catalog's `10m_wind_gusts` product draws it.
fn push_gust_10m(
    fields: &mut WrfHourFields,
    file: &WrfFile,
    timeidx: usize,
    grid: &LatLonGrid,
    projection: Option<GridProjection>,
    cells: usize,
    options: &WrfProcessOptions,
) {
    let selector = FieldSelector::height_agl(CanonicalField::WindGust, 10);
    let key = selector.key();
    if !options.should_process("GUST", Some(&key), WrfProductGroup::Core) {
        return;
    }
    match gust_10m_plane(file, timeidx, cells) {
        Ok(values) => push_canonical_values(fields, grid, projection, &key, selector, "m/s", values),
        Err(why) => fields.notes.push(format!("10 m gust skipped: {why}")),
    }
}

/// The gust plane of [`push_gust_10m`], or why this frame cannot give one.
pub fn gust_10m_plane(file: &WrfFile, timeidx: usize, cells: usize) -> Result<Vec<f32>, String> {
    use rw_post::group_e::gust::{GustInputs, choose_tke, plane, theta_v};
    let get = |var: &str| -> Option<Vec<f64>> { compute_var(file, var, timeidx, None).ok().map(|v| v.data) };
    let need = |var: &str| get(var).ok_or_else(|| format!("the frame gives no {var}"));
    let narrow = |v: Vec<f64>| -> Vec<f32> { v.into_iter().map(|x| x as f32).collect() };
    let hagl = need("height_agl")?;
    if cells == 0 || hagl.len() % cells != 0 {
        return Err("unexpected field shapes".to_string());
    }
    let nz = hagl.len() / cells;
    let (theta, qv) = (need("theta")?, need("QVAPOR")?);
    if theta.len() != hagl.len() || qv.len() != hagl.len() {
        return Err("unexpected field shapes".to_string());
    }
    let thv: Vec<f32> = theta.iter().zip(&qv).map(|(t, q)| theta_v(*t, *q)).collect();
    drop((theta, qv));
    let (u, v, hagl) = (narrow(need("ua")?), narrow(need("va")?), narrow(hagl));
    let tke = choose_tke(cells, nz, |name| Ok(get(name).map(narrow)))?;
    let (psfc, u10, v10) = (narrow(need("PSFC")?), narrow(need("U10")?), narrow(need("V10")?));
    let two = |name: &str| get(name).map(narrow);
    let (ust, t2, q2, hfx, qfx, lh) = (two("UST"), two("T2"), two("Q2"), two("HFX"), two("QFX"), two("LH"));
    plane(
        &GustInputs {
            cells,
            nz,
            theta_v: &thv,
            height_agl: &hagl,
            u: &u,
            v: &v,
            tke: tke.as_ref().map(|t| t.0.as_slice()),
            psfc: &psfc,
            u10: &u10,
            v10: &v10,
            ust: ust.as_deref(),
            t2: t2.as_deref(),
            q2: q2.as_deref(),
            hfx: hfx.as_deref(),
            qfx: qfx.as_deref(),
            lh: lh.as_deref(),
        },
        None,
    )
    .map(|(values, _)| values)
}

/// The stored plane of the one precipitation-type map: a kind and a rate class in one code
/// (`rustwx_products::viewer::precipitation_type_code`).
pub const PRECIP_TYPE_RATE: &str = "wrf_precip_type_rate";

/// Store the types (rain, freezing rain, ice pellets, snow: 0 or 1) and the rate in mm of water an hour as the one plane
/// [`PRECIP_TYPE_RATE`]; dry ground is `PRECIPITATION_NONE`.
fn push_precip_type_rate(fields: &mut WrfHourFields, flags: &[Vec<f32>; 4], rate_mm_h: &[f32]) {
    use rustwx_products::viewer::{PRECIPITATION_NONE, precipitation_type_code};
    let values = rate_mm_h.iter().enumerate().map(|(i, &rate)| {
        let cell = [flags[0][i], flags[1][i], flags[2][i], flags[3][i]];
        if cell.iter().any(|flag| flag.is_nan()) || rate.is_nan() {
            f32::NAN
        } else if cell.iter().all(|&flag| flag == 0.0) {
            PRECIPITATION_NONE
        } else {
            precipitation_type_code(precipitation_kind(cell), rate)
        }
    }).collect();
    fields.derived.push(OwnedDerivedField { name: PRECIP_TYPE_RATE.to_string(), units: "code".to_string(), values });
}

/// Precipitation type at the ground from the microphysics, as the four
/// categorical flags (rain, freezing rain, ice pellets, snow) the catalog's
/// `precipitation_type` and `categorical_*` products draw.
///
/// Method: hydrometeor fall FLUX at the lowest model level (rho q Vt, with
/// Vt 5 m/s rain, 1 m/s snow, 3 m/s graupel); precipitation where the
/// liquid-equivalent rate reaches 0.1 mm/h.  Frozen share >= 0.7: snow, or
/// ice pellets when graupel outweighs snow beneath a melting layer (T > 0 C
/// within 3 km above a sub-freezing 2 m).  Frozen share <= 0.3: rain, or
/// freezing rain where T2 <= 0 C or the ground is below it.  Between: snow
/// with rain, or with freezing rain where T2 <= 0 C.  Where T2 is 3 C or more:
/// rain whatever falls (rustwx-calc ptype.rs).
/// Breakage it prevents: WOOF wrfouts carry no categorical type, so a
/// winter forecast had no precipitation-type map at all.
///
/// The same types and rates are stored as one plane as well ([`PRECIP_TYPE_RATE`]), which one map draws with a colour
/// for each type, darker where it falls harder.
fn push_precip_type(
    fields: &mut WrfHourFields,
    file: &WrfFile,
    timeidx: usize,
    grid: &LatLonGrid,
    projection: Option<GridProjection>,
    cells: usize,
    options: &WrfProcessOptions,
) {
    let flags = [
        CanonicalField::CategoricalRain,
        CanonicalField::CategoricalFreezingRain,
        CanonicalField::CategoricalIcePellets,
        CanonicalField::CategoricalSnow,
    ];
    let wanted: Vec<bool> = flags
        .iter()
        .map(|f| {
            let key = FieldSelector::surface(*f).key();
            options.should_process("PTYPE", Some(&key), WrfProductGroup::Core)
        })
        .collect();
    let coded = options.should_process("PTYPE_RATE", Some(PRECIP_TYPE_RATE), WrfProductGroup::Raw);
    if !coded && !wanted.iter().any(|w| *w) {
        return;
    }
    let get = |var: &str| compute_var(file, var, timeidx, None).ok();
    // The run's own categorical type where the frame carries it (ptype_series::ROUTE_TYPE_CARRIERS), so the type
    // map is the one the amounts by type are made from, and a frame without graupel can still say sleet.
    if crate::ptype_series::has_route_type(file) {
        match crate::ptype_series::route_type_cells(file, timeidx) {
            Ok((out, _)) => {
                if coded {
                    let rate = match (get("QRAIN"), get("QSNOW"), get("T2"), get("PSFC")) {
                        (Some(qr), Some(qs), Some(t2), Some(psfc)) if qr.data.len() >= cells && qs.data.len() >= cells
                            && t2.data.len() == cells && psfc.data.len() == cells =>
                        {
                            let qg = get("QGRAUP").filter(|q| q.data.len() >= cells);
                            Some(rustwx_calc::ptype::fall_rate_mm_h(&qr.data, &qs.data,
                                qg.as_ref().map(|q| q.data.as_slice()), &t2.data, &psfc.data, cells))
                        }
                        _ => None,
                    };
                    match rate {
                        Some(rate) => push_precip_type_rate(fields, &out, &rate),
                        None => fields.notes.push(
                            "precipitation type and rate skipped: needs QRAIN, QSNOW, T2, PSFC".to_string()),
                    }
                }
                for ((field, values), want) in flags.iter().zip(out).zip(wanted) {
                    if want {
                        let selector = FieldSelector::surface(*field);
                        push_canonical_values(fields, grid, projection.clone(), &selector.key(), selector, "0/1", values);
                    }
                }
            }
            Err(e) => fields.notes.push(format!("precipitation type skipped: {e}")),
        }
        return;
    }
    let (Some(qr), Some(qs), Some(t2), Some(psfc), Some(temp), Some(hagl)) =
        (get("QRAIN"), get("QSNOW"), get("T2"), get("PSFC"), get("temp"), get("height_agl"))
    else {
        fields.notes.push("precipitation type skipped: needs QRAIN, QSNOW, T2, PSFC, T, PH".to_string());
        return;
    };
    let qg = get("QGRAUP");
    if qr.data.len() < cells || qs.data.len() < cells || t2.data.len() != cells || psfc.data.len() != cells
        || temp.shape.len() != 3 || hagl.shape != temp.shape
    {
        fields.notes.push("precipitation type skipped: unexpected field shapes".to_string());
        return;
    }
    let nz = temp.shape[0];
    // The classifier lives in rustwx-calc, so the any-point column store's ptype planes are this map's.
    let warm = rustwx_calc::ptype::warm_layer_aloft(&temp.data, &hagl.data, &t2.data, nz, cells);
    let skin = get("TSK").filter(|s| s.data.len() == cells);
    let out = rustwx_calc::ptype::classify(&qr.data, &qs.data, qg.as_ref().map(|q| q.data.as_slice()), &t2.data,
        &psfc.data, skin.as_ref().map(|s| s.data.as_slice()), &warm, cells);
    if coded {
        let rate = rustwx_calc::ptype::fall_rate_mm_h(
            &qr.data, &qs.data, qg.as_ref().map(|q| q.data.as_slice()), &t2.data, &psfc.data, cells);
        push_precip_type_rate(fields, &out, &rate);
    }
    for ((field, values), want) in flags.iter().zip(out).zip(wanted) {
        if want {
            let selector = FieldSelector::surface(*field);
            push_canonical_values(fields, grid, projection.clone(), &selector.key(), selector, "0/1", values);
        }
    }
}

/// The one kind of a cell's four yes/no flags (rain, freezing rain, ice pellets, snow; at least one set).
fn precipitation_kind(flags: [f32; 4]) -> rustwx_products::viewer::PrecipitationKind {
    use rustwx_products::viewer::PrecipitationKind::*;
    match flags.map(|flag| flag > 0.5) {
        [true, _, _, true] => RainAndSnow,
        // Snow and rain that freezes where it lands: the ice is what the map has to show.
        [_, true, _, true] => FreezingRain,
        [_, _, _, true] => Snow,
        [_, _, true, _] => IcePellets,
        [_, true, _, _] => FreezingRain,
        _ => Rain,
    }
}

/// Snow level guide in FEET above SEA LEVEL: the wet-bulb 0 C height
/// (wrf-core `wet_bulb_0`, metres above ground) plus the terrain height,
/// published as `wrf_snow_level_ft`.  Breakage it prevents: the only
/// snow-level field was the wet-bulb zero height ABOVE GROUND in metres,
/// which a forecaster in feet MSL cannot read against a mountain pass.
fn push_snow_level_ft(
    fields: &mut WrfHourFields,
    file: &WrfFile,
    timeidx: usize,
    cells: usize,
    options: &WrfProcessOptions,
) {
    if !options.should_process("SNOW_LEVEL_FT", Some("wrf_snow_level_ft"), WrfProductGroup::Raw) {
        return;
    }
    let (Ok(wb0), Ok(hgt)) = (
        compute_var(file, "wet_bulb_0", timeidx, Some("m")),
        compute_var(file, "terrain", timeidx, Some("m")),
    ) else {
        fields.notes.push("snow level skipped: wet_bulb_0 or terrain unavailable".to_string());
        return;
    };
    if wb0.data.len() != cells || hgt.data.len() != cells {
        return;
    }
    let wb0 = clean_values(&wb0.data);
    let hgt = clean_values(&hgt.data);
    let values = wb0
        .iter()
        .zip(hgt.iter())
        .map(|(&w, &h)| if w.is_finite() && h.is_finite() { (w.max(0.0) + h) * 3.280_84 } else { f32::NAN })
        .collect();
    fields.derived.push(OwnedDerivedField {
        name: "wrf_snow_level_ft".to_string(),
        units: "ft".to_string(),
        values,
    });
}

/// Publish catalog rows through the same operators used by the GRIB exporter.
fn push_vertical_products(fields: &mut WrfHourFields, file: &WrfFile, timeidx: usize,
    grid: &LatLonGrid, projection: Option<GridProjection>, options: &WrfProcessOptions) {
    use rayon::prelude::*;
    use rustwx_products::vertical::{Operator, ROWS};
    let selected: Vec<_> = ROWS.iter().filter(|r| {
        let key=r.selector.key(); options.should_process(&key,Some(&key),WrfProductGroup::Core)
    }).collect();
    if selected.is_empty() { return; }
    let mut levels=Vec::new(); let mut heights=Vec::new();
    for row in &selected { match row.operator {
        Operator::Pressure(_,p) => levels.push(p), Operator::WindSpeed(z) => heights.push(z),
    }}
    levels.sort(); levels.dedup(); heights.sort(); heights.dedup();
    match rw_mlexport::diagnostics::compute_file(file,timeidx,&levels,&heights,!levels.is_empty()) {
        Err(e) => fields.notes.push(format!("pressure/height rows unavailable: {e}")),
        Ok(out) => for row in selected {
            let values=match row.operator {
                Operator::Pressure(field,p) => {
                    let i=levels.iter().position(|&v|v==p).unwrap();
                    out.pressure[field][i*file.nxy()..(i+1)*file.nxy()].to_vec()
                },
                Operator::WindSpeed(z) => {
                    let (_,u,v)=out.wind.iter().find(|(h,_,_)|*h==z).unwrap();
                    u.par_iter().zip(v).map(|(u,v)|u.hypot(*v)).collect()
                },
            };
            push_canonical_values(fields,grid,projection.clone(),&row.selector.key(),row.selector,row.selector.native_units(),values);
        },
    }
}


#[cfg(test)]
mod model_own_cloud_cover_tests {
    use super::*;

    /// The four cloud-cover chart planes each have a row, and each row names the model's own diagnostic first and
    /// the keeper's layer maximum of the boundary-layer cloud fraction second.
    #[test]
    fn every_cloud_cover_plane_has_a_row_of_the_models_own_fractions() {
        let stores: Vec<String> =
            MODEL_OWN_CLOUD_COVER.iter().map(|(field, _)| FieldSelector::entire_atmosphere(*field).key()).collect();
        assert_eq!(
            stores,
            [
                "total_cloud_cover_entire_atmosphere",
                "low_cloud_cover_entire_atmosphere",
                "middle_cloud_cover_entire_atmosphere",
                "high_cloud_cover_entire_atmosphere"
            ]
        );
        for (_, sources) in MODEL_OWN_CLOUD_COVER {
            assert!(sources[0].starts_with("MPAS_CLDFRAC_") && sources[0].ends_with("_UPP"), "{sources:?}");
            assert!(sources[1].starts_with("MPAS_CLDFRAC_BL_"), "{sources:?}");
        }
        // The diagnosed planes (wrf-core cloudfrac, from 3-D state) keep their own rows: these stand in only where
        // the import wrote none.
        for (_, _, field) in DIAGNOSTIC_CHART_PLANES {
            assert!(MODEL_OWN_CLOUD_COVER.iter().any(|(own, _)| *own == field));
        }
    }

    /// A fraction is drawn in percent, 0 to 100; a missing cell stays missing (it is never clear sky).
    #[test]
    fn a_layer_cloud_fraction_is_stored_in_percent() {
        let got = cloud_fraction_percent(vec![0.0, 0.25, 1.0, 1.0000001, -1e-7, f32::NAN]);
        assert_eq!(&got[..5], &[0.0, 25.0, 100.0, 100.0, 0.0]);
        assert!(got[5].is_nan());
    }
}

#[cfg(test)]
mod precipitation_type_plane_tests {
    use super::*;
    use rustwx_products::viewer::{PrecipitationKind, precipitation_type_code};

    /// The four yes/no flags and the rate become one plane: a mix is its own kind.
    #[test]
    fn one_plane_holds_every_kind_and_its_rate() {
        let kinds = [
            ([1.0, 0.0, 0.0, 0.0], PrecipitationKind::Rain),
            ([0.0, 1.0, 0.0, 0.0], PrecipitationKind::FreezingRain),
            ([0.0, 0.0, 1.0, 0.0], PrecipitationKind::IcePellets),
            ([1.0, 0.0, 0.0, 1.0], PrecipitationKind::RainAndSnow),
            ([0.0, 0.0, 0.0, 1.0], PrecipitationKind::Snow),
        ];
        // Snow with rain that freezes where it lands is drawn as the freezing rain.
        assert_eq!(precipitation_kind([0.0, 1.0, 0.0, 1.0]), PrecipitationKind::FreezingRain);
        for (flags, kind) in kinds {
            assert_eq!(precipitation_kind(flags), kind);
        }
        let mut codes: Vec<f32> =
            kinds.iter().flat_map(|(_, kind)| [0.5, 2.0, 9.0].map(|rate| precipitation_type_code(*kind, rate))).collect();
        codes.dedup();
        assert_eq!(codes, (0..15).map(|v| v as f32).collect::<Vec<_>>(), "fifteen classes, no two alike");
    }
}

#[cfg(test)]
mod store_repair2_tests {
    use super::*;

    #[test]
    fn the_surface_pressure_comes_back_from_t2_and_th2m() {
        for (p, t) in [(101_325.0_f64, 288.0_f64), (85_000.0, 270.0), (62_000.0, 255.0)] {
            let theta = t * (100_000.0 / p).powf(2.0 / 7.0);
            let back = surface_pressure_from_t2_th2m(t, theta).unwrap();
            assert!((back - p).abs() < 1e-6, "{p} {back}");
        }
        assert!(surface_pressure_from_t2_th2m(f64::NAN, 290.0).is_none());
    }

    #[test]
    fn the_dewpoint_gives_back_the_mixing_ratio_the_model_wrote_it_from() {
        // the model's dewpoint: e = q p / (0.622 + q), Td = Bolton's inverse of e (wrf-core dewpoint_from_q)
        for (q, p) in [(0.012_f64, 95_000.0_f64), (0.0008, 60_000.0), (1.0e-5, 30_000.0)] {
            let e_hpa = q * p / 100.0 / (0.622 + q);
            let ln_e = (e_hpa / 6.112).ln();
            let td_k = 243.5 * ln_e / (17.67 - ln_e) + 273.15;
            let back = mixing_ratio_from_dewpoint(td_k, p);
            assert!((back - q).abs() < 1e-9 * q.max(1e-3) * 1e3, "{q} {back}");
        }
    }

    #[test]
    fn chart_humidity_is_over_water_and_never_above_100() {
        assert!((rh_over_water_from_dewpoint(260.0, 260.0) - 100.0).abs() < 1e-4);
        // Saturated over ice at -30 C (e = 0.380 hPa) is about 75 % over water (es 0.509 hPa): the model's relhum
        // reads 100 % there, the history route about 75 %.
        let e_ice: f64 = 0.380;
        let ln_e = (e_ice / 6.112).ln();
        let td = 243.5 * ln_e / (17.67 - ln_e) + 273.15;
        let rh = rh_over_water_from_dewpoint(243.15, td);
        assert!((70.0..80.0).contains(&rh), "{rh}");
        assert_eq!(rh_over_water_from_dewpoint(250.0, 255.0), 100.0);
        assert_eq!(rh_over_water_from_dewpoint(250.0, 150.0) >= 0.0, true);
    }

    #[test]
    fn the_diag_reduction_is_the_history_routes_reduction() {
        // The same column: what shuell_mslp reduces from the frame's 3-D state, and what the diag stand-in
        // reduces from T2/TH2M, temperature_surface and dewpoint_surface, with the lowest level at the ground.
        let (ps, z, t1, q1) = (84_000.0_f64, 1_600.0_f64, 279.0_f64, 0.004_f64);
        let history = rw_mpas::mslp::shuell_mslp_pa(ps, z, t1, q1, z);
        let theta = 281.0 * (100_000.0 / ps).powf(2.0 / 7.0);
        let ps_diag = surface_pressure_from_t2_th2m(281.0, theta).unwrap();
        let e_hpa = q1 * ps / 100.0 / (0.622 + q1);
        let ln_e = (e_hpa / 6.112).ln();
        let td1 = 243.5 * ln_e / (17.67 - ln_e) + 273.15;
        let diag = rw_mpas::mslp::shuell_mslp_pa(ps_diag, z, t1, mixing_ratio_from_dewpoint(td1, ps_diag), z);
        assert!((history - diag).abs() < 0.5, "{history} {diag}");
    }

    #[test]
    fn a_stand_in_starts_from_the_frames_own_surface_pressure() {
        // A high column at a run's initial time: the model's surface_pressure 757.6 hPa, T2 and TH2M the start
        // file's pair, whose pressure (718.0 hPa) is about 40 hPa off.
        let (psfc, t2, th2m) = (75_758.5_f64, 272.0_f64, 299.0_f64);
        let from_pair = surface_pressure_from_t2_th2m(t2, th2m).unwrap();
        assert!((from_pair - psfc).abs() > 3_000.0, "{from_pair}");
        // PSFC wins at any time.
        for at_start in [true, false] {
            assert_eq!(
                stand_in_surface_pressure(Some(psfc), Some(t2), Some(th2m), at_start),
                Some((psfc, SurfacePressureFrom::Psfc))
            );
        }
        // No PSFC: the pair after the initial time, nothing at it (the defect: the pair was used there).
        assert_eq!(
            stand_in_surface_pressure(None, Some(t2), Some(th2m), false),
            Some((from_pair, SurfacePressureFrom::T2Th2m))
        );
        assert_eq!(stand_in_surface_pressure(None, Some(t2), Some(th2m), true), None);
        // An unusable PSFC (missing, zero fill) is no PSFC.
        for bad in [f64::NAN, 0.0, -1.0] {
            assert_eq!(
                stand_in_surface_pressure(Some(bad), Some(t2), Some(th2m), false),
                Some((from_pair, SurfacePressureFrom::T2Th2m))
            );
            assert_eq!(stand_in_surface_pressure(Some(bad), Some(t2), Some(th2m), true), None);
        }
        assert_eq!(stand_in_surface_pressure(None, None, Some(th2m), false), None);
    }

    #[test]
    fn the_initial_time_is_the_frames_own_start_label() {
        assert!(is_same_wrf_time("2026-11-25_18:00:00", "2026-11-25_18:00:00"));
        assert!(is_same_wrf_time("2026-11-25_18:00:00\0\0", " 2026-11-25T18:00:00 "));
        assert!(!is_same_wrf_time("2026-11-25_19:00:00", "2026-11-25_18:00:00"));
        assert!(!is_same_wrf_time("", ""));
    }

    #[test]
    fn heavy_planes_are_named_heavy_with_or_without_their_prefixes() {
        for name in ["var:ecape_el", "ecape_lfc", "wrf_ecape_cape", "var:wrf_ncape", "sbecape"] {
            assert!(is_heavy_plane_name(name), "{name}");
        }
        for name in ["var:wrf_mpas_cape", "wrf_t2", "sbcape", "var:stp"] {
            assert!(!is_heavy_plane_name(name), "{name}");
        }
    }
}

#[cfg(test)]
mod globe_open_products_tests {
    use super::*;

    /// A level's diagnosed cloud fraction grades with humidity and condensate (Xu and Randall 1996), and the layers
    /// and total follow: maximum overlap within a layer, random between the three. Fails before: the layers were
    /// wrf-core cloudfrac's 0 or 100 and the total the largest of them.
    #[test]
    fn cloud_cover_grades_and_overlaps_maximum_random() {
        // Clear air: no condensate, no cloud; saturated air: overcast.
        assert_eq!(xu_randall_cloud_fraction(85000.0, 280.0, 0.004, 0.0, 0.0), 0.0);
        let rs = 287.0 / 461.6 * 610.94 * (17.625 * 6.85_f64 / (6.85 + 243.04)).exp()
            / (85000.0 - 610.94 * (17.625 * 6.85_f64 / (6.85 + 243.04)).exp());
        assert_eq!(xu_randall_cloud_fraction(85000.0, 280.0, rs * 1.01, 1e-5, 0.0), 1.0);
        // Partly cloudy: 90 % humidity, a little cloud water: a fraction strictly between 0 and 1, by the formula.
        let (rh, l) = (0.9_f64, 2.0e-5_f64);
        let want = rh.powf(0.25) * (1.0 - (-(100.0 * l / ((1.0 - rh) * rs).powf(0.49))).exp());
        let got = xu_randall_cloud_fraction(85000.0, 280.0, rh * rs, l, 0.0);
        assert!((got - want).abs() < 1e-12 && got > 0.05 && got < 0.95, "{got} {want}");
        // More condensate, more cloud.
        assert!(xu_randall_cloud_fraction(85000.0, 280.0, rh * rs, 1.0e-4, 0.0) > got);
        // Layers by height above the ground; total by random overlap of the three.
        let f = [0.2, 0.5, 0.0, 0.3, 0.1, 0.4];
        let z = [100.0, 1500.0, 2500.0, 5000.0, 7000.0, 12000.0];
        let got = column_cloud_cover(6, |k| f[k], |k| z[k]);
        let total = 1.0 - (1.0 - 0.5) * (1.0 - 0.3) * (1.0 - 0.4);
        assert_eq!(got[..3], [50.0, 30.0, 40.0]);
        assert!((got[3] as f64 - 100.0 * total).abs() < 1e-4, "{got:?}");
        assert!(column_cloud_cover(2, |k| [0.1, f64::NAN][k], |k| z[k])[3].is_nan());
    }

    /// The model's own fraction (CLDFRA, the history's `cldfrac`) is drawn as it is, graded: it comes first, over the
    /// diagnosis and the boundary-layer fraction, and its layers and total are fractions, not a mask.
    #[test]
    fn the_models_own_cloud_fraction_gives_graded_cloud_cover() {
        // Own first, even below the diagnosis; boundary layer only where there is no own fraction.
        assert_eq!(level_cloud_fraction(Some(0.4), Some(0.9), Some(1.0)), 0.4);
        assert_eq!(level_cloud_fraction(None, Some(0.6), Some(0.2)), 0.6);
        assert_eq!(level_cloud_fraction(None, None, Some(0.2)), 0.2);
        assert!(level_cloud_fraction(None, None, None).is_nan());
        // A column of cldfrac 0.4 low, 0.25 middle, 0.85 high: graded covers, total by maximum-random overlap.
        let own = [0.1, 0.4, 0.25, 0.0, 0.85];
        let z = [300.0, 1200.0, 3000.0, 5000.0, 8000.0];
        let got = column_cloud_cover(5, |k| level_cloud_fraction(Some(own[k]), None, None), |k| z[k]);
        assert_eq!(got[..3], [40.0, 25.0, 85.0]);
        let total = 100.0 * (1.0 - 0.6 * 0.75 * 0.15);
        assert!((got[3] as f64 - total).abs() < 1e-4, "{got:?}");
        assert!(got.iter().all(|v| *v > 0.0 && *v < 100.0), "graded, not a mask: {got:?}");
    }

    /// With no cloud fraction in the frame, cloud is stored as yes/no from the condensate, by layer. Fails before:
    /// a mask was stored as a percentage under the cloud-cover table.
    #[test]
    fn without_a_cloud_fraction_cloud_is_stored_as_condensate_yes_no() {
        // Presence by layer: water low, ice high, a trace (under 1e-6) in the middle.
        let c = [2.0e-5, 0.0, 5.0e-7, 0.0, 1.0e-4];
        let z = [500.0, 1800.0, 3000.0, 5500.0, 9000.0];
        assert_eq!(column_condensate_presence(5, |k| c[k], |k| z[k]), [100.0, 0.0, 100.0, 100.0]);
        assert_eq!(column_condensate_presence(2, |_| 0.0, |k| z[k]), [0.0, 0.0, 0.0, 0.0]);
        assert!(column_condensate_presence(2, |k| [0.0, f64::NAN][k], |k| z[k])[0].is_nan());
    }

    /// A frame without QICE (a scheme with no ice category) has its cloud from cloud water alone: the ice reads as zero
    /// on every level and is never read, and a frame with QICE reads it as before. Fails before: QICE was required,
    /// and such a frame lost its four cloud-cover planes.
    #[test]
    fn a_frame_without_qice_has_its_cloud_from_cloud_water_alone() {
        let zeros = cloud_ice_or_none(false, 3, || panic!("QICE read on a frame without it")).unwrap();
        assert_eq!(zeros, vec![0.0; 3]);
        assert_eq!(cloud_ice_or_none(true, 2, || Ok(vec![1.0e-5, 0.0])).unwrap(), vec![1.0e-5, 0.0]);
        assert!(cloud_ice_or_none(true, 2, || Err("QICE: bad shape".to_string())).is_err());
        // Cloud water alone still marks its layer cloudy.
        let qc = [2.0e-5_f64, 0.0];
        let z = [500.0, 3000.0];
        let c: Vec<f64> = qc.iter().zip(&zeros).map(|(c, i)| c.max(0.0) + i.max(0.0)).collect();
        assert_eq!(column_condensate_presence(2, |k| c[k], |k| z[k]), [100.0, 0.0, 0.0, 100.0]);
    }

    /// The cloud planes' units say whether they are a fraction or yes/no, by what the frame carries: any cloud
    /// fraction (the model's own or the boundary layer's) is "%", even on an hour where it is 0 everywhere; none is
    /// yes/no. Fails before: every plane was "%", and the renderer told a mask from a fraction by its values, so a
    /// fraction run's all-0 analysis hour was drawn yes/no.
    #[test]
    fn the_cloud_planes_units_say_fraction_or_yes_no_by_the_frames_fields() {
        assert_eq!(cloud_cover_units(true, true), "%");
        assert_eq!(cloud_cover_units(true, false), "%");
        assert_eq!(cloud_cover_units(false, true), "%");
        assert_eq!(cloud_cover_units(false, false), rustwx_models::CLOUD_YES_NO_UNITS);
    }

    /// The radiation's own written fraction is the cover, as written, wherever the frame carries it: on routes whose
    /// radiation takes CLDFRA_BL (WRF icloud_bl=1, hex hrrr-like, RRFS cld_fraction_mynn) the written CLDFRA already
    /// is that combination, so CLDFRA_BL is never combined with it again, above or below it.
    #[test]
    fn the_radiations_written_fraction_is_the_cover_and_cldfra_bl_is_not_combined_again() {
        for (own, bl) in [(0.3, 0.8), (0.8, 0.3), (0.0, 0.6), (1.0, 0.0)] {
            assert_eq!(level_cloud_fraction(Some(own), Some(bl), None), own);
            assert_eq!(level_cloud_fraction(Some(own), Some(bl), Some(0.95)), own);
        }
    }

    /// A store kept before the units rule (writer science v9 or none) whose cloud plane is stored as "%" but holds
    /// only 0 and 100 is a yes/no mask that cannot be drawn under its right title: refused, keep it again. Graded or
    /// all-0 planes, planes stored in the yes/no units, and any store from a v10 writer are drawn. Fails before: there
    /// was no check, and an old no-fraction store retiled by the units build drew its mask as "Cloud Cover (%)".
    #[test]
    fn an_old_store_yes_no_cloud_stored_as_percent_is_refused() {
        let old = "rw-wrfbatch 0.1.0 wrf_science_v9_refc_holds_parameterised_rain";
        let new = writer_build();
        assert_eq!(writer_science_version(old), Some(9));
        assert!(writer_science_version(new) >= Some(CLOUD_UNITS_SCIENCE_VERSION), "{new}");
        assert_eq!(writer_science_version("rw-wrfbatch 0.1.0"), None);
        let mask = [0.0_f32, 100.0, f32::NAN, 0.0];
        assert!(old_store_cloud_mask(old, "%", &mask));
        assert!(old_store_cloud_mask("rw-wrfbatch 0.1.0", "%", &mask), "a writer naming no science version is old");
        assert!(!old_store_cloud_mask(new, "%", &mask), "a v10 store's % plane is a fraction");
        assert!(!old_store_cloud_mask(old, rustwx_models::CLOUD_YES_NO_UNITS, &mask));
        assert!(!old_store_cloud_mask(old, "%", &[0.0, 100.0, 55.0]), "graded: a fraction");
        assert!(!old_store_cloud_mask(old, "%", &[0.0, 0.0, f32::NAN]), "all clear draws nothing either way");
    }

    /// The default plan stores total cloud cover wherever it stores the three layers.
    #[test]
    fn the_plan_stores_total_cloud_cover_beside_the_layers() {
        let keys: Vec<String> = WrfProcessOptions::default().planned_store_selectors().iter().map(|s| s.key()).collect();
        assert!(keys.iter().any(|k| k == "low_cloud_cover_entire_atmosphere"), "{keys:?}");
        assert!(keys.iter().any(|k| k == "total_cloud_cover_entire_atmosphere"), "{keys:?}");
        // Asking for the total alone asks for the three layers it is made of.
        let scoped = WrfProcessOptions {
            required_fields: Some(vec!["total_cloud_cover_entire_atmosphere".to_string()]),
            ..WrfProcessOptions::default()
        }
        .normalized();
        let required = scoped.required_fields.expect("required");
        for plane in ["wrf_cloudfrac_low", "wrf_cloudfrac_mid", "wrf_cloudfrac_high"] {
            assert!(required.iter().any(|name| name == plane), "{plane}: {required:?}");
        }
    }

    /// The model's CIN is held negative, whichever sign it was written with.
    #[test]
    fn the_models_cin_is_held_negative() {
        assert_eq!(model_cin_negative(211.5), -211.5);
        assert_eq!(model_cin_negative(-40.0), -40.0);
        assert_eq!(model_cin_negative(0.0), 0.0);
        assert!(model_cin_negative(f32::NAN).is_nan());
    }

    /// A store kept hour by hour leaves out only the products integrated over frames: the standing snow depth is one
    /// frame's own. Fails before: snow_depth_total was left out with the windows.
    #[test]
    fn a_kept_store_hour_keeps_the_standing_snow_depth() {
        let windows = crate::snowfall::integrated_products();
        assert!(!windows.contains(&"snow_depth_total"), "{windows:?}");
        assert_eq!(
            windows,
            ["snowfall_window", "snow_10to1_window", "snow_kuchera_window", "snow_nbm_window", "snowfall_liquid_equivalent",
             "snow_depth_change", "snowfall_10to1_24h", "snowfall_kuchera_24h", "snowfall_explicit_24h", "snowfall_nbm_24h",
             "snow_liquid_accumulation", "ice_pellets_accumulation", "freezing_rain_accumulation", "rain_accumulation"]
        );
    }
}

/// Idealized histories on a written file: `gpuwm les-batch`'s (MAP_PROJ 0,
/// no XLAT/XLONG), WRF em_les's (MAP_PROJ 0, XLAT/XLONG zero), and ArWen's
/// global ideal grid (MAP_PROJ 0 with real coordinates, which stays a map).
///
/// THE BREAKAGE THIS HOLDS (gpuwm 3.0.11 user runs, 4 Dec 2026): `gpuwm
/// render` refused every les-batch history with "Read XLAT ... variable
/// not found in WRF file: XLAT".
#[cfg(test)]
mod cartesian_plane_tests {
    use super::*;
    use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};

    const NX: usize = 3;
    const NY: usize = 2;

    enum Coordinates {
        Absent,
        Zero,
        LatLon,
    }

    fn write_history(tag: &str, coordinates: Coordinates, dx: Option<f32>) -> (PathBuf, PathBuf) {
        write_history_stating(tag, coordinates, dx, &[])
    }

    fn write_history_stating(
        tag: &str,
        coordinates: Coordinates,
        dx: Option<f32>,
        stated: &[(&str, i32)],
    ) -> (PathBuf, PathBuf) {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let folder = std::env::temp_dir().join(format!(
            "rw-cartesian-plane-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        ));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("wrfout_d01_2012-06-02_18_10_00");
        let mut schema = Schema::new(NcFormat::Offset64);
        let time = schema.def_dim("Time", 0, true).unwrap();
        let strlen = schema.def_dim("DateStrLen", 19, false).unwrap();
        let bottom_top = schema.def_dim("bottom_top", 1, false).unwrap();
        let south_north = schema.def_dim("south_north", NY, false).unwrap();
        let west_east = schema.def_dim("west_east", NX, false).unwrap();
        for (name, value) in [
            ("TITLE", " OUTPUT FROM gpuwm les-batch"),
            ("START_DATE", "2012-06-02_18:00:00"),
            ("SIMULATION_START_DATE", "2012-06-02_18:00:00"),
            ("MAP_PROJ_CHAR", "Cartesian"),
        ] {
            schema
                .put_global_attr(name, AttrValue::Text(value.into()))
                .unwrap();
        }
        for (name, value) in [("MAP_PROJ", 0i32), ("GRID_ID", 1)].iter().chain(stated) {
            schema
                .put_global_attr(name, AttrValue::Ints(vec![*value]))
                .unwrap();
        }
        let mut floats = vec![("DY", 120.0f32), ("CEN_LAT", 37.7), ("CEN_LON", -84.1)];
        if let Some(dx) = dx {
            floats.push(("DX", dx));
        }
        for (name, value) in floats {
            schema
                .put_global_attr(name, AttrValue::Floats(vec![value]))
                .unwrap();
        }
        let times = schema
            .def_var("Times", NcType::Char, &[time, strlen])
            .unwrap();
        let plane = |schema: &mut Schema, name: &str| {
            schema
                .def_var(name, NcType::Float, &[time, south_north, west_east])
                .unwrap()
        };
        let coordinate_vars = match coordinates {
            Coordinates::Absent => None,
            Coordinates::Zero | Coordinates::LatLon => {
                Some((plane(&mut schema, "XLAT"), plane(&mut schema, "XLONG")))
            }
        };
        let t2 = plane(&mut schema, "T2");
        let theta = schema
            .def_var("T", NcType::Float, &[time, bottom_top, south_north, west_east])
            .unwrap();
        let mut writer = NcWriter::create(&path, schema).unwrap();
        writer
            .write_record(0, times, VarData::Char(b"2012-06-02_18:10:00"))
            .unwrap();
        if let Some((xlat, xlong)) = coordinate_vars {
            let (lat, lon): (Vec<f32>, Vec<f32>) = match coordinates {
                Coordinates::LatLon => (
                    vec![-30.0, -30.0, -30.0, 30.0, 30.0, 30.0],
                    vec![0.0, 120.0, 240.0, 0.0, 120.0, 240.0],
                ),
                _ => (vec![0.0; NX * NY], vec![0.0; NX * NY]),
            };
            writer.write_record(0, xlat, VarData::F32(&lat)).unwrap();
            writer.write_record(0, xlong, VarData::F32(&lon)).unwrap();
        }
        let warm = [300.0f32, 300.5, 301.0, 300.2, 300.7, 301.2];
        writer.write_record(0, t2, VarData::F32(&warm)).unwrap();
        writer.write_record(0, theta, VarData::F32(&[0.0; NX * NY])).unwrap();
        writer.finish().unwrap();
        (folder, path)
    }

    fn horizontal_grid(
        coordinates: Coordinates,
        dx: Option<f32>,
        tag: &str,
    ) -> Result<(LatLonGrid, Option<GridProjection>), String> {
        let (folder, path) = write_history(tag, coordinates, dx);
        let file = WrfFile::open(&path).expect("wrf-core opens the idealized history");
        let shape = GridShape::new(file.nx, file.ny).unwrap();
        let answer = wrf_horizontal_grid(&file, &path, 0, shape);
        let _ = std::fs::remove_dir_all(&folder);
        answer
    }

    fn assert_plane(grid: &LatLonGrid, projection: Option<GridProjection>) {
        assert_eq!(
            projection,
            Some(GridProjection::Cartesian {
                dx_m: 120.0,
                dy_m: 120.0
            })
        );
        assert_eq!((grid.shape.nx, grid.shape.ny), (NX, NY));
        // Mass points half a cell in from the south-west corner, in km:
        // north in the latitude slot, east in the longitude slot.
        let close = |got: &[f32], want: &[f32]| {
            got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6)
        };
        let east: Vec<f32> = grid.lon_deg[..NX].to_vec();
        let north: Vec<f32> = grid.lat_deg.iter().step_by(NX).copied().collect();
        assert!(close(&east, &[0.06, 0.18, 0.3]), "east km {east:?}");
        assert!(close(&north, &[0.06, 0.18]), "north km {north:?}");
    }

    /// The width a regional run states for its lateral boundary reaches the draw, from the files and from a saved
    /// import; a file that states none (a periodic or a global run, another model's) leaves the whole grid drawn.
    #[test]
    fn the_width_of_the_boundary_a_file_states_reaches_the_draw() {
        let context_of = |tag: &str, stated: &[(&str, i32)]| {
            let (folder, path) = write_history_stating(tag, Coordinates::LatLon, Some(120.0), stated);
            let (tx, _rx) = std::sync::mpsc::channel();
            let (_, _, context) = preflight_wrf_sources(&[path], "identity", "", &tx).unwrap();
            let _ = std::fs::remove_dir_all(&folder);
            context
        };
        let regional = context_of("rows", &[(BOUNDARY_ROWS_ATTRIBUTE, 5)]);
        assert_eq!(regional.boundary_rows, 5);
        assert_eq!(WrfRunContext::from_json(&regional.to_json()), regional);
        regional.state_boundary_rows("a_regional_run");
        assert_eq!(rusty_weather::render_all::boundary_rows("a_regional_run"), 5);
        let periodic = context_of("norows", &[]);
        assert_eq!(periodic.boundary_rows, 0);
        periodic.state_boundary_rows("a_regional_run");
        assert_eq!(rusty_weather::render_all::boundary_rows("a_regional_run"), 0);
    }

    #[test]
    fn a_les_batch_history_without_coordinates_is_a_plane_dx_by_dy() {
        let (grid, projection) = horizontal_grid(Coordinates::Absent, Some(120.0), "absent")
            .expect("a les-batch history imports");
        assert_plane(&grid, projection);
    }

    #[test]
    fn a_wrf_em_les_history_with_zero_coordinates_is_a_plane_not_a_point() {
        let (grid, projection) = horizontal_grid(Coordinates::Zero, Some(120.0), "zero")
            .expect("an em_les history imports");
        assert_plane(&grid, projection);
    }

    #[test]
    fn a_map_proj_zero_grid_with_real_coordinates_stays_on_the_earth() {
        let (grid, projection) = horizontal_grid(Coordinates::LatLon, Some(120.0), "latlon")
            .expect("a global ideal history imports");
        assert!(
            !rustwx_core::is_cartesian_projection(projection.as_ref()),
            "{projection:?}"
        );
        assert_eq!(grid.lat_deg[0], -30.0);
        assert_eq!(grid.lon_deg[1], 120.0);
    }

    #[test]
    fn a_plane_without_its_spacing_is_refused_by_name() {
        let error = horizontal_grid(Coordinates::Absent, None, "nodx")
            .expect_err("a plane with no DX cannot be drawn");
        assert!(error.contains("MAP_PROJ = 0"), "{error}");
        assert!(error.contains("DX"), "{error}");
        let error = horizontal_grid(Coordinates::Absent, Some(0.0), "zerodx")
            .expect_err("a plane with DX = 0 cannot be drawn");
        assert!(error.contains("DX"), "{error}");
    }

    #[test]
    fn plane_sea_level_pressure_smooths_on_the_planes_spacing_not_degrees() {
        // An idealized hill on a 1.2 km plane: a pressure bump over ground
        // above the smoothing floor.  On the plane the smoother's passes
        // come from DX; read as degrees, the plane's km coordinates are a
        // lat-lon grid ~13 km per cell and get far fewer passes.
        let (nx, ny) = (24usize, 24usize);
        let shape = GridShape::new(nx, ny).unwrap();
        let plane = GridProjection::Cartesian {
            dx_m: 1200.0,
            dy_m: 1200.0,
        };
        let grid = cartesian_plane_grid(shape, &plane).unwrap();
        let terrain = vec![2000.0f32; nx * ny];
        let bump: Vec<f32> = (0..nx * ny)
            .map(|k| {
                let (i, j) = ((k % nx) as f32 - 11.5, (k / nx) as f32 - 11.5);
                1000.0 + 10.0 * (-(i * i + j * j) / 4.0).exp()
            })
            .collect();

        let mut on_plane = bump.clone();
        display_mslp_on_grid(&mut on_plane, &terrain, &grid, Some(&plane));
        let mut expected = bump.clone();
        crate::mslp_smoothing::display_mslp_on_plane(&mut expected, &terrain, nx, ny, 1200.0);
        assert_eq!(on_plane, expected, "smoothed on DX");

        let mut as_degrees = bump.clone();
        display_mslp_on_grid(&mut as_degrees, &terrain, &grid, None);
        assert_ne!(on_plane, as_degrees, "the plane's km must not be read as degrees");
    }
}

#[cfg(test)]
mod rain_relocation_carry_tests {
    use super::*;

    fn records(cells: &[(u32, f32)]) -> String {
        cells
            .iter()
            .flat_map(|(cell, mm)| cell.to_le_bytes().into_iter().chain(mm.to_le_bytes()))
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    /// A parent frame after a two-way nest move: the cells the move's feedback replaced get the parent-minus-nest
    /// amount back across chunk attributes, every other cell is untouched, and a carry for another grid, a missing
    /// chunk or a cell off the plane is refused rather than misplaced.
    #[test]
    fn a_moves_replaced_totals_are_added_back_on_their_cells_only() {
        let mut values = vec![1.0_f32, 2.0, 0.0, 4.0, f32::NAN, 6.0];
        let head = r#"{"schema":"gpuwm.rain-relocation-carry.v2","ny":2,"nx":3,"cells":3,"chunks":2}"#;
        let first = records(&[(2, 5.5646e-05), (4, 1.0)]);
        let second = records(&[(5, -0.25)]);
        let chunk = |n: usize| match n {
            1 => Some(first.clone()),
            2 => Some(second.clone()),
            _ => None,
        };
        add_rain_relocation_carry(head, chunk, &mut values).unwrap();
        assert_eq!(&values[..2], &[1.0, 2.0]);
        assert_eq!(values[2], 5.5646e-05_f32);
        assert_eq!(values[3], 4.0);
        assert!(values[4].is_nan(), "an off-domain cell stays off the map");
        assert_eq!(values[5], 5.75);
        let other_grid = r#"{"schema":"gpuwm.rain-relocation-carry.v2","ny":3,"nx":3,"cells":1,"chunks":1}"#;
        assert!(add_rain_relocation_carry(other_grid, |_| Some(records(&[(2, 1.0)])), &mut values.clone()).is_err());
        assert!(add_rain_relocation_carry(head, |n| (n == 1).then(|| first.clone()), &mut values.clone()).is_err());
        let off = r#"{"schema":"gpuwm.rain-relocation-carry.v2","ny":2,"nx":3,"cells":1,"chunks":1}"#;
        assert!(add_rain_relocation_carry(off, |_| Some(records(&[(6, 1.0)])), &mut values.clone()).is_err());
    }
}
