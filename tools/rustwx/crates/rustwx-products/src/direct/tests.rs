use super::planning::{build_direct_execution_plan, partition_recipes_by_selector_availability};
use super::*;
use crate::shared_context::TitleProvenance;
use rustwx_core::{GridProjection, GridShape, LatLonGrid, SelectedField2D};

#[test]
fn chem_reference_display_conversions_are_exact_float32_multiplications() {
    for (slug, input, factor) in [("smoke_near_surface", 2.5e-8_f32, 1.0e9_f32),
                                  ("smoke_column", 4.0e-5_f32, 1.0e6_f32),
                                  ("aod_550", 0.5_f32, 1.0_f32),
                                  ("ozone_near_surface", 70.0_f32, 1.0_f32)] {
        let recipe = rustwx_models::plot_recipe(slug).unwrap();
        let (conversion, _) = super::rendering::direct_fill_unit_conversion(
            recipe, recipe.filled.selector.unwrap());
        let actual = conversion.apply(input);
        let expected = input * factor;
        let ulp = actual.to_bits().abs_diff(expected.to_bits());
        println!("ULP display-reference {slug} max={ulp}");
        assert_eq!(ulp, 0, "{slug}");
    }
}

fn sample_grid() -> LatLonGrid {
    LatLonGrid::new(
        GridShape::new(2, 2).unwrap(),
        vec![35.0, 35.0, 36.0, 36.0],
        vec![-100.0, -99.0, -100.0, -99.0],
    )
    .unwrap()
}

fn regular_geographic_grid_3x3() -> LatLonGrid {
    LatLonGrid::new(
        GridShape::new(3, 3).unwrap(),
        vec![34.0, 34.0, 34.0, 35.0, 35.0, 35.0, 36.0, 36.0, 36.0],
        vec![
            -101.0, -100.0, -99.0, -101.0, -100.0, -99.0, -101.0, -100.0, -99.0,
        ],
    )
    .unwrap()
}

fn skewed_geographic_grid_3x3() -> LatLonGrid {
    LatLonGrid::new(
        GridShape::new(3, 3).unwrap(),
        vec![34.0, 34.1, 34.2, 35.0, 35.1, 35.2, 36.0, 36.1, 36.2],
        vec![
            -101.0, -100.0, -99.0, -100.8, -99.8, -98.8, -100.6, -99.6, -98.6,
        ],
    )
    .unwrap()
}

fn sample_selected_field(
    selector: FieldSelector,
    units: &str,
    values: Vec<f32>,
) -> SelectedField2D {
    SelectedField2D::new(selector, units, sample_grid(), values).unwrap()
}

#[test]
fn barb_density_targets_thin_operational_synoptic_domains() {
    assert_eq!(
        barb_target_columns_rows((-127.0, -66.0, 23.0, 51.5)),
        (23.0, 14.0)
    );
    assert_eq!(
        barb_target_columns_rows((-170.0, -50.0, 5.0, 84.0)),
        (26.0, 13.0)
    );
    assert_eq!(
        barb_target_columns_rows((-180.0, 179.999, -90.0, 90.0)),
        (34.0, 16.0)
    );
}

#[test]
fn partition_blocks_recipe_whose_filled_selector_is_missing() {
    // Partial-success regression: direct_batch used to crash the
    // whole batch on the first missing GRIB message (GFS f000
    // missing APCP@Surface, ECMWF f000 missing RH@2m_agl). Now a
    // missing selector produces a per-recipe blocker and the rest
    // of the recipes still render.
    let rh_recipe = plot_recipe("2m_relative_humidity").expect("2m RH recipe should exist");
    let tmp_recipe = plot_recipe("2m_temperature").expect("2m temperature recipe should exist");

    let planned = vec![
        PlannedDirectRecipe {
            recipe: rh_recipe,
            plan: plot_recipe_fetch_plan(rh_recipe.slug, ModelId::Hrrr).unwrap(),
        },
        PlannedDirectRecipe {
            recipe: tmp_recipe,
            plan: plot_recipe_fetch_plan(tmp_recipe.slug, ModelId::Hrrr).unwrap(),
        },
    ];
    let mut missing = HashSet::new();
    missing.insert(
        rh_recipe
            .filled
            .selector
            .expect("2m RH recipe has a filled selector"),
    );

    let (renderable, blockers) = partition_recipes_by_selector_availability(&planned, &missing);
    assert_eq!(renderable.len(), 1);
    assert_eq!(renderable[0].recipe.slug, tmp_recipe.slug);
    assert_eq!(blockers.len(), 1);
    assert_eq!(blockers[0].recipe_slug, rh_recipe.slug);
    assert!(
        blockers[0].reason.contains("filled selector"),
        "blocker reason should mention the missing filled selector; got: {}",
        blockers[0].reason
    );
}

#[test]
fn empty_renderable_batch_returns_without_projected_map_failure() {
    let request = sample_direct_request(ModelId::Hrrr);
    let latest = LatestRun {
        model: ModelId::Hrrr,
        cycle: rustwx_core::CycleSpec::new("20260414", 23).unwrap(),
        source: SourceId::Nomads,
    };

    let rendered = render_direct_recipes(
        &request,
        &latest,
        &[],
        &HashMap::new(),
        &HashMap::new(),
        None,
    )
    .expect("empty renderable batches should not fail projected-map prep");

    assert!(rendered.is_empty());
}

#[test]
fn prepared_projected_maps_use_composite_components_as_projection_sample() {
    let request = sample_direct_request(ModelId::Hrrr);
    let recipe = plot_recipe("cloud_cover_levels").expect("cloud-cover panel recipe should exist");
    let plan = plot_recipe_fetch_plan(recipe.slug, ModelId::Hrrr)
        .expect("cloud-cover panel should have a direct fetch plan");
    let planned = vec![PlannedDirectRecipe { recipe, plan }];
    let mut extracted = HashMap::new();
    for selector in planned[0].plan.selectors() {
        extracted.insert(
            selector,
            sample_selected_field(selector, "%", vec![10.0, 20.0, 30.0, 40.0]),
        );
    }

    let latest = LatestRun {
        model: ModelId::Hrrr,
        cycle: rustwx_core::CycleSpec::new("20260414", 23).unwrap(),
        source: SourceId::Nomads,
    };
    let prepared = build_prepared_projected_maps(&request, &latest, &planned, &extracted)
        .expect("composite-only batches should prepare panel projections");
    let spec = composite_panel_spec(recipe.slug)
        .expect("cloud-cover recipe should be a composite panel");
    let sheet = composite_sheet(recipe, spec, &request, &latest, &extracted)
        .expect("the default canvas holds a cloud-cover sheet");
    assert_eq!((sheet.plan.canvas_w, sheet.plan.canvas_h), (request.output_width, request.output_height));
    let sample_selector =
        projected_sample_selector(&planned[0]).expect("composite panel should expose a selector");
    let sample_field = extracted
        .get(&sample_selector)
        .expect("sample selector should have an extracted field");

    assert!(prepared.contains_key(&projected_map_cache_key(
        sheet.plan.member.canvas_w,
        sheet.plan.member.canvas_h,
        visual_mode_cache_key(ProductVisualMode::PanelMember),
        sample_field,
    )));
}

/// A cloud levels sheet of a run with no cloud fraction says "cloud water or ice: yes/no" once, in its title, and names
/// each panel by its layer alone. THE BREAKAGE THIS PREVENTS (gpuwm-hex 0.7.8 globe, Europe view, 16 Dec 2026): every
/// panel carried the whole mark, and the middle one ran to two lines above the other two.
#[test]
fn a_yes_no_cloud_levels_sheet_says_yes_no_once_and_names_its_layers() {
    let request = sample_direct_request(ModelId::Hrrr);
    let recipe = plot_recipe("cloud_cover_levels").expect("cloud-cover panel recipe should exist");
    let plan = plot_recipe_fetch_plan(recipe.slug, ModelId::Hrrr).expect("a direct fetch plan");
    let latest = LatestRun {
        model: ModelId::Hrrr,
        cycle: rustwx_core::CycleSpec::new("20260414", 23).unwrap(),
        source: SourceId::Nomads,
    };
    let sheet_for = |units: &str| {
        let mut extracted = HashMap::new();
        for selector in plan.selectors() {
            extracted.insert(selector, sample_selected_field(selector, units, vec![0.0, 100.0, 100.0, 0.0]));
        }
        let spec = composite_panel_spec(recipe.slug).expect("a composite panel");
        composite_sheet(recipe, spec, &request, &latest, &extracted).expect("the default canvas holds the sheet")
    };
    let yes_no = sheet_for(rustwx_models::CLOUD_YES_NO_UNITS);
    assert_eq!(yes_no.labels, ["Low cloud", "Middle cloud", "High cloud"]);
    assert!(yes_no.header().title.unwrap().contains(rustwx_models::CLOUD_YES_NO_MARK), "{:?}", yes_no.header().title);
    assert!(yes_no.labels.iter().all(|label| !label.contains(rustwx_models::CLOUD_YES_NO_MARK)));
    // A run with cloud fractions keeps its sheet as it was.
    let fraction = sheet_for("%");
    assert!(!fraction.header().title.unwrap().contains(rustwx_models::CLOUD_YES_NO_MARK));
    assert!(fraction.header().title.unwrap().starts_with(recipe.title), "{:?}", fraction.header().title);
}

/// A sheet's map on a small named canvas loses the county mesh and the lake outlines it has no pixels for, which on a
/// 101 x 78 map hid the field, and keeps its states; a larger one keeps them all.
#[test]
fn a_small_map_of_a_sheet_carries_no_lines_that_would_hide_its_field() {
    use rustwx_render::LineworkRole::{County, Lake, State};
    let carries = |bounds: (f64, f64, f64, f64), size: (u32, u32)| {
        let (west, east, south, north) = bounds;
        let (mut lat, mut lon) = (Vec::new(), Vec::new());
        for j in 0..12 {
            for i in 0..12 {
                lat.push((south + (north - south) * f64::from(j) / 11.0) as f32);
                lon.push((west + (east - west) * f64::from(i) / 11.0) as f32);
            }
        }
        let aspect = projection::natural_grid_aspect(&lat, &lon, None, bounds).unwrap();
        let header = rustwx_render::chrome_plan::PlanHeaderText::compose(Some("Cloud Cover, Levels"), None, None, None, None);
        let labels = ["Low Cloud Cover", "Middle Cloud Cover", "High Cloud Cover"].map(String::from);
        let sheet =
            rustwx_render::LayoutTable::builtin().plan_sheet_on(size.0, size.1, aspect, &header, &labels).unwrap();
        let map = build_sheet_member_map(&lat, &lon, None, bounds, &sheet.member).unwrap();
        [County, Lake, State].map(|role| map.lines.iter().any(|line| line.role == role))
    };
    let (valley, conus) = ((-87.0, -78.0, 37.0, 44.0), (-125.0, -67.0, 24.0, 50.0));
    assert_eq!(carries(valley, (640, 480)), [true, true, true]);
    assert_eq!(carries(valley, (320, 240)), [false, true, true]);
    assert_eq!(carries(conus, (640, 480)), [false, true, true]);
    assert_eq!(carries(conus, (320, 240)), [false, false, true]);
}

fn sample_direct_request(model: ModelId) -> DirectBatchRequest {
    DirectBatchRequest {
        accumulation_window: None,
        model,
        date_yyyymmdd: "20260414".to_string(),
        cycle_override_utc: Some(23),
        forecast_hour: 6,
        source: rustwx_models::model_summary(model).sources[0].id,
        domain: DomainSpec::new("midwest", (-105.0, -80.0, 30.0, 50.0)),
        out_dir: PathBuf::from("C:\\temp\\rustwx-tests"),
        cache_root: PathBuf::from("C:\\temp\\rustwx-tests-cache"),
        use_cache: false,
        recipe_slugs: Vec::new(),
        product_overrides: HashMap::new(),
        contour_mode: NativeContourRenderMode::Automatic,
        native_fill_level_multiplier: 1,
        output_width: OUTPUT_WIDTH,
        output_height: OUTPUT_HEIGHT,
        png_compression: PngCompressionMode::Default,
        place_label_overlay: None,
        output_suffix: None,
        subtitle_left_override: None,
        subtitle_right_override: None,
        title_provenance: TitleProvenance::default(),
        geographic_overlays: None,
        panel_annotations: None,
    }
}

#[test]
fn snowfall_titles_name_the_resolved_window_before_the_domain() {
    let mut request = sample_direct_request(ModelId::WrfGdex);
    request.title_provenance = TitleProvenance::LocalImport { grid_label: Some("d02 750 m".into()) };
    let parse = |value: &str| chrono::NaiveDateTime::parse_from_str(value, "%Y-%m-%d_%H:%M:%S")
        .unwrap().and_utc().timestamp();
    let init = parse("2026-10-08_18:00:00");
    let end = parse("2026-10-12_18:00:00");
    let whole_hour = local_accumulation_window_from_cycle("20261008", 18, 96, Some("2026-10-11_18:00:00")).unwrap();
    assert_eq!((whole_hour.start_unix, whole_hour.end_unix), (parse("2026-10-11_18:00:00"), end));
    request.accumulation_window = Some(local_accumulation_window(init, end, Some("2026-10-11_18:00:00")).unwrap());
    for (base, expected) in [
        ("Kuchera snowfall, window total", "24 h Kuchera snowfall ending Mon 12 Oct 18Z (d02 750 m)"),
        ("10:1 snowfall, window total", "24 h 10:1 snowfall ending Mon 12 Oct 18Z (d02 750 m)"),
        ("Model snowfall, window total", "24 h Model snowfall ending Mon 12 Oct 18Z (d02 750 m)"),
    ] {
        assert_eq!(direct_title_for_planned_product(&request, "native_grid", base), expected);
    }
    request.panel_annotations = Some(serde_json::from_str(
        r#"{"title_suffix":", 24 h ending Mon 12 Oct 18Z","subtitle_center":"keep"}"#,
    ).unwrap());
    let annotations = titles::product_annotations(&request, "Kuchera snowfall, window total").unwrap();
    assert!(annotations.title_suffix.is_none(), "the legacy caption now repeats the resolved window");
    assert_eq!(annotations.subtitle_center.as_deref(), Some("keep"));
    request.panel_annotations.as_mut().unwrap().title = Some("Caller title".into());
    assert!(titles::product_annotations(&request, "Kuchera snowfall, window total").unwrap().title_suffix.is_some());
    request.panel_annotations.as_mut().unwrap().title = None;
    request.panel_annotations.as_mut().unwrap().title_suffix = Some("EXPERIMENTAL".into());
    assert_eq!(titles::product_annotations(&request, "Kuchera snowfall, window total").unwrap().title_suffix.as_deref(), Some("EXPERIMENTAL"));
    request.accumulation_window = Some(local_accumulation_window(init, end, None).unwrap());
    assert_eq!(direct_title_for_planned_product(&request, "native_grid", "Kuchera snowfall, window total"),
        "Kuchera snowfall since Thu 8 Oct 18Z (d02 750 m)");
    request.accumulation_window = Some(local_accumulation_window(init, end, Some("2026-10-11_18:00:30")).unwrap());
    assert_eq!(direct_title_for_planned_product(&request, "native_grid", "Kuchera snowfall, window total"),
        "Kuchera snowfall since Sun 11 Oct 18:00:30Z (d02 750 m)");
    assert_eq!(direct_title_for_planned_product(&request, "native_grid", "2 m temperature"),
        "2 m temperature (d02 750 m)");
}

/// A title note reaches its own recipe's title only, ahead of a caller's
/// suffix, and JSON without `title_notes` (every `--annotate` file written
/// so far) still parses.
#[test]
fn a_title_note_reaches_only_its_own_recipe() {
    let mut request = sample_direct_request(ModelId::WrfGdex);
    let mut annotations: crate::geographic_overlays::PanelAnnotations =
        serde_json::from_str(r#"{"subtitle_center":"keep"}"#).unwrap();
    assert!(annotations.title_notes.is_empty());
    annotations.title_notes.insert("composite_reflectivity".into(), "incl. parameterised convection".into());
    request.panel_annotations = Some(annotations);
    let refc = titles::recipe_annotations(&request, "composite_reflectivity", "Composite Reflectivity").unwrap();
    assert_eq!(refc.title_suffix.as_deref(), Some("incl. parameterised convection"));
    assert!(refc.title_notes.is_empty());
    assert_eq!(refc.subtitle_center.as_deref(), Some("keep"));
    let t2 = titles::recipe_annotations(&request, "2m_temperature", "2 m temperature").unwrap();
    assert_eq!(t2.title_suffix, None);
    request.panel_annotations.as_mut().unwrap().title_suffix = Some("EXPERIMENTAL".into());
    let refc = titles::recipe_annotations(&request, "composite_reflectivity", "Composite Reflectivity").unwrap();
    assert_eq!(refc.title_suffix.as_deref(), Some("incl. parameterised convection EXPERIMENTAL"));
}

#[test]
fn native_stat_product_overrides_promote_stat_to_static_titles() {
    let mut request = sample_direct_request(ModelId::Sref);
    request.product_overrides.insert(
        "ensprod/pgrb212/mean_3hrly".to_string(),
        "ensprod/pgrb212/p50_3hrly".to_string(),
    );

    assert_eq!(
        native_stat_label_for_request(&request, Some("ensprod/pgrb212/mean_3hrly")).as_deref(),
        Some("P50")
    );
    let title = direct_title_for_planned_product(
        &request,
        "ensprod/pgrb212/mean_3hrly",
        "2m Temperature + 10m Winds",
    );
    assert!(
        title.starts_with("SREF P50 2m Temperature + 10m Winds"),
        "{title}"
    );
}

#[test]
fn native_stat_title_prefix_keeps_existing_model_prefix_first() {
    assert_eq!(
        apply_native_stat_title_prefix(ModelId::Sref, "Spread", "SREF 2m Dewpoint"),
        "SREF Spread 2m Dewpoint"
    );
    assert_eq!(
        apply_native_stat_title_prefix(ModelId::Sref, "Mean", "SREF Mean 2m Dewpoint"),
        "SREF Mean 2m Dewpoint"
    );
}

#[test]
fn local_wrf_netcdf_titles_omit_gdex_dataset_token() {
    let mut request = sample_direct_request(ModelId::WrfGdex);
    request.subtitle_right_override = Some("source: local WRF NetCDF".to_string());

    let title =
        direct_title_for_planned_product(&request, "d612005-hist2d", "Composite Reflectivity / UH");

    assert!(title.starts_with("Composite Reflectivity / UH"), "{title}");
    assert!(!title.contains("d612005"), "{title}");
}

#[test]
fn locally_imported_titles_name_the_grid_and_never_a_dataset_token() {
    // The shipped local-import path: the store model identity is still
    // `wrf`, and the provenance subtitle says `source: ArWen`, not "local
    // WRF NetCDF".  Before the grid identity was plumbed, that combination
    // fell through to the GDEX fallback and stamped a dataset id this lane
    // never read onto every frame anyone screenshots.
    let mut request = sample_direct_request(ModelId::WrfGdex);
    request.subtitle_right_override = Some("source: ArWen".to_string());
    request.title_provenance = TitleProvenance::LocalImport {
        grid_label: Some("d02 750 m".to_string()),
    };

    let title = direct_title_for_planned_product(&request, "native_grid", "MSLP / 10m Winds");

    assert_eq!(title, "MSLP / 10m Winds (d02 750 m)");
    assert!(!title.contains("d612005"), "{title}");
}

#[test]
fn a_locally_imported_batch_with_no_readable_grid_stamps_nothing() {
    // A wrfout with no usable GRID_ID/DX: no parenthetical at all beats a
    // borrowed one.  This is the arm that keeps the fallback from creeping
    // back in as "well, we had to print something".
    let mut request = sample_direct_request(ModelId::WrfGdex);
    request.subtitle_right_override = Some("source: ArWen".to_string());
    request.title_provenance = TitleProvenance::LocalImport { grid_label: None };

    let title = direct_title_for_planned_product(&request, "native_grid", "MSLP / 10m Winds");

    assert_eq!(title, "MSLP / 10m Winds");
}

#[test]
fn a_fetched_batch_keeps_its_source_catalog_dataset_token() {
    // The negative control for the two above: nothing about this change may
    // strip the dataset token from frames that really did come from the
    // catalog, because for those it is the only thing naming the archive.
    let request = sample_direct_request(ModelId::WrfGdex);

    let title = direct_title_for_planned_product(&request, "d612005-hist2d", "Composite Reflectivity / UH");

    assert_eq!(title, "Composite Reflectivity / UH (d612005)");
}

#[test]
fn global_scale_domain_detection_handles_dateline_bounds() {
    assert!(is_global_scale_domain((-180.0, 179.999, -90.0, 90.0)));
    assert!(!is_global_scale_domain((-125.0, -66.0, 24.0, 50.0)));
}

#[test]
fn full_world_geographic_bounds_include_all_longitudes() {
    let bounds = (-180.0, 180.0, -90.0, 90.0);

    assert!(point_in_geographic_bounds(-179.5, 0.0, bounds));
    assert!(point_in_geographic_bounds(-90.0, 0.0, bounds));
    assert!(point_in_geographic_bounds(0.0, 0.0, bounds));
    assert!(point_in_geographic_bounds(90.0, 0.0, bounds));
    assert!(point_in_geographic_bounds(179.5, 0.0, bounds));
}

fn periodic_global_grid() -> rustwx_core::LatLonGrid {
    let nx = 36usize;
    let ny = 3usize;
    let mut lat = Vec::with_capacity(nx * ny);
    let mut lon = Vec::with_capacity(nx * ny);
    for row_lat in [-10.0_f32, 0.0, 10.0] {
        for x in 0..nx {
            lat.push(row_lat);
            lon.push((x as f32) * 10.0);
        }
    }
    rustwx_core::LatLonGrid::new(rustwx_core::GridShape::new(nx, ny).unwrap(), lat, lon).unwrap()
}

#[test]
fn periodic_global_crop_wraps_regional_domains_across_greenwich() {
    let grid = periodic_global_grid();

    let crop = crop_for_direct_grid(&grid, (-12.0, 12.0, -2.0, 2.0), 1, true)
        .unwrap()
        .expect("regional Greenwich crop should trim the periodic axis");

    assert_eq!(
        crop,
        DirectGridCrop::Wrapped {
            x_start: 34,
            x_end: 3,
            y_start: 0,
            y_end: 3,
        }
    );

    let cropped = crop_latlon_grid_for_direct(&grid, crop).unwrap();
    assert_eq!(cropped.shape.nx, 5);
    assert_eq!(cropped.shape.ny, 3);
    assert_eq!(&cropped.lon_deg[0..5], &[340.0, 350.0, 0.0, 10.0, 20.0]);
}

#[test]
fn periodic_global_direct_crop_normalizes_longitudes_near_domain_center() {
    let grid = periodic_global_grid();
    let values = (0..grid.shape.nx * grid.shape.ny)
        .map(|value| value as f32)
        .collect::<Vec<_>>();
    let field = SelectedField2D::new(
        FieldSelector::isobaric(CanonicalField::GeopotentialHeight, 300),
        "m",
        grid,
        values,
    )
    .unwrap();

    let cropped =
        crop_selected_field_for_domain(&field, (-12.0, 12.0, -2.0, 2.0), 1, true).unwrap();

    assert_eq!(cropped.grid.shape.nx, 5);
    assert_eq!(cropped.grid.shape.ny, 3);
    assert_eq!(
        &cropped.grid.lon_deg[0..5],
        &[-20.0, -10.0, 0.0, 10.0, 20.0]
    );
}

#[test]
fn streamline_auto_mode_disables_regular_latlon_grids() {
    assert!(!streamlines_enabled_for_grid(
        StreamlineSetting::Auto,
        &periodic_global_grid()
    ));
    assert!(streamlines_enabled_for_grid(
        StreamlineSetting::Enabled,
        &periodic_global_grid()
    ));
}

/// The front door outranks the environment, and saying nothing changes
/// nothing.
///
/// The concrete breakage: streamlines had no command-line spelling at all,
/// so a user could ask for a wind product and had no visible switch for
/// which wind layer to draw. Once a flag exists it has to WIN — a
/// `--streamlines` overruled by a stale `RUSTWX_WIND_STREAMLINES=0` in a
/// shell profile would be a flag that lies, with nothing on screen saying
/// why.
#[test]
fn a_command_line_streamline_request_outranks_the_environment() {
    // The setting is process-wide; this is the only test that moves it.
    static GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _held = GUARD.lock().unwrap_or_else(|poisoned| poisoned.into_inner());

    crate::shared_context::set_wind_streamline_request(None);
    let unasked = static_streamline_setting();

    crate::shared_context::set_wind_streamline_request(Some(true));
    assert_eq!(static_streamline_setting(), StreamlineSetting::Enabled);
    assert!(streamlines_enabled_for_grid(
        static_streamline_setting(),
        &periodic_global_grid()
    ));

    crate::shared_context::set_wind_streamline_request(Some(false));
    assert_eq!(static_streamline_setting(), StreamlineSetting::Disabled);
    assert!(!streamlines_enabled_for_grid(
        static_streamline_setting(),
        &periodic_global_grid()
    ));

    crate::shared_context::set_wind_streamline_request(None);
    assert_eq!(
        static_streamline_setting(),
        unasked,
        "clearing the request must hand the choice back untouched"
    );
}

#[test]
fn inverse_raster_latlon_maps_clip_regional_bounds() {
    let bounds = (110.0, 180.0, -50.0, 0.0);
    let grid = regular_geographic_grid_3x3();
    let inverse =
        inverse_raster_projection_for_grid(Some(&GridProjection::Geographic), bounds, &grid)
            .expect("regional regular lat/lon maps should use inverse raster");

    assert!(inverse.clip_bounds.is_some());
    assert_eq!(
        inverse.reference_longitude_deg,
        Some(center_longitude_for_bounds(bounds))
    );
}

#[test]
fn inverse_raster_requires_rectilinear_geographic_mesh() {
    let bounds = (-127.0, -66.0, 23.0, 51.5);
    let grid = skewed_geographic_grid_3x3();

    let inverse =
        inverse_raster_projection_for_grid(Some(&GridProjection::Geographic), bounds, &grid);

    assert!(
        inverse.is_none(),
        "rotated or curvilinear grids tagged geographic must not use regular-axis inverse raster"
    );
}

#[test]
fn inverse_raster_does_not_geo_clip_projected_conus_frames() {
    let clip = inverse_raster_clip_bounds(
        (-127.0, -66.0, 23.0, 51.5),
        &rustwx_render::ProjectionSpec::LambertConformal {
            standard_parallel_1_deg: PIVOTAL_CONUS_STANDARD_PARALLEL_1_DEG,
            standard_parallel_2_deg: PIVOTAL_CONUS_STANDARD_PARALLEL_2_DEG,
            central_meridian_deg: PIVOTAL_CONUS_CENTRAL_MERIDIAN_DEG,
        },
    );

    assert!(clip.is_none());
}

#[test]
fn broad_native_projected_grids_use_full_domain_frame_by_default() {
    let lambert = GridProjection::LambertConformal {
        standard_parallel_1_deg: 33.0,
        standard_parallel_2_deg: 45.0,
        central_meridian_deg: -96.0,
    };
    let conus_bounds = (-127.0, -66.0, 23.0, 51.5);
    let local_bounds = (-124.0, -122.0, 44.5, 46.0);

    assert!(full_domain_projected_frame_default(
        Some(&lambert),
        conus_bounds
    ));
    assert!(!full_domain_projected_frame_default(
        Some(&lambert),
        local_bounds
    ));
    assert!(!full_domain_projected_frame_default(
        Some(&GridProjection::Geographic),
        conus_bounds,
    ));
    assert!(!full_domain_projected_frame_default(None, conus_bounds));
}

#[test]
fn requested_projected_map_builder_bypasses_native_full_domain_default() {
    let lambert = GridProjection::LambertConformal {
        standard_parallel_1_deg: 33.0,
        standard_parallel_2_deg: 45.0,
        central_meridian_deg: -96.0,
    };
    let conus_bounds = (-127.0, -66.0, 23.0, 51.5);
    assert!(full_domain_projected_frame_default(
        Some(&lambert),
        conus_bounds
    ));

    let grid = sample_grid();
    let full_domain = build_projected_map_with_projection(
        &grid.lat_deg,
        &grid.lon_deg,
        Some(&lambert),
        conus_bounds,
        16.0 / 9.0,
    )
    .expect("full-domain projected map should build");
    let requested_domain = build_requested_projected_map_with_projection(
        &grid.lat_deg,
        &grid.lon_deg,
        Some(&lambert),
        conus_bounds,
        16.0 / 9.0,
    )
    .expect("requested-domain projected map should build");

    let full_width = full_domain.extent.x_max - full_domain.extent.x_min;
    let requested_width = requested_domain.extent.x_max - requested_domain.extent.x_min;
    assert!(
        requested_width > full_width * 10.0,
        "requested frame should follow map bounds, not the tiny native mesh extent"
    );
}

#[test]
fn pivotal_lambert_variant_uses_fixed_conus_projection_for_geographic_grids() {
    let bounds = (-127.0, -66.0, 23.0, 51.5);
    let projection = presentation_projection_for_bounds(
        Some(&GridProjection::Geographic),
        bounds,
        ProjectionPresentationVariant::PivotalLambert,
    )
    .expect("CONUS geographic grids should get a presentation projection");

    assert_eq!(
        projection,
        rustwx_render::ProjectionSpec::LambertConformal {
            standard_parallel_1_deg: PIVOTAL_CONUS_STANDARD_PARALLEL_1_DEG,
            standard_parallel_2_deg: PIVOTAL_CONUS_STANDARD_PARALLEL_2_DEG,
            central_meridian_deg: PIVOTAL_CONUS_CENTRAL_MERIDIAN_DEG,
        }
    );
    assert_eq!(
        reference_latitude_for_projection_variant(
            ProjectionPresentationVariant::PivotalLambert,
            Some(&GridProjection::Geographic),
            bounds,
        ),
        Some(PIVOTAL_CONUS_REFERENCE_LATITUDE_DEG)
    );
}

#[test]
fn pivotal_lambert_variant_keeps_global_geographic_grids_on_robinson() {
    let bounds = (-180.0, 179.999, -90.0, 90.0);
    let projection = presentation_projection_for_bounds(
        Some(&GridProjection::Geographic),
        bounds,
        ProjectionPresentationVariant::PivotalLambert,
    )
    .expect("global geographic grids should get a presentation projection");

    assert!(matches!(
        projection,
        rustwx_render::ProjectionSpec::Robinson {
            central_meridian_deg
        } if central_meridian_deg == 0.0
    ));
    assert_eq!(
        reference_latitude_for_projection_variant(
            ProjectionPresentationVariant::PivotalLambert,
            Some(&GridProjection::Geographic),
            bounds,
        ),
        None
    );
}

/// One batch, two panels, two DIFFERENT projections -- the measured
/// finding behind the georeference feature.  A regional CONUS panel is
/// drawn in a presentation Lambert and a global panel in Robinson, so any
/// consumer that assumes one transform per batch is wrong on arrival.
/// Pinned here so a future single-transform assumption fails loudly, and
/// pinned through `panel_resolved_projection` -- the function that
/// PUBLISHES the transform -- rather than through the projection ladder
/// alone, so the published answer itself carries the difference.  The
/// Lambert's resolved reference latitude is asserted too: it exists only
/// on the RESOLVED projection, which is why publishing the spec alone
/// under-determined the map.
#[test]
fn one_batch_publishes_different_projections_for_regional_and_global_panels() {
    let conus_grid = regular_geographic_grid_3x3();
    let regional = panel_resolved_projection(
        &conus_grid.lat_deg,
        &conus_grid.lon_deg,
        None,
        (-127.0, -66.0, 23.0, 51.5),
        16.0 / 9.0,
    )
    .expect("a CONUS panel must resolve a projection");

    let global_grid = LatLonGrid::new(
        GridShape::new(3, 3).unwrap(),
        vec![-80.0, -80.0, -80.0, 0.0, 0.0, 0.0, 80.0, 80.0, 80.0],
        vec![
            -170.0, 0.0, 170.0, -170.0, 0.0, 170.0, -170.0, 0.0, 170.0,
        ],
    )
    .unwrap();
    let global = panel_resolved_projection(
        &global_grid.lat_deg,
        &global_grid.lon_deg,
        None,
        (-180.0, 180.0, -90.0, 90.0),
        16.0 / 9.0,
    )
    .expect("a global panel must resolve a projection");

    match regional {
        rustwx_render::ResolvedProjection::LambertConformal {
            reference_latitude_deg,
            ..
        } => assert_eq!(
            reference_latitude_deg, PIVOTAL_CONUS_REFERENCE_LATITUDE_DEG,
            "the resolved Lambert must carry the derived reference latitude \
             the spec alone does not have"
        ),
        other => panic!("a CONUS panel must present in Lambert, got {other:?}"),
    }
    assert!(
        matches!(
            global,
            rustwx_render::ResolvedProjection::Robinson { .. }
        ),
        "a global panel must present in Robinson, got {global:?}"
    );
    assert_ne!(
        regional, global,
        "two panels of one batch must be free to publish different projections"
    );
}

#[test]
fn albers_variant_uses_conus_equal_area_regionally_and_robinson_globally() {
    let conus_bounds = (-127.0, -66.0, 23.0, 51.5);
    let conus_projection = presentation_projection_for_bounds(
        Some(&GridProjection::Geographic),
        conus_bounds,
        ProjectionPresentationVariant::AlbersEqualArea,
    )
    .expect("CONUS geographic grids should get a presentation projection");

    assert_eq!(
        conus_projection,
        rustwx_render::ProjectionSpec::AlbersEqualArea {
            standard_parallel_1_deg: 29.5,
            standard_parallel_2_deg: 45.5,
            central_meridian_deg: -96.0,
            latitude_of_origin_deg: 23.0,
        }
    );

    let global_projection = presentation_projection_for_bounds(
        Some(&GridProjection::Geographic),
        (-180.0, 179.999, -90.0, 90.0),
        ProjectionPresentationVariant::AlbersEqualArea,
    )
    .expect("global geographic grids should get a presentation projection");

    assert!(matches!(
        global_projection,
        rustwx_render::ProjectionSpec::Robinson {
            central_meridian_deg
        } if central_meridian_deg == 0.0
    ));
}

#[test]
fn mercator_variant_uses_mercator_regionally_and_robinson_globally() {
    let conus_bounds = (-127.0, -66.0, 23.0, 51.5);
    let conus_projection = presentation_projection_for_bounds(
        Some(&GridProjection::Geographic),
        conus_bounds,
        ProjectionPresentationVariant::Mercator,
    )
    .expect("CONUS geographic grids should get a presentation projection");

    assert!(matches!(
        conus_projection,
        rustwx_render::ProjectionSpec::Mercator { .. }
    ));

    let global_projection = presentation_projection_for_bounds(
        Some(&GridProjection::Geographic),
        (-180.0, 179.999, -90.0, 90.0),
        ProjectionPresentationVariant::Mercator,
    )
    .expect("global geographic grids should get a presentation projection");

    assert!(matches!(
        global_projection,
        rustwx_render::ProjectionSpec::Robinson {
            central_meridian_deg
        } if central_meridian_deg == 0.0
    ));
}

#[test]
fn rectangular_variant_uses_geographic_regionally_and_robinson_globally() {
    let europe_bounds = (-25.0, 45.0, 34.0, 72.0);
    let europe_projection = presentation_projection_for_bounds(
        Some(&GridProjection::Geographic),
        europe_bounds,
        ProjectionPresentationVariant::RectangularGeographic,
    )
    .expect("regional geographic grids should get a presentation projection");
    assert_eq!(europe_projection, rustwx_render::ProjectionSpec::Geographic);

    let global_projection = presentation_projection_for_bounds(
        Some(&GridProjection::Geographic),
        (-180.0, 179.999, -90.0, 90.0),
        ProjectionPresentationVariant::RectangularGeographic,
    )
    .expect("global geographic grids should get a presentation projection");
    assert!(matches!(
        global_projection,
        rustwx_render::ProjectionSpec::Robinson {
            central_meridian_deg
        } if central_meridian_deg == 0.0
    ));
}

#[test]
fn adaptive_geographic_regions_use_presentation_projections() {
    assert!(matches!(
        presentation_projection_for_bounds(
            Some(&GridProjection::Geographic),
            (-180.0, 179.999, -90.0, 90.0),
            ProjectionPresentationVariant::Adaptive,
        )
        .unwrap(),
        rustwx_render::ProjectionSpec::Robinson { .. }
    ));

    let conus_projection = presentation_projection_for_bounds(
        Some(&GridProjection::Geographic),
        (-127.0, -66.0, 23.0, 51.5),
        ProjectionPresentationVariant::Adaptive,
    )
    .unwrap();
    assert!(matches!(
        conus_projection,
        rustwx_render::ProjectionSpec::LambertConformal { .. }
    ));

    let europe_projection = presentation_projection_for_bounds(
        Some(&GridProjection::Geographic),
        (-25.0, 45.0, 34.0, 72.0),
        ProjectionPresentationVariant::Adaptive,
    )
    .unwrap();
    assert!(matches!(
        europe_projection,
        rustwx_render::ProjectionSpec::LambertConformal { .. }
    ));

    let north_america_projection = presentation_projection_for_bounds(
        Some(&GridProjection::Geographic),
        (-170.0, -50.0, 5.0, 84.0),
        ProjectionPresentationVariant::Adaptive,
    )
    .unwrap();
    assert_eq!(
        north_america_projection,
        rustwx_render::ProjectionSpec::LambertConformal {
            standard_parallel_1_deg: 25.0,
            standard_parallel_2_deg: 60.0,
            central_meridian_deg: -100.0,
        }
    );

    assert!(matches!(
        presentation_projection_for_bounds(
            Some(&GridProjection::Geographic),
            (-180.0, 179.999, -90.0, -60.0),
            ProjectionPresentationVariant::Adaptive,
        )
        .unwrap(),
        rustwx_render::ProjectionSpec::PolarStereographic { .. }
    ));
}

/// A western domain is drawn in its own grid projection like every other
/// domain.  The north-up Mercator it used to get by default, chosen by a
/// hard-coded western lat/lon box, drew the Lambert grid as a slanted
/// quadrilateral with blank corner wedges; it is now only an explicit
/// `RUSTWX_STRAIGHT_WEST_PROJECTION` opt-in.
#[test]
fn adaptive_native_lambert_keeps_western_coast_domains_on_the_grid_projection() {
    let native = GridProjection::LambertConformal {
        standard_parallel_1_deg: 38.5,
        standard_parallel_2_deg: 38.5,
        central_meridian_deg: -97.5,
    };
    for bounds in [(-124.9, -113.8, 31.9, 42.5), (-126.5, -108.0, 30.0, 50.5)] {
        let projection = presentation_projection_for_bounds(
            Some(&native),
            bounds,
            ProjectionPresentationVariant::Adaptive,
        )
        .unwrap();
        assert!(
            matches!(projection, rustwx_render::ProjectionSpec::LambertConformal { .. }),
            "{bounds:?}: {projection:?}"
        );
    }
}

#[test]
fn adaptive_native_lambert_keeps_rockies_on_native_projection() {
    let native = GridProjection::LambertConformal {
        standard_parallel_1_deg: 38.5,
        standard_parallel_2_deg: 38.5,
        central_meridian_deg: -97.5,
    };

    let projection = presentation_projection_for_bounds(
        Some(&native),
        (-112.0, -96.0, 37.0, 49.5),
        ProjectionPresentationVariant::Adaptive,
    )
    .unwrap();
    assert_eq!(projection, native.into());
}

#[test]
fn explicit_rectangular_variant_overrides_native_lambert() {
    let native = GridProjection::LambertConformal {
        standard_parallel_1_deg: 38.5,
        standard_parallel_2_deg: 38.5,
        central_meridian_deg: -97.5,
    };

    let projection = presentation_projection_for_bounds(
        Some(&native),
        (-124.9, -113.8, 31.9, 42.5),
        ProjectionPresentationVariant::RectangularGeographic,
    )
    .unwrap();
    assert_eq!(projection, rustwx_render::ProjectionSpec::Geographic);
}

#[test]
fn rectangular_variant_expands_tall_bounds_to_target_aspect() {
    let bounds = (110.0, 180.0, -50.0, 0.0);
    let expanded = presentation_frame_bounds_for_grid(
        Some(&GridProjection::Geographic),
        bounds,
        ProjectionPresentationVariant::RectangularGeographic,
        16.0 / 9.0,
    );

    assert!((expanded.3 - expanded.2 - 50.0).abs() < 1.0e-6);
    assert!(
        longitude_bounds_span_deg(expanded) > longitude_bounds_span_deg(bounds),
        "expanded bounds should widen the crop for a 16:9 rectangular map"
    );
}

/// Test-only equivalent of the legacy `build_direct_fetch_request`
/// helper. Tests still want to assert that direct's fetch identity
/// stays consistent across HRRR's nat→sfc routing and product
/// overrides; the production path now builds requests inside the
/// loader, but the same routing logic lives in the planner so this
/// thin shim stays accurate.
fn build_direct_fetch_request(
    request: &DirectBatchRequest,
    latest: &LatestRun,
    forecast_hour: u16,
    group: &FetchGroup,
) -> Result<rustwx_io::FetchRequest, rustwx_core::RustwxError> {
    Ok(rustwx_io::FetchRequest {
        request: rustwx_core::ModelRunRequest::new(
            request.model,
            latest.cycle.clone(),
            forecast_hour,
            group.product.as_str(),
        )?,
        source_override: Some(latest.source),
        variable_patterns: if should_attach_direct_idx_patterns(latest.source) {
            group.variable_patterns.clone()
        } else {
            Vec::new()
        },
    })
}

#[test]
fn planning_hrrr_direct_batch_dedupes_recipe_aliases() {
    let planned = plan_direct_recipes(
        ModelId::Hrrr,
        &[
            "500mb_temperature_height_winds".to_string(),
            "500mb temperature height winds".to_string(),
        ],
    )
    .unwrap();
    assert_eq!(planned.len(), 1);
    assert_eq!(planned[0].recipe.slug, "500mb_temperature_height_winds");
    assert_eq!(planned[0].plan.product, "prs");
}

#[test]
fn grouping_preserves_logical_family_aliases_when_nat_reroutes_to_sfc() {
    let planned = plan_direct_recipes(
        ModelId::Hrrr,
        &[
            "composite_reflectivity".to_string(),
            "2m_temperature_10m_winds".to_string(),
        ],
    )
    .unwrap();
    let request = sample_direct_request(ModelId::Hrrr);
    let groups = group_direct_fetches(&request, &planned);
    // Both recipes share the canonical sfc fetch, but the logical
    // planning recorded "nat" for composite_reflectivity; the alias
    // set must retain both "nat" and "sfc" for provenance.
    let sfc_group = groups
        .iter()
        .find(|group| group.product == "sfc")
        .expect("expected a canonical sfc fetch group");
    assert!(sfc_group.planned_family_aliases.contains("nat"));
    assert!(sfc_group.planned_family_aliases.contains("sfc"));
}

#[test]
fn grouping_keeps_shared_prs_selector_union_under_structured_fetches() {
    let planned = plan_direct_recipes(
        ModelId::Hrrr,
        &[
            "500mb_temperature_height_winds".to_string(),
            "700mb_temperature_height_winds".to_string(),
        ],
    )
    .unwrap();
    let request = sample_direct_request(ModelId::Hrrr);
    let groups = group_direct_fetches(&request, &planned);
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].product, "prs");
    assert_eq!(
        groups[0].fetch_mode,
        PlotRecipeFetchMode::WholeFileStructuredExtract
    );
    assert!(
        groups[0]
            .selectors
            .contains(&FieldSelector::isobaric(CanonicalField::Temperature, 500))
    );
    assert!(
        groups[0]
            .selectors
            .contains(&FieldSelector::isobaric(CanonicalField::Temperature, 700))
    );
    assert!(
        groups[0]
            .variable_patterns
            .iter()
            .any(|pattern| pattern.contains("500 mb"))
    );
    assert!(
        groups[0]
            .variable_patterns
            .iter()
            .any(|pattern| pattern.contains("700 mb"))
    );
}

#[test]
fn direct_fetch_request_strips_nomads_subset_patterns() {
    let request = sample_direct_request(ModelId::Hrrr);
    let latest = LatestRun {
        model: ModelId::Hrrr,
        cycle: rustwx_core::CycleSpec::new("20260414", 23).unwrap(),
        source: SourceId::Nomads,
    };
    let group = FetchGroup {
        product: "prs".to_string(),
        fetch_mode: PlotRecipeFetchMode::WholeFileStructuredExtract,
        variable_patterns: vec!["TMP:500 mb".to_string()],
        selectors: vec![FieldSelector::isobaric(CanonicalField::Temperature, 500)],
        planned_family_aliases: std::collections::BTreeSet::from(["prs".to_string()]),
    };
    let fetch = build_direct_fetch_request(&request, &latest, 6, &group).unwrap();
    assert_eq!(fetch.request.product, "prs");
    assert_eq!(fetch.source_override, Some(SourceId::Nomads));
    assert!(fetch.variable_patterns.is_empty());
}

#[test]
fn native_fetches_share_surface_family_file() {
    let request = sample_direct_request(ModelId::Hrrr);
    let latest = LatestRun {
        model: ModelId::Hrrr,
        cycle: rustwx_core::CycleSpec::new("20260414", 23).unwrap(),
        source: SourceId::Aws,
    };
    let group = FetchGroup {
        product: canonical_fetch_product(&request, "nat"),
        fetch_mode: PlotRecipeFetchMode::WholeFileStructuredExtract,
        variable_patterns: Vec::new(),
        selectors: vec![FieldSelector::entire_atmosphere(
            CanonicalField::CompositeReflectivity,
        )],
        planned_family_aliases: std::collections::BTreeSet::from(["nat".to_string()]),
    };
    let fetch = build_direct_fetch_request(&request, &latest, 6, &group).unwrap();
    assert_eq!(fetch.request.product, "sfc");
}

#[test]
fn smoke_fetches_stay_on_hrrr_wrfnat_family() {
    let planned = plan_direct_recipes(
        ModelId::Hrrr,
        &[
            "smoke_pm25_native".to_string(),
            "2m_temperature_10m_winds".to_string(),
        ],
    )
    .unwrap();
    let request = sample_direct_request(ModelId::Hrrr);
    let groups = group_direct_fetches(&request, &planned);

    assert!(groups.iter().any(|group| group.product == "nat"));
    assert!(groups.iter().any(|group| group.product == "sfc"));

    let smoke_group = groups
        .iter()
        .find(|group| {
            group.selectors.contains(&FieldSelector::height_agl(
                CanonicalField::SmokeMassDensity,
                8,
            ))
        })
        .expect("expected a dedicated smoke wrfnat group");
    assert_eq!(smoke_group.product, "nat");
    assert_eq!(
        smoke_group.planned_family_aliases,
        std::collections::BTreeSet::from(["nat".to_string()])
    );
}

#[test]
fn direct_fetch_timing_keeps_planned_vs_actual_family_truth() {
    let request = sample_direct_request(ModelId::Hrrr);
    let latest = LatestRun {
        model: ModelId::Hrrr,
        cycle: rustwx_core::CycleSpec::new("20260414", 23).unwrap(),
        source: SourceId::Nomads,
    };
    let planned_product = "nat";
    let group = FetchGroup {
        product: canonical_fetch_product(&request, planned_product),
        fetch_mode: PlotRecipeFetchMode::WholeFileStructuredExtract,
        variable_patterns: Vec::new(),
        selectors: vec![FieldSelector::entire_atmosphere(
            CanonicalField::CompositeReflectivity,
        )],
        planned_family_aliases: std::collections::BTreeSet::from([planned_product.to_string()]),
    };
    let fetch = build_direct_fetch_request(&request, &latest, 6, &group).unwrap();
    let runtime = HrrrDirectFetchRuntimeInfo {
        fetch_key: crate::publication::fetch_key(planned_product, &fetch.request),
        planned_product: planned_product.into(),
        fetched_product: fetch.request.product.clone(),
        planned_family_aliases: vec![planned_product.into()],
        requested_source: fetch.source_override.unwrap(),
        resolved_source: SourceId::Nomads,
        resolved_url: "https://example.test/hrrr.t23z.wrfsfcf06.grib2".into(),
    };
    assert_eq!(runtime.planned_product, "nat");
    assert_eq!(runtime.fetched_product, "sfc");
    assert_eq!(runtime.planned_family_aliases, vec!["nat".to_string()]);
    assert_eq!(runtime.resolved_source, SourceId::Nomads);
    assert!(runtime.resolved_url.contains("wrfsfc"));
}

#[test]
fn nomads_hrrr_direct_fetch_requests_use_full_grib_files() {
    let request = sample_direct_request(ModelId::Hrrr);
    let latest = LatestRun {
        model: ModelId::Hrrr,
        cycle: rustwx_core::CycleSpec::new("20260414", 23).unwrap(),
        source: SourceId::Nomads,
    };
    let planned = plan_direct_recipes(
        ModelId::Hrrr,
        &[
            "500mb_temperature_height_winds".to_string(),
            "2m_temperature_10m_winds".to_string(),
            "composite_reflectivity".to_string(),
        ],
    )
    .unwrap();
    let groups = group_direct_fetches(&request, &planned);
    assert_eq!(groups.len(), 2);

    for group in &groups {
        let fetch = build_direct_fetch_request(&request, &latest, 6, group).unwrap();
        assert_eq!(
            group.fetch_mode,
            PlotRecipeFetchMode::WholeFileStructuredExtract
        );
        assert!(
            fetch.variable_patterns.is_empty(),
            "NOMADS production direct fetches should not carry .idx subset patterns"
        );
    }
}

#[test]
fn aws_hrrr_direct_fetch_requests_keep_idx_patterns_for_fallback() {
    let request = sample_direct_request(ModelId::Hrrr);
    let latest = LatestRun {
        model: ModelId::Hrrr,
        cycle: rustwx_core::CycleSpec::new("20260414", 23).unwrap(),
        source: SourceId::Aws,
    };
    let planned = plan_direct_recipes(
        ModelId::Hrrr,
        &[
            "500mb_temperature_height_winds".to_string(),
            "2m_temperature_10m_winds".to_string(),
        ],
    )
    .unwrap();
    let groups = group_direct_fetches(&request, &planned);
    let prs_group = groups
        .iter()
        .find(|group| group.product == "prs")
        .expect("expected a pressure fetch group");
    assert!(!prs_group.variable_patterns.is_empty());

    let fetch = build_direct_fetch_request(&request, &latest, 6, prs_group).unwrap();
    assert_eq!(fetch.source_override, Some(SourceId::Aws));
    assert_eq!(fetch.variable_patterns, prs_group.variable_patterns);
}

#[test]
fn direct_execution_plan_strips_group_subset_patterns_for_nomads() {
    let planned = plan_direct_recipes(
        ModelId::Hrrr,
        &[
            "500mb_temperature_height_winds".to_string(),
            "700mb_temperature_height_winds".to_string(),
        ],
    )
    .unwrap();
    let request = sample_direct_request(ModelId::Hrrr);
    let groups = group_direct_fetches(&request, &planned);
    let latest = LatestRun {
        model: ModelId::Hrrr,
        cycle: rustwx_core::CycleSpec::new("20260414", 23).unwrap(),
        source: SourceId::Nomads,
    };
    let plan = build_direct_execution_plan(&latest, 6, &groups);
    let prs_bundle = plan
        .bundles
        .iter()
        .find(|bundle| bundle.id.native_product == "prs")
        .expect("expected a planned HRRR pressure bundle");
    let patterns = prs_bundle
        .aliases
        .iter()
        .flat_map(|alias| alias.variable_patterns.iter())
        .collect::<Vec<_>>();
    assert!(
        patterns.is_empty(),
        "NOMADS production execution should use full GRIB files without .idx subset patterns"
    );
}

#[test]
fn direct_execution_plan_keeps_group_subset_patterns_for_aws_fallback() {
    let planned = plan_direct_recipes(
        ModelId::Hrrr,
        &[
            "500mb_temperature_height_winds".to_string(),
            "700mb_temperature_height_winds".to_string(),
        ],
    )
    .unwrap();
    let request = sample_direct_request(ModelId::Hrrr);
    let groups = group_direct_fetches(&request, &planned);
    let latest = LatestRun {
        model: ModelId::Hrrr,
        cycle: rustwx_core::CycleSpec::new("20260414", 23).unwrap(),
        source: SourceId::Aws,
    };
    let plan = build_direct_execution_plan(&latest, 6, &groups);
    let prs_bundle = plan
        .bundles
        .iter()
        .find(|bundle| bundle.id.native_product == "prs")
        .expect("expected a planned HRRR pressure bundle");
    let patterns = prs_bundle
        .aliases
        .iter()
        .flat_map(|alias| alias.variable_patterns.iter())
        .collect::<Vec<_>>();
    assert!(patterns.iter().any(|pattern| pattern.contains("500 mb")));
    assert!(patterns.iter().any(|pattern| pattern.contains("700 mb")));
}

#[test]
fn grouping_splits_prs_and_nat_recipes() {
    let planned = plan_direct_recipes(
        ModelId::Hrrr,
        &[
            "500mb_temperature_height_winds".to_string(),
            "composite_reflectivity".to_string(),
        ],
    )
    .unwrap();
    let request = sample_direct_request(ModelId::Hrrr);
    let groups = group_direct_fetches(&request, &planned);
    assert_eq!(groups.len(), 2);
    assert!(groups.iter().any(|group| group.product == "prs"));
    assert!(groups.iter().any(|group| group.product == "sfc"));
}

#[test]
fn planning_supports_hrrr_direct_composite_layout_recipes() {
    let planned = plan_direct_recipes(
        ModelId::Hrrr,
        &[
            "cloud_cover_levels".to_string(),
            "precipitation_type".to_string(),
        ],
    )
    .unwrap();
    assert_eq!(planned.len(), 2);

    let request = sample_direct_request(ModelId::Hrrr);
    let groups = group_direct_fetches(&request, &planned);
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].product, "sfc");
    assert!(
        groups[0]
            .selectors
            .contains(&FieldSelector::entire_atmosphere(
                CanonicalField::LowCloudCover
            ))
    );
    assert!(
        groups[0]
            .selectors
            .contains(&FieldSelector::surface(CanonicalField::CategoricalSnow))
    );
}

#[test]
fn nbm_pop_direct_recipe_groups_to_core_surface_product() {
    let planned =
        plan_direct_recipes(ModelId::Nbm, &["probability_of_precipitation".to_string()]).unwrap();
    let request = sample_direct_request(ModelId::Nbm);
    let groups = group_direct_fetches(&request, &planned);
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].product, "core/co");
    assert!(groups[0].selectors.contains(&FieldSelector::surface(
        CanonicalField::ProbabilityOfPrecipitation
    )));
}

#[test]
fn nbm_qmd_direct_recipes_are_explicit_only_for_all_supported() {
    let supported = supported_direct_recipe_slugs(ModelId::Nbm);
    assert!(!supported.iter().any(|slug| slug.starts_with("nbm_qmd_")));
    let sref_supported = supported_direct_recipe_slugs(ModelId::Sref);
    assert!(
        !sref_supported
            .iter()
            .any(|slug| slug.starts_with("sref_prob_"))
    );
    let gefs_supported = supported_direct_recipe_slugs(ModelId::Gefs);
    assert!(
        !gefs_supported
            .iter()
            .any(|slug| slug.starts_with("gefs_avg_") || slug.starts_with("gefs_spr_"))
    );
    let aigefs_supported = supported_direct_recipe_slugs(ModelId::Aigefs);
    assert!(
        !aigefs_supported
            .iter()
            .any(|slug| slug.starts_with("aigefs_spr_"))
    );
    let hgefs_supported = supported_direct_recipe_slugs(ModelId::Hgefs);
    assert!(
        !hgefs_supported
            .iter()
            .any(|slug| slug.starts_with("hgefs_spr_"))
    );
    let href_supported = supported_direct_recipe_slugs(ModelId::Href);
    assert!(!href_supported.iter().any(|slug| {
        slug.starts_with("href_sprd_")
            || slug.starts_with("href_prob_")
            || slug.starts_with("href_mean_")
    }));
    let refs_supported = supported_direct_recipe_slugs(ModelId::Refs);
    assert!(
        !refs_supported
            .iter()
            .any(|slug| { slug.starts_with("refs_sprd_") || slug.starts_with("refs_prob_") })
    );

    let planned =
        plan_direct_recipes(ModelId::Nbm, &["nbm_qmd_2m_temperature_p50".to_string()]).unwrap();
    assert_eq!(planned[0].plan.product, "qmd/co");

    let sref_planned = plan_direct_recipes(
        ModelId::Sref,
        &["sref_prob_2m_temperature_below_273k".to_string()],
    )
    .unwrap();
    assert_eq!(sref_planned[0].plan.product, "ensprod/pgrb212/prob_3hrly");

    let gefs_planned = plan_direct_recipes(
        ModelId::Gefs,
        &["gefs_spr_2m_temperature_stddev".to_string()],
    )
    .unwrap();
    assert_eq!(gefs_planned[0].plan.product, "pgrb2ap5/gespr");

    let aigefs_planned = plan_direct_recipes(
        ModelId::Aigefs,
        &["aigefs_spr_2m_temperature_stddev".to_string()],
    )
    .unwrap();
    assert_eq!(aigefs_planned[0].plan.product, "sfc/spr");

    let hgefs_planned = plan_direct_recipes(
        ModelId::Hgefs,
        &["hgefs_spr_2m_temperature_stddev".to_string()],
    )
    .unwrap();
    assert_eq!(hgefs_planned[0].plan.product, "sfc/spr");

    let href_planned =
        plan_direct_recipes(ModelId::Href, &["href_sprd_2m_temperature".to_string()]).unwrap();
    assert_eq!(href_planned[0].plan.product, "ensprod/conus/sprd");

    let href_prob_planned = plan_direct_recipes(
        ModelId::Href,
        &["href_prob_2m_temperature_below_273p15k".to_string()],
    )
    .unwrap();
    assert_eq!(href_prob_planned[0].plan.product, "ensprod/conus/prob");

    let href_mean_planned =
        plan_direct_recipes(ModelId::Href, &["href_mean_2m_temperature".to_string()]).unwrap();
    assert_eq!(href_mean_planned[0].plan.product, "ensprod/conus/mean");

    let refs_spread_planned =
        plan_direct_recipes(ModelId::Refs, &["refs_sprd_2m_temperature".to_string()]).unwrap();
    assert_eq!(refs_spread_planned[0].plan.product, "sprd-conus");

    let refs_prob_planned = plan_direct_recipes(
        ModelId::Refs,
        &["refs_prob_2m_temperature_below_273p15k".to_string()],
    )
    .unwrap();
    assert_eq!(refs_prob_planned[0].plan.product, "prob-conus");
}

#[test]
fn unsupported_recipe_error_stays_explicit() {
    let err = plan_direct_recipes(ModelId::Hrrr, &["1h_qpf".to_string()])
        .unwrap_err()
        .to_string();
    assert!(err.contains("windowed lane") || err.contains("not supported"));
}

#[test]
fn gfs_direct_fetches_are_now_whole_file() {
    let planned = plan_direct_recipes(
        ModelId::Gfs,
        &["500mb_temperature_height_winds".to_string()],
    )
    .unwrap();
    let request = sample_direct_request(ModelId::Gfs);
    let groups = group_direct_fetches(&request, &planned);
    assert_eq!(groups.len(), 1);
    assert_eq!(
        groups[0].fetch_mode,
        PlotRecipeFetchMode::WholeFileStructuredExtract
    );
    let request = sample_direct_request(ModelId::Gfs);
    let latest = LatestRun {
        model: ModelId::Gfs,
        cycle: rustwx_core::CycleSpec::new("20260414", 18).unwrap(),
        source: SourceId::Nomads,
    };
    let fetch = build_direct_fetch_request(&request, &latest, 6, &groups[0]).unwrap();
    assert_eq!(fetch.request.product, "pgrb2.0p25");
    assert!(fetch.variable_patterns.is_empty());
}

#[test]
fn rrfs_direct_product_overrides_can_select_na_family() {
    let mut request = sample_direct_request(ModelId::RrfsA);
    request
        .product_overrides
        .insert("prs-conus".to_string(), "prs-na".to_string());
    let latest = LatestRun {
        model: ModelId::RrfsA,
        cycle: rustwx_core::CycleSpec::new("20260414", 20).unwrap(),
        source: SourceId::Aws,
    };
    let group = FetchGroup {
        product: canonical_fetch_product(&request, "prs-conus"),
        fetch_mode: PlotRecipeFetchMode::WholeFileStructuredExtract,
        variable_patterns: Vec::new(),
        selectors: vec![FieldSelector::isobaric(CanonicalField::Temperature, 500)],
        planned_family_aliases: std::collections::BTreeSet::from(["prs-conus".to_string()]),
    };
    let fetch = build_direct_fetch_request(&request, &latest, 2, &group).unwrap();
    assert_eq!(fetch.request.product, "prs-na");
}

#[test]
fn convert_filled_field_applies_operational_unit_transforms() {
    let pressure_recipe = plot_recipe("mslp_10m_winds").unwrap();
    let pressure_field = sample_selected_field(
        FieldSelector::mean_sea_level(CanonicalField::PressureReducedToMeanSeaLevel),
        "Pa",
        vec![100000.0; 4],
    );
    let converted_pressure = convert_filled_field(pressure_recipe, &pressure_field);
    assert_eq!(converted_pressure.units, "hPa");
    assert_eq!(converted_pressure.values[0], 1000.0);

    let pwat_recipe = plot_recipe("precipitable_water").unwrap();
    let pwat_field = sample_selected_field(
        FieldSelector::entire_atmosphere(CanonicalField::PrecipitableWater),
        "kg/m^2",
        vec![25.4; 4],
    );
    let converted_pwat = convert_filled_field(pwat_recipe, &pwat_field);
    assert_eq!(converted_pwat.units, "in");
    assert!((converted_pwat.values[0] - 1.0).abs() < 1.0e-6);

    let vis_recipe = plot_recipe("visibility").unwrap();
    let vis_field = sample_selected_field(
        FieldSelector::surface(CanonicalField::Visibility),
        "m",
        vec![1609.344; 4],
    );
    let converted_vis = convert_filled_field(vis_recipe, &vis_field);
    assert_eq!(converted_vis.units, "m, 1600 = 1 mi, 4800 = 3 mi, 8000 = 5 mi");
    assert_eq!(super::rendering::direct_recipe_render_controls(vis_recipe, vis_field.selector), (Some(rustwx_render::LegendMode::Thresholds), None));
    assert!((converted_vis.values[0] - 1609.344).abs() < 1.0e-4);

    let vort_recipe = plot_recipe("500mb_absolute_vorticity_height_winds").unwrap();
    let vort_field = sample_selected_field(
        FieldSelector::isobaric(CanonicalField::AbsoluteVorticity, 500),
        "s^-1",
        vec![0.0002; 4],
    );
    let converted_vort = convert_filled_field(vort_recipe, &vort_field);
    assert_eq!(converted_vort.units, "10^-5 s^-1");
    assert!((converted_vort.values[0] - 20.0).abs() < 1.0e-6);

    let temp_recipe = plot_recipe("2m_temperature").unwrap();
    let temp_field = sample_selected_field(
        FieldSelector::height_agl(CanonicalField::Temperature, 2),
        "K",
        vec![273.15; 4],
    );
    let converted_temp = convert_filled_field(temp_recipe, &temp_field);
    assert_eq!(converted_temp.units, "degF");
    assert!((converted_temp.values[0] - 32.0).abs() < 1.0e-5);

    let upper_temp_recipe = plot_recipe("500mb_temperature_height_winds").unwrap();
    let upper_temp_field = sample_selected_field(
        FieldSelector::isobaric(CanonicalField::Temperature, 500),
        "K",
        vec![253.15; 4],
    );
    let converted_upper_temp = convert_filled_field(upper_temp_recipe, &upper_temp_field);
    assert_eq!(converted_upper_temp.units, "degC");
    assert!((converted_upper_temp.values[0] + 20.0).abs() < 1.0e-5);

    let wind_speed_recipe = plot_recipe("nbm_qmd_10m_wind_speed_p50").unwrap();
    let wind_speed_field = sample_selected_field(
        FieldSelector::height_agl(CanonicalField::WindSpeed, 10).with_percentile(50),
        "m/s",
        vec![10.0; 4],
    );
    let converted_wind_speed = convert_filled_field(wind_speed_recipe, &wind_speed_field);
    assert_eq!(converted_wind_speed.units, "kt");
    assert!((converted_wind_speed.values[0] - 19.438_445).abs() < 1.0e-5);
}

#[test]
fn overlay_only_rule_only_catches_height_products() {
    assert!(should_render_overlay_only(
        FieldSelector::isobaric(CanonicalField::GeopotentialHeight, 500),
        false
    ));
    assert!(!should_render_overlay_only(
        FieldSelector::mean_sea_level(CanonicalField::PressureReducedToMeanSeaLevel),
        false
    ));
    assert!(!should_render_overlay_only(
        FieldSelector::isobaric(CanonicalField::Temperature, 500),
        true
    ));
    assert!(!should_render_overlay_only(
        FieldSelector::surface(CanonicalField::Visibility),
        false
    ));
    // The height of an isotherm is a scalar map with a fill of its own,
    // not a contour analysis: overlay-only it was drawn as decametre
    // contours on a blank map.
    assert!(!should_render_overlay_only(
        FieldSelector::isotherm_celsius(CanonicalField::GeopotentialHeight, 0),
        false
    ));
    assert!(!should_render_overlay_only(
        FieldSelector::surface(CanonicalField::GeopotentialHeight),
        false
    ));
}

#[test]
fn direct_synoptic_contours_use_operational_emphasis() {
    let pressure = crate::plot_design::operational_contour_layer_for_values(
        FieldSelector::mean_sea_level(CanonicalField::PressureReducedToMeanSeaLevel),
        &[100000.0, 100200.0, 100400.0, 100600.0],
    )
    .expect("pressure contour layer");
    assert_eq!(pressure.levels.first().copied(), Some(864.0));
    assert_eq!(pressure.width, 1);
    assert_eq!(pressure.major_every, Some(2));
    assert_eq!(pressure.major_width, Some(2));
    assert!(pressure.labels);
    assert!(pressure.show_extrema);
    assert_eq!(pressure.pattern, rustwx_render::ContourLinePattern::Solid);
    assert_eq!(pressure.data[0], 1000.0);

    let height = crate::plot_design::operational_contour_layer_for_values(
        FieldSelector::isobaric(CanonicalField::GeopotentialHeight, 500),
        &[5400.0, 5460.0, 5520.0, 5580.0],
    )
    .expect("height contour layer");
    assert_eq!(height.major_every, Some(2));
    assert_eq!((height.width, height.major_width), (2, Some(3)));
    assert!(height.rules.is_some() && pressure.rules.is_some());
    assert!(height.labels);
    assert!(!height.show_extrema);
    assert_eq!(height.data[0], 540.0);
}

#[test]
fn qmd_stddev_temperature_keeps_spread_units_and_scale() {
    let recipe = plot_recipe("nbm_qmd_2m_temperature_stddev").unwrap();
    let field = sample_selected_field(
        FieldSelector::height_agl(CanonicalField::Temperature, 2)
            .with_ensemble_standard_deviation(),
        "K",
        vec![0.0, 1.5, 3.0, 6.0],
    );
    let converted = convert_filled_field(recipe, &field);
    assert_eq!(converted.units, "K");
    assert_eq!(converted.values, vec![0.0, 1.5, 3.0, 6.0]);

    let ColorScale::Discrete(scale) =
        scale_for_filled_selector(recipe, field.selector, &converted.values)
    else {
        panic!("expected discrete spread scale");
    };
    assert_eq!(scale.levels.first().copied(), Some(0.0));
    assert!(scale.levels.last().copied().unwrap_or(0.0) >= 6.0);
    assert_eq!(scale.extend, ExtendMode::Max);
}

#[test]
fn weather_uh_scale_uses_operational_levels_and_masks_negative_noise() {
    let recipe = plot_recipe("uh_2to5km").unwrap();
    let scale = scale_for_recipe(
        recipe,
        FieldSelector::height_layer_agl(CanonicalField::UpdraftHelicity, 2000, 5000),
    );
    let ColorScale::Discrete(discrete) = scale else {
        panic!("expected discrete UH scale");
    };
    assert_eq!(discrete.levels.first().copied(), Some(0.0));
    assert_eq!(discrete.levels.last().copied(), Some(400.0));
    assert_eq!(discrete.mask_below, Some(0.0));
}

#[test]
fn reflectivity_scale_masks_no_return_values() {
    let recipe = plot_recipe("composite_reflectivity").unwrap();
    let scale = scale_for_recipe(
        recipe,
        FieldSelector::surface(CanonicalField::CompositeReflectivity),
    );
    let ColorScale::Discrete(discrete) = scale else {
        panic!("expected discrete reflectivity scale");
    };
    assert_eq!(discrete.levels.first().copied(), Some(10.0));
    // Re-recorded 2026-10-03: the reflectivity products moved to the
    // radar reflectivity table, which runs to 85 dBZ (was 70).
    assert_eq!(discrete.levels.last().copied(), Some(85.0));
    assert_eq!(discrete.extend, ExtendMode::Max);
    assert_eq!(discrete.mask_below, Some(10.0));
}

#[test]
fn categorical_precip_scale_masks_false_flags() {
    let recipe = plot_recipe("categorical_snow").unwrap();
    let scale = scale_for_recipe(
        recipe,
        FieldSelector::surface(CanonicalField::CategoricalSnow),
    );
    let ColorScale::Discrete(discrete) = scale else {
        panic!("expected discrete categorical scale");
    };
    // Re-recorded 2026-10-22 (fix/render-legends): one band per code (0, 1)
    // for the category legend; false flags stay masked.
    assert_eq!(discrete.levels, vec![-0.5, 0.5, 1.5]);
    assert_eq!(discrete.extend, ExtendMode::Neither);
    assert_eq!(discrete.mask_below, Some(0.5));
}

#[test]
fn height_winds_fill_uses_derived_wind_speed_in_knots() {
    let recipe = plot_recipe("500mb_height_winds").unwrap();
    let filled = sample_selected_field(
        FieldSelector::isobaric(CanonicalField::GeopotentialHeight, 500),
        "gpm",
        vec![540.0, 543.0, 546.0, 549.0],
    );
    let u = sample_selected_field(
        FieldSelector::isobaric(CanonicalField::UWind, 500),
        "m/s",
        vec![10.0, 0.0, 3.0, 4.0],
    );
    let v = sample_selected_field(
        FieldSelector::isobaric(CanonicalField::VWind, 500),
        "m/s",
        vec![0.0, 10.0, 4.0, 3.0],
    );
    let mut extracted = HashMap::new();
    extracted.insert(filled.selector, filled.clone());
    extracted.insert(u.selector, u);
    extracted.insert(v.selector, v);

    let render_field = render_filled_field(recipe, &filled, &extracted).unwrap();

    assert_eq!(render_field.units, "kt");
    assert_eq!(
        render_field.product.as_named(),
        Some("500mb_height_winds_wind_speed")
    );
    assert!((render_field.values[0] - 19.438_445).abs() < 0.01);
    assert!((render_field.values[1] - 19.438_445).abs() < 0.01);
    assert!((render_field.values[2] - 9.719_223).abs() < 0.01);
    assert!((render_field.values[3] - 9.719_223).abs() < 0.01);
}

/// The standalone wind chart colours its own field, in knots, from the
/// stored 10 m speed plane -- not from a companion substitution and not
/// left in raw m/s against a knot-calibrated ramp.
#[test]
fn standalone_10m_wind_fill_is_the_stored_speed_in_knots() {
    let recipe = plot_recipe("10m_wind_speed_and_direction").unwrap();
    let filled = sample_selected_field(
        FieldSelector::height_agl(CanonicalField::WindSpeed, 10),
        "m/s",
        vec![0.0, 2.5, 10.0, 25.0],
    );
    let u = sample_selected_field(
        FieldSelector::height_agl(CanonicalField::UWind, 10),
        "m/s",
        vec![0.0, 2.5, 10.0, 25.0],
    );
    let v = sample_selected_field(
        FieldSelector::height_agl(CanonicalField::VWind, 10),
        "m/s",
        vec![0.0, 0.0, 0.0, 0.0],
    );
    let mut extracted = HashMap::new();
    extracted.insert(filled.selector, filled.clone());
    extracted.insert(u.selector, u);
    extracted.insert(v.selector, v);

    let render_field = render_filled_field(recipe, &filled, &extracted).unwrap();

    assert_eq!(render_field.units, "kt");
    assert!((render_field.values[0] - 0.0).abs() < 0.01);
    assert!((render_field.values[1] - 4.859_611).abs() < 0.01);
    assert!((render_field.values[2] - 19.438_445).abs() < 0.01);
    assert!((render_field.values[3] - 48.596_11).abs() < 0.01);
}

/// Snow cutting visibility to 2 miles is not clear air, and the 1, 3, 5 and 10 mile limits are on the bar.
#[test]
fn the_visibility_bar_reads_every_aviation_limit() {
    let recipe = plot_recipe("visibility").unwrap();
    let ColorScale::Discrete(scale) = scale_for_recipe(recipe, FieldSelector::surface(CanonicalField::Visibility))
    else { panic!("expected a discrete visibility scale") };
    for limit in [400.0, 800.0, 1600.0, 4800.0, 8000.0, 16000.0] {
        assert!(scale.levels.contains(&limit), "{limit} in {:?}", scale.levels);
    }
    assert_eq!(scale.colors.len(), scale.levels.len(), "one listed colour per band and one for clear air");
    let band = |metres: f64| scale.levels.iter().filter(|level| **level <= metres).count() - 1;
    let colour = |metres: f64| scale.colors[band(metres)];
    assert_ne!(colour(3000.0), colour(30000.0));
    assert_ne!(colour(3000.0), colour(6000.0));
}

/// A derecho core of 86 kt is not the colour of a 62 kt gust, on the gust map or the hourly maximum.
#[test]
fn the_gust_bar_resolves_a_hundred_knots() {
    let recipe = plot_recipe("10m_wind_gusts").unwrap();
    let ColorScale::Discrete(gust) = scale_for_recipe(recipe, FieldSelector::height_agl(CanonicalField::WindGust, 10))
    else { panic!("expected a discrete gust scale") };
    assert_eq!(gust.levels.last().copied(), Some(120.0));
    let maximum = crate::windowed_decoder::wind10m_scale();
    assert_eq!((&maximum.levels, &maximum.colors), (&gust.levels, &gust.colors));
    // The fill samples the palette by value between the first and last level.
    let shade = |kt: f64| gust.colors[((kt - 10.0) / 110.0 * (gust.colors.len() - 1) as f64).round() as usize];
    let shades: Vec<_> = [45.0, 62.0, 72.0, 82.0, 92.0, 102.0, 112.0].iter().map(|kt| shade(*kt)).collect();
    for (index, a) in shades.iter().enumerate() {
        for b in &shades[index + 1..] {
            let apart = (i32::from(a.r) - i32::from(b.r)).abs() + (i32::from(a.g) - i32::from(b.g)).abs()
                + (i32::from(a.b) - i32::from(b.b)).abs();
            assert!(apart > 60, "{a:?} {b:?}");
        }
    }
}

/// A calm morning must still draw a map.
///
/// The MSLP overlay's wind ramp masks everything under 10 kt, which is
/// right for a pressure chart and catastrophic for a chart whose only
/// subject is the wind: on a light-wind day it renders blank.
#[test]
fn standalone_10m_wind_scale_masks_nothing_and_starts_at_calm() {
    let recipe = plot_recipe("10m_wind_speed_and_direction").unwrap();
    let scale = scale_for_recipe(
        recipe,
        FieldSelector::height_agl(CanonicalField::WindSpeed, 10),
    );
    let ColorScale::Discrete(discrete) = scale else {
        panic!("expected a discrete wind speed scale");
    };
    assert_eq!(discrete.mask_below, None, "no calm cutout on a wind chart");
    assert_eq!(discrete.levels.first().copied(), Some(0.0));
    assert_eq!(discrete.extend, ExtendMode::Max);

    // The overlay it must NOT share a ramp with.
    let overlay = plot_recipe("mslp_10m_winds").unwrap();
    let ColorScale::Discrete(overlay_scale) = scale_for_recipe(
        overlay,
        FieldSelector::mean_sea_level(CanonicalField::PressureReducedToMeanSeaLevel),
    ) else {
        panic!("expected a discrete scale");
    };
    assert_eq!(overlay_scale.mask_below, Some(10.0));
}

#[test]
fn aifs_inference_direct_policy_uses_interpolated_raster_sampling() {
    let field = sample_selected_field(
        FieldSelector::height_agl(CanonicalField::Temperature, 2),
        "K",
        vec![290.0; 4],
    )
    .into_field2d();
    let mut request = MapRenderRequest::contour_only(field.into());
    assert_eq!(request.raster_sample_mode, RasterSampleMode::Linear);

    apply_source_raster_policy(SourceId::AifsInference, &mut request);

    assert_eq!(request.raster_sample_mode, RasterSampleMode::Linear);
}

#[test]
fn full_domain_regular_grid_inverse_matches_its_native_frame() {
    let lat = vec![22.,22.,22.,26.5,26.5,26.5,31.,31.,31.];
    let lon = vec![-87.,-82.,-77.,-87.,-82.,-77.,-87.,-82.,-77.];
    let bounds = (-87.,-77.,22.,31.);
    let map = build_full_domain_projected_map_with_projection(&lat,&lon,None,bounds,1.4).unwrap();
    let resolved = full_domain_panel_resolved_projection(&lat,&lon,None,bounds,1.4).unwrap();
    let inverse = map.inverse_raster_projection.unwrap();
    assert_eq!(inverse.projection,resolved.spec());
    match resolved {
        rustwx_render::ResolvedProjection::LambertConformal { reference_latitude_deg, .. } =>
            assert_eq!(inverse.reference_latitude_deg,Some(reference_latitude_deg)),
        rustwx_render::ResolvedProjection::Geographic { central_meridian_deg } =>
            assert_eq!(inverse.reference_longitude_deg,Some(central_meridian_deg)),
        _ => {}
    }
    for i in 0..lat.len() {
        let (x,y) = resolved.project(lat[i] as f64,lon[i] as f64);
        assert!((x-map.projected_x[i]).abs()<1e-6 && (y-map.projected_y[i]).abs()<1e-6);
    }
}

/// On the globe's tiles every view and hour of a run is coded on one ladder: with the frame fitting off
/// (`plot_design::styles_fixed_for_the_run`) a warm tropical view and a cold polar view of the 300 hPa temperature
/// fill take one ladder, the table's for the whole globe; with it on (a single PNG) the warm view's is widened.
/// Fails before: there was no way to draw without the fitting, and the variable mesh F003 coded its 300 hPa fill on
/// four ladders across seven views (starting -65, -64, -63 and -70 C); the page read them all on the first one.
#[test]
fn the_tile_path_codes_every_view_of_a_plane_on_one_ladder() {
    use crate::plot_design::Hemisphere;
    let recipe = plot_recipe("300mb_temperature_height_winds").unwrap();
    let selector = recipe.filled.selector.unwrap();
    let warm: Vec<f32> = (0..400).map(|i| -36.0 + 12.0 * i as f32 / 399.0).collect();
    let cold: Vec<f32> = (0..400).map(|i| -62.0 + 20.0 * i as f32 / 399.0).collect();
    let levels = |values: &[f32], fit: bool| {
        let ColorScale::Discrete(scale) =
            super::rendering::scale_for_filled_selector_fitted(recipe, selector, values, Hemisphere::Northern, fit)
        else {
            panic!("a temperature fill is discrete");
        };
        scale.levels
    };
    let fixed = scale_for_recipe(recipe, selector).resolved_discrete();
    // The tiles' 300 hPa ladder is the table's (data/fitted-scales.json tile_range), the same for both views: the
    // fixed ladder widened to -75..-20 C, every band it had with its value and its colour.
    let tile: Vec<f64> = (-75..=-20).map(f64::from).collect();
    assert_eq!(levels(&warm, false), tile);
    assert_eq!(levels(&cold, false), tile);
    let ColorScale::Discrete(tiled) = super::rendering::scale_for_filled_selector_fitted(
        recipe, selector, &warm, Hemisphere::Northern, false) else { panic!() };
    assert_eq!(tiled.colors[5..5 + fixed.colors.len()], fixed.colors[..]);
    // A single PNG: the ladder is widened for the warm field and kept for the cold one.
    assert_ne!(levels(&warm, true), fixed.levels);
    assert_eq!(levels(&cold, true), fixed.levels);
    // A level the table gives no tile range keeps its fixed ladder on the tiles, whatever the field.
    let r500 = plot_recipe("700mb_temperature_height_winds").unwrap();
    let s500 = r500.filled.selector.unwrap();
    let hot: Vec<f32> = (0..400).map(|i| -5.0 + 20.0 * i as f32 / 399.0).collect();
    let ColorScale::Discrete(t500) = super::rendering::scale_for_filled_selector_fitted(
        r500, s500, &hot, Hemisphere::Northern, false) else { panic!() };
    assert_eq!(t500.levels, scale_for_recipe(r500, s500).resolved_discrete().levels);
}


// ------------------------------------------------------------------ globe demo rows (27 Nov 2026)

const SMOOTH_ROWS: [&str; 5] = [
    "mslp_10m_wind_speed",
    "500mb_height_wind_speed",
    "300mb_height_wind_speed",
    "250mb_height_wind_speed",
    "500mb_cyclonic_vorticity_height_winds",
];

/// Every new row is in the recipe table with plain units and its ladder: drawn from a fixed start with nothing clear,
/// whatever the frame, the hemisphere or the path (tile or PNG). Fails before: the rows did not exist.
#[test]
fn each_globe_demo_row_draws_one_fixed_ladder_on_every_path() {
    use crate::plot_design::{Hemisphere, smooth_fill_row, smooth_fill_scale};
    for slug in SMOOTH_ROWS {
        let recipe = plot_recipe(slug).unwrap_or_else(|| panic!("{slug} is a recipe row"));
        let row = smooth_fill_row(slug).unwrap_or_else(|| panic!("{slug} has a smooth-fill row"));
        let selector = recipe.filled.selector.unwrap();
        let table = smooth_fill_scale(row);
        assert_eq!(table.mask_below, None, "{slug}: nothing clear");
        assert_eq!(table.levels.first().copied(), Some(row.ladder.0), "{slug}");
        assert_eq!(table.levels.last().copied(), Some(row.ladder.1), "{slug}");
        let calm: Vec<f32> = vec![0.0; 64];
        let wild: Vec<f32> = (0..64).map(|i| -90.0 + 6.0 * i as f32).collect();
        for values in [&calm, &wild] {
            for hemisphere in [Hemisphere::Northern, Hemisphere::Southern] {
                for fit in [true, false] {
                    let ColorScale::Discrete(scale) = super::rendering::scale_for_filled_selector_fitted(
                        recipe, selector, values, hemisphere, fit)
                    else {
                        panic!("{slug}: a discrete ladder");
                    };
                    assert_eq!(scale.levels, table.levels, "{slug} {hemisphere:?} fit={fit}");
                    assert_eq!(scale.colors, table.colors, "{slug} {hemisphere:?} fit={fit}");
                    assert_eq!(scale.mask_below, None, "{slug}");
                }
            }
        }
        let (mode, tick) = super::rendering::direct_recipe_render_controls(recipe, selector);
        assert_eq!(mode, None, "{slug}");
        assert_eq!(tick, Some(row.tick_step), "{slug}");
    }
}

/// The wind rows fill the speed of their barb wind in knots from 0 (a calm cell is drawn, in the ladder's first
/// colour), and the MSLP row keeps contouring pressure. Fails before: no such rows.
#[test]
fn the_wind_rows_fill_their_barb_wind_speed_in_knots_from_zero() {
    let cases = [
        ("mslp_10m_wind_speed", FieldSelector::mean_sea_level(CanonicalField::PressureReducedToMeanSeaLevel), "Pa",
         FieldSelector::height_agl(CanonicalField::UWind, 10), FieldSelector::height_agl(CanonicalField::VWind, 10)),
        ("500mb_height_wind_speed", FieldSelector::isobaric(CanonicalField::GeopotentialHeight, 500), "gpm",
         FieldSelector::isobaric(CanonicalField::UWind, 500), FieldSelector::isobaric(CanonicalField::VWind, 500)),
        ("300mb_height_wind_speed", FieldSelector::isobaric(CanonicalField::GeopotentialHeight, 300), "gpm",
         FieldSelector::isobaric(CanonicalField::UWind, 300), FieldSelector::isobaric(CanonicalField::VWind, 300)),
        ("250mb_height_wind_speed", FieldSelector::isobaric(CanonicalField::GeopotentialHeight, 250), "gpm",
         FieldSelector::isobaric(CanonicalField::UWind, 250), FieldSelector::isobaric(CanonicalField::VWind, 250)),
    ];
    for (slug, filled_selector, units, u_selector, v_selector) in cases {
        let recipe = plot_recipe(slug).unwrap();
        assert_eq!(recipe.filled.selector, Some(filled_selector), "{slug}");
        assert_eq!(recipe.contours.as_ref().and_then(|c| c.selector), Some(filled_selector), "{slug}");
        let filled = sample_selected_field(filled_selector, units, vec![101_000.0, 100_800.0, 100_600.0, 100_400.0]);
        let u = sample_selected_field(u_selector, "m/s", vec![0.0, 10.0, 3.0, 60.0]);
        let v = sample_selected_field(v_selector, "m/s", vec![0.0, 0.0, 4.0, 0.0]);
        let mut extracted = HashMap::new();
        extracted.insert(filled.selector, filled.clone());
        extracted.insert(u.selector, u);
        extracted.insert(v.selector, v);
        let field = render_filled_field(recipe, &filled, &extracted).unwrap();
        assert_eq!(field.units, "kt", "{slug}");
        let expect = [0.0_f32, 19.438_445, 9.719_223, 116.630_67];
        for (got, want) in field.values.iter().zip(expect) {
            assert!((got - want).abs() < 0.01, "{slug}: {got} against {want}");
        }
        let scale = crate::plot_design::smooth_fill_scale(crate::plot_design::smooth_fill_row(slug).unwrap());
        assert_eq!(scale.levels[0], 0.0, "{slug}: a calm cell is in the first band, drawn");
    }
}

/// The vorticity row is cyclonic positive in both hemispheres: absolute vorticity times the sign of the latitude,
/// in 10^-5 s^-1. A southern cyclone (absolute vorticity -12e-5) reads +12, a northern one +12, and on the equator
/// the field is as it is. Fails before: no such row (the older row draws the southern cyclone at -12).
#[test]
fn the_vorticity_row_is_cyclonic_positive_in_both_hemispheres() {
    let recipe = plot_recipe("500mb_cyclonic_vorticity_height_winds").unwrap();
    let selector = FieldSelector::isobaric(CanonicalField::AbsoluteVorticity, 500);
    assert_eq!(recipe.filled.selector, Some(selector));
    let grid = LatLonGrid::new(
        GridShape::new(2, 2).unwrap(),
        vec![-50.0, -0.5, 0.0, 40.0],
        vec![10.0, 10.0, 10.0, 10.0],
    )
    .unwrap();
    let filled = SelectedField2D::new(selector, "s^-1", grid, vec![-12.0e-5, 3.0e-5, -2.0e-5, 12.0e-5]).unwrap();
    let mut extracted = HashMap::new();
    extracted.insert(filled.selector, filled.clone());
    let field = render_filled_field(recipe, &filled, &extracted).unwrap();
    assert_eq!(field.units, "10^-5 s^-1");
    let expect = [12.0_f32, -3.0, -2.0, 12.0];
    for (got, want) in field.values.iter().zip(expect) {
        assert!((got - want).abs() < 1e-4, "{got} against {want}");
    }
    // The older row draws the field as it is: unchanged.
    let older = plot_recipe("500mb_absolute_vorticity_height_winds").unwrap();
    let field = render_filled_field(older, &filled, &extracted).unwrap();
    assert!((field.values[0] + 12.0).abs() < 1e-4);
}

/// A storm of one strength takes one colour north and south of the equator on a map that holds both hemispheres.
/// Fails before: the globe drew the stored sign on the northern scale, so -30e-5 at 45 S was a grey of the scale's
/// anticyclonic end while +30e-5 at 45 N was purple.
#[test]
fn the_whole_globes_vorticity_gives_storms_of_both_hemispheres_one_colour() {
    use super::rendering::{cyclonic_signed, draws_cyclonic_positive};
    use crate::plot_design::{Hemisphere, operational_fill_scale_for_recipe_in};
    let recipe = plot_recipe("500mb_absolute_vorticity_height_winds").unwrap();
    let selector = recipe.filled.selector.unwrap();
    let globe = (-180.0, 180.0, -90.0, 90.0);
    assert!(draws_cyclonic_positive(recipe, selector, globe, false));
    let mut storms = vec![30.0_f32, -30.0];
    cyclonic_signed(&mut storms, &[45.0, -45.0]);
    let scale = operational_fill_scale_for_recipe_in(recipe, selector, Hemisphere::Northern);
    let cmap = rustwx_render::build_colormap(&scale, Default::default());
    let colours: Vec<_> = storms.iter().map(|v| cmap.map(f64::from(*v))).collect();
    assert_eq!(colours[0], colours[1]);
    assert!(colours[0] != cmap.map(-30.0), "a storm is not drawn in the grey end");
    // One hemisphere alone keeps the stored sign and its own scale; the tiles of one run share the globe's.
    assert!(!draws_cyclonic_positive(recipe, selector, (110.0, 160.0, -45.0, -10.0), false));
    assert!(!draws_cyclonic_positive(recipe, selector, (-125.0, -66.0, 24.0, 50.0), false));
    assert!(draws_cyclonic_positive(recipe, selector, (110.0, 160.0, -45.0, -10.0), true));
    // Other fills, and the row that is already cyclonic positive, are untouched.
    for slug in ["500mb_cyclonic_vorticity_height_winds", "2m_temperature_10m_winds"] {
        let other = plot_recipe(slug).unwrap();
        assert!(!draws_cyclonic_positive(other, other.filled.selector.unwrap(), globe, false), "{slug}");
    }
}

/// The older rows keep their fills and ladders exactly (the demo rows are new rows beside them): the MSLP and
/// height-wind fills stay clear below 10 / 20 / 50 kt, and the vorticity row keeps its hemisphere tables.
#[test]
fn the_older_rows_keep_their_ladders() {
    use crate::plot_design::{Hemisphere, smooth_fill_row};
    for slug in ["mslp_10m_winds", "500mb_height_winds", "300mb_height_winds", "250mb_height_winds",
                 "500mb_absolute_vorticity_height_winds", "10m_wind_speed_and_direction"] {
        assert!(smooth_fill_row(slug).is_none(), "{slug}");
    }
    let mask = |slug: &str| {
        let recipe = plot_recipe(slug).unwrap();
        scale_for_recipe(recipe, recipe.filled.selector.unwrap()).resolved_discrete().mask_below
    };
    assert_eq!(mask("mslp_10m_winds"), Some(10.0));
    assert_eq!(mask("500mb_height_winds"), Some(20.0));
    assert_eq!(mask("250mb_height_winds"), Some(50.0));
    let vort = plot_recipe("500mb_absolute_vorticity_height_winds").unwrap();
    let selector = vort.filled.selector.unwrap();
    let north = crate::plot_design::operational_fill_scale_for_recipe_in(vort, selector, Hemisphere::Northern)
        .resolved_discrete();
    let south = crate::plot_design::operational_fill_scale_for_recipe_in(vort, selector, Hemisphere::Southern)
        .resolved_discrete();
    assert_eq!(north.levels.first().copied(), Some(-40.0));
    assert_eq!(south.levels.first().copied(), Some(-60.0));
}

/// The globe chart rows draw their own isobars and heights: the MSLP row from 900 to 1084 hPa every 4 (the older row's
/// 960-1044 left the deepest lows of a globe hollow), from a field smoothed over 15 km, and none over ground above
/// 2,500 m; the older rows' contours are as they were. Fails before: the new rows took the older rows' levels and
/// raw field.
#[test]
fn the_globe_chart_rows_draw_their_own_isobars_and_the_older_rows_keep_theirs() {
    // 60 x 40 points of 0.125 degrees at 60 N: the cell staircase of a mesh kept cell by cell (one value per block of
    // 4 x 2 points), low ground to the west, a 3,000 m plateau to the east.
    let (nx, ny) = (60usize, 40usize);
    let mut lat = Vec::new();
    let mut lon = Vec::new();
    let mut pa = Vec::new();
    let mut ground = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            lat.push(60.0 + 0.125 * j as f32);
            lon.push(-20.0 + 0.125 * i as f32);
            pa.push(93_500.0 + 60.0 * (i / 4) as f32 + 25.0 * (j / 2) as f32);
            ground.push(if i < 12 { 0.0 } else if i >= 28 { 3000.0 } else { 100.0 * (i as f32 - 12.0) * 1.875 });
        }
    }
    let grid = LatLonGrid::new(GridShape::new(nx, ny).unwrap(), lat, lon).unwrap();
    let mslp = SelectedField2D::new(FieldSelector::mean_sea_level(CanonicalField::PressureReducedToMeanSeaLevel), "Pa", grid.clone(), pa.clone()).unwrap();
    let terrain = SelectedField2D::new(FieldSelector::surface(CanonicalField::GeopotentialHeight), "m", grid, ground).unwrap();
    let mut extracted = HashMap::new();
    extracted.insert(mslp.selector, mslp.clone());
    extracted.insert(terrain.selector, terrain);
    let cache: SharedContourLayerCache = Default::default();
    let new = super::rendering::build_contour_layers(plot_recipe("mslp_10m_wind_speed").unwrap(), &extracted, &cache);
    assert_eq!(new.len(), 1);
    let layer = &new[0];
    assert_eq!(layer.levels.first().copied(), Some(900.0));
    assert_eq!(layer.levels.last().copied(), Some(1084.0));
    assert_eq!(layer.major_every, None, "every isobar labelled");
    assert_eq!(layer.levels[1] - layer.levels[0], 4.0, "every 4 hPa");
    assert!(layer.show_extrema && layer.labels);
    // West (low ground): drawn, smoothed (no longer one value per block); east of the plateau's edge: not drawn.
    let at = |i: usize, j: usize| layer.data[j * nx + i];
    assert!(at(2, 20).is_finite() && at(50, 20).is_nan());
    assert!((at(4, 20) - at(3, 20)).abs() < 0.55, "the 0.6 hPa block step is smoothed: {} {}", at(3, 20), at(4, 20));
    assert!((at(4, 20) - at(3, 20)).abs() > 0.0);
    // The older row: its levels and the raw field, in hPa, untouched (and through the shared cache, as before).
    let old = super::rendering::build_contour_layers(plot_recipe("mslp_10m_winds").unwrap(), &extracted, &cache);
    assert_eq!(old[0].levels.first().copied(), Some(864.0));
    assert_eq!(old[0].levels.last().copied(), Some(1086.0));
    for (k, v) in old[0].data.iter().enumerate() {
        assert_eq!(*v, pa[k] * 0.01);
    }
    // The isobars over 2 m temperature are the same isobars.
    let t2 = super::rendering::build_contour_layers(plot_recipe("2m_temperature_mslp_isobars").unwrap(), &extracted, &cache);
    assert_eq!(t2[0].levels, layer.levels);
    assert_eq!(t2[0].data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), layer.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    // Every row that reads the ground asks for it, so a store render loads it.
    for slug in rustwx_models::RECIPES_READING_TERRAIN {
        let needs = rustwx_models::plot_recipe_store_requirements(slug).unwrap();
        assert!(needs.iter().any(|r| r.selector == Some(FieldSelector::surface(CanonicalField::GeopotentialHeight))), "{slug}");
        assert!(crate::plot_design::row_contours(slug).unwrap().high_ground.is_some(), "{slug}");
    }
}

/// The 10 m wind is drawn on its product's fixed ladder on every frame, view and run: a calm run and a stormy run, a
/// held run whose first frame was calm and one whose first frame was a storm, a regional grid and a whole globe, all
/// give the same scale, the ladder itself. THE BREAKAGE THIS PREVENTS (WOOF, 14 Dec 2026): the ladder was stretched past
/// the first frame's strongest wind and its colours resampled, so one hex globe run drew 0-60 kt and the same wind on
/// another 0-100 kt.
#[test]
fn the_10m_wind_takes_its_fixed_ladder_on_every_run() {
    use crate::plot_design::{Hemisphere, ScaleHold};
    let calm: Vec<f32> = (0..400).map(|i| (i % 30) as f32).collect();
    let storm: Vec<f32> = (0..400).map(|i| (i % 140) as f32).collect();
    for (slug, selector) in [
        ("10m_wind_speed_and_direction", FieldSelector::height_agl(CanonicalField::WindSpeed, 10)),
        ("mslp_10m_winds", FieldSelector::mean_sea_level(CanonicalField::PressureReducedToMeanSeaLevel)),
    ] {
        let recipe = plot_recipe(slug).unwrap();
        let fixed = scale_for_recipe(recipe, selector).resolved_discrete();
        for grid_km in [Some(1000.0), Some(40_000.0), None] {
            for values in [&calm, &storm] {
                let frame = super::rendering::scale_for_filled_selector_on_fitted(
                    recipe, selector, values, Hemisphere::Northern, grid_km, true, None);
                assert_eq!(frame.resolved_discrete(), fixed, "{slug}: one frame");
            }
            // Two runs, each holding its scales: one whose first frame was calm, one whose first frame was a storm.
            let (calm_run, storm_run) = (ScaleHold::new(None), ScaleHold::new(None));
            for (run, first) in [(&calm_run, &calm), (&storm_run, &storm)] {
                for values in [first, &calm, &storm] {
                    let held = super::rendering::scale_for_filled_selector_on_fitted(
                        recipe, selector, values, Hemisphere::Northern, grid_km, true, Some((run, "grid")));
                    assert_eq!(held.resolved_discrete(), fixed, "{slug}: a held run");
                }
            }
        }
    }
}

/// A run difference subtracts the one field a map fills, so its title, its units and its values are that field's on
/// every map that draws several; a map that fills the companion wind speed of its own field (`MSLP / 10m Winds`,
/// `500mb Height / Winds`, `500mb Heights / Wind Speed`) is differenced on its own field, the pressure or the height.
/// THE BREAKAGES THIS PREVENTS: a WRF benchmark pair (15 Dec 2026) titled the wind-speed difference of those maps
/// MSLP and 500mb Height; a 60 km hex frame with PSFC + 300 Pa (18 Dec 2026) drew their difference as the unchanged
/// wind, no differing cell, while `var:mslp` drew 2,204.
#[test]
fn a_difference_of_a_map_of_several_fields_is_titled_by_the_field_it_subtracts() {
    use rustwx_render::difference::{CapturedPanel, DifferenceLabels, DifferenceTable, difference_request};
    // Each quantity as the recipes' titles spell it. A title may name one of them only: the fill's.
    const QUANTITIES: &[&[&str]] = &[
        &["Sea Level Pressure"], &["Height"], &["Wind Speed"], &["Winds"], &["Wind Component"], &["Direction"], &["Temperature"],
        &["Dewpoint"], &["Relative Humidity"], &["Vorticity"], &["Reflectivity"], &["Updraft Helicity"], &["Theta-e"],
        &["Vapor Transport", "IVT"],
    ];
    let quantity = |recipe: &rustwx_models::PlotRecipe, wind: bool| -> &'static str {
        if wind { return "Wind Speed"; }
        match recipe.filled.selector.unwrap().field {
            CanonicalField::WindSpeed => "Wind Speed",
            CanonicalField::UWind | CanonicalField::VWind => "Wind Component",
            CanonicalField::Temperature => "Temperature",
            CanonicalField::Dewpoint => "Dewpoint",
            CanonicalField::RelativeHumidity => "Relative Humidity",
            CanonicalField::AbsoluteVorticity => "Vorticity",
            CanonicalField::CompositeReflectivity | CanonicalField::RadarReflectivity => "Reflectivity",
            CanonicalField::PressureReducedToMeanSeaLevel => "Sea Level Pressure",
            CanonicalField::GeopotentialHeight => "Height",
            _ => "Vapor Transport",
        }
    };
    let grid = regular_geographic_grid_3x3();
    let bounds = (-101.0, -99.0, 34.0, 36.0);
    let request = |recipe: &'static rustwx_models::PlotRecipe, shift: f32| {
        let mut extracted = HashMap::new();
        let mut field = |selector: FieldSelector, values: Vec<f32>| {
            extracted.entry(selector)
                .or_insert_with(|| SelectedField2D::new(selector, "si", grid.clone(), values).unwrap()).clone()
        };
        // The barb wind first: a map of a wind component fills one of the two it draws.
        for spec in [&recipe.barbs_u, &recipe.barbs_v].into_iter().flatten() {
            field(spec.selector.unwrap(), vec![20.0 + shift; 9]);
        }
        if let Some(selector) = recipe.contours.as_ref().and_then(|spec| spec.selector) {
            field(selector, vec![5500.0 - shift; 9]);
        }
        let filled = field(recipe.filled.selector.unwrap(), vec![5500.0 - shift; 9]);
        let projected = build_projected_map_with_projection(&grid.lat_deg, &grid.lon_deg, None, bounds, 1.3).unwrap();
        let (mut request, _) = super::rendering::build_render_request(recipe, &filled, &extracted, projected, bounds,
            600, 450, None, &Default::default(), &Default::default(), &Default::default(), &Default::default(),
            crate::derived::NativeContourRenderMode::Automatic, 1).unwrap();
        // What the lane adds while a difference is in progress (a session is process-wide, so it is not opened here).
        let companion = request.field.product.as_named().is_some_and(|name| name == format!("{}_wind_speed", recipe.slug));
        super::rendering::carry_own_field(recipe, &filled, companion, &mut request);
        request
    };
    let table = DifferenceTable::builtin();
    let mut of_their_own = Vec::new();
    let (mut checked, mut shaded) = (0, 0);
    for recipe in rustwx_models::built_in_plot_recipes() {
        if recipe.filled.selector.is_none() || (recipe.contours.is_none() && recipe.barbs_u.is_none()) { continue; }
        // A contour or a barb drawn from a difference of selectors, not a stored field, has nothing to stand in for it.
        if [&recipe.contours, &recipe.barbs_u, &recipe.barbs_v].into_iter().flatten().any(|spec| spec.selector.is_none()) { continue; }
        let (a, b) = (request(recipe, 1.0), request(recipe, 0.0));
        let companion = a.difference_field.is_some();
        let key = format!("d01-3km_{}", recipe.slug);
        let (drawn, ..) = difference_request(&a, &CapturedPanel::from_request(&b, None), &key,
            &DifferenceLabels::default(), table).unwrap();
        let title = drawn.title.clone().unwrap();
        let mine = quantity(recipe, false);
        for names in QUANTITIES {
            let named = names.iter().any(|name| title.contains(name));
            assert_eq!(named, names.contains(&mine), "{}: {title:?} is a difference of {mine}", recipe.slug);
        }
        if companion {
            // Differenced on its own field, in its units: the barb wind is the same shift in both runs' fill.
            let (own_a, own_b) = (a.difference_field.as_ref().unwrap(), b.difference_field.as_ref().unwrap());
            assert!(!title.contains("(kt)"), "{title}");
            assert_eq!(drawn.field.units, own_a.units, "{title}");
            let step = own_a.values[0] - own_b.values[0];
            assert!(step != 0.0 && drawn.field.values.iter().all(|value| (value - step).abs() < 1.0e-3),
                "{title}: {:?} against {step}", drawn.field.values);
            assert!(table.rows.iter().filter(|row| row.product == recipe.slug).all(|row| row.units == own_a.units),
                "{}: its bar's row is in the units of its own field", recipe.slug);
            of_their_own.push(title.clone());
        }
        // Run A's contours, its shaded ones too (updraft helicity over reflectivity), and its barbs are not differences.
        assert!(drawn.contours.is_empty() && drawn.contour_fills.is_empty() && drawn.wind_barbs.is_empty(), "{title}");
        checked += 1;
        shaded += usize::from(!a.contour_fills.is_empty());
    }
    assert!(checked >= 40 && shaded > 0, "{checked} maps of several fields, {shaded} with a shaded contour field");
    for title in ["Sea Level Pressure difference (hPa), A minus B", "500 hPa Height difference (si), A minus B"] {
        assert!(of_their_own.iter().any(|drawn| drawn == title), "{title}: {of_their_own:?}");
    }
}

/// An empty map of the snow on the ground said "No snowfall accumulated in this window" until 3.0.19.
#[test]
fn an_empty_snow_depth_map_speaks_of_the_ground_and_not_of_snowfall() {
    let note = |slug: &str| {
        let recipe = rustwx_models::plot_recipe(slug).unwrap_or_else(|| panic!("no recipe {slug}"));
        let selector = recipe.filled.selector.unwrap_or_else(|| panic!("{slug} has no selector"));
        super::rendering::empty_note_for_recipe(recipe, selector)
    };
    let zero = |text: &str| Some(rustwx_render::EmptyNote::Zero(text.into()));
    assert_eq!(note("snow_depth_total"), zero("No snow on the ground"));
    assert_eq!(note("snowfall_liquid_equivalent"), zero("No snowfall in this period"));
    // A spread of zero is agreement: a wet day on which every member gives the same amount read "No precipitation".
    assert_eq!(note("gefs_spr_6h_qpf_stddev"), zero("No spread: every member has the same value"));
    assert_eq!(note("gefs_avg_6h_qpf"), zero("No precipitation in this period"));
    // A kind of precipitation is named: "Not diagnosed anywhere at this time" did not say what was meant.
    assert_eq!(note("categorical_snow"), zero("No snow falling here at this time"));
    assert_eq!(note("fog_flag"), None);
}

/// Every map writes its units as a reader does: "W/m²" and never "W/m^2" or "kg m-1 s-1" (20 Dec 2026).
#[test]
fn every_map_writes_its_units_with_real_symbols() {
    let mut bad = Vec::new();
    for recipe in rustwx_models::built_in_plot_recipes() {
        let Some(selector) = recipe.filled.selector else { continue };
        let units = super::rendering::direct_fill_unit_conversion(recipe, selector).1.unwrap_or(selector.native_units());
        let drawn = rustwx_render::chrome_plan::display_units(units);
        let code = drawn.contains('^') || drawn.as_bytes().windows(2)
            .any(|w| w[0].is_ascii_alphabetic() && (w[1].is_ascii_digit() || w[1] == b'-'));
        if code { bad.push(format!("{}: {drawn}", recipe.slug)); }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
