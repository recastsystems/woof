//! The field map: every WRF variable a catalogue product actually reads,
//! paired with the MPAS history (or pinned init) variable carrying the same
//! quantity.
//!
//! What this does not do is invent a field the MPAS history does not carry. A
//! WRF variable with no MPAS source is simply absent, its products report
//! missing fields, and the absence is recorded in the emitted file's
//! `MPAS_ABSENT_WRF_FIELDS` attribute. A missing field is an output-stream gap
//! to fix upstream, never something to synthesize here.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rank {
    Surface,
    Mass3d,
    W3d,
    U3d,
    V3d,
    Soil,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldSource {
    History,
    Init,
    /// A value the WRF schema requires that MPAS has no equivalent for, and
    /// whose correct value is a constant, not an interpolation.
    Constant,
}

#[derive(Debug, Clone, Copy)]
pub struct FieldMapping {
    pub wrf_name: &'static str,
    pub mpas_name: Option<&'static str>,
    pub rank: Rank,
    pub units: &'static str,
    pub description: &'static str,
    pub source: FieldSource,
    pub note: &'static str,
}

const fn f(
    wrf_name: &'static str,
    mpas_name: Option<&'static str>,
    rank: Rank,
    units: &'static str,
    description: &'static str,
    source: FieldSource,
    note: &'static str,
) -> FieldMapping {
    FieldMapping {
        wrf_name,
        mpas_name,
        rank,
        units,
        description,
        source,
        note,
    }
}

/// MPAS-A v8.4.2 Registry.xml:1891-1896,2754-2756,3038-3040,
/// 3183-3185,3810-3812: native stream names for existing rendered quantities.
/// Legacy hex/WRF-derived history names remain the fallback; nothing is derived.
pub fn native_history_name(wrf_name: &str) -> Option<&'static str> {
    match wrf_name {
        "U" => Some("uReconstructZonal"),
        "V" => Some("uReconstructMeridional"),
        "T2" => Some("t2m"),
        "TSK" => Some("skintemp"),
        "PBLH" => Some("hpbl"),
        "SWDOWN" => Some("swdnb"),
        "OLR" => Some("olrtoa"),
        _ => None,
    }
}

pub static FIELD_MAP: &[FieldMapping] = &[
    // --- three-dimensional mass fields --------------------------------------
    f("T", Some("theta"), Rank::Mass3d, "K",
      "perturbation potential temperature theta-t0", FieldSource::History,
      "theta - 300 K; MPAS theta is the dry potential temperature"),
    f("PB", Some("pressure"), Rank::Mass3d, "Pa", "BASE STATE PRESSURE", FieldSource::History,
      "MPAS has no base/perturbation split; PB carries the full model pressure so P+PB is exactly it"),
    f("P", None, Rank::Mass3d, "Pa", "perturbation pressure", FieldSource::Constant,
      "identically zero; see PB"),
    f("QVAPOR", Some("qv"), Rank::Mass3d, "kg kg-1", "Water vapor mixing ratio", FieldSource::History, ""),
    f("QCLOUD", Some("qc"), Rank::Mass3d, "kg kg-1", "Cloud water mixing ratio", FieldSource::History, ""),
    f("QRAIN", Some("qr"), Rank::Mass3d, "kg kg-1", "Rain water mixing ratio", FieldSource::History, ""),
    f("QICE", Some("qi"), Rank::Mass3d, "kg kg-1", "Ice mixing ratio", FieldSource::History, ""),
    f("QSNOW", Some("qs"), Rank::Mass3d, "kg kg-1", "Snow mixing ratio", FieldSource::History, ""),
    f("QGRAUP", Some("qg"), Rank::Mass3d, "kg kg-1", "Graupel mixing ratio", FieldSource::History, ""),
    f("QNCLOUD", Some("nc"), Rank::Mass3d, "kg-1", "Cloud droplet number mixing ratio", FieldSource::History, "published moments only; never synthesized"),
    f("QNICE", Some("ni"), Rank::Mass3d, "kg-1", "Cloud ice number mixing ratio", FieldSource::History, ""),
    f("QNRAIN", Some("nr"), Rank::Mass3d, "kg-1", "Rain number mixing ratio", FieldSource::History, ""),
    f("QNSNOW", Some("ns"), Rank::Mass3d, "kg-1", "Snow number mixing ratio", FieldSource::History, ""),
    f("QNGRAUPEL", Some("ng"), Rank::Mass3d, "kg-1", "Graupel number mixing ratio", FieldSource::History, ""),
    f("QNHAIL", Some("nh"), Rank::Mass3d, "kg-1", "Hail number mixing ratio", FieldSource::History, ""),
    // P3 (mp_p3) alone carries these. Its one ice has no density or shape without them, so a converted P3 frame
    // without them can give no simulated radar field but REFL_10CM (gpuwm export-awips refuses it by name).
    f("QIR", Some("qir"), Rank::Mass3d, "kg kg-1", "Rime ice mass mixing ratio", FieldSource::History, SCHEME_ONLY),
    f("QIB", Some("qib"), Rank::Mass3d, "m3 kg-1", "Rime ice volume mixing ratio", FieldSource::History, SCHEME_ONLY),
    f("REFL_10CM", Some("refl10cm"), Rank::Mass3d, "dBZ", "Radar reflectivity (lambda = 10 cm)",
      FieldSource::History,
      "the model's own microphysics-time diagnostic; when the history carries it, reflectivity products read the model rather than the renderer's hydrometeor fallback"),
    f("U", Some("u_zonal"), Rank::U3d, "m s-1", "x-wind component", FieldSource::History,
      "earth-relative zonal wind, restaggered in x"),
    f("V", Some("v_meridional"), Rank::V3d, "m s-1", "y-wind component", FieldSource::History,
      "earth-relative meridional wind, restaggered in y"),
    f("W", Some("w"), Rank::W3d, "m s-1", "z-wind component", FieldSource::History, ""),
    f("PHB", Some("zgrid"), Rank::W3d, "m2 s-2", "base-state geopotential", FieldSource::Init,
      "g * zgrid from the pinned init file; MPAS is height based"),
    f("PH", None, Rank::W3d, "m2 s-2", "perturbation geopotential", FieldSource::Constant,
      "identically zero; see PHB"),
    // --- surface diagnostics ------------------------------------------------
    f("T2", Some("t2"), Rank::Surface, "K", "TEMP at 2 M", FieldSource::History, ""),
    f("Q2", Some("q2"), Rank::Surface, "kg kg-1", "QV at 2 M", FieldSource::History,
      "published bitwise by the history writer; native q2 carries occasional small negatives, so dewpoint consumers clamp at their own boundary"),
    f("PSFC", Some("surface_pressure"), Rank::Surface, "Pa", "SFC PRESSURE", FieldSource::History, ""),
    f("U10", Some("u10"), Rank::Surface, "m s-1", "U at 10 M", FieldSource::History, ""),
    f("V10", Some("v10"), Rank::Surface, "m s-1", "V at 10 M", FieldSource::History, ""),
    f("TSK", Some("tsk"), Rank::Surface, "K", "SURFACE SKIN TEMPERATURE", FieldSource::History, ""),
    f("HGT", Some("ter"), Rank::Surface, "m", "Terrain Height", FieldSource::History, ""),
    f("PBLH", Some("pblh"), Rank::Surface, "m", "PBL HEIGHT", FieldSource::History, ""),
    f("HFX", Some("hfx"), Rank::Surface, "W m-2", "UPWARD HEAT FLUX AT THE SURFACE", FieldSource::History, ""),
    f("LH", Some("lh"), Rank::Surface, "W m-2", "LATENT HEAT FLUX AT THE SURFACE", FieldSource::History, ""),
    f("QFX", Some("qfx"), Rank::Surface, "kg m-2 s-1", "UPWARD MOISTURE FLUX AT THE SURFACE", FieldSource::History, ""),
    f("SWDOWN", Some("swdown"), Rank::Surface, "W m-2", "DOWNWARD SHORT WAVE FLUX AT GROUND SURFACE", FieldSource::History, ""),
    f("GLW", Some("glw"), Rank::Surface, "W m-2", "DOWNWARD LONG WAVE FLUX AT GROUND SURFACE", FieldSource::History, ""),
    f("REFC", Some("refl10cm_max"), Rank::Surface, "dBZ", "COMPOSITE REFLECTIVITY (COLUMN MAXIMUM, LAMBDA = 10 CM)",
      FieldSource::History,
      "the model's own column-maximum reflectivity; MPAS-A writes it to the diagnostics stream (diag.*.nc), not to output, so a run that writes no 3-D refl10cm still delivers its radar picture"),
    f("CUPREC", Some("cuprec"), Rank::Surface, "mm s-1", "CONVECTIVE PRECIPITATION RATE", FieldSource::History,
      "the cumulus scheme's rain rate at the output time (MPAS-A output stream; absent when no cumulus scheme runs); REFC adds its reflectivity (convective_reflectivity)"),
    // --- precipitation accumulations ----------------------------------------
    f("RAINC", Some("rainc"), Rank::Surface, "mm", "ACCUMULATED TOTAL CUMULUS PRECIPITATION", FieldSource::History, ""),
    f("RAINNC", Some("rainnc"), Rank::Surface, "mm", "ACCUMULATED TOTAL GRID SCALE PRECIPITATION", FieldSource::History, ""),
    f("SNOWNC", Some("snownc"), Rank::Surface, "mm", "ACCUMULATED TOTAL GRID SCALE SNOW AND ICE", FieldSource::History, ""),
    f("GRAUPELNC", Some("graupelnc"), Rank::Surface, "mm", "ACCUMULATED TOTAL GRID SCALE GRAUPEL", FieldSource::History, ""),
    // --- hail ------------------------------------------------------------------
    // gpuwm-hex 0.6.x hexcore.hailcast writes ArWen's HAILCAST under HRRR's name and unit in the diagnostics stream
    // (hourly maximum, mm); hail_max_hailcast reads it.  Every field set: it is a surface product row.
    f("HAILCAST_DIAM_MAX", Some("HAILCAST_DIAM_MAX"), Rank::Surface, "mm", "MAX HAILCAST DIAMETER", FieldSource::History, ""),
    // The size distribution's largest hail, in metres as WRF and HRRR write it (hail_max_surface / hail_max_column
    // scale m to mm).  hexcore.hailcast writes HAIL_MAXK1 / HAIL_MAX2D itself in m; an MPAS run without it (MPAS-A,
    // RRFS-MPAS) carries TEMPO's own words in mm, read through [`alternate_carriers`] times 0.001.  THE BREAKAGE THIS
    // FIXES: these rows read TEMPO's mm words as metres, so a 25 mm stone drew and exported as 25 m (25,000 mm), and
    // as mpassit-only rows no hex render frame carried them at all.
    f("HAIL_MAXK1", Some("HAIL_MAXK1"), Rank::Surface, "m", "MAX HAIL DIAMETER AT THE LOWEST LEVEL", FieldSource::History, ""),
    f("HAIL_MAX2D", Some("HAIL_MAX2D"), Rank::Surface, "m", "MAX HAIL DIAMETER IN THE COLUMN", FieldSource::History, ""),
    // The run's largest of each, which the run-maximum hail maps read.  THE BREAKAGE THIS PREVENTS: the frame carried
    // each hour's maximum alone, so a hail swath over the whole run could not be drawn.
    f("HAILCAST_RUNMAX", Some("HAILCAST_RUNMAX"), Rank::Surface, "mm", "MAX HAILCAST DIAMETER SINCE THE RUN BEGAN", FieldSource::History, ""),
    f("HAIL_MAXK1_RUN", Some("HAIL_MAXK1_RUN"), Rank::Surface, "m", "MAX HAIL DIAMETER AT THE LOWEST LEVEL SINCE THE RUN BEGAN", FieldSource::History, ""),
    f("HAIL_MAX2D_RUN", Some("HAIL_MAX2D_RUN"), Rank::Surface, "m", "MAX HAIL DIAMETER IN THE COLUMN SINCE THE RUN BEGAN", FieldSource::History, ""),
    // --- land surface --------------------------------------------------------
    f("TSLB", Some("tslb"), Rank::Soil, "K", "SOIL TEMPERATURE", FieldSource::History, ""),
    f("SMOIS", Some("smois"), Rank::Soil, "m3 m-3", "SOIL MOISTURE", FieldSource::History, ""),
    f("LANDMASK", Some("landmask"), Rank::Surface, "1", "LAND MASK (1 FOR LAND, 0 FOR WATER)", FieldSource::Init,
      "units 1, not WRF's empty string: a CF reader (the engine's mapped NetCDF route) pins units, and an empty unit is no unit"),
    f("LU_INDEX", Some("ivgtyp"), Rank::Surface, "", "LAND USE CATEGORY", FieldSource::Init, ""),
    // Sea ice and snow ride the history (hex's ArWen backend publishes the
    // land surface's own xice, snow and snowh) so a hex frame can be a
    // regional model's initial and boundary surface, not only a picture.
    f("SEAICE", Some("xice"), Rank::Surface, "1", "SEA ICE FLAG", FieldSource::History,
      "fractional sea-ice cover, MPAS xice"),
    f("SNOW", Some("snow"), Rank::Surface, "kg m-2", "SNOW WATER EQUIVALENT", FieldSource::History, ""),
    // The column-maximum reflectivity MPAS writes to its diag stream. A run
    // whose history keeps no 3-D refl10cm (hex's 72 h TC run) otherwise had
    // no model reflectivity at all, and its maps were drawn from a
    // nearest-cell Python plane instead. WRF's own name for the same plane.
    f("REFD_MAX", Some("refl10cm_max"), Rank::Surface, "dBZ", "MAX REFLECTIVITY (column maximum)",
      FieldSource::History,
      "MPAS diag refl10cm_max, read from the history or its diag stream file"),
    // Top-of-atmosphere outgoing longwave: the hex history spelling `olr`,
    // MPAS-A's own `olrtoa` (diag stream) through native_history_name.
    f("OLR", Some("olr"), Rank::Surface, "W m-2", "TOA OUTGOING LONG WAVE", FieldSource::History, ""),
    f("SNOWH", Some("snowh"), Rank::Surface, "m", "PHYSICAL SNOW DEPTH", FieldSource::History, ""),
    // The model's own cloud fraction on its levels, where a history writes it (MPAS-A Registry `cldfrac`, the
    // radiation's cloud fraction; `--history-field cldfrac`): the cloud-cover charts read it first
    // (rw-wrfbatch push_level_cloud_cover). Absent from MPAS-A's default history stream.
    f("CLDFRA", Some("cldfrac"), Rank::Mass3d, "1", "CLOUD FRACTION", FieldSource::History, ""),
    // --- grid geometry the renderer reads ------------------------------------
    f("SINALPHA", None, Rank::Surface, "", "Local sine of map rotation", FieldSource::Constant,
      "0: the emitted U/V/U10/V10 are already earth-relative, so the renderer's grid-to-earth rotation must be the identity"),
    f("COSALPHA", None, Rank::Surface, "", "Local cosine of map rotation", FieldSource::Constant,
      "1; see SINALPHA"),
    // --- the MPASSIT field set (`--field-set mpassit`): every remaining variable
    // rrfs-workflow 570c81f fix/mpassit histlist_2d, histlist_3d and diaglist name,
    // under the WRF name MPASSIT writes it as, so a gathered RRFS frame carries what
    // UPP reads.  Only the mpassit set emits these rows ([`MPASSIT_ONLY`]).
    f("XLAND", Some("xland"), Rank::Surface, "1", "LAND MASK (1 FOR LAND, 2 FOR WATER)", FieldSource::History, "mpassit"),
    f("SNOWFALLAC", Some("snowfallac"), Rank::Surface, "mm", "RUN TOTAL SNOWFALL DEPTH", FieldSource::History, "mpassit"),
    f("SST", Some("sst"), Rank::Surface, "K", "SEA SURFACE TEMPERATURE", FieldSource::History, "mpassit"),
    f("RMOL", Some("rmol"), Rank::Surface, "m-1", "1/MONIN-OBUKHOV LENGTH", FieldSource::History, "mpassit"),
    f("BR", Some("br"), Rank::Surface, "1", "BULK RICHARDSON NUMBER IN SURFACE LAYER", FieldSource::History, "mpassit"),
    f("ALBEDO", Some("sfc_albedo"), Rank::Surface, "1", "SURFACE ALBEDO", FieldSource::History, "mpassit"),
    f("ZNT", Some("znt"), Rank::Surface, "m", "TIME-VARYING ROUGHNESS LENGTH", FieldSource::History, "mpassit"),
    f("UST", Some("ust"), Rank::Surface, "m s-1", "U* IN SIMILARITY THEORY", FieldSource::History, "mpassit"),
    f("ISLTYP", Some("isltyp"), Rank::Surface, "", "DOMINANT SOIL CATEGORY", FieldSource::History, "mpassit"),
    f("IVGTYP", Some("ivgtyp"), Rank::Surface, "", "DOMINANT VEGETATION CATEGORY", FieldSource::History, "mpassit"),
    f("VEGFRA", Some("vegfra"), Rank::Surface, "%", "VEGETATION FRACTION", FieldSource::History, "mpassit"),
    f("SHDMIN", Some("shdmin"), Rank::Surface, "%", "ANNUAL MIN VEG FRACTION", FieldSource::History, "mpassit"),
    f("SHDMAX", Some("shdmax"), Rank::Surface, "%", "ANNUAL MAX VEG FRACTION", FieldSource::History, "mpassit"),
    f("CANWAT", Some("canwat"), Rank::Surface, "kg m-2", "CANOPY WATER", FieldSource::History, "mpassit"),
    f("SNOWC", Some("snowc"), Rank::Surface, "1", "FLAG INDICATING SNOW COVERAGE (1 FOR SNOW COVER)", FieldSource::History, "mpassit"),
    f("ACSNOW", Some("snownc"), Rank::Surface, "kg m-2", "ACCUMULATED SNOW", FieldSource::History, "mpassit"),
    f("ACGRAUP", Some("graupelnc"), Rank::Surface, "kg m-2", "ACCUMULATED GRAUPEL", FieldSource::History, "mpassit"),
    f("SFROFF", Some("sfcrunoff"), Rank::Surface, "mm", "SURFACE RUNOFF", FieldSource::History, "mpassit"),
    f("MAVAIL", Some("mavail"), Rank::Surface, "1", "SURFACE MOISTURE AVAILABILITY", FieldSource::History, "mpassit"),
    f("ACFRAIN", Some("frainnc"), Rank::Surface, "mm", "ACCUMULATED FREEZING RAIN", FieldSource::History, "mpassit"),
    f("SNOWNCV", Some("snowncv"), Rank::Surface, "mm", "TIME-STEP NONCONVECTIVE SNOW AND ICE", FieldSource::History, "mpassit"),
    f("RAINNCV", Some("rainncv"), Rank::Surface, "mm", "TIME-STEP NONCONVECTIVE PRECIPITATION", FieldSource::History, "mpassit"),
    f("GRAUPELNCV", Some("graupelncv"), Rank::Surface, "mm", "TIME-STEP NONCONVECTIVE GRAUPEL", FieldSource::History, "mpassit"),
    f("PREC_ACC_C", Some("prec_acc_c"), Rank::Surface, "mm", "ACCUMULATED CUMULUS PRECIPITATION OVER THE BUCKET INTERVAL", FieldSource::History, "mpassit"),
    f("PREC_ACC_NC", Some("prec_acc_nc"), Rank::Surface, "mm", "ACCUMULATED GRID SCALE PRECIPITATION OVER THE BUCKET INTERVAL", FieldSource::History, "mpassit"),
    f("SNOW_ACC_NC", Some("snow_acc_nc"), Rank::Surface, "mm", "ACCUMULATED SNOW WATER EQUIVALENT OVER THE BUCKET INTERVAL", FieldSource::History, "mpassit"),
    f("REFL_10CM_1KM", Some("refl10cm_1km"), Rank::Surface, "dBZ", "1 KM AGL REFLECTIVITY (LAMBDA = 10 CM)", FieldSource::History, "mpassit"),
    f("REFD_MAX", Some("refl10cm_1km_max"), Rank::Surface, "dBZ", "MAX 1 KM AGL REFLECTIVITY OVER THE OUTPUT INTERVAL", FieldSource::History, "mpassit"),
    f("TH2", Some("th2m"), Rank::Surface, "K", "POT TEMP at 2 M", FieldSource::History, "mpassit"),
    // Only the grib2 sets emit these two ([`GRIB2_ONLY`]).
    f("GRDFLX", Some("grdflx"), Rank::Surface, "W m-2", "GROUND HEAT FLUX", FieldSource::History, "grib2"),
    f("LAI", Some("lai"), Rank::Surface, "m-2/m-2", "LEAF AREA INDEX", FieldSource::History, "grib2"),
    f("UP_HELI_MAX", Some("updraft_helicity_max"), Rank::Surface, "m2 s-2", "MAX UPDRAFT HELICITY 2-5 KM", FieldSource::History, "mpassit"),
    f("W_UP_MAX", Some("w_velocity_max"), Rank::Surface, "m s-1", "MAX UPDRAFT VELOCITY", FieldSource::History, "mpassit"),
    f("W_MIN", Some("w_velocity_min"), Rank::Surface, "m s-1", "MAX DOWNDRAFT VELOCITY", FieldSource::History, "mpassit"),
    f("W_MEAN", Some("w_velocity_mean"), Rank::Surface, "m s-1", "MEAN VERTICAL VELOCITY", FieldSource::History, "mpassit"),
    f("UP_HELI_MAX01", Some("updraft_helicity_max_01"), Rank::Surface, "m2 s-2", "MAX UPDRAFT HELICITY 0-1 KM", FieldSource::History, "mpassit"),
    f("UP_HELI_MAX16", Some("updraft_helicity_max_16"), Rank::Surface, "m2 s-2", "MAX UPDRAFT HELICITY 1-6 KM", FieldSource::History, "mpassit"),
    f("UP_HELI_MAX0_15", Some("updraft_helicity_max0_15"), Rank::Surface, "m2 s-2", "MAX UPDRAFT HELICITY", FieldSource::History, "mpassit"),
    f("UP_HELI_MAX05_15", Some("updraft_helicity_max05_15"), Rank::Surface, "m2 s-2", "MAX UPDRAFT HELICITY", FieldSource::History, "mpassit"),
    f("UP_HELI_MAX02", Some("updraft_helicity_max_02"), Rank::Surface, "m2 s-2", "MAX UPDRAFT HELICITY 0-2 KM", FieldSource::History, "mpassit"),
    f("UP_HELI_MAX03", Some("updraft_helicity_max_03"), Rank::Surface, "m2 s-2", "MAX UPDRAFT HELICITY 0-3 KM", FieldSource::History, "mpassit"),
    f("UP_HELI_MIN01", Some("updraft_helicity_min_01"), Rank::Surface, "m2 s-2", "MIN UPDRAFT HELICITY 0-1 KM", FieldSource::History, "mpassit"),
    f("UP_HELI_MIN16", Some("updraft_helicity_min_16"), Rank::Surface, "m2 s-2", "MIN UPDRAFT HELICITY 1-6 KM", FieldSource::History, "mpassit"),
    f("UP_HELI_MIN0_15", Some("updraft_helicity_min0_15"), Rank::Surface, "m2 s-2", "MIN UPDRAFT HELICITY", FieldSource::History, "mpassit"),
    f("UP_HELI_MIN05_15", Some("updraft_helicity_min05_15"), Rank::Surface, "m2 s-2", "MIN UPDRAFT HELICITY", FieldSource::History, "mpassit"),
    f("UP_HELI_MIN02", Some("updraft_helicity_min_02"), Rank::Surface, "m2 s-2", "MIN UPDRAFT HELICITY 0-2 KM", FieldSource::History, "mpassit"),
    f("UP_HELI_MIN03", Some("updraft_helicity_min_03"), Rank::Surface, "m2 s-2", "MIN UPDRAFT HELICITY 0-3 KM", FieldSource::History, "mpassit"),
    f("WIND02MAX", Some("wind02_max"), Rank::Surface, "m s-1", "MAX 0-2 KM WIND SPEED", FieldSource::History, "mpassit"),
    f("SPD02INTMAX", Some("wind02_integral_max"), Rank::Surface, "m2 s-1", "MAX 0-2 KM INTEGRATED WIND SPEED", FieldSource::History, "mpassit"),
    f("WSPD10MAX", Some("wind_speed_10m_max"), Rank::Surface, "m s-1", "MAX 10 M WIND SPEED", FieldSource::History, "mpassit"),
    f("SPDUV10MEAN", Some("wind_speed_10m_mean"), Rank::Surface, "m s-1", "MEAN 10 M WIND SPEED", FieldSource::History, "mpassit"),
    f("U10MEAN", Some("u10m_mean"), Rank::Surface, "m s-1", "MEAN U AT 10 M", FieldSource::History, "mpassit"),
    f("V10MEAN", Some("v10m_mean"), Rank::Surface, "m s-1", "MEAN V AT 10 M", FieldSource::History, "mpassit"),
    f("SWDDIR", Some("swddir"), Rank::Surface, "W m-2", "SHORTWAVE SURFACE DOWNWARD DIRECT IRRADIANCE", FieldSource::History, "mpassit"),
    f("SWDDNI", Some("swddni"), Rank::Surface, "W m-2", "SHORTWAVE SURFACE DOWNWARD DIRECT NORMAL IRRADIANCE", FieldSource::History, "mpassit"),
    f("SWDDIF", Some("swddif"), Rank::Surface, "W m-2", "SHORTWAVE SURFACE DOWNWARD DIFFUSE IRRADIANCE", FieldSource::History, "mpassit"),
    f("SWUPT", Some("swupt"), Rank::Surface, "W m-2", "INSTANTANEOUS UPWELLING SHORTWAVE FLUX AT TOP", FieldSource::History, "mpassit"),
    // OLR has no mpassit row of its own: the every-set OLR row already reads MPASSIT's `olrtoa` first
    // (native_history_name), then hex's `olr`. THE BREAKAGE THIS PREVENTS (8 Dec 2026): with a second OLR row from
    // `olrtoa` here, a history beside a diag stream carrying `olrtoa` stopped the mpassit conversion with
    // "duplicate variable name 'OLR'".
    f("QVGRAUPEL", Some("volg"), Rank::Mass3d, "m3 kg-1", "Graupel particle volume mixing ratio", FieldSource::History, "mpassit"),
    f("QNWFA", Some("nwfa"), Rank::Mass3d, "kg-1", "water-friendly aerosol number concentration", FieldSource::History, "mpassit"),
    f("QNIFA", Some("nifa"), Rank::Mass3d, "kg-1", "ice-friendly aerosol number concentration", FieldSource::History, "mpassit"),
    // Not MPASSIT-only: a render frame carries it too where the history has it, for the cloud-cover charts.
    f("CLDFRA_BL", Some("cldfrac_bl"), Rank::Mass3d, "1", "boundary-layer cloud fraction", FieldSource::History, ""),
    f("QKE", Some("qke"), Rank::Mass3d, "m2 s-2", "twice the turbulent kinetic energy", FieldSource::History, "mpassit"),
    f("EL_PBL", Some("el_pbl"), Rank::Mass3d, "m", "mixing length", FieldSource::History, "mpassit"),
];

/// WRF variables some catalogue product wants that the port's history stream
/// does not carry. Gaps to file against the output stream, not things to
/// synthesize.
pub static ABSENT_WRF_FIELDS: &[(&str, &str, &str)] = &[
    ("UP_HELI_MAX", "maximum updraught helicity",
     "not in the port history stream; blocks composite_reflectivity_uh"),
    ("WSPD10MAX", "maximum 10 m wind speed",
     "not in the port history stream; the gust product has no store selector in any WRF lane anyway"),
    ("OLR", "top-of-atmosphere outgoing longwave",
     "not in the port history stream; blocks the OLR raw-extra plane"),
    ("SST", "sea surface temperature",
     "not in the port history stream: hex carries no ocean model, so the water skin temperature TSK is the SST the run was initialised with, and a consumer takes SST from TSK over water by a named policy (the engine's hex-global profile does)"),
    ("RAINSH", "shallow-cumulus precipitation accumulation",
     "the pinned suite runs Grell-Freitas with no separate shallow bucket; total precipitation is RAINC + RAINNC and is complete"),
];

/// How a product conversion carries each field onto the render grid
/// (`crate::remap`).  Metadata, not code paths: a new history field takes
/// the class of what it physically is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemapClass {
    /// Continuous state: barycentric on the mesh's Delaunay triangles.
    Linear,
    /// Accumulations: first-order area-conservative.
    Conservative,
    /// Categories and land-only arrays: the cell's own value.
    Nearest,
}

impl RemapClass {
    pub fn label(self) -> &'static str {
        match self {
            RemapClass::Linear => "linear",
            RemapClass::Conservative => "conservative",
            RemapClass::Nearest => "nearest",
        }
    }
}

/// Accumulated water: a pixel must carry the area mean of what fell on it,
/// and the window's integral must be the mesh's.
pub static CONSERVATIVE_FIELDS: &[&str] = &[
    "RAINC", "RAINNC", "SNOWNC", "GRAUPELNC", "ACSNOW", "ACGRAUP", "SFROFF", "ACFRAIN", "PREC_ACC_C",
    "PREC_ACC_NC", "SNOW_ACC_NC", "SNOWFALLAC", "RAINNCV", "SNOWNCV", "GRAUPELNCV",
];

/// Categories have no average; soil arrays carry placeholders over water
/// that a blend would smear into the coast.
pub static NEAREST_FIELDS: &[&str] = &["LANDMASK", "LU_INDEX", "TSLB", "SMOIS", "XLAND", "ISLTYP", "IVGTYP"];

/// Interval maxima of a size: a pixel takes its cell's own value, so a stone's peak is not averaged away
/// against the cells around it that hold none (a linear blend lowered a lone 50 mm cell; a conservative one
/// would spread it).  They are in mm or m, so the accumulation rule (mm is conservative) names them apart.
///
/// The echo and the updraft helicity are read for their peaks too: a storm's core, the highest level of a column, the
/// strongest rotation of an interval. THE BREAKAGE THIS PREVENTS (3 km, 20 Aug 2026 18:30Z, Florida): between three cells
/// the area of 40 dBZ came out 5 % and that of 50 dBZ 13 % too small, and from a volume smoothed level by level 16 % and
/// 25 %; the strongest updraft helicity fell from 60 to 37 m2 s-2. ArWen draws its own cells, so a set of both engines
/// gave the hex members fewer strong storms. The whole volume is here, not the column maximum alone: a map that takes
/// the maximum of the frame's volume and one that reads REFC show the same cell.
pub static PEAK_FIELDS: &[&str] = &["HAILCAST_DIAM_MAX", "HAIL_MAXK1", "HAIL_MAX2D", "HAILCAST_RUNMAX", "HAIL_MAXK1_RUN",
    "HAIL_MAX2D_RUN", "REFC", "REFD_MAX", "REFL_10CM", "UP_HELI_MAX", "UP_HELI_MAX01", "UP_HELI_MAX02", "UP_HELI_MAX03"];

/// The peaks NOAA's MPASSIT interpolates between cells. The `mpassit` set is the frame NOAA's post-processing reads, so
/// there they stay linear.
pub static MPASSIT_LINEAR_PEAKS: &[&str] = &["REFC", "REFD_MAX", "REFL_10CM", "UP_HELI_MAX", "UP_HELI_MAX01",
    "UP_HELI_MAX02", "UP_HELI_MAX03"];

/// Further MPAS carriers of a WRF variable, each with the factor that brings it to the row's unit, tried in
/// order when the row's own carrier (and [`native_history_name`]) is in neither the history nor its diag file.
pub fn alternate_carriers(wrf_name: &str) -> &'static [(&'static str, f32)] {
    match wrf_name {
        // TEMPO's own size-distribution words (RRFS-MPAS / MPAS-A Registry, units "mm"), the largest of each
        // diagnostics window: mm to the row's m.
        "HAIL_MAXK1" => &[("max_hail_diameter_sfc_acc", 0.001)],
        "HAIL_MAX2D" => &[("max_hail_diameter_column_acc", 0.001)],
        _ => &[],
    }
}

/// The factor that brings a row's own carrier to the row's unit: 1 but where the MPAS model writes the quantity in
/// another unit than the WRF field it stands for.
///
/// THE BREAKAGE THIS PREVENTS (hex 0.7.6 release walk, 8 Dec 2026, a 3 km hrrrv5 run over Montana): the RRFS-MPAS
/// RUC land model accumulates `snowfallac` in metres of snow (its new-snow depth `newsn`, compared with metre
/// thresholds in the same routine; the Registry labels it "mm"), while WRF's RUC keeps SNOWFALLAC in mm
/// (module_sf_ruclsm.F scales it by 1.0e-3 where it compares it with metres) and the renderer's snowfall_window
/// reads mm, as does the RRFS UPP field set (rw-grib2export rrfs_upp GSD_ACM_SNOD, SNOWFALLAC / 1000 to metres).
/// The plane went through as it stood, so 51 mm of snow drew as 0.05 mm, under the first 0.1 in bin, every hrrrv5
/// snowfall_window map said no snowfall had accumulated where up to 4.7 mm of liquid fell as snow, and the GRIB
/// snow-depth accumulation was 1000 times small. Every reader takes the frame's SNOWFALLAC, so it is scaled once, here.
pub fn carrier_factor(wrf_name: &str, mpas_name: &str) -> f32 {
    match (wrf_name, mpas_name) {
        ("SNOWFALLAC", "snowfallac") => 1000.0,
        _ => 1.0,
    }
}

/// The note that marks a row one microphysics scheme alone carries. A history of any other scheme is not short of
/// it, so it is not named among the absent fields, and that history converts to the bytes it always did.
pub const SCHEME_ONLY: &str = "one scheme's own";

/// `absent` without the rows of schemes this history does not run.
pub fn missed(mut absent: Vec<String>) -> Vec<String> {
    absent.retain(|name| !FIELD_MAP.iter().any(|row| row.note == SCHEME_ONLY && row.wrf_name == name));
    absent
}

/// The note that marks a row only the `mpassit` field set emits, so the
/// `full` and `surface` render frames keep exactly the fields they had.
pub const MPASSIT_ONLY: &str = "mpassit";

/// The note of a row only the `grib2` and `grib2-surface` sets emit.
pub const GRIB2_ONLY: &str = "grib2";

/// The mpassit rows the grib2 sets emit too: the surface fields a GRIB2 file of a forecast carries and a rendered
/// frame has no use for.
///
/// THE BREAKAGE THIS PREVENTS (hex 0.7.15, a 120 km global run, 16 Dec 2026): the GRIB2 export of a hex frame left out
/// the 2 m potential temperature, snow cover, ground heat flux, vegetation fraction, roughness length and leaf area
/// index that the history held, because the `full` frame it is made from does not carry them.
pub static GRIB2_ROWS: &[&str] = &["XLAND", "ALBEDO", "ZNT", "UST", "IVGTYP", "VEGFRA", "SHDMIN", "SHDMAX", "CANWAT",
    "SNOWC", "TH2"];

/// The set a grib2 set adds its rows to: `grib2` is `full` and them, `grib2-surface` is `surface` and them.
fn base_field_set(field_set: &str) -> &str {
    match field_set {
        "grib2" => "full",
        "grib2-surface" => "surface",
        other => other,
    }
}

/// Under `--remap cells` every field keeps its cell's own value (a picture of the mesh's cells) except these: the
/// model-level winds, whose curl the renderer takes for vorticity. Differentiating a field that is constant over
/// each cell gives spikes along the cell edges that depend on the grid it was sampled on (check 2: the hex route's
/// 500 hPa vorticity agreed with its own PNG on 56-67 % of pixels, and each window showed a different texture),
/// so they come in barycentric over the mesh's own triangles: a field the mesh defines, whose derivative is the
/// same on every window.
pub static CELL_LINEAR_FIELDS: &[&str] = &["U", "V"];

pub fn remap_class(wrf_name: &str) -> RemapClass {
    if CONSERVATIVE_FIELDS.contains(&wrf_name) {
        RemapClass::Conservative
    } else if NEAREST_FIELDS.contains(&wrf_name) || PEAK_FIELDS.contains(&wrf_name) {
        RemapClass::Nearest
    } else {
        RemapClass::Linear
    }
}

/// [`remap_class`] of a row in the field set asked for.
pub fn remap_class_in(field_set: &str, wrf_name: &str) -> RemapClass {
    if field_set == "mpassit" && MPASSIT_LINEAR_PEAKS.contains(&wrf_name) {
        RemapClass::Linear
    } else {
        remap_class(wrf_name)
    }
}

/// The named field sets. A global 0.25 degree window carries four million
/// points per level, so the surface set keeps only what the surface,
/// precipitation, MSLP, precipitable-water and 100 m wind products read -- which is the
/// accurate content of a coarse overview anyway.
pub fn field_set_allows(field_set: &str, mapping: &FieldMapping) -> bool {
    // Interval-max updraft helicity (MPAS updraft_helicity_max 2-5 km; RRFS and hex 0-1, 0-2, 0-3 km) is a surface
    // map deliverable, so it rides every set. THE BREAKAGE THIS PREVENTS: as mpassit-only rows no hex export
    // (full or surface) carried any updraft helicity, so no hex run could draw a UH map.
    if matches!(mapping.wrf_name, "UP_HELI_MAX" | "UP_HELI_MAX01" | "UP_HELI_MAX02" | "UP_HELI_MAX03") {
        return true;
    }
    let asked = field_set;
    let field_set = base_field_set(asked);
    if mapping.note == GRIB2_ONLY || (mapping.note == MPASSIT_ONLY && GRIB2_ROWS.contains(&mapping.wrf_name)) {
        if asked != field_set {
            return true;
        }
    }
    if mapping.note == GRIB2_ONLY {
        return false;
    }
    if mapping.note == MPASSIT_ONLY {
        return field_set == "mpassit";
    }
    // MPASSIT's own field list has no such row.
    if mapping.note == SCHEME_ONLY && field_set == "mpassit" {
        return false;
    }
    // MPASSIT and NOAA's RRFS UPP read REFD_MAX as the hourly maximum 1 km reflectivity (`refl10cm_1km_max`, the
    // mpassit row; rrfs_upp MAX_REF_ON_SPEC_HGT_LVL_ABOVE_GRND_1km), and the instantaneous column maximum
    // `refl10cm_max` reaches that frame as REFC. The every-set REFD_MAX row from `refl10cm_max` stays out of the
    // mpassit set by name. THE BREAKAGE THIS PREVENTS (hex 0.7.6 / gpuwm 3.0.14 release, 8 Dec 2026): a history whose
    // diag stream carries both words (every hrrrv5 run) stopped the mpassit conversion with "duplicate variable name
    // 'REFD_MAX'", so rw_rrfs_upp had no frame to write.
    if field_set == "mpassit" && mapping.wrf_name == "REFD_MAX" && mapping.mpas_name == Some("refl10cm_max") {
        return false;
    }
    match field_set {
        "full" | "mpassit" => true,
        // REFL_10CM rides in the surface set because its consumer product --
        // composite reflectivity, the MRMS-comparable quantity -- is a
        // surface-deliverable map even though the carrier is 3-D.
        // QCLOUD and QICE ride for the same reason: low, mid and high cloud
        // cover (the maps and the point forecast's cloud planes) are surface
        // deliverables read from them. THE BREAKAGE THIS PREVENTS: wrf-core's
        // cloudfrac reads a missing QCLOUD/QICE as zero, so every cloud-cover
        // map of a surface export (the WOOF site's hex runs) drew clear sky,
        // and a hex run's point forecast had no cloud. The model's own cloud fractions ride for the same maps, which
        // read them before any diagnosis (rw-wrfbatch push_level_cloud_cover).
        // QRAIN, QSNOW and QGRAUP ride for the visibility, the precipitation type and the snowfall by type, all surface
        // maps read from them. THE BREAKAGE THIS PREVENTS: a surface export drew no visibility map, and the ensemble's
        // counted the absent rain and snow as none: over New York in the snow of 3 Feb 2026 06Z, clear air.
        "surface" => matches!(
            mapping.wrf_name,
            "T" | "P" | "PB" | "QVAPOR" | "PH" | "PHB" | "U" | "V" | "W" | "REFL_10CM" | "QCLOUD" | "QRAIN" | "QICE"
                | "QSNOW" | "QGRAUP" | "CLDFRA" | "CLDFRA_BL"
        ) || matches!(mapping.rank, Rank::Surface | Rank::Soil),
        _ => true,
    }
}

pub fn field_set_is_known(field_set: &str) -> bool {
    matches!(field_set, "full" | "surface" | "mpassit" | "grib2" | "grib2-surface" | RECORD_FIELD_SET)
}

/// The field set a kept store is converted with: every row `full` writes, plus every other plane the history and its
/// diag stream carry, as itself (`history::record_planes`), so a store can draw what the model wrote and not only
/// what today's product list reads.
pub const RECORD_FIELD_SET: &str = "record";

#[cfg(test)]
mod tests {
    use super::*;

    /// P3's rime fields ride the full set, never the surface or mpassit one, and their absence from another scheme's
    /// history is not an absence.
    #[test]
    fn one_schemes_rows_are_carried_but_never_missed() {
        for name in ["QIR", "QIB"] {
            let row = mapping(name);
            assert!(field_set_allows("full", row) && field_set_allows(RECORD_FIELD_SET, row));
            assert!(!field_set_allows("surface", row) && !field_set_allows("mpassit", row));
        }
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(missed(names(&["QIB", "QNHAIL", "QIR"])), names(&["QNHAIL"]));
    }

    fn mapping(wrf_name: &str) -> &'static FieldMapping {
        FIELD_MAP
            .iter()
            .find(|m| m.wrf_name == wrf_name)
            .unwrap_or_else(|| panic!("{wrf_name} is not mapped; the obs referee's model bundle refuses frames without it"))
    }

    #[test]
    fn export_carriers_survive_conversion_field_sets() {
        for name in ["P", "PB", "PH", "PHB", "QVAPOR", "W", "U", "V", "T", "HGT", "QCLOUD", "QICE", "QRAIN", "QSNOW",
                     "QGRAUP"] {
            let row = FIELD_MAP.iter().find(|row| row.wrf_name == name).unwrap();
            assert!(field_set_allows("full", row), "full lost {name}");
            assert!(field_set_allows("surface", row), "surface lost {name}");
        }
    }

    #[test]
    fn every_accumulation_is_conservative_and_every_category_nearest() {
        for m in FIELD_MAP {
            let class = remap_class(m.wrf_name);
            if m.units == "mm" && !PEAK_FIELDS.contains(&m.wrf_name) {
                assert_eq!(class, RemapClass::Conservative, "{} is an accumulation", m.wrf_name);
            }
            if m.units.is_empty() && m.source != FieldSource::Constant {
                assert_eq!(class, RemapClass::Nearest, "{} is a category", m.wrf_name);
            }
        }
        assert_eq!(remap_class("T2"), RemapClass::Linear);
        assert_eq!(remap_class("PBLH"), RemapClass::Linear);
    }

    #[test]
    fn q2_is_a_mapped_surface_history_field() {
        let q2 = mapping("Q2");
        assert_eq!(q2.mpas_name, Some("q2"));
        assert_eq!(q2.rank, Rank::Surface);
        assert_eq!(q2.source, FieldSource::History);
        assert!(field_set_allows("surface", q2));
    }

    #[test]
    fn refl_10cm_is_a_mapped_mass3d_history_field_in_both_sets() {
        let refl = mapping("REFL_10CM");
        assert_eq!(refl.mpas_name, Some("refl10cm"));
        assert_eq!(refl.rank, Rank::Mass3d);
        assert_eq!(refl.source, FieldSource::History);
        assert!(field_set_allows("surface", refl));
        assert!(field_set_allows("full", refl));
    }

    #[test]
    fn the_declared_absent_list_no_longer_names_the_mapped_pair() {
        for (name, _, _) in ABSENT_WRF_FIELDS {
            assert_ne!(*name, "Q2");
            assert_ne!(*name, "REFL_10CM");
        }
    }
}

/// The convective Z-R relation, Z = A R^B (Z in mm^6 m^-3, R in mm h^-1): the WSR-88D
/// default convective relation, Z = 300 R^1.4 (Fulton et al. 1998, Wea. Forecasting 13).
pub const CONVECTIVE_ZR_A: f64 = 300.0;
pub const CONVECTIVE_ZR_B: f64 = 1.4;
/// Below this a resolved REFC carries no echo (MPAS-A's diagnostic floor is -35 dBZ).
const NO_ECHO_DBZ: f64 = -30.0;

/// Adds the parameterised convection's reflectivity to the resolved composite reflectivity, cell by
/// cell: REFC = 10 log10(Z_resolved + 300 R^1.4), R the cumulus scheme's rain rate (`CUPREC`, mm/s,
/// as mm/h).  A cell the cumulus scheme does not rain on keeps its value exactly.  Returns how many
/// cells changed.
///
/// THE BREAKAGE THIS PREVENTS (WOOF Hex with Regional, the recorded run, 2026-10-28 20Z): on a
/// 120 km mesh the storms are the cumulus scheme's, and its rain makes no hydrometeors, so the
/// microphysics-only REFC drew nothing over Minnesota and Wisconsin while MRMS had a 55-65 dBZ
/// line; the same frame with this term draws 20-30 dBZ there.  Post-processors add the same term
/// (NCEP's UPP adds a convective reflectivity from the convective rain rate to its composite).
pub fn add_convective_reflectivity(refc: &mut [f32], cuprec_mm_per_s: &[f32]) -> usize {
    let mut changed = 0;
    for (dbz, rate) in refc.iter_mut().zip(cuprec_mm_per_s) {
        let rate = f64::from(*rate);
        if !(rate > 0.0) || !rate.is_finite() {
            continue;
        }
        let r = rate * 3600.0;
        let z_conv = CONVECTIVE_ZR_A * r.powf(CONVECTIVE_ZR_B);
        let resolved = f64::from(*dbz);
        let z_resolved = if resolved.is_finite() && resolved > NO_ECHO_DBZ {
            10f64.powf(resolved / 10.0)
        } else {
            0.0
        };
        let combined = 10.0 * (z_resolved + z_conv).log10();
        if combined.is_finite() && (resolved.is_nan() || combined > resolved) {
            *dbz = combined as f32;
            changed += 1;
        }
    }
    changed
}

#[cfg(test)]
mod convective_tests {
    use super::*;

    #[test]
    fn no_cumulus_rain_leaves_refc_exactly() {
        let mut refc = vec![-35.0f32, 12.5, 41.0];
        assert_eq!(add_convective_reflectivity(&mut refc, &[0.0, 0.0, -1.0]), 0);
        assert_eq!(refc, vec![-35.0, 12.5, 41.0]);
    }

    #[test]
    fn convective_rain_alone_gives_its_z_r_reflectivity() {
        // 2.32 mm/h, the strongest cumulus rate over MN/WI at 20Z: 300 * 2.32^1.4 -> 29.9 dBZ.
        let mut refc = vec![-35.0f32];
        add_convective_reflectivity(&mut refc, &[2.32 / 3600.0]);
        assert!((refc[0] - 29.9).abs() < 0.05, "{}", refc[0]);
        // 10 mm/h: 10 log10(300 * 10^1.4) = 38.8 dBZ.
        let mut refc = vec![-35.0f32];
        add_convective_reflectivity(&mut refc, &[10.0 / 3600.0]);
        assert!((refc[0] - 38.77).abs() < 0.05, "{}", refc[0]);
    }

    #[test]
    fn resolved_and_convective_echoes_add_in_linear_z() {
        // 30 dBZ resolved + 30 dBZ convective = 33.0 dBZ.
        let r = (1000.0f64 / 300.0).powf(1.0 / 1.4); // mm/h giving Z = 1000
        let mut refc = vec![30.0f32];
        add_convective_reflectivity(&mut refc, &[(r / 3600.0) as f32]);
        assert!((refc[0] - 33.01).abs() < 0.02, "{}", refc[0]);
    }

    #[test]
    fn cuprec_is_mapped_and_read_with_the_surface_set() {
        let m = FIELD_MAP.iter().find(|m| m.wrf_name == "CUPREC").expect("CUPREC is mapped");
        assert_eq!(m.mpas_name, Some("cuprec"));
        assert!(field_set_allows("surface", m));
    }
}

#[cfg(test)]
mod hail_tests {
    use super::*;

    fn row_of(name: &str) -> &'static FieldMapping {
        FIELD_MAP.iter().find(|m| m.wrf_name == name).unwrap_or_else(|| panic!("{name} is not mapped"))
    }

    /// THE BREAKAGE THIS GUARDS: TEMPO's hail words are mm and the WRF rows are m; read as metres a 25 mm stone
    /// drew as 25 m.  Each hail row states its unit, hex's own carriers come first, and TEMPO's mm words are brought
    /// to m; HAILCAST stays in mm (HRRR's unit for it), and every hail maximum keeps its peak.
    #[test]
    fn hail_rows_state_their_units_and_bring_tempo_mm_to_m() {
        assert_eq!(row_of("HAILCAST_DIAM_MAX").units, "mm");
        assert_eq!(row_of("HAILCAST_DIAM_MAX").mpas_name, Some("HAILCAST_DIAM_MAX"));
        for (name, tempo) in [("HAIL_MAXK1", "max_hail_diameter_sfc_acc"), ("HAIL_MAX2D", "max_hail_diameter_column_acc")] {
            let row = row_of(name);
            assert_eq!((row.units, row.mpas_name), ("m", Some(name)), "{name}: hex's own words, in m, first");
            assert_eq!(alternate_carriers(name), &[(tempo, 0.001_f32)], "{name}: TEMPO's mm words times 0.001");
            for set in ["full", "surface", "mpassit"] {
                assert!(field_set_allows(set, row), "{name} rides the {set} set");
            }
        }
        for (name, units) in [("HAILCAST_RUNMAX", "mm"), ("HAIL_MAXK1_RUN", "m"), ("HAIL_MAX2D_RUN", "m")] {
            let row = row_of(name);
            assert_eq!((row.units, row.mpas_name), (units, Some(name)), "{name}: the run's largest");
            assert!(field_set_allows("full", row), "{name} rides the full set");
        }
        for name in ["HAILCAST_DIAM_MAX", "HAIL_MAXK1", "HAIL_MAX2D", "HAILCAST_RUNMAX", "HAIL_MAXK1_RUN", "HAIL_MAX2D_RUN"] {
            assert!(PEAK_FIELDS.contains(&name) && !MPASSIT_LINEAR_PEAKS.contains(&name), "{name}");
        }
        for name in PEAK_FIELDS {
            row_of(name);
            assert_eq!(remap_class(name), RemapClass::Nearest, "{name} keeps its peak");
        }
        assert!(alternate_carriers("T2").is_empty());
    }
}

#[cfg(test)]
mod storm_peak_tests {
    use super::*;

    /// Every echo and updraft helicity row a map reads keeps its cell's own value, in every set but NOAA's own, whose
    /// interpolation it follows. Fails before: all of them were blended between the cells around a map point.
    #[test]
    fn echo_and_rotation_keep_the_cells_own_value() {
        for name in ["REFC", "REFD_MAX", "REFL_10CM", "UP_HELI_MAX", "UP_HELI_MAX01", "UP_HELI_MAX02", "UP_HELI_MAX03"] {
            for set in ["full", "surface", "grib2", "grib2-surface", RECORD_FIELD_SET] {
                assert_eq!(remap_class_in(set, name), RemapClass::Nearest, "{name} in {set}");
            }
            assert_eq!(remap_class_in("mpassit", name), RemapClass::Linear, "{name} as MPASSIT writes it");
        }
        assert_eq!(remap_class_in("mpassit", "HAIL_MAX2D"), RemapClass::Nearest);
        assert_eq!(remap_class_in("mpassit", "RAINNC"), RemapClass::Conservative);
    }
}

#[cfg(test)]
mod field_set_target_tests {
    use super::*;

    /// No field set writes two rows to one WRF name: the frame writer refuses a duplicate variable, so a second row
    /// for a name stops every conversion of that set whose history carries both carriers.
    #[test]
    fn no_field_set_writes_two_rows_to_one_name() {
        for set in ["full", "surface", "mpassit", RECORD_FIELD_SET] {
            let mut seen = std::collections::BTreeMap::new();
            for row in FIELD_MAP.iter().filter(|row| field_set_allows(set, row)) {
                if let Some(first) = seen.insert(row.wrf_name, row.mpas_name) {
                    panic!("{set} writes {} twice: from {:?} and {:?}", row.wrf_name, first, row.mpas_name);
                }
            }
        }
    }

    /// MPASSIT / RRFS UPP: REFD_MAX is the hourly maximum 1 km reflectivity; the column maximum is REFC.
    #[test]
    fn the_mpassit_set_takes_refd_max_from_the_1_km_hourly_maximum() {
        let rows: Vec<_> = FIELD_MAP.iter().filter(|row| field_set_allows("mpassit", row)).collect();
        let refd: Vec<_> = rows.iter().filter(|row| row.wrf_name == "REFD_MAX").map(|row| row.mpas_name).collect();
        assert_eq!(refd, vec![Some("refl10cm_1km_max")]);
        let refc: Vec<_> = rows.iter().filter(|row| row.wrf_name == "REFC").map(|row| row.mpas_name).collect();
        assert_eq!(refc, vec![Some("refl10cm_max")]);
        // the other sets keep what they had
        let full: Vec<_> = FIELD_MAP.iter().filter(|row| field_set_allows("full", row) && row.wrf_name == "REFD_MAX")
            .map(|row| row.mpas_name).collect();
        assert_eq!(full, vec![Some("refl10cm_max")]);
    }
}

#[cfg(test)]
mod grib2_field_set_tests {
    use super::*;

    /// A grib2 set is its base set and the surface rows a GRIB2 file carries, each WRF name once.
    #[test]
    fn a_grib2_set_adds_its_rows_to_the_set_it_is_named_for() {
        for (set, base) in [("grib2", "full"), ("grib2-surface", "surface")] {
            assert!(field_set_is_known(set));
            let mut names = std::collections::BTreeSet::new();
            for row in FIELD_MAP {
                let added = row.note == GRIB2_ONLY || (row.note == MPASSIT_ONLY && GRIB2_ROWS.contains(&row.wrf_name));
                assert_eq!(field_set_allows(set, row), added || field_set_allows(base, row), "{set} {}", row.wrf_name);
                if field_set_allows(set, row) {
                    assert!(names.insert(row.wrf_name), "{set} writes {} twice", row.wrf_name);
                }
            }
            for name in GRIB2_ROWS.iter().chain(&["GRDFLX", "LAI"]) {
                assert!(names.contains(name), "{set} lacks {name}");
            }
        }
        for row in FIELD_MAP.iter().filter(|row| row.note == GRIB2_ONLY) {
            assert!(!field_set_allows("full", row) && !field_set_allows("surface", row) && !field_set_allows("mpassit", row));
        }
    }
}

#[cfg(test)]
mod snowfall_depth_unit_tests {
    use super::*;

    /// hex 0.7.6 release walk (8 Dec 2026): the RRFS-MPAS RUC `snowfallac` is metres of snow and SNOWFALLAC is mm,
    /// so the row's own carrier is read times 1000; every other row's own carrier is read as it stands.
    #[test]
    fn the_ruc_snowfall_depth_reaches_the_frame_in_mm() {
        let row = FIELD_MAP.iter().find(|m| m.wrf_name == "SNOWFALLAC").expect("SNOWFALLAC row");
        assert_eq!(row.units, "mm");
        assert_eq!(carrier_factor("SNOWFALLAC", row.mpas_name.expect("carrier")), 1000.0);
        for row in FIELD_MAP.iter().filter(|m| m.wrf_name != "SNOWFALLAC") {
            if let Some(name) = row.mpas_name {
                assert_eq!(carrier_factor(row.wrf_name, name), 1.0, "{} from {name}", row.wrf_name);
            }
        }
    }
}
