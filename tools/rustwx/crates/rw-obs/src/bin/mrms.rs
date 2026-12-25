//! `rw_mrms` — ArWen's MRMS front door.
//!
//! Lists, fetches and decodes archived MRMS gridded products from the
//! anonymous `noaa-mrms-pds` bucket, and writes the observed field as a
//! `gpuwm-obs.obs-grid.v1` pack the scorer reads with `numpy.frombuffer`.
//!
//! Two facts about the archive shape this whole bin:
//!
//! * **Filenames carry off-cadence seconds.** The nominal cadence is two
//!   minutes, but the stamps are `...-210037`, `...-210240`, `...-210438`:
//!   the second is whatever the product finished at. A URL cannot be
//!   constructed for a valid time; the day prefix must be listed and the
//!   nearest stamp chosen. That is why `nearest` exists as its own
//!   subcommand and why `decode` never fetches.
//! * **Two sentinels, and they mean opposite things.** Measured over the
//!   whole 24.5 M-cell CONUS composite, `-999` covers 38.4 % of cells and
//!   `-99` covers 52.8 %, with real data starting at -31.5 dBZ. `-999` is
//!   *no radar coverage* — genuinely unobserved, and it belongs under the
//!   validity mask. `-99` is *no echo* — an observation that the column was
//!   below detection, which is the single most common true observation on
//!   any day and the one that makes a fractions-skill score mean anything.
//!   Masking it would delete half the CONUS grid, and with it every correct
//!   negative the score is built on. So `-99` maps to a floor value and
//!   stays valid, and the counts of both go in the record.
//!
//! ```text
//! rw_mrms list    --start 2021-12-10T21:00:00Z --end 2021-12-10T21:10:00Z
//! rw_mrms nearest --valid-time 2021-12-10T21:00:00Z [--window-seconds 240]
//! rw_mrms fetch   --start ... --end ... --out DIR
//! rw_mrms decode  --file F.grib2.gz --out F.obspack [--bbox W,S,E,N]
//! rw_mrms grid    --file F.grib2.gz --out grid.obspack [--bbox W,S,E,N]
//! rw_mrms verify  --pack F.obspack
//! rw_mrms frames  --issue 2026-10-01T18:00:00Z --start ... --end ... --step-minutes 10 --out DIR
//! ```
//!
//! `frames` writes the composite at a list of window ends as
//! `gpuwm-obs.nowcast-frames.v1` (the radar latent heating plug point that
//! `rw_nexrad grid-composite` reads): the nearest archived object within
//! 120 s of each time, its own stamp recorded, `-999` as NaN (no coverage)
//! and `-99` kept as `-99` (observed no echo).  A frame stamped after
//! `--issue` makes the receipt `causal: false`, so it can only be used as an
//! oracle.

use std::error::Error;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;

use chrono::{DateTime, Datelike, NaiveDate, NaiveDateTime, TimeZone, Utc};
use serde::{Deserialize, Serialize};

use rw_nexrad::s3::{build_agent, list_s3, object_url, parse_time, ListRequest, S3Object};
use rw_obs::cli::{out_pack_path, source_bytes};
use rw_obs::pack::{
    payload_digest, write_pack, ArrayEntry, GeoPackMeta, PayloadBuilder, GRID_SCHEMA,
};
use rw_obs::seam::{
    seam_bounds, seam_time, wrap_longitude, Provenance, QUANTITY_COMPOSITE_REFLECTIVITY,
    QUANTITY_PRECIPITATION_ACCUMULATION, UNITS_DBZ, UNITS_MM,
};
use rw_obs::{err, gunzip_if_wrapped, hex_sha256};
use rustwx_core::{CanonicalField, FieldSelector, GridShape, LatLonGrid, SelectedField2D};
use grib_core::grib2::{grid_latlon, unpack, Grib2File};

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// `GPUWM_BRIDGE_SOURCE_REV=<40-hex commit>`: the source revision this
/// binary was built from, embedded so the gpuwm release cut can prove a
/// staged bridge matches the commit being released by reading bytes
/// alone (`tools/build_bridge_bundle.py pin --source-rev`).  `build.rs`
/// injects the value; `main` references the constant so the linker
/// cannot discard it.
pub static GPUWM_BRIDGE_SOURCE_REV_STAMP: &str =
    concat!("GPUWM_BRIDGE_SOURCE_REV=", env!("GPUWM_BRIDGE_SOURCE_REV"));

/// The AWS Open Data bucket. Probed 2026-08-03: anonymous `ListObjectsV2`
/// and anonymous GET both answered 200 for keys from 2020 through 2026.
const DEFAULT_BUCKET: &str = "noaa-mrms-pds";
/// The bucket's top-level domain directory. `ALASKA`, `CARIB`, `GUAM`,
/// `HAWAII` and `CONUS_5KM` are the others; the battery is CONUS-only by
/// Stage-IV's construction, but the region is data, not a gate.
const DEFAULT_REGION: &str = "CONUS";
/// The QC'd column-max composite: the standard verification target for
/// convection-permitting reflectivity.
const DEFAULT_PRODUCT: &str = "MergedReflectivityQCComposite_00.50";
/// The altitude-above-MSL selector this product family is filed under.
/// Verified against archived bytes from five separate years: every message
/// carried level type 102 at 500 m, discipline 209 / category 10 / number 0.
const PRODUCT_ALTITUDE_M: u16 = 500;

/// Any value at or below this is *no radar coverage*.
const NO_COVERAGE_CEILING_DBZ: f64 = -900.0;
/// Any value at or below this (and above the coverage ceiling) is *no echo*.
const NO_ECHO_CEILING_DBZ: f64 = -90.0;
/// What a no-echo cell is worth as a number. Below every registered FSS
/// threshold and below the -31.5 dBZ floor real data was measured at, while
/// staying inside the seam's [-40, 100] bound.
const DEFAULT_NO_ECHO_DBZ: f64 = -35.0;
/// What a masked cell is filled with. The scorer never reads under a false
/// mask, but its contract requires the number to be finite anyway — a NaN a
/// mask should have covered is the bug that refusal exists to catch.
const MASKED_FILL_DBZ: f64 = -35.0;

const REFLECTIVITY_UNIT_MAPPINGS: &[(&str, f64)] = &[("dBZ", 1.0)];
/// Liquid-water mass per area and equivalent depth have identical numbers:
/// one kilogram per square metre is one millimetre of water.
const ACCUMULATION_UNIT_MAPPINGS: &[(&str, f64)] = &[("mm", 1.0), ("kg/m^2", 1.0)];
const RATE_UNIT_MAPPINGS: &[(&str, f64)] = &[("mm/hr", 1.0)];
const QUALITY_UNIT_MAPPINGS: &[(&str, f64)] = &[("non-dim", 1.0)];

/// Archive quantity conventions, selected by product metadata.
struct ProductDecodeSpec {
    product: &'static str,
    selector: Option<FieldSelector>,
    native_parameter: Option<[u8; 3]>,
    quantity: &'static str,
    units: &'static str,
    accepted_units: &'static [(&'static str, f64)],
    coverage_ceiling: f64,
    no_echo_ceiling: Option<f64>,
    fill: f64,
    accumulation_seconds: Option<u32>,
}

impl ProductDecodeSpec {
    fn native_altitude_m(&self) -> f64 {
        // MRMS product suffix is the declared altitude in kilometres.
        self.product.rsplit('_').next().unwrap().parse::<f64>()
            .expect("registered MRMS altitude suffix") * 1000.0
    }

    /// `(value, observed, below_detection)`. Missing cells never become dry.
    fn normalize(&self, raw: f64, no_echo: f64) -> (f64, bool, bool) {
        if !raw.is_finite() || raw <= self.coverage_ceiling {
            (self.fill, false, false)
        } else if self.no_echo_ceiling.is_some_and(|ceiling| raw <= ceiling) {
            (no_echo, true, true)
        } else {
            (raw, true, false)
        }
    }
}

fn decode_specs() -> Vec<ProductDecodeSpec> {
    let mut specs = vec![
        ProductDecodeSpec {
            product: DEFAULT_PRODUCT,
            selector: Some(FieldSelector::altitude_msl(CanonicalField::CompositeReflectivity, PRODUCT_ALTITUDE_M)),
            native_parameter: None,
            quantity: QUANTITY_COMPOSITE_REFLECTIVITY,
            units: UNITS_DBZ,
            accepted_units: REFLECTIVITY_UNIT_MAPPINGS,
            coverage_ceiling: NO_COVERAGE_CEILING_DBZ,
            no_echo_ceiling: Some(NO_ECHO_CEILING_DBZ),
            fill: MASKED_FILL_DBZ,
            accumulation_seconds: None,
        },
        ProductDecodeSpec {
            product: "MultiSensor_QPE_01H_Pass1_00.00",
            selector: Some(FieldSelector::altitude_msl(CanonicalField::TotalPrecipitation, 0)),
            native_parameter: None,
            quantity: QUANTITY_PRECIPITATION_ACCUMULATION,
            units: UNITS_MM,
            accepted_units: ACCUMULATION_UNIT_MAPPINGS,
            // Published missing=-1 and no coverage=-3; zero is observed dry.
            coverage_ceiling: -0.5,
            no_echo_ceiling: None,
            fill: 0.0,
            accumulation_seconds: Some(3600),
        },
        ProductDecodeSpec {
            product: "MultiSensor_QPE_01H_Pass2_00.00",
            selector: Some(FieldSelector::altitude_msl(CanonicalField::TotalPrecipitation, 0)),
            native_parameter: None,
            quantity: QUANTITY_PRECIPITATION_ACCUMULATION,
            units: UNITS_MM,
            accepted_units: ACCUMULATION_UNIT_MAPPINGS,
            coverage_ceiling: -0.5,
            no_echo_ceiling: None,
            fill: 0.0,
            accumulation_seconds: Some(3600),
        },
        // The public MRMS parameter table pins these product-specific rows:
        // https://www.nssl.noaa.gov/projects/mrms/operational/tables.php
        // They use the existing grib-core parser and unpacker directly so
        // a precipitation rate never masquerades as an accumulation selector.
        ProductDecodeSpec {
            product: "PrecipRate_00.00", selector: None, native_parameter: Some([209, 6, 1]),
            quantity: "precipitation_rate", units: "mm/hr", accepted_units: RATE_UNIT_MAPPINGS,
            coverage_ceiling: -0.5, no_echo_ceiling: None, fill: 0.0, accumulation_seconds: None,
        },
        ProductDecodeSpec {
            product: "RadarQualityIndex_00.00", selector: None, native_parameter: Some([209, 8, 0]),
            quantity: "radar_quality_index", units: "non-dim", accepted_units: QUALITY_UNIT_MAPPINGS,
            coverage_ceiling: -0.5, no_echo_ceiling: None, fill: 0.0, accumulation_seconds: None,
        },
        // NOAA MRMS v12.2 GRIB table: hail size in mm, -1 missing, -3 no coverage.
        ProductDecodeSpec {
            product: "MESH_00.50", selector: None, native_parameter: Some([209, 3, 28]),
            quantity: "maximum_estimated_hail_size", units: UNITS_MM,
            accepted_units: &[("mm", 1.0)], coverage_ceiling: -0.5,
            no_echo_ceiling: None, fill: 0.0, accumulation_seconds: None,
        },
        ProductDecodeSpec {
            product: "MESH_Max_30min_00.50", selector: None, native_parameter: Some([209, 3, 29]),
            quantity: "maximum_estimated_hail_size", units: UNITS_MM,
            accepted_units: &[("mm", 1.0)], coverage_ceiling: -0.5,
            no_echo_ceiling: None, fill: 0.0, accumulation_seconds: None,
        },
        ProductDecodeSpec {
            product: "MESH_Max_60min_00.50", selector: None, native_parameter: Some([209, 3, 30]),
            quantity: "maximum_estimated_hail_size", units: UNITS_MM,
            accepted_units: &[("mm", 1.0)], coverage_ceiling: -0.5,
            no_echo_ceiling: None, fill: 0.0, accumulation_seconds: None,
        },
        ProductDecodeSpec {
            product: "MESH_Max_120min_00.50", selector: None, native_parameter: Some([209, 3, 31]),
            quantity: "maximum_estimated_hail_size", units: UNITS_MM,
            accepted_units: &[("mm", 1.0)], coverage_ceiling: -0.5,
            no_echo_ceiling: None, fill: 0.0, accumulation_seconds: None,
        },
        ProductDecodeSpec {
            product: "MESH_Max_240min_00.50", selector: None, native_parameter: Some([209, 3, 32]),
            quantity: "maximum_estimated_hail_size", units: UNITS_MM,
            accepted_units: &[("mm", 1.0)], coverage_ceiling: -0.5,
            no_echo_ceiling: None, fill: 0.0, accumulation_seconds: None,
        },
        ProductDecodeSpec {
            product: "MESH_Max_360min_00.50", selector: None, native_parameter: Some([209, 3, 33]),
            quantity: "maximum_estimated_hail_size", units: UNITS_MM,
            accepted_units: &[("mm", 1.0)], coverage_ceiling: -0.5,
            no_echo_ceiling: None, fill: 0.0, accumulation_seconds: None,
        },
        ProductDecodeSpec {
            product: "MESH_Max_1440min_00.50", selector: None, native_parameter: Some([209, 3, 34]),
            quantity: "maximum_estimated_hail_size", units: UNITS_MM,
            accepted_units: &[("mm", 1.0)], coverage_ceiling: -0.5,
            no_echo_ceiling: None, fill: 0.0, accumulation_seconds: None,
        },
        ProductDecodeSpec {
            product: "RadarOnly_QPE_01H_00.00", selector: None, native_parameter: Some([209, 6, 2]),
            quantity: QUANTITY_PRECIPITATION_ACCUMULATION, units: UNITS_MM,
            accepted_units: ACCUMULATION_UNIT_MAPPINGS,
            coverage_ceiling: -0.5, no_echo_ceiling: None, fill: 0.0, accumulation_seconds: Some(3600),
        },
    ];
    let known: Vec<&str> = specs.iter().map(|spec| spec.product).collect();
    let extra = table_specs(&known);
    specs.extend(extra);
    specs
}

/// MRMS accumulation rows the built-in list does not carry, read from the
/// shared precipitation product table (`data/precipitation-products.json`),
/// so a new QPE accumulation is a table row, not code. Each row is decoded
/// by its own GRIB parameter triple; its largest published missing value
/// sets the coverage ceiling, and zero stays observed dry.
fn table_specs(known: &[&str]) -> Vec<ProductDecodeSpec> {
    static ROWS: std::sync::OnceLock<Vec<rw_obs::precipitation::Product>> = std::sync::OnceLock::new();
    let rows = ROWS.get_or_init(|| rw_obs::precipitation::products().unwrap_or_default());
    rows.iter()
        .filter(|row| row.source == "mrms" && !known.contains(&row.name.as_str()))
        .filter(|row| row.units == UNITS_MM && row.accumulation_seconds > 0)
        .filter(|row| row.level_type == 102 && row.level_value == 0.0)
        .filter_map(|row| {
            let ceiling = row.missing_values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let seconds = u32::try_from(row.accumulation_seconds).ok()?;
            Some(ProductDecodeSpec {
                product: row.name.as_str(),
                selector: None,
                native_parameter: Some([row.discipline, row.category, row.parameter]),
                quantity: QUANTITY_PRECIPITATION_ACCUMULATION,
                units: UNITS_MM,
                accepted_units: ACCUMULATION_UNIT_MAPPINGS,
                coverage_ceiling: if ceiling.is_finite() { ceiling + 0.5 } else { -0.5 },
                no_echo_ceiling: None,
                fill: 0.0,
                accumulation_seconds: Some(seconds),
            })
        })
        .collect()
}

fn decode_spec(product: &str) -> Result<ProductDecodeSpec, Box<dyn Error>> {
    decode_specs().into_iter().find(|spec| spec.product == product).ok_or_else(|| {
        err(format!("no decoded quantity metadata for product {product:?}"))
    })
}

const LIST_SCHEMA: &str = "gpuwm-obs.mrms-list.v1";
const NEAREST_SCHEMA: &str = "gpuwm-obs.mrms-nearest.v1";
const FETCH_SCHEMA: &str = "gpuwm-obs.mrms-fetch.v1";
const DECODE_SCHEMA: &str = "gpuwm-obs.mrms-decode.v1";
const GRIDCMD_SCHEMA: &str = "gpuwm-obs.mrms-grid.v1";
const VERIFY_SCHEMA: &str = "gpuwm-obs.mrms-verify.v1";
/// The 2D reflectivity frames contract (`docs/nowcast-frames.md`).
const NOWCAST_FRAMES_SCHEMA: &str = "gpuwm-obs.nowcast-frames.v1";
const INPUTS_SCHEMA: &str = "gpuwm-obs.nowcast-inputs.v1";
/// How far an archived object may sit from the time a frame is asked for.
/// The archive's cadence is about two minutes with off-cadence seconds.
const FRAME_TOLERANCE_SECONDS: i64 = 120;

/// The exact `--abi` line the Python bridge pins, so a bin that drifted out
/// from under a pinned wrapper is caught at probe time rather than at parse
/// time three receipts later.
const ABI_MARKER: &str = "gpuwm-obs.mrms-fetch.v1\tproduct\twindow\tbucket\tfiles\tbytes\t\
sha256\tgpuwm-obs.obs-grid.v1\tcomposite_reflectivity\tdBZ\t\
precipitation_accumulation\tmm\taccumulation_seconds\tradar_range_km";

const USAGE: &str = "\
usage: rw_mrms <list|nearest|fetch|decode|decode-batch|grid|verify|frames> [OPTIONS]
       rw_mrms --version | --help | --abi | --list-products

  list     report the MRMS objects a window resolves to, moving no payload
  nearest  report the one object nearest a valid time, refusing a distant match
  fetch    download objects and print a fetch record with a sha256 per file
  decode   turn one archived object into a `gpuwm-obs.obs-grid.v1` pack
  grid     write the pack's latitude/longitude once, as a `gpuwm-obs.obs-geo.v1`
  verify   re-read a pack and re-prove its header, index and payload digest
  frames   write the composite at each window end as gpuwm-obs.nowcast-frames.v1

archive options
  --bucket NAME           default: noaa-mrms-pds (anonymous list+get, probed
                          2026-08-03 for keys from 2020 through 2026)
  --region NAME           bucket top-level directory. Default: CONUS
  --product NAME          default: MergedReflectivityQCComposite_00.50.
                          --list-products prints native decoded quantity rows
  --start TIME            window start, 2021-12-10T21:00:00Z or 20211210T210000
  --end TIME              window end (inclusive)
  --valid-time TIME       nearest: the instant to match
  --window-seconds N      nearest: refuse a match further than this from
                          --valid-time. Default 240 (the +/- 4 min the
                          battery registers around each hourly valid time)
  --limit N               keep at most the first N objects
  --cache DIR             object cache root (default: <out>/.cache, else
                          ./.rw-obs-cache)
  --no-cache              always re-download, never read the cache
  --out PATH              fetch: a directory. decode/grid: the pack file

decode options
  --file FILE             one archived object on disk (gzipped or plain)
  --bbox W,S,E,N          keep only cells inside this lon/lat box. Strongly
                          advised: the full CONUS grid is 7000x3500, which is
                          196 MB of float64 values per frame
  --radar-range-km KM     composite reflectivity only: a cell farther than KM
                          from every operational WSR-88D (the rw_simradar site
                          catalog) is unobserved. MRMS writes -99 (no echo) to
                          460 km, where the lowest beam is far above a shallow
                          shower. Default: off
  --no-echo-dbz VALUE     what a `-99` no-echo cell is worth. Default -35

verify options
  --pack FILE             the pack to re-prove (--file and --out accepted too)

frames options (the composite only; --product must stay the default)
  --issue TIME            the forecast start the frames are judged against:
                          any frame stamped after it makes the receipt
                          causal: false (an oracle, never a forecast)
  --start TIME            first frame time (a window end)
  --end TIME              last frame time (inclusive)
  --step-minutes N        frame spacing. Each frame is the nearest archived
                          object within 120 s, its own stamp recorded
  --files DIR             read archived objects from this directory instead of
                          the bucket (names as the archive spells them)
  --bbox W,S,E,N          keep only this box of the 0.01 degree lattice
  --out DIR               frames root: nowcast.json, inputs.json, <stamp>/refc.f32
";

fn main() -> ExitCode {
    let _ = std::hint::black_box(GPUWM_BRIDGE_SOURCE_REV_STAMP);
    rw_obs::cli::main("rw_mrms", run)
}

fn run(args: &[String]) -> Result<String, Box<dyn Error>> {
    if let Some(output) = rw_obs::cli::information(args, "rw_mrms", VERSION, USAGE, ABI_MARKER) {
        return Ok(output);
    }
    let first = &args[0];
    if first == "--list-products" {
        let products = decode_specs().iter().map(|spec| serde_json::json!({
            "product": spec.product, "quantity": spec.quantity, "units": spec.units,
            "selector": spec.selector, "native_grib_parameter": spec.native_parameter,
            "accumulation_seconds": spec.accumulation_seconds,
            "accepted_unit_mappings": spec.accepted_units,
            "missing_ceiling": spec.coverage_ceiling,
            "below_detection_ceiling": spec.no_echo_ceiling,
        })).collect::<Vec<_>>();
        return Ok(format!("{}\n", serde_json::json!({
            "schema": "gpuwm.observation-products.v1", "products": products,
        })));
    }
    let options = Options::parse(&args[1..])?;
    match first.as_str() {
        "list" => cmd_list(&options),
        "nearest" => cmd_nearest(&options),
        "fetch" => cmd_fetch(&options),
        "decode" => cmd_decode(&options),
        "decode-batch" => cmd_decode_batch(&options),
        "grid" => cmd_grid(&options),
        "verify" => cmd_verify(&options),
        "frames" => cmd_frames(&options),
        other => Err(err(format!("unknown subcommand {other:?}\n\n{USAGE}"))),
    }
}

// One process, unchanged native decode/grid implementations, stable input order.
fn cmd_decode_batch(options: &Options) -> Result<String, Box<dyn Error>> {
    let manifest = options.files.as_ref().ok_or_else(|| err("decode-batch requires --files containing local decode/grid argument arrays"))?;
    let jobs: Vec<Vec<String>> = serde_json::from_slice(&std::fs::read(manifest)?)?;
    if jobs.is_empty() {
        return Err(err("empty MRMS batch would produce no verification truth"));
    }
    let mut parsed = Vec::with_capacity(jobs.len());
    let mut destinations = std::collections::HashSet::new();
    for job in &jobs {
        let kind = job.first().ok_or_else(|| err("empty batch job"))?;
        if kind != "decode" && kind != "grid" {
            return Err(err("MRMS batch permits only local decode and grid; fetching would escape the frozen input inventory"));
        }
        let options = Options::parse(&job[1..])?;
        let destination = out_pack_path(options.out.as_deref())?;
        if !destination.is_absolute() || destination.components().any(|part| matches!(part, Component::ParentDir)) {
            return Err(err("batch outputs must be absolute without parent traversal; duplicate aliases could overwrite truth packs"));
        }
        if !destinations.insert(destination) {
            return Err(err("duplicate batch output would overwrite a truth product"));
        }
        parsed.push((kind.as_str(), options));
    }
    let mut records = Vec::with_capacity(parsed.len());
    for (index, (kind, options)) in parsed.into_iter().enumerate() {
        let started = std::time::Instant::now();
        let raw = if kind == "decode" { cmd_decode(&options)? } else { cmd_grid(&options)? };
        let receipt: serde_json::Value = serde_json::from_str(&raw)?;
        records.push(serde_json::json!({"index": index, "operation": kind,
            "out": options.out, "native_receipt": receipt,
            "decode_wall_seconds": started.elapsed().as_secs_f64()}));
    }
    Ok(format!("{}\n", serde_json::json!({"schema": "gpuwm-obs.mrms-decode-batch.v1",
        "status": "COMPLETE", "records": records})))
}

// ---------------------------------------------------------------- options

#[derive(Debug, Default)]
struct Options {
    bucket: Option<String>,
    region: Option<String>,
    product: Option<String>,
    start: Option<String>,
    end: Option<String>,
    valid_time: Option<String>,
    window_seconds: Option<i64>,
    limit: Option<usize>,
    cache: Option<PathBuf>,
    no_cache: bool,
    out: Option<PathBuf>,
    file: Option<PathBuf>,
    pack: Option<PathBuf>,
    bbox: Option<BoundingBox>,
    no_echo_dbz: Option<f64>,
    radar_range_km: Option<f64>,
    issue: Option<String>,
    step_minutes: Option<i64>,
    files: Option<PathBuf>,
    fetched_at: Option<String>,
}

impl Options {
    fn parse(args: &[String]) -> Result<Self, Box<dyn Error>> {
        let mut options = Options::default();
        let mut index = 0;
        while index < args.len() {
            // `--flag=value` is the same option as `--flag value`. The
            // attached spelling is the only one argparse-style callers can
            // use for a value that opens with a minus (a western longitude),
            // so refusing it refused every CONUS --bbox they could build.
            let (flag, attached) = match args[index].split_once('=') {
                Some((name, value)) if name.starts_with("--") => (name, Some(value.to_string())),
                _ => (args[index].as_str(), None),
            };
            let takes_no_value = flag == "--no-cache";
            if takes_no_value && attached.is_some() {
                return Err(err(format!("{flag} takes no value")));
            }
            let mut value = || -> Result<String, Box<dyn Error>> {
                if let Some(value) = attached.clone() {
                    return Ok(value);
                }
                index += 1;
                args.get(index)
                    .cloned()
                    .ok_or_else(|| err(format!("{flag} needs a value")))
            };
            match flag {
                "--bucket" => options.bucket = Some(value()?),
                "--region" => options.region = Some(value()?),
                "--product" => options.product = Some(value()?),
                "--start" => options.start = Some(value()?),
                "--end" => options.end = Some(value()?),
                "--fetched-at" => options.fetched_at = Some(seam_time(parse_time(&value()?)?)),
                "--valid-time" => options.valid_time = Some(value()?),
                "--window-seconds" => {
                    let raw = value()?;
                    let seconds: i64 = raw
                        .parse()
                        .map_err(|_| err(format!("--window-seconds expects a count, got {raw:?}")))?;
                    if seconds <= 0 {
                        return Err(err("--window-seconds must be positive"));
                    }
                    options.window_seconds = Some(seconds);
                }
                "--limit" => {
                    let raw = value()?;
                    options.limit = Some(
                        raw.parse()
                            .map_err(|_| err(format!("--limit expects a count, got {raw:?}")))?,
                    );
                }
                "--cache" => options.cache = Some(PathBuf::from(value()?)),
                "--no-cache" => options.no_cache = true,
                "--out" => options.out = Some(PathBuf::from(value()?)),
                "--file" => options.file = Some(PathBuf::from(value()?)),
                "--pack" => options.pack = Some(PathBuf::from(value()?)),
                "--issue" => options.issue = Some(value()?),
                "--files" => options.files = Some(PathBuf::from(value()?)),
                "--step-minutes" => {
                    let raw = value()?;
                    let minutes: i64 = raw
                        .parse()
                        .map_err(|_| err(format!("--step-minutes expects a count, got {raw:?}")))?;
                    if minutes <= 0 {
                        return Err(err("--step-minutes must be positive"));
                    }
                    options.step_minutes = Some(minutes);
                }
                "--bbox" => options.bbox = Some(BoundingBox::parse(&value()?)?),
                "--radar-range-km" => {
                    let raw = value()?;
                    let km: f64 = raw
                        .parse()
                        .map_err(|_| err(format!("--radar-range-km expects kilometres, got {raw:?}")))?;
                    if !km.is_finite() || km <= 0.0 {
                        return Err(err(format!("--radar-range-km {raw:?} must be a positive distance")));
                    }
                    options.radar_range_km = Some(km);
                }
                "--no-echo-dbz" => {
                    let raw = value()?;
                    let dbz: f64 = raw
                        .parse()
                        .map_err(|_| err(format!("--no-echo-dbz expects a number, got {raw:?}")))?;
                    let (low, high) = seam_bounds(QUANTITY_COMPOSITE_REFLECTIVITY).unwrap();
                    if !dbz.is_finite() || dbz < low || dbz > high {
                        return Err(err(format!(
                            "--no-echo-dbz {raw:?} is outside the seam's [{low}, {high}] dBZ bound"
                        )));
                    }
                    options.no_echo_dbz = Some(dbz);
                }
                other => return Err(err(format!("unknown option {other:?}\n\n{USAGE}"))),
            }
            index += 1;
        }
        Ok(options)
    }

    fn bucket(&self) -> &str {
        self.bucket.as_deref().unwrap_or(DEFAULT_BUCKET)
    }

    fn region(&self) -> Result<&str, Box<dyn Error>> {
        let region = self.region.as_deref().unwrap_or(DEFAULT_REGION);
        check_prefix_token(region, "--region")?;
        Ok(region)
    }

    fn product(&self) -> Result<&str, Box<dyn Error>> {
        let product = self.product.as_deref().unwrap_or(DEFAULT_PRODUCT);
        check_prefix_token(product, "--product")?;
        Ok(product)
    }

    fn window(&self) -> Result<(DateTime<Utc>, DateTime<Utc>), Box<dyn Error>> {
        rw_obs::cli::window(self.start.as_deref(), self.end.as_deref())
    }

    fn cache_dir(&self) -> PathBuf {
        if let Some(cache) = &self.cache {
            return cache.clone();
        }
        match &self.out {
            Some(out) if out.is_dir() => out.join(".cache"),
            _ => PathBuf::from(".rw-obs-cache"),
        }
    }

    fn no_echo_dbz(&self) -> f64 {
        self.no_echo_dbz.unwrap_or(DEFAULT_NO_ECHO_DBZ)
    }
}

/// A prefix token is *data* — nothing branches on a particular product — but
/// it is concatenated into an S3 prefix and, on the cache path, into a local
/// directory name. A token carrying a separator or a parent reference would
/// list somewhere else or write outside the cache, so it fails closed.
fn check_prefix_token(token: &str, flag: &str) -> Result<(), Box<dyn Error>> {
    if token.is_empty() {
        return Err(err(format!("{flag} may not be empty")));
    }
    if !token
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-')
    {
        return Err(err(format!(
            "{flag} {token:?} may carry only letters, digits, '_', '.' and '-'; it is \
             concatenated into an archive prefix and a cache path"
        )));
    }
    if token == "." || token == ".." {
        return Err(err(format!("{flag} {token:?} is not a name")));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
struct BoundingBox {
    west: f64,
    south: f64,
    east: f64,
    north: f64,
}

impl BoundingBox {
    fn parse(raw: &str) -> Result<Self, Box<dyn Error>> {
        let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
        if parts.len() != 4 {
            return Err(err(format!("--bbox expects W,S,E,N, got {raw:?}")));
        }
        let mut values = [0.0f64; 4];
        for (slot, text) in values.iter_mut().zip(parts) {
            *slot = text
                .parse()
                .map_err(|_| err(format!("--bbox component {text:?} is not a number")))?;
            if !slot.is_finite() {
                return Err(err("--bbox components must be finite"));
            }
        }
        // A 0..360 box (the MRMS grid's own longitude convention) names the
        // same ground as its -180..180 spelling; normalize it rather than
        // refuse it. Only a box that is unambiguously 0..360 (a longitude
        // past 180, none below 0) is rewritten.
        let (mut west, mut east) = (values[0], values[2]);
        if (west > 180.0 || east > 180.0) && west >= 0.0 && east >= 0.0 {
            if west > 360.0 || east > 360.0 {
                return Err(err("--bbox 0..360 longitudes must lie inside [0, 360]"));
            }
            west = wrap_longitude(west);
            east = wrap_longitude(east);
        }
        let box_ = Self {
            west,
            south: values[1],
            east,
            north: values[3],
        };
        if box_.south >= box_.north {
            return Err(err(format!(
                "--bbox south {} is not below north {}",
                box_.south, box_.north
            )));
        }
        if box_.west >= box_.east {
            return Err(err(format!(
                "--bbox west {} is not west of east {}; a box that crosses the antimeridian \
                 is not supported, and silently wrapping one would score the wrong hemisphere",
                box_.west, box_.east
            )));
        }
        if box_.south < -90.0 || box_.north > 90.0 {
            return Err(err("--bbox latitudes must lie inside [-90, 90]"));
        }
        if box_.west < -180.0 || box_.east >= 180.0 {
            return Err(err("--bbox longitudes must lie inside [-180, 180)"));
        }
        Ok(box_)
    }
}

// ------------------------------------------------------------ the archive

/// One listed object that parsed as a product frame.
#[derive(Debug, Clone)]
struct Frame {
    object: S3Object,
    valid_time: DateTime<Utc>,
    gzipped: bool,
}

/// Read the valid time out of `MRMS_<product>_<YYYYMMDD>-<HHMMSS>.grib2[.gz]`.
///
/// The stamp is the file's own, seconds and all. Rounding it to the nominal
/// two-minute cadence would make two frames collide and silently drop one.
fn parse_frame_name(name: &str, product: &str) -> Option<(DateTime<Utc>, bool)> {
    let prefix = format!("MRMS_{product}_");
    let rest = name.strip_prefix(&prefix)?;
    let (stamp, tail) = rest.split_once('.')?;
    let gzipped = match tail {
        "grib2" => false,
        "grib2.gz" => true,
        _ => return None,
    };
    let (day, hms) = stamp.split_once('-')?;
    if day.len() != 8 || hms.len() != 6 {
        return None;
    }
    let naive = NaiveDateTime::parse_from_str(&format!("{day}{hms}"), "%Y%m%d%H%M%S").ok()?;
    Some((Utc.from_utc_datetime(&naive), gzipped))
}

fn day_prefix(region: &str, product: &str, day: NaiveDate) -> String {
    format!(
        "{region}/{product}/{:04}{:02}{:02}/",
        day.year(),
        day.month(),
        day.day()
    )
}

/// Every UTC day the window touches, inclusive of both ends.
fn window_days(start: DateTime<Utc>, end: DateTime<Utc>) -> Vec<NaiveDate> {
    let mut days = Vec::new();
    let mut day = start.date_naive();
    let last = end.date_naive();
    while day <= last {
        days.push(day);
        match day.succ_opt() {
            Some(next) => day = next,
            None => break,
        }
    }
    days
}

fn list_frames(
    agent: &ureq::Agent,
    bucket: &str,
    region: &str,
    product: &str,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
) -> Result<Vec<Frame>, Box<dyn Error>> {
    let mut frames = Vec::new();
    for day in window_days(start, end) {
        let prefix = day_prefix(region, product, day);
        // `list_s3` replaced `list_s3_objects` when the live-chunk route
        // needed a listing's roll-up prefixes and the bucket's own clock.
        // This call wants neither, and passed `start_after: None`, so the
        // undelimited request is the exact equivalent of the old one.
        let objects = list_s3(agent, ListRequest::new(bucket, &prefix))?.objects;
        for object in objects {
            let name = object.key.rsplit('/').next().unwrap_or(&object.key);
            let Some((valid_time, gzipped)) = parse_frame_name(name, product) else {
                continue;
            };
            if valid_time >= start && valid_time <= end {
                frames.push(Frame {
                    object,
                    valid_time,
                    gzipped,
                });
            }
        }
    }
    frames.sort_by_key(|frame| (frame.valid_time, frame.object.key.clone()));
    Ok(frames)
}

/// Localize an S3 key under the cache root, one segment at a time, refusing
/// any segment that is not an ordinary name.
///
/// Same rule the radar client applies to its own cache; the namespace
/// differs (`mrms` rather than `nexrad`) so two instruments sharing one
/// `--cache` cannot collide.
fn cached_object_path(cache_dir: &Path, bucket: &str, key: &str) -> Result<PathBuf, Box<dyn Error>> {
    let root = cache_dir.join("mrms").join(bucket);
    let mut path = root.clone();
    for segment in key.split('/') {
        path.push(segment);
    }
    let under_root = path.strip_prefix(&root).is_ok_and(|tail| {
        tail.components()
            .all(|component| matches!(component, Component::Normal(_)))
    });
    if !under_root {
        return Err(err(format!(
            "archive key {key:?} does not name a file under the cache directory for \
             s3://{bucket}/ ({}); a key is localized one segment at a time, so a key whose \
             segments walk back out would put bucket bytes somewhere this client never \
             offered to manage",
            root.display()
        )));
    }
    Ok(path)
}

struct Downloaded {
    path: PathBuf,
    sha256: String,
    bytes: u64,
    cache_hit: bool,
    fetched_at: String,
}

fn download(
    agent: &ureq::Agent,
    bucket: &str,
    cache_dir: &Path,
    frame: &Frame,
    use_cache: bool,
) -> Result<Downloaded, Box<dyn Error>> {
    let target = cached_object_path(cache_dir, bucket, &frame.object.key)?;
    let fetched_at = seam_time(Utc::now());
    if use_cache && target.is_file() {
        let metadata = target.metadata()?;
        if metadata.len() == frame.object.size_bytes {
            let bytes = std::fs::read(&target)?;
            return Ok(Downloaded {
                sha256: hex_sha256(&bytes),
                bytes: bytes.len() as u64,
                path: target,
                cache_hit: true,
                fetched_at,
            });
        }
    }
    let url = object_url(bucket, &frame.object.key);
    let bytes = rw_obs::net::get_bytes(agent, &url, "MRMS object")?;
    if frame.object.size_bytes > 0 && bytes.len() as u64 != frame.object.size_bytes {
        return Err(err(format!(
            "downloaded byte count mismatch for {}: the listing says {}, {} arrived",
            frame.object.key,
            frame.object.size_bytes,
            bytes.len()
        )));
    }
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let temporary = target.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&temporary, &bytes)?;
    if target.exists() {
        std::fs::remove_file(&target)?;
    }
    std::fs::rename(&temporary, &target).inspect_err(|_| {
        let _ = std::fs::remove_file(&temporary);
    })?;
    Ok(Downloaded {
        sha256: hex_sha256(&bytes),
        bytes: bytes.len() as u64,
        path: target,
        cache_hit: false,
        fetched_at,
    })
}

// ------------------------------------------------------------- the fields

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GridSpec {
    kind: String,
    nx: usize,
    ny: usize,
    /// Index range kept out of the source grid, so a subset states what it
    /// is a subset of rather than pretending to be a whole grid.
    source_nx: usize,
    source_ny: usize,
    i_start: usize,
    j_start: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SentinelReport {
    #[serde(rename = "missing_ceiling", alias = "no_coverage_ceiling_dbz")]
    no_coverage_ceiling_dbz: f64,
    #[serde(rename = "below_detection_ceiling", alias = "no_echo_ceiling_dbz")]
    no_echo_ceiling_dbz: f64,
    #[serde(rename = "below_detection_value", alias = "no_echo_value_dbz")]
    no_echo_value_dbz: f64,
    #[serde(rename = "masked_fill", alias = "masked_fill_dbz")]
    masked_fill_dbz: f64,
    no_coverage_cells: usize,
    no_echo_cells: usize,
    echo_cells: usize,
    masked_cells: usize,
    observed_fraction: f64,
    /// Cells that read observed but lie past `--radar-range-km` from every
    /// operational WSR-88D; they are counted in `masked_cells`. Absent
    /// without the option, so every other record keeps its bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    beyond_radar_range_cells: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    radar_range_km: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GridPackMeta {
    schema: String,
    status: String,
    quantity: String,
    units: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    accumulation_seconds: Option<u32>,
    valid_time: String,
    provenance: serde_json::Value,
    grid: GridSpec,
    sentinels: SentinelReport,
    #[serde(rename = "value_min", alias = "value_min_dbz")]
    value_min_dbz: f64,
    #[serde(rename = "value_max", alias = "value_max_dbz")]
    value_max_dbz: f64,
    arrays: std::collections::BTreeMap<String, ArrayEntry>,
    payload_bytes: usize,
    content_sha256: String,
}

/// The decoded field, already subset and already in seam conventions.
struct Field {
    units: String,
    source_units: String,
    unit_multiplier: f64,
    grid: GridSpec,
    latitude: Vec<f64>,
    longitude: Vec<f64>,
    values: Vec<f64>,
    valid: Vec<bool>,
    sentinels: SentinelReport,
    value_min: f64,
    value_max: f64,
}

/// Decode one archived object into a seam-ready field.
///
/// The GRIB2 work is entirely `rustwx-io`'s: its MRMS selector matches
/// discipline 209 / category 10 / number 0 at level type 102, 500 m, which
/// is what every archived message in this product family was measured to
/// carry. Nothing here re-implements a decoder; it converts conventions.
fn load_field(
    raw: &[u8],
    bbox: Option<BoundingBox>,
    no_echo_dbz: f64,
    spec: &ProductDecodeSpec,
    radar_range: Option<&RadarRange>,
) -> Result<Field, Box<dyn Error>> {
    canonical_field(decode_raw(raw, spec)?, bbox, no_echo_dbz, spec, radar_range)
}

/// The radar catalog `rw_simradar` reads, the same table and not a copy:
/// every WSR-88D and TDWR by id, latitude, longitude and band.
const RADAR_SITES_JSON: &str = include_str!("../../../rw-simradar/data/sites.json");

/// Where the MRMS composite is an observation: within `range_km` of an
/// operational WSR-88D.
///
/// THE BREAKAGE THIS PREVENTS. MRMS writes `-99` (no echo) out to 460 km
/// from each radar and `-999` (no coverage) only past that. Measured on the
/// HAWAII mosaic (2026-12-02 12Z, 2600 x 2200 cells): every cell to 260 km
/// of the four Hawaii radars and 67 % of those at 400-460 km read `-99`,
/// and no echo was seen past 200 km, where the lowest beam is about 4 km
/// up and above the trade-wind showers. The HiresW Hawaii 48 h check (cycle
/// 2026-12-01 12Z) counted about 82 % of its domain as observed, so every
/// open-ocean shower the model made beyond the radars was scored as a false
/// alarm against an observation of nothing (FSS 0.00 to 0.15, f24 bias +10
/// dBZ).
struct RadarRange {
    range_km: f64,
    /// (latitude, longitude) in degrees.
    sites: Vec<(f64, f64)>,
}

impl RadarRange {
    fn wsr88d(range_km: f64) -> Result<Self, Box<dyn Error>> {
        #[derive(Deserialize)]
        struct CatalogSite {
            lat: f64,
            lon: f64,
            #[serde(default)]
            band: Option<String>,
            #[serde(default)]
            historical: Option<bool>,
            #[serde(default)]
            alias_of: Option<String>,
        }
        let catalog: Vec<CatalogSite> = serde_json::from_str(RADAR_SITES_JSON)
            .map_err(|e| err(format!("the radar site catalog will not parse: {e}")))?;
        let sites: Vec<(f64, f64)> = catalog
            .into_iter()
            .filter(|site| {
                site.band.as_deref() == Some("S")
                    && site.historical != Some(true)
                    && site.alias_of.is_none()
            })
            .map(|site| (site.lat, wrap_longitude(site.lon)))
            .collect();
        if sites.is_empty() {
            return Err(err("the radar site catalog names no operational WSR-88D"));
        }
        Ok(Self { range_km, sites })
    }

    /// Is (`lat`, `lon`) within the range of any site? Great-circle distance.
    fn covers(&self, lat: f64, lon: f64) -> bool {
        const EARTH_RADIUS_KM: f64 = 6371.0;
        const KM_PER_DEGREE: f64 = EARTH_RADIUS_KM * std::f64::consts::PI / 180.0;
        let (phi, lam) = (lat.to_radians(), lon.to_radians());
        self.sites.iter().any(|&(site_lat, site_lon)| {
            // The latitude gap alone rules most sites out.
            if (lat - site_lat).abs() * KM_PER_DEGREE > self.range_km {
                return false;
            }
            let (phi0, lam0) = (site_lat.to_radians(), site_lon.to_radians());
            let a = ((phi - phi0) * 0.5).sin().powi(2)
                + phi.cos() * phi0.cos() * ((lam - lam0) * 0.5).sin().powi(2);
            2.0 * EARTH_RADIUS_KM * a.sqrt().min(1.0).asin() <= self.range_km
        })
    }
}

/// The archive object decoded, values still in the archive's own
/// conventions (sentinels untouched), with its native coordinates.
fn decode_raw(raw: &[u8], spec: &ProductDecodeSpec) -> Result<DecodedField, Box<dyn Error>> {
    let (stream, _was_gzipped) = gunzip_if_wrapped(raw, "MRMS archive object")?;
    let mut field: DecodedField = if let Some(parameter) = spec.native_parameter {
        decode_native_product(&stream, parameter, spec.units, spec.native_altitude_m())?
    } else {
        rustwx_io::extract_field_from_bytes(&stream, spec.selector.ok_or_else(|| err("MRMS product has no selector"))?)
            .map_err(|e| err(format!("MRMS decode failed: {e}")))?.into()
    };
    if spec.native_parameter.is_none() {
        let file = Grib2File::from_bytes(&stream).map_err(|e| err(format!("MRMS grid metadata will not parse: {e}")))?;
        if file.messages.len() == 1 && file.messages[0].grid.template == 0 {
            let grid = &file.messages[0].grid;
            let (mut lat, mut lon) = grid_latlon(grid).map_err(|e| err(format!("MRMS native grid will not place: {e}")))?;
            if grid.scan_mode & 0x40 != 0 {
                unpack::flip_rows(&mut lat, grid.nx as usize, grid.ny as usize);
                unpack::flip_rows(&mut lon, grid.nx as usize, grid.ny as usize);
            }
            // Retain the GRIB's binary64 angular geometry. FieldSelector's
            // coordinate interchange is f32 and cannot pin cell bounds.
            field.native_coordinates = Some((lat, lon));
        }
    }
    Ok(field)
}

struct DecodedField {
    units: String,
    grid: LatLonGrid,
    values: Vec<f32>,
    native_coordinates: Option<(Vec<f64>, Vec<f64>)>,
}

impl From<SelectedField2D> for DecodedField {
    fn from(field: SelectedField2D) -> Self {
        Self { units: field.units, grid: field.grid, values: field.values, native_coordinates: None }
    }
}

fn decode_native_product(bytes: &[u8], parameter: [u8; 3], units: &str, altitude_m: f64) -> Result<DecodedField, Box<dyn Error>> {
    let file = Grib2File::from_bytes(bytes).map_err(|e| err(format!("MRMS product will not parse as GRIB2: {e}")))?;
    let matches = file.messages.iter().filter(|message|
        [message.discipline, message.product.parameter_category, message.product.parameter_number] == parameter
        && message.product.level_type == 102 && message.product.level_value == altitude_m
        && message.product.second_level_type == 255
    ).collect::<Vec<_>>();
    if matches.len() != 1 {
        return Err(err(format!("MRMS product requires one GRIB parameter {parameter:?} at {altitude_m} m MSL, found {}", matches.len())));
    }
    let message = matches[0];
    if message.grid.template != 0 || message.grid.is_reduced || message.grid.scan_mode & 0x30 != 0 {
        return Err(err("MRMS product-specific decode requires regular latitude/longitude rows without alternating/column scanning"));
    }
    let shape = GridShape::new(message.grid.nx as usize, message.grid.ny as usize)?;
    // Both coordinates and payload stay in the message's declared row order.
    // Pairing grid_latlon with a row-normalizing unpacker would mirror rows.
    let values = unpack::unpack_message(message).map_err(|e| err(format!("MRMS product will not unpack: {e}")))?;
    let (latitude, longitude) = grid_latlon(&message.grid).map_err(|e| err(format!("MRMS product grid will not place: {e}")))?;
    if values.len() != shape.len() || latitude.len() != shape.len() || longitude.len() != shape.len() {
        return Err(err("MRMS product grid and unpacked values have different cell counts"));
    }
    let grid = LatLonGrid::new(shape, latitude.iter().map(|x| *x as f32).collect(), longitude.iter().map(|x| *x as f32).collect())?;
    Ok(DecodedField {units: units.to_string(), grid, values: values.into_iter().map(|x| x as f32).collect(),
                    native_coordinates: Some((latitude, longitude))})
}

/// Canonicalize only observed values. Sentinel classification stays in the
/// archive's original units, before any registered numeric conversion.
fn canonical_field(
    field: impl Into<DecodedField>,
    bbox: Option<BoundingBox>,
    no_echo_dbz: f64,
    spec: &ProductDecodeSpec,
    radar_range: Option<&RadarRange>,
) -> Result<Field, Box<dyn Error>> {
    if radar_range.is_some() && spec.quantity != QUANTITY_COMPOSITE_REFLECTIVITY {
        return Err(err(format!(
            "--radar-range-km is for the composite reflectivity; {} ({}) is not a radar-only \
             field, so the range of a radar does not say where it was observed",
            spec.product, spec.quantity
        )));
    }
    let field = field.into();
    let (_, unit_multiplier) = spec.accepted_units.iter()
        .find(|(units, _)| *units == field.units)
        .copied()
        .ok_or_else(|| err(format!(
            "archive units {:?} have no conversion to canonical units {:?}", field.units, spec.units
        )))?;
    let source_nx = field.grid.shape.nx;
    let source_ny = field.grid.shape.ny;
    let cells = source_nx
        .checked_mul(source_ny)
        .ok_or_else(|| err("MRMS grid shape overflows"))?;
    if field.values.len() != cells
        || field.grid.lat_deg.len() != cells
        || field.grid.lon_deg.len() != cells
    {
        return Err(err(format!(
            "MRMS decode returned {} values and {}/{} coordinates for a {source_nx}x{source_ny} \
             grid",
            field.values.len(),
            field.grid.lat_deg.len(),
            field.grid.lon_deg.len()
        )));
    }
    let (native_lat, native_lon) = field.native_coordinates.as_ref().map(|(lat, lon)| (lat.as_slice(), lon.as_slice())).unwrap_or((&[], &[]));
    if (!native_lat.is_empty() || !native_lon.is_empty()) && (native_lat.len() != cells || native_lon.len() != cells) {
        return Err(err("MRMS native angular geometry differs from the payload cell count"));
    }
    let latitude_at = |index| if native_lat.is_empty() {f64::from(field.grid.lat_deg[index])} else {native_lat[index]};
    let longitude_at = |index| if native_lon.is_empty() {f64::from(field.grid.lon_deg[index])} else {native_lon[index]};

    // The grid is a regular latitude/longitude template, so a lon/lat box is
    // a rectangle in index space and can be found from one row and one
    // column rather than by testing every cell.
    let (i_start, i_end, j_start, j_end) = match bbox {
        None => (0, source_nx, 0, source_ny),
        Some(box_) => {
            let mut i_lo = usize::MAX;
            let mut i_hi = 0usize;
            for i in 0..source_nx {
                let lon = wrap_longitude(longitude_at(i));
                if lon >= box_.west && lon <= box_.east {
                    i_lo = i_lo.min(i);
                    i_hi = i_hi.max(i);
                }
            }
            let mut j_lo = usize::MAX;
            let mut j_hi = 0usize;
            for j in 0..source_ny {
                let lat = latitude_at(j * source_nx);
                if lat >= box_.south && lat <= box_.north {
                    j_lo = j_lo.min(j);
                    j_hi = j_hi.max(j);
                }
            }
            if i_lo == usize::MAX || j_lo == usize::MAX {
                return Err(err(format!(
                    "--bbox {},{},{},{} selects no cell of the {source_nx}x{source_ny} MRMS grid",
                    box_.west, box_.south, box_.east, box_.north
                )));
            }
            (i_lo, i_hi + 1, j_lo, j_hi + 1)
        }
    };
    let nx = i_end - i_start;
    let ny = j_end - j_start;

    let mut latitude = Vec::with_capacity(nx * ny);
    let mut longitude = Vec::with_capacity(nx * ny);
    let mut values = Vec::with_capacity(nx * ny);
    let mut valid = Vec::with_capacity(nx * ny);
    let mut no_coverage_cells = 0usize;
    let mut beyond_range_cells = 0usize;
    let mut no_echo_cells = 0usize;
    let mut echo_cells = 0usize;
    let mut value_min = f64::INFINITY;
    let mut value_max = f64::NEG_INFINITY;

    for j in j_start..j_end {
        for i in i_start..i_end {
            let index = j * source_nx + i;
            let (lat, lon) = (latitude_at(index), wrap_longitude(longitude_at(index)));
            latitude.push(lat);
            longitude.push(lon);
            let raw_value = f64::from(field.values[index]);
            let (value, is_valid, no_echo) = spec.normalize(raw_value, no_echo_dbz);
            let value = if is_valid && !no_echo { value * unit_multiplier } else { value };
            if !is_valid {
                // Either the decoder masked it (bitmap -> NaN) or the
                // product states no radar coverage. Both are unobserved.
                no_coverage_cells += 1;
                values.push(value);
                valid.push(false);
            } else if radar_range.is_some_and(|range| !range.covers(lat, lon)) {
                // Read as observed, but beyond every radar: unobserved.
                beyond_range_cells += 1;
                values.push(spec.fill);
                valid.push(false);
            } else if no_echo {
                no_echo_cells += 1;
                values.push(value);
                valid.push(true);
                value_min = value_min.min(value);
                value_max = value_max.max(value);
            } else {
                echo_cells += 1;
                values.push(value);
                valid.push(true);
                value_min = value_min.min(value);
                value_max = value_max.max(value);
            }
        }
    }

    let observed = no_echo_cells + echo_cells;
    if observed == 0 {
        return Err(err(
            "every cell of the selected MRMS region is unobserved; a field with no observation \
             in it cannot be scored, and scoring it as all-missing would silently contribute \
             nothing while looking like a frame",
        ));
    }
    // The seam refuses a field whose valid cells leave the quantity's bound,
    // and it is cheaper to say which archive object did it here.
    let (low, high) = match spec.quantity {
        "precipitation_rate" => (0.0, 2000.0),
        "radar_quality_index" => (0.0, 1.0),
        quantity => seam_bounds(quantity).ok_or_else(|| err("MRMS product has no validity bounds"))?,
    };
    if value_min < low || value_max > high {
        return Err(err(format!(
            "decoded {} spans [{value_min:.3}, {value_max:.3}] {}, outside the seam bound [{low}, {high}]",
            spec.quantity, spec.units
        )));
    }

    Ok(Field {
        units: spec.units.to_string(),
        source_units: field.units,
        unit_multiplier,
        grid: GridSpec {
            kind: "regular_latlon".to_string(),
            nx,
            ny,
            source_nx,
            source_ny,
            i_start,
            j_start,
        },
        latitude,
        longitude,
        values,
        valid,
        sentinels: SentinelReport {
            no_coverage_ceiling_dbz: spec.coverage_ceiling,
            no_echo_ceiling_dbz: spec.no_echo_ceiling.unwrap_or(spec.coverage_ceiling),
            no_echo_value_dbz: if spec.no_echo_ceiling.is_some() { no_echo_dbz } else { spec.fill },
            masked_fill_dbz: spec.fill,
            no_coverage_cells,
            no_echo_cells,
            echo_cells,
            masked_cells: no_coverage_cells + beyond_range_cells,
            observed_fraction: observed as f64 / (nx * ny) as f64,
            beyond_radar_range_cells: radar_range.map(|_| beyond_range_cells),
            radar_range_km: radar_range.map(|range| range.range_km),
        },
        value_min,
        value_max,
    })
}

// ---------------------------------------------------------------- records

#[derive(Serialize)]
struct FrameRecord {
    key: String,
    filename: String,
    valid_time: String,
    gzipped: bool,
    size_bytes: u64,
    last_modified: String,
}

impl From<&Frame> for FrameRecord {
    fn from(frame: &Frame) -> Self {
        Self {
            key: frame.object.key.clone(),
            filename: frame.object.key.rsplit('/').next().unwrap_or("").to_string(),
            valid_time: seam_time(frame.valid_time),
            gzipped: frame.gzipped,
            size_bytes: frame.object.size_bytes,
            last_modified: frame.object.last_modified.clone(),
        }
    }
}

#[derive(Serialize)]
struct WindowRecord {
    bucket: String,
    region: String,
    product: String,
    start: String,
    end: String,
    day_prefixes: Vec<String>,
}

fn window_record(options: &Options, start: DateTime<Utc>, end: DateTime<Utc>) -> Result<WindowRecord, Box<dyn Error>> {
    let region = options.region()?;
    let product = options.product()?;
    Ok(WindowRecord {
        bucket: options.bucket().to_string(),
        region: region.to_string(),
        product: product.to_string(),
        start: seam_time(start),
        end: seam_time(end),
        day_prefixes: window_days(start, end)
            .into_iter()
            .map(|day| day_prefix(region, product, day))
            .collect(),
    })
}

fn cmd_list(options: &Options) -> Result<String, Box<dyn Error>> {
    let (start, end) = options.window()?;
    let agent = build_agent();
    let frames = list_frames(
        &agent,
        options.bucket(),
        options.region()?,
        options.product()?,
        start,
        end,
    )?;
    let matched = frames.len();
    let kept: Vec<&Frame> = match options.limit {
        Some(limit) => frames.iter().take(limit).collect(),
        None => frames.iter().collect(),
    };

    #[derive(Serialize)]
    struct ListRecord {
        schema: &'static str,
        status: &'static str,
        window: WindowRecord,
        matched_frames: usize,
        frames: Vec<FrameRecord>,
        total_bytes: u64,
    }

    let record = ListRecord {
        schema: LIST_SCHEMA,
        status: if kept.is_empty() { "EMPTY" } else { "READY" },
        window: window_record(options, start, end)?,
        matched_frames: matched,
        total_bytes: kept.iter().map(|f| f.object.size_bytes).sum(),
        frames: kept.into_iter().map(FrameRecord::from).collect(),
    };
    Ok(format!("{}\n", serde_json::to_string_pretty(&record)?))
}

fn cmd_nearest(options: &Options) -> Result<String, Box<dyn Error>> {
    let target = parse_time(
        options
            .valid_time
            .as_deref()
            .ok_or_else(|| err("--valid-time is required"))?,
    )?;
    let window = options.window_seconds.unwrap_or(240);
    let span = chrono::Duration::seconds(window);
    let agent = build_agent();
    let frames = list_frames(
        &agent,
        options.bucket(),
        options.region()?,
        options.product()?,
        target - span,
        target + span,
    )?;
    let best = frames
        .iter()
        .min_by_key(|frame| (frame.valid_time - target).num_seconds().abs())
        .ok_or_else(|| {
            err(format!(
                "no MRMS frame within {window} s of {}; refusing rather than reaching further, \
                 because a distant frame scored as coincident is a wrong number that looks \
                 like a right one",
                seam_time(target)
            ))
        })?;

    #[derive(Serialize)]
    struct NearestRecord {
        schema: &'static str,
        status: &'static str,
        window: WindowRecord,
        requested_valid_time: String,
        window_seconds: i64,
        offset_seconds: i64,
        candidates: usize,
        frame: FrameRecord,
    }

    let record = NearestRecord {
        schema: NEAREST_SCHEMA,
        status: "READY",
        window: window_record(options, target - span, target + span)?,
        requested_valid_time: seam_time(target),
        window_seconds: window,
        offset_seconds: (best.valid_time - target).num_seconds(),
        candidates: frames.len(),
        frame: FrameRecord::from(best),
    };
    Ok(format!("{}\n", serde_json::to_string_pretty(&record)?))
}

fn cmd_fetch(options: &Options) -> Result<String, Box<dyn Error>> {
    let (start, end) = options.window()?;
    let bucket = options.bucket().to_string();
    let agent = build_agent();
    let frames = list_frames(&agent, &bucket, options.region()?, options.product()?, start, end)?;
    let matched = frames.len();
    let kept: Vec<Frame> = match options.limit {
        Some(limit) => frames.into_iter().take(limit).collect(),
        None => frames,
    };
    if kept.is_empty() {
        return Err(err(format!(
            "no MRMS frames for {} .. {} under s3://{bucket}/{}",
            seam_time(start),
            seam_time(end),
            day_prefix(options.region()?, options.product()?, start.date_naive())
        )));
    }
    // `--out` is the fetch directory (the help: "fetch: a directory", cache
    // default "<out>/.cache").  cache_dir() takes <out>/.cache only when the
    // directory exists, so a new --out was ignored and the objects went to
    // ./.rw-obs-cache with nothing under --out.  Make it first, as `frames`
    // does.
    if let Some(out) = &options.out {
        std::fs::create_dir_all(out)?;
    }
    let cache_dir = options.cache_dir();

    #[derive(Serialize)]
    struct FileRecord {
        key: String,
        path: String,
        valid_time: String,
        bytes: u64,
        sha256: String,
        fetched_at: String,
        cache_hit: bool,
    }

    #[derive(Serialize)]
    struct FetchRecord {
        schema: &'static str,
        status: &'static str,
        window: WindowRecord,
        matched_frames: usize,
        cache_dir: String,
        files: Vec<FileRecord>,
        total_bytes: u64,
        cache_hits: usize,
    }

    let mut files = Vec::new();
    let mut cache_hits = 0usize;
    for frame in &kept {
        let got = download(&agent, &bucket, &cache_dir, frame, !options.no_cache)?;
        if got.cache_hit {
            cache_hits += 1;
        }
        files.push(FileRecord {
            key: frame.object.key.clone(),
            path: got.path.to_string_lossy().to_string(),
            valid_time: seam_time(frame.valid_time),
            bytes: got.bytes,
            sha256: got.sha256,
            fetched_at: got.fetched_at,
            cache_hit: got.cache_hit,
        });
    }
    let record = FetchRecord {
        schema: FETCH_SCHEMA,
        status: "READY",
        window: window_record(options, start, end)?,
        matched_frames: matched,
        cache_dir: cache_dir.to_string_lossy().to_string(),
        total_bytes: files.iter().map(|f| f.bytes).sum(),
        cache_hits,
        files,
    };
    Ok(format!("{}\n", serde_json::to_string_pretty(&record)?))
}

fn cmd_decode(options: &Options) -> Result<String, Box<dyn Error>> {
    let (path, raw, sha256) = source_bytes(options.file.as_deref())?;
    let out = out_pack_path(options.out.as_deref())?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let (valid_time, _) = parse_frame_name(&name, options.product()?).ok_or_else(|| {
        err(format!(
            "cannot read a valid time out of {name:?}; the archive names frames \
             MRMS_<product>_<YYYYMMDD>-<HHMMSS>.grib2[.gz], and a frame decoded under the \
             wrong time would be scored against the wrong hour"
        ))
    })?;

    let spec = decode_spec(options.product()?)?;
    let radar_range = options.radar_range_km.map(RadarRange::wsr88d).transpose()?;
    let field = load_field(&raw, options.bbox, options.no_echo_dbz(), &spec, radar_range.as_ref())?;
    let shape = vec![field.grid.ny, field.grid.nx];
    let mut builder = PayloadBuilder::new();
    builder.push_f64("values", &field.values, shape.clone());
    builder.push_mask("valid", &field.valid, shape);
    let (payload, arrays) = builder.finish();

    let mut provenance = serde_json::to_value(Provenance::new(
        "mrms", options.product()?, rw_obs::absolute_uri(&path), sha256,
        options.fetched_at.clone().unwrap_or_else(|| seam_time(Utc::now())),
    ))?;
    provenance["source_units"] = serde_json::json!(field.source_units);
    provenance["canonical_units"] = serde_json::json!(field.units);
    provenance["unit_multiplier"] = serde_json::json!(field.unit_multiplier);
    let meta = GridPackMeta {
        schema: GRID_SCHEMA.to_string(),
        status: "READY".to_string(),
        quantity: spec.quantity.to_string(),
        units: field.units.clone(),
        accumulation_seconds: spec.accumulation_seconds,
        valid_time: seam_time(valid_time),
        provenance,
        grid: field.grid.clone(),
        sentinels: field.sentinels.clone(),
        value_min_dbz: field.value_min,
        value_max_dbz: field.value_max,
        arrays,
        payload_bytes: payload.len(),
        content_sha256: payload_digest(&payload),
    };
    let bytes = write_pack(&out, &meta, &payload)?;

    #[derive(Serialize)]
    struct DecodeRecord<'a> {
        schema: &'static str,
        status: &'static str,
        pack_path: String,
        pack_schema: &'a str,
        pack_bytes: usize,
        payload_bytes: usize,
        content_sha256: &'a str,
        quantity: &'a str,
        units: &'a str,
        valid_time: &'a str,
        provenance: &'a serde_json::Value,
        grid: &'a GridSpec,
        sentinels: &'a SentinelReport,
        #[serde(rename = "value_min")]
        value_min_dbz: f64,
        #[serde(rename = "value_max")]
        value_max_dbz: f64,
    }

    let record = DecodeRecord {
        schema: DECODE_SCHEMA,
        status: "READY",
        pack_path: out.to_string_lossy().to_string(),
        pack_schema: &meta.schema,
        pack_bytes: bytes,
        payload_bytes: meta.payload_bytes,
        content_sha256: &meta.content_sha256,
        quantity: &meta.quantity,
        units: &meta.units,
        valid_time: &meta.valid_time,
        provenance: &meta.provenance,
        grid: &meta.grid,
        sentinels: &meta.sentinels,
        value_min_dbz: meta.value_min_dbz,
        value_max_dbz: meta.value_max_dbz,
    };
    Ok(format!("{}\n", serde_json::to_string_pretty(&record)?))
}

fn cmd_grid(options: &Options) -> Result<String, Box<dyn Error>> {
    let (_path, raw, _sha) = source_bytes(options.file.as_deref())?;
    let out = out_pack_path(options.out.as_deref())?;
    let spec = decode_spec(options.product()?)?;
    let field = load_field(&raw, options.bbox, options.no_echo_dbz(), &spec, None)?;
    rw_obs::pack::write_geometry(
        &out,
        &field.grid,
        vec![field.grid.ny, field.grid.nx],
        &field.latitude,
        &field.longitude,
        options.product()?,
        GRIDCMD_SCHEMA,
    )
}

fn cmd_verify(options: &Options) -> Result<String, Box<dyn Error>> {
    let path = options
        .pack
        .as_deref()
        .or(options.file.as_deref())
        .or(options.out.as_deref())
        .ok_or_else(|| err("verify needs the pack path in --pack (or --file/--out)"))?;
    rw_obs::pack::verify_pack(
        path,
        VERIFY_SCHEMA,
        |meta: GridPackMeta| meta.arrays,
        |meta: GeoPackMeta<GridSpec>| meta.arrays,
    )
}

// ------------------------------------------------------------- frames

/// One archived object a frame may be cut from.
struct FrameCandidate {
    valid_time: DateTime<Utc>,
    name: String,
    /// The bucket listing row, or a file under `--files`.
    archived: Option<Frame>,
    path: Option<PathBuf>,
}

/// The candidate nearest `target` within the tolerance; the earlier on a tie.
fn nearest_candidate(candidates: &[FrameCandidate], target: DateTime<Utc>) -> Option<&FrameCandidate> {
    candidates
        .iter()
        .filter(|c| (c.valid_time - target).num_seconds().abs() <= FRAME_TOLERANCE_SECONDS)
        .min_by_key(|c| ((c.valid_time - target).num_seconds().abs(), c.valid_time, c.name.clone()))
}

/// The four values a frame needs from one archived composite.
struct CompositeFrame {
    /// NaN where the archive says no coverage (-999, or a masked cell),
    /// -99 where it says no echo, dBZ elsewhere; row-major in the archive's
    /// own row order.
    values: Vec<f32>,
    lattice: serde_json::Value,
    /// (ny, nx)
    shape: (usize, usize),
    /// echo, no echo, no coverage
    census: [usize; 3],
}

fn composite_frame(raw: &[u8], bbox: Option<BoundingBox>) -> Result<CompositeFrame, Box<dyn Error>> {
    let spec = decode_spec(DEFAULT_PRODUCT)?;
    let field = decode_raw(raw, &spec)?;
    if !spec.accepted_units.iter().any(|(units, _)| *units == field.units) {
        return Err(err(format!("MRMS composite arrived in units {:?}, not dBZ", field.units)));
    }
    let (snx, sny) = (field.grid.shape.nx, field.grid.shape.ny);
    let cells = snx * sny;
    if field.values.len() != cells || snx < 2 || sny < 2 {
        return Err(err("MRMS composite grid is not a 2D lattice of its stated shape"));
    }
    let (lat, lon): (Vec<f64>, Vec<f64>) = match &field.native_coordinates {
        Some((lat, lon)) if lat.len() == cells && lon.len() == cells => (lat.clone(), lon.clone()),
        _ => (
            field.grid.lat_deg.iter().map(|v| f64::from(*v)).collect(),
            field.grid.lon_deg.iter().map(|v| f64::from(*v)).collect(),
        ),
    };
    let (i0, i1, j0, j1) = match bbox {
        None => (0, snx, 0, sny),
        Some(b) => {
            let is: Vec<usize> = (0..snx)
                .filter(|&i| {
                    let x = wrap_longitude(lon[i]);
                    x >= b.west && x <= b.east
                })
                .collect();
            let js: Vec<usize> = (0..sny)
                .filter(|&j| lat[j * snx] >= b.south && lat[j * snx] <= b.north)
                .collect();
            match (is.first(), is.last(), js.first(), js.last()) {
                (Some(a), Some(z), Some(c), Some(d)) if z > a && d > c => (*a, z + 1, *c, d + 1),
                _ => return Err(err("--bbox keeps fewer than 2 x 2 cells of the MRMS lattice")),
            }
        }
    };
    let (nx, ny) = (i1 - i0, j1 - j0);
    let at = |j: usize, i: usize| (j0 + j) * snx + i0 + i;
    // The lattice as the coordinates state it: spacing from the first to
    // the last row and column, so rounding in one cell does not set it.
    let lat0 = lat[at(0, 0)];
    let dlat = (lat[at(ny - 1, 0)] - lat0) / (ny - 1) as f64;
    let lon0 = wrap_longitude(lon[at(0, 0)]);
    let span = (wrap_longitude(lon[at(0, nx - 1)]) - lon0).rem_euclid(360.0);
    let dlon = span / (nx - 1) as f64;
    if !(dlat.is_finite() && dlat != 0.0 && dlon.is_finite() && dlon > 0.0) {
        return Err(err(format!("MRMS lattice spacing dlat={dlat} dlon={dlon} is not a regular lattice")));
    }
    // Keyed as the frames contract keys them (docs/nowcast-frames.md).
    let corner = |j: usize, i: usize| serde_json::json!([lat[at(j, i)], wrap_longitude(lon[at(j, i)])]);
    let lattice = serde_json::json!({
        "kind": "latlon",
        "lat0": lat0, "lon0": lon0, "dlat": dlat, "dlon": dlon,
        "nx": nx, "ny": ny,
        "row_order": if dlat > 0.0 { "south_to_north" } else { "north_to_south" },
        "corners_latlon": {
            "j0_i0": corner(0, 0), "j0_in": corner(0, nx - 1),
            "jn_i0": corner(ny - 1, 0), "jn_in": corner(ny - 1, nx - 1),
        },
        "subset": {"source_nx": snx, "source_ny": sny, "i_start": i0, "j_start": j0},
    });
    let mut census = [0usize; 3];
    let mut values = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let raw_value = f64::from(field.values[at(j, i)]);
            values.push(if !raw_value.is_finite() || raw_value <= NO_COVERAGE_CEILING_DBZ {
                census[2] += 1;
                f32::NAN
            } else if raw_value <= NO_ECHO_CEILING_DBZ {
                census[1] += 1;
                -99.0
            } else {
                census[0] += 1;
                raw_value as f32
            });
        }
    }
    Ok(CompositeFrame { values, lattice, shape: (ny, nx), census })
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&temporary, bytes)?;
    std::fs::rename(&temporary, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&temporary);
    })?;
    Ok(())
}

fn zulu(when: DateTime<Utc>) -> String {
    format!("{}Z", seam_time(when))
}

fn cmd_frames(options: &Options) -> Result<String, Box<dyn Error>> {
    let started = std::time::Instant::now();
    if options.product()? != DEFAULT_PRODUCT {
        return Err(err(format!(
            "frames writes the composite {DEFAULT_PRODUCT} only; the heating windows read a \
             column maximum, and another product under that name would be heated as one"
        )));
    }
    let issue = parse_time(options.issue.as_deref().ok_or_else(|| err("--issue is required"))?)?;
    let (start, end) = options.window()?;
    let step = options.step_minutes.ok_or_else(|| err("--step-minutes is required"))?;
    let out = options.out.clone().ok_or_else(|| err("--out is required (the frames root)"))?;
    let mut targets = Vec::new();
    let mut when = start;
    while when <= end {
        targets.push(when);
        when += chrono::Duration::minutes(step);
    }
    let tolerance = chrono::Duration::seconds(FRAME_TOLERANCE_SECONDS);
    let agent = build_agent();
    let mut candidates: Vec<FrameCandidate> = Vec::new();
    match &options.files {
        Some(dir) => {
            for entry in std::fs::read_dir(dir)
                .map_err(|e| err(format!("cannot read --files {}: {e}", dir.display())))?
            {
                let path = entry?.path();
                let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                if let Some((valid_time, _)) = parse_frame_name(&name, DEFAULT_PRODUCT) {
                    candidates.push(FrameCandidate { valid_time, name, archived: None, path: Some(path) });
                }
            }
        }
        None => {
            for frame in list_frames(&agent, options.bucket(), options.region()?, DEFAULT_PRODUCT,
                                     start - tolerance, end + tolerance)? {
                let name = frame.object.key.rsplit('/').next().unwrap_or("").to_string();
                candidates.push(FrameCandidate {
                    valid_time: frame.valid_time, name, archived: Some(frame), path: None,
                });
            }
        }
    }
    // Every frame is found before anything is fetched or written.
    let chosen: Vec<&FrameCandidate> = targets
        .iter()
        .map(|target| {
            nearest_candidate(&candidates, *target).ok_or_else(|| {
                err(format!(
                    "no MRMS composite within {FRAME_TOLERANCE_SECONDS} s of {}; a window \
                     without its frame would run on the model while the record says forced",
                    zulu(*target)
                ))
            })
        })
        .collect::<Result<_, _>>()?;
    std::fs::create_dir_all(&out)?;
    let cache_dir = options.cache_dir();
    let mut frames = Vec::new();
    let mut inputs = Vec::new();
    let mut slots = Vec::new();
    let mut lattice: Option<serde_json::Value> = None;
    let mut latest = None::<DateTime<Utc>>;
    for (target, candidate) in targets.iter().zip(&chosen) {
        let (raw, sha256, bucket, key) = match (&candidate.archived, &candidate.path) {
            (Some(frame), _) => {
                let got = download(&agent, options.bucket(), &cache_dir, frame, !options.no_cache)?;
                (std::fs::read(&got.path)?, got.sha256, Some(options.bucket().to_string()),
                 frame.object.key.clone())
            }
            (None, Some(path)) => {
                let raw = std::fs::read(path)?;
                let digest = hex_sha256(&raw);
                (raw, digest, None, rw_obs::absolute_uri(path))
            }
            _ => unreachable!("a candidate is listed or local"),
        };
        let frame = composite_frame(&raw, options.bbox)?;
        match &lattice {
            None => lattice = Some(frame.lattice.clone()),
            Some(first) if *first != frame.lattice => {
                return Err(err(format!(
                    "the composite at {} sits on another lattice than the first frame's; the \
                     frames contract states one lattice for every frame",
                    zulu(candidate.valid_time)
                )))
            }
            Some(_) => {}
        }
        latest = Some(latest.map_or(candidate.valid_time, |l| l.max(candidate.valid_time)));
        let bytes: Vec<u8> = frame.values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let directory = target.format("%Y%m%dT%H%MZ").to_string();
        let file = format!("{directory}/refc.f32");
        write_file_atomic(&out.join(&file), &bytes)?;
        let stamp = zulu(candidate.valid_time);
        frames.push(serde_json::json!({
            "valid": stamp,
            "stamp": stamp,
            "nominal": zulu(*target),
            "offset_seconds": (candidate.valid_time - *target).num_seconds(),
            "lead_minutes": (*target - issue).num_seconds() as f64 / 60.0,
            "file": file,
            "shape": [1, frame.shape.0, frame.shape.1],
            "dtype": "float32-le",
            "sha256": hex_sha256(&bytes),
            "cells": {"echo": frame.census[0], "no_echo": frame.census[1],
                      "no_coverage": frame.census[2]},
        }));
        inputs.push(serde_json::json!({
            "stream": "mrms-composite", "bucket": bucket, "key": key,
            "name": candidate.name, "stamp": stamp, "slot": zulu(*target),
            "sha256": sha256, "bytes": raw.len(),
            "after_issue": candidate.valid_time > issue,
        }));
        slots.push(serde_json::json!({
            "stream": "mrms-composite", "slot": zulu(*target), "stamp": stamp,
            "offset_seconds": (candidate.valid_time - *target).num_seconds(),
        }));
    }
    let causal = chosen.iter().all(|c| c.valid_time <= issue);
    let inputs_doc = serde_json::json!({"schema": INPUTS_SCHEMA, "objects": inputs, "slots": slots});
    let inputs_text = format!("{}\n", serde_json::to_string_pretty(&inputs_doc)?);
    write_file_atomic(&out.join("inputs.json"), inputs_text.as_bytes())?;
    let receipt = serde_json::json!({
        "schema": NOWCAST_FRAMES_SCHEMA,
        "status": "READY",
        "source": {
            "kind": "observed",
            "id": "mrms-composite",
            "package": "rw_mrms",
            "revision": VERSION,
            "code": {"rw_mrms": VERSION},
            "product": DEFAULT_PRODUCT,
        },
        "issue_time": zulu(issue),
        "latest_input_time": latest.map(zulu),
        "causal": causal,
        "causal_rule": "true only when every frame's own stamp is at or before issue_time",
        "variable": "refc",
        "units": "dBZ",
        "members": 1,
        "conventions": {
            "no_coverage": "NaN (archive -999 or masked)",
            "observed_no_echo": -99.0,
            "tolerance_seconds": FRAME_TOLERANCE_SECONDS,
        },
        "lattice": lattice,
        "inputs": {"file": "inputs.json", "sha256": hex_sha256(inputs_text.as_bytes())},
        "frames": frames,
        "timing": {"seconds": (started.elapsed().as_secs_f64() * 1000.0).round() / 1000.0},
        "peak_device_bytes": null,
    });
    let text = format!("{}\n", serde_json::to_string_pretty(&receipt)?);
    write_file_atomic(&out.join("nowcast.json"), text.as_bytes())?;
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radar_range_masks_a_no_echo_cell_beyond_every_wsr88d_and_keeps_one_inside() {
        use rustwx_core::{GridShape, LatLonGrid};
        let spec = decode_spec(DEFAULT_PRODUCT).unwrap();
        // PHKI (South Kauai, 21.8939 N 159.5525 W), the westernmost radar.
        // Along its latitude 1, 2 and 3 degrees west are about 103, 206 and
        // 310 km from it, and every other radar is farther.
        let lats = vec![21.8939; 4];
        let lons = vec![-160.5525, -161.5525, -162.5525, -162.5525];
        let field = || SelectedField2D::new(
            spec.selector.unwrap(), "dBZ",
            LatLonGrid {shape: GridShape {nx: 4, ny: 1}, lat_deg: lats.clone().into(),
                        lon_deg: lons.clone().into()},
            vec![-99.0, -99.0, -99.0, -999.0],
        ).unwrap();
        let range = RadarRange::wsr88d(230.0).unwrap();
        assert!(range.sites.len() >= 150, "the catalog's WSR-88Ds");
        let masked = canonical_field(field(), None, DEFAULT_NO_ECHO_DBZ, &spec, Some(&range)).unwrap();
        assert_eq!(masked.valid, vec![true, true, false, false]);
        assert_eq!(masked.sentinels.no_echo_cells, 2);
        assert_eq!(masked.sentinels.no_coverage_cells, 1);
        assert_eq!(masked.sentinels.beyond_radar_range_cells, Some(1));
        assert_eq!(masked.sentinels.masked_cells, 2);
        assert_eq!(masked.sentinels.radar_range_km, Some(230.0));
        assert_eq!(masked.values[2], MASKED_FILL_DBZ);
        // Without the option the cell 334 km out is an observed no echo,
        // and the record carries neither new key.
        let plain = canonical_field(field(), None, DEFAULT_NO_ECHO_DBZ, &spec, None).unwrap();
        assert_eq!(plain.valid, vec![true, true, true, false]);
        assert_eq!(plain.sentinels.beyond_radar_range_cells, None);
        let record = serde_json::to_value(&plain.sentinels).unwrap();
        assert!(record.get("beyond_radar_range_cells").is_none());
        assert!(record.get("radar_range_km").is_none());
        // A QPE product is not a radar-only field: refused by name.
        let qpe = decode_spec("MultiSensor_QPE_01H_Pass2_00.00").unwrap();
        let rain = SelectedField2D::new(
            qpe.selector.unwrap(), "mm",
            LatLonGrid {shape: GridShape {nx: 1, ny: 1}, lat_deg: vec![20.0].into(), lon_deg: vec![-157.0].into()},
            vec![0.0],
        ).unwrap();
        let refused = canonical_field(rain, None, DEFAULT_NO_ECHO_DBZ, &qpe, Some(&range));
        assert!(refused.err().unwrap().to_string().contains("--radar-range-km"));
    }

    #[test]
    fn liquid_mass_accumulations_become_canonical_depth_without_changing_values() {
        use rustwx_core::{GridShape, LatLonGrid};
        let spec = decode_spec("MultiSensor_QPE_01H_Pass2_00.00").unwrap();
        let field = |units| SelectedField2D::new(
            spec.selector.unwrap(), units,
            LatLonGrid {shape: GridShape {nx: 2, ny: 1}, lat_deg: vec![35.0; 2].into(), lon_deg: vec![-100.0,-99.0].into()},
            vec![0.0, 5.0],
        ).unwrap();
        let decoded = canonical_field(field("kg/m^2"), None, DEFAULT_NO_ECHO_DBZ, &spec, None).unwrap();
        assert_eq!(spec.quantity, QUANTITY_PRECIPITATION_ACCUMULATION);
        assert_eq!(decoded.units, "mm");
        assert_eq!(decoded.source_units, "kg/m^2");
        assert_eq!(decoded.unit_multiplier, 1.0);
        assert_eq!(decoded.values, vec![0.0,5.0]);
        assert_eq!(decoded.valid, vec![true,true]);
        assert_eq!(decoded.value_min, 0.0);
        assert_eq!(decoded.value_max, 5.0);
        assert!(canonical_field(field("m/s"), None, DEFAULT_NO_ECHO_DBZ, &spec, None).is_err());
    }

    #[test]
    fn precipitation_metadata_keeps_dry_cells_and_masks_both_missing_sentinels() {
        let specs = decode_specs();
        for spec in specs.iter().filter(|spec| spec.accumulation_seconds.is_some()) {
            assert_eq!(spec.quantity, QUANTITY_PRECIPITATION_ACCUMULATION);
            assert_eq!(spec.units, "mm");
            let seconds = spec.accumulation_seconds.unwrap();
            assert!(seconds > 0 && seconds % 3600 == 0, "{}: {seconds}", spec.product);
            assert_eq!(spec.normalize(0.0, -35.0), (0.0, true, false));
            assert_eq!(spec.normalize(5.0, -35.0), (5.0, true, false));
            assert_eq!(spec.normalize(-1.0, -35.0), (0.0, false, false));
            assert_eq!(spec.normalize(-3.0, -35.0), (0.0, false, false));
            assert_eq!(spec.normalize(f64::NAN, -35.0), (0.0, false, false));
        }
        let reflectivity = decode_spec(DEFAULT_PRODUCT).unwrap();
        assert_eq!(reflectivity.normalize(-99.0, -35.0), (-35.0, true, true));
        assert_eq!(reflectivity.normalize(-999.0, -35.0), (-35.0, false, false));
    }

    #[test]
    fn rate_and_quality_rows_keep_units_parameters_and_dry_support_separate() {
        let rate = decode_spec("PrecipRate_00.00").unwrap();
        assert_eq!(rate.native_parameter, Some([209, 6, 1]));
        assert_eq!(rate.selector, None);
        assert_eq!(rate.quantity, "precipitation_rate");
        assert_eq!(rate.units, "mm/hr");
        assert_eq!(rate.accumulation_seconds, None);
        let quality = decode_spec("RadarQualityIndex_00.00").unwrap();
        assert_eq!(quality.native_parameter, Some([209, 8, 0]));
        assert_eq!(quality.quantity, "radar_quality_index");
        for spec in [&rate, &quality] {
            assert_eq!(spec.normalize(0.0, -35.0), (0.0, true, false));
            assert_eq!(spec.normalize(-1.0, -35.0), (0.0, false, false));
            assert_eq!(spec.normalize(-3.0, -35.0), (0.0, false, false));
        }
        let qpe = decode_spec("RadarOnly_QPE_01H_00.00").unwrap();
        assert_eq!(qpe.native_parameter, Some([209, 6, 2]));
        assert_eq!(qpe.accumulation_seconds, Some(3600));
        assert_eq!(qpe.units, "mm");
    }

    #[test]
    fn rate_values_are_not_rescaled_as_mass_accumulation() {
        let spec = decode_spec("PrecipRate_00.00").unwrap();
        let field = DecodedField {
            units: "mm/hr".to_string(),
            grid: LatLonGrid {shape: GridShape {nx: 3, ny: 1}, lat_deg: vec![35.0; 3].into(), lon_deg: vec![-100.0, -99.0, -98.0].into()},
            values: vec![0.0, 12.0, -3.0],
            native_coordinates: None,
        };
        let result = canonical_field(field, None, DEFAULT_NO_ECHO_DBZ, &spec, None).unwrap();
        assert_eq!(result.units, "mm/hr");
        assert_eq!(result.values, vec![0.0, 12.0, 0.0]);
        assert_eq!(result.valid, vec![true, true, false]);
    }

    #[test]
    fn mesh_keeps_observed_zero_and_uses_500_m_selector() {
        for spec in decode_specs().iter().filter(|s| s.quantity == "maximum_estimated_hail_size") {
            assert_eq!(spec.native_altitude_m(), 500.0);
            assert_eq!(spec.normalize(0.0, -35.0), (0.0,true,false));
            assert_eq!(spec.normalize(76.2, -35.0), (76.2,true,false));
            assert_eq!(spec.normalize(-1.0, -35.0), (0.0,false,false));
            assert_eq!(spec.normalize(-3.0, -35.0), (0.0,false,false));
        }
    }

    #[test]
    fn help_version_and_abi_are_stable_surfaces() {
        assert!(run(&[]).unwrap().contains("usage: rw_mrms"));
        let help = run(&["--help".to_string()]).unwrap();
        for subcommand in ["list", "nearest", "fetch", "decode", "grid", "verify", "frames"] {
            assert!(help.contains(subcommand), "usage must document {subcommand}");
        }
        assert!(run(&["--version".to_string()]).unwrap().starts_with("rw_mrms "));
        assert_eq!(run(&["--abi".to_string()]).unwrap(), format!("{ABI_MARKER}\n"));
    }

    #[test]
    fn unknown_subcommands_and_options_fail_closed() {
        assert!(run(&["superob".to_string()]).is_err());
        assert!(Options::parse(&["--nope".to_string()]).is_err());
        assert!(Options::parse(&["--product".to_string()]).is_err());
    }

    #[test]
    fn frame_names_parse_with_their_own_seconds_and_reject_neighbours() {
        let product = DEFAULT_PRODUCT;
        let (when, gz) = parse_frame_name(
            "MRMS_MergedReflectivityQCComposite_00.50_20211210-210037.grib2.gz",
            product,
        )
        .unwrap();
        assert!(gz);
        assert_eq!(seam_time(when), "2021-12-10T21:00:37");
        // Plain (ungzipped) spelling is accepted too.
        let (when, gz) = parse_frame_name(
            "MRMS_MergedReflectivityQCComposite_00.50_20240521-210037.grib2",
            product,
        )
        .unwrap();
        assert!(!gz);
        assert_eq!(seam_time(when), "2024-05-21T21:00:37");
        // A different product's frame is not this product's frame.
        assert!(parse_frame_name(
            "MRMS_MergedReflectivityQCComposite_00.25_20211210-210037.grib2.gz",
            product
        )
        .is_none());
        // Junk, wrong extension, and short stamps are all refused.
        assert!(parse_frame_name("readme.txt", product).is_none());
        assert!(parse_frame_name(
            "MRMS_MergedReflectivityQCComposite_00.50_20211210-2100.grib2.gz",
            product
        )
        .is_none());
        assert!(parse_frame_name(
            "MRMS_MergedReflectivityQCComposite_00.50_20211210-210037.nc",
            product
        )
        .is_none());
    }

    #[test]
    fn day_prefixes_cover_a_window_that_crosses_midnight() {
        let start = parse_time("2021-12-10T23:00:00Z").unwrap();
        let end = parse_time("2021-12-11T01:00:00Z").unwrap();
        let days = window_days(start, end);
        assert_eq!(days.len(), 2);
        let prefixes: Vec<String> = days
            .into_iter()
            .map(|d| day_prefix(DEFAULT_REGION, DEFAULT_PRODUCT, d))
            .collect();
        assert_eq!(
            prefixes,
            vec![
                "CONUS/MergedReflectivityQCComposite_00.50/20211210/".to_string(),
                "CONUS/MergedReflectivityQCComposite_00.50/20211211/".to_string(),
            ]
        );
    }

    #[test]
    fn a_prefix_token_that_would_walk_out_of_the_cache_is_refused() {
        assert!(check_prefix_token("MergedReflectivityQCComposite_00.50", "--product").is_ok());
        assert!(check_prefix_token("CONUS", "--region").is_ok());
        for hostile in ["../etc", "a/b", "..", ".", "", "with space", "C:\\x"] {
            assert!(
                check_prefix_token(hostile, "--product").is_err(),
                "{hostile:?} must be refused"
            );
        }
    }

    #[test]
    fn the_cache_path_refuses_a_key_that_climbs_out() {
        let root = Path::new("cache");
        assert!(cached_object_path(root, "b", "CONUS/x/20211210/f.grib2.gz").is_ok());
        assert!(cached_object_path(root, "b", "../../escape").is_err());
        assert!(cached_object_path(root, "b", "CONUS/../../escape").is_err());
    }

    #[test]
    fn a_backwards_window_is_refused_before_any_request() {
        let options = Options {
            start: Some("2021-12-10T21:30:00Z".to_string()),
            end: Some("2021-12-10T21:00:00Z".to_string()),
            ..Options::default()
        };
        assert!(options.window().unwrap_err().to_string().contains("precedes"));
    }

    #[test]
    fn a_bounding_box_must_be_ordered_wrapped_and_not_cross_the_antimeridian() {
        let box_ = BoundingBox::parse("-100,33,-88,43").unwrap();
        assert_eq!(box_.west, -100.0);
        assert_eq!(box_.north, 43.0);
        for hostile in [
            "-100,33,-88",          // too few
            "-88,33,-100,43",       // east of west
            "-100,43,-88,33",       // north below south
            "170,33,-170,43",       // crosses the antimeridian
            "-100,33,-88,95",       // latitude out of range
            "-190,33,-88,43",       // longitude out of range
            "-100,33,180,43",       // +180 is not a seam longitude
            "a,b,c,d",
        ] {
            assert!(BoundingBox::parse(hostile).is_err(), "{hostile:?} must be refused");
        }
    }

    #[test]
    fn a_western_box_parses_detached_and_attached() {
        let want = BoundingBox { west: -125.0, south: 25.0, east: -67.0, north: 50.0 };
        let detached = Options::parse(&["--bbox".to_string(), "-125,25,-67,50".to_string()]).unwrap();
        assert_eq!(detached.bbox, Some(want));
        let attached = Options::parse(&["--bbox=-125,25,-67,50".to_string()]).unwrap();
        assert_eq!(attached.bbox, Some(want));
        let product = Options::parse(&["--product=PrecipRate_00.00".to_string()]).unwrap();
        assert_eq!(product.product.as_deref(), Some("PrecipRate_00.00"));
        assert!(Options::parse(&["--no-cache=yes".to_string()]).is_err());
        assert!(Options::parse(&["--nope=1".to_string()]).is_err());
    }

    #[test]
    fn a_zero_to_360_box_names_the_same_ground() {
        let box_ = BoundingBox::parse("235,25,293,50").unwrap();
        assert_eq!(box_, BoundingBox { west: -125.0, south: 25.0, east: -67.0, north: 50.0 });
        // One longitude under 180 and one past it: still the 0..360 convention.
        let box_ = BoundingBox::parse("170,25,185,50");
        assert!(box_.is_err(), "170..185 crosses the antimeridian once wrapped");
        let box_ = BoundingBox::parse("120,25,250,50");
        assert!(box_.is_err(), "120..250 crosses the antimeridian once wrapped");
        let box_ = BoundingBox::parse("250,25,260,50").unwrap();
        assert_eq!((box_.west, box_.east), (-110.0, -100.0));
    }

    #[test]
    fn a_zero_to_360_box_still_refuses_what_it_cannot_mean() {
        for hostile in [
            "170,33,190,43",  // crosses the antimeridian once wrapped
            "235,25,370,50",  // past 360
            "-10,25,200,50",  // mixes a negative with a 0..360 longitude
        ] {
            assert!(BoundingBox::parse(hostile).is_err(), "{hostile:?} must be refused");
        }
    }

    #[test]
    fn longer_qpe_accumulations_come_from_the_product_table() {
        let six = decode_spec("MultiSensor_QPE_06H_Pass2_00.00").unwrap();
        assert_eq!(six.native_parameter, Some([209, 6, 39]));
        assert_eq!(six.accumulation_seconds, Some(21_600));
        assert_eq!(six.quantity, QUANTITY_PRECIPITATION_ACCUMULATION);
        assert_eq!(six.normalize(-1.0, -35.0), (0.0, false, false));
        assert_eq!(six.normalize(-3.0, -35.0), (0.0, false, false));
        assert_eq!(six.normalize(0.0, -35.0), (0.0, true, false));
        // The built-in hourly row keeps precedence over its table twin.
        let hourly = decode_spec("MultiSensor_QPE_01H_Pass2_00.00").unwrap();
        assert!(hourly.selector.is_some());
        assert_eq!(
            decode_specs().iter().filter(|s| s.product == "MultiSensor_QPE_01H_Pass2_00.00").count(),
            1
        );
    }

    #[test]
    fn the_no_echo_value_must_stay_inside_the_seam_bound() {
        let parsed = Options::parse(&["--no-echo-dbz".to_string(), "-35".to_string()]).unwrap();
        assert_eq!(parsed.no_echo_dbz(), -35.0);
        assert_eq!(Options::default().no_echo_dbz(), DEFAULT_NO_ECHO_DBZ);
        for hostile in ["-999", "1e9", "nan", "low"] {
            assert!(
                Options::parse(&["--no-echo-dbz".to_string(), hostile.to_string()]).is_err(),
                "{hostile:?} must be refused"
            );
        }
    }

    #[test]
    fn the_two_sentinels_are_ordered_so_no_coverage_never_reads_as_no_echo() {
        // -999 must be caught by the coverage test before the echo test can
        // see it; the ordering is the whole correctness of the classifier.
        assert!(NO_COVERAGE_CEILING_DBZ < NO_ECHO_CEILING_DBZ);
        assert!(-999.0 <= NO_COVERAGE_CEILING_DBZ);
        assert!(-99.0 > NO_COVERAGE_CEILING_DBZ && -99.0 <= NO_ECHO_CEILING_DBZ);
        // The lowest real datum measured in the archive is -31.5 dBZ, which
        // must land on the observed side of both.
        assert!(-31.5 > NO_ECHO_CEILING_DBZ);
        // And every registered FSS threshold is above the no-echo floor, so
        // a no-echo cell can never be counted as an exceedance.
        for threshold in [20.0, 30.0, 40.0, 50.0] {
            assert!(DEFAULT_NO_ECHO_DBZ < threshold);
        }
        let (low, high) = seam_bounds(QUANTITY_COMPOSITE_REFLECTIVITY).unwrap();
        assert!(DEFAULT_NO_ECHO_DBZ >= low && DEFAULT_NO_ECHO_DBZ <= high);
        assert!(MASKED_FILL_DBZ >= low && MASKED_FILL_DBZ <= high);
    }

    #[test]
    fn decode_and_grid_require_both_a_source_and_a_destination() {
        assert!(cmd_decode(&Options::default()).is_err());
        assert!(cmd_grid(&Options::default()).is_err());
        assert!(cmd_verify(&Options::default()).is_err());
        let only_file = Options {
            file: Some(PathBuf::from("nope.grib2.gz")),
            ..Options::default()
        };
        assert!(cmd_decode(&only_file).is_err());
    }

    #[test]
    fn nearest_requires_a_valid_time() {
        assert!(cmd_nearest(&Options::default()).is_err());
    }
}
