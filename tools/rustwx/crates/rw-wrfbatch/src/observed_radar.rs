//! Observed radar on the model's own map: NEXRAD level II volumes gridded
//! onto the frame's cells, so a radar map and a model map share one frame.
//!
//! THE BREAKAGE THIS PREVENTS: observed radar could not be drawn by the
//! renderer at all, so a model map and the radar it is judged against were
//! drawn by two programs on two frames and could not be laid side by side.
//!
//! Two planes, each a generic product:
//!
//! | product | what it is |
//! |---|---|
//! | `var:obs_radar_lowest_tilt` | reflectivity on the lowest beam that reached each cell, from the nearest radar that saw it |
//! | `var:obs_radar_composite` | the highest reflectivity in any beam above each cell, from any radar |
//!
//! The volumes are named by `--radar-volumes` (or `RUSTWX_RADAR_VOLUMES`):
//! files or folders, separated by `;` or `,`.  For each frame the renderer
//! takes, per radar, the volume whose start is nearest the frame's valid time
//! and no more than ten minutes from it, so one list serves a whole series.
//!
//! **How a cell gets its value.**  For each radar, the cell's distance and
//! bearing from the radar give, for each sweep, the slant range at which that
//! sweep's beam passes over the cell (a 4/3-earth beam, the same geometry
//! `rw_nexrad grid-ref` uses), and the bearing picks the radial.  The gate
//! there is read: a measured value is an echo; "below threshold" means the
//! radar looked and saw nothing (drawn clear).  Range-folded gates are not
//! used.  An echo under 45 dBZ whose correlation coefficient is under 0.80 is
//! treated as not weather (the same declared filter as `grid-ref`) and is
//! skipped, so the beam above it or another radar fills the cell.  The
//! lowest-tilt mosaic takes the nearest radar whose lowest beam over the cell
//! held an echo; the composite takes the highest echo of any radar.  Reading
//! the gate over each cell, rather than placing each gate in a cell, leaves
//! no holes on a grid finer than the radar's beam.
//!
//! The decoder is the workspace's own (`rw-nexrad`, `wx-radar`; MIT, shipped
//! in this package since 2.x).

use std::path::{Path, PathBuf};

use chrono::{DateTime, NaiveDateTime, Utc};
use rayon::prelude::*;
use wx_radar::level2::{censor, Level2Sweep};
use wx_radar::products::RadarProduct;

/// Where the volumes are named for every import in this process.
pub const VOLUMES_ENV: &str = "RUSTWX_RADAR_VOLUMES";
/// The lowest-beam plane's store name.
pub const LOWEST_TILT: &str = "obs_radar_lowest_tilt";
/// The composite plane's store name.
pub const COMPOSITE: &str = "obs_radar_composite";

/// The farthest a radar's reflectivity is used, metres.
const MAX_RANGE_M: f64 = 230_000.0;
/// The most a volume's start may differ from the frame's valid time, seconds.
const MAX_OFFSET_S: i64 = 600;
/// Sweeps above this elevation are not used, degrees.
const MAX_ELEVATION_DEG: f32 = 20.0;
/// Mean earth radius for the cell-to-radar distance, and the 4/3-earth beam.
const EARTH_RADIUS_M: f64 = 6_370_000.0;
const REFRACTION_FACTOR: f64 = 4.0 / 3.0;
/// A radial is used for a bearing within this many degrees of it.
const MAX_AZIMUTH_GAP_DEG: f64 = 1.0;
const NONMET_RHO_MAX: f32 = 0.80;
const NONMET_SHIELD_DBZ: f32 = 45.0;

/// The volume files named by `spec`: files, or every file in a folder.
pub fn volume_files(spec: &str) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for part in spec.split([';', ',']).map(str::trim).filter(|part| !part.is_empty()) {
        let path = Path::new(part);
        if path.is_dir() {
            let mut inside: Vec<PathBuf> = std::fs::read_dir(path)
                .into_iter()
                .flatten()
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.is_file())
                .collect();
            inside.sort();
            files.extend(inside);
        } else {
            files.push(path.to_path_buf());
        }
    }
    files
}

/// For each radar, the volume nearest `valid` (by the time in its file
/// name) and within [`MAX_OFFSET_S`].
pub fn nearest_volumes(files: &[PathBuf], valid: DateTime<Utc>) -> Vec<(PathBuf, i64)> {
    let mut best: std::collections::BTreeMap<String, (PathBuf, i64)> = std::collections::BTreeMap::new();
    for file in files {
        let name = file.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let Some(key) = rw_nexrad::s3::parse_volume_key(&name) else { continue };
        let offset = (key.valid_time - valid).num_seconds();
        if offset.abs() > MAX_OFFSET_S {
            continue;
        }
        let keep = best.get(&key.site).is_none_or(|(_, kept)| offset.abs() < kept.abs());
        if keep {
            best.insert(key.site, (file.clone(), offset));
        }
    }
    best.into_values().collect()
}

/// One sweep, ready for reading by bearing and range.
struct Sweep<'a> {
    elevation_deg: f64,
    sweep: &'a Level2Sweep,
    /// For each tenth of a degree of bearing, the nearest radial within
    /// [`MAX_AZIMUTH_GAP_DEG`].
    by_bearing: Vec<Option<u32>>,
}

impl<'a> Sweep<'a> {
    fn new(sweep: &'a Level2Sweep) -> Option<Self> {
        let has_ref = sweep
            .radials
            .iter()
            .any(|radial| radial.moments.iter().any(|m| m.product == RadarProduct::Reflectivity));
        if !has_ref || sweep.elevation_angle > MAX_ELEVATION_DEG {
            return None;
        }
        let mut by_bearing = vec![None; 3600];
        let mut gap = vec![f64::INFINITY; 3600];
        for (index, radial) in sweep.radials.iter().enumerate() {
            let azimuth = f64::from(radial.azimuth).rem_euclid(360.0);
            let reach = (MAX_AZIMUTH_GAP_DEG * 10.0).ceil() as i64;
            let centre = (azimuth * 10.0).round() as i64;
            for step in -reach..=reach {
                let bin = (centre + step).rem_euclid(3600) as usize;
                let bin_deg = bin as f64 / 10.0;
                let mut distance = (bin_deg - azimuth).abs();
                if distance > 180.0 {
                    distance = 360.0 - distance;
                }
                if distance <= MAX_AZIMUTH_GAP_DEG && distance < gap[bin] {
                    gap[bin] = distance;
                    by_bearing[bin] = Some(index as u32);
                }
            }
        }
        let elevation_deg = f64::from(sweep.elevation_angle);
        Some(Self { elevation_deg, sweep, by_bearing })
    }

    /// The gate this sweep's beam reads over a cell `arc_m` along the ground
    /// at `bearing_deg`: `Some(Some(dbz))` an echo, `Some(None)` clear, `None`
    /// not seen.
    fn read(&self, arc_m: f64, bearing_deg: f64, radar_alt_m: f64) -> Option<Option<f32>> {
        let radial = self.by_bearing[((bearing_deg.rem_euclid(360.0) * 10.0).round() as usize) % 3600]?;
        let radial = &self.sweep.radials[radial as usize];
        let reflectivity = radial.moments.iter().find(|m| m.product == RadarProduct::Reflectivity)?;
        let effective = EARTH_RADIUS_M * REFRACTION_FACTOR;
        let theta = arc_m / effective;
        let angle = self.elevation_deg.to_radians() + theta;
        if angle.cos() <= 0.0 {
            return None;
        }
        let slant = (effective + radar_alt_m) * theta.sin() / angle.cos();
        let first = f64::from(reflectivity.first_gate_range);
        let size = f64::from(reflectivity.gate_size);
        if size <= 0.0 || slant < first - 0.5 * size {
            return None;
        }
        let gate = ((slant - first) / size).round() as usize;
        if gate >= reflectivity.data.len() || gate >= reflectivity.censor.len() {
            return None;
        }
        match reflectivity.censor[gate] {
            censor::MEASURED => {
                let dbz = reflectivity.data[gate];
                if !dbz.is_finite() {
                    return None;
                }
                if dbz < NONMET_SHIELD_DBZ {
                    if let Some(rho) = radial.moments.iter().find(|m| m.product == RadarProduct::CorrelationCoefficient) {
                        let rho_size = f64::from(rho.gate_size);
                        if rho_size > 0.0 {
                            let index = ((slant - f64::from(rho.first_gate_range)) / rho_size).round();
                            if index >= 0.0 {
                                if let Some(value) = rho.data.get(index as usize) {
                                    if value.is_finite() && *value < NONMET_RHO_MAX {
                                        // Not weather, and not "clear" either:
                                        // the beam above, or another radar,
                                        // says what is there.
                                        return None;
                                    }
                                }
                            }
                        }
                    }
                }
                Some(Some(dbz))
            }
            censor::BELOW_THRESHOLD => Some(None),
            _ => None,
        }
    }
}

/// Ground distance (m) and bearing (degrees from north) from one point to another.
fn distance_and_bearing(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> (f64, f64) {
    let (p1, p2) = (lat1.to_radians(), lat2.to_radians());
    let dl = (lon2 - lon1).to_radians();
    let a = ((p2 - p1) / 2.0).sin().powi(2) + p1.cos() * p2.cos() * (dl / 2.0).sin().powi(2);
    let arc = 2.0 * a.sqrt().min(1.0).asin() * EARTH_RADIUS_M;
    let y = dl.sin() * p2.cos();
    let x = p1.cos() * p2.sin() - p1.sin() * p2.cos() * dl.cos();
    (arc, y.atan2(x).to_degrees().rem_euclid(360.0))
}

/// One decoded radar, ready to read.
struct Radar<'a> {
    lat: f64,
    lon: f64,
    alt: f64,
    /// Lowest first.
    sweeps: Vec<Sweep<'a>>,
}

/// The two planes over cells at `lat`/`lon` from `radars`.
fn grid(lat: &[f64], lon: &[f64], radars: &[Radar<'_>]) -> (Vec<f32>, Vec<f32>) {
    lat.par_iter()
        .zip(lon.par_iter())
        .map(|(&cell_lat, &cell_lon)| {
            // The nearest radar whose lowest beam over the cell held an echo;
            // clear only when every radar that looked saw nothing.  (A radar
            // that reports clear where a farther one sees rain drew a hard
            // edge along the line half-way between them.)
            let mut lowest: Option<(f64, f32)> = None;
            let mut composite: Option<f32> = None;
            for radar in radars {
                let (arc, bearing) = distance_and_bearing(radar.lat, radar.lon, cell_lat, cell_lon);
                if arc > MAX_RANGE_M {
                    continue;
                }
                let mut first_seen: Option<Option<f32>> = None;
                for sweep in &radar.sweeps {
                    let Some(seen) = sweep.read(arc, bearing, radar.alt) else { continue };
                    if first_seen.is_none() {
                        first_seen = Some(seen);
                    }
                    if let Some(dbz) = seen {
                        composite = Some(composite.map_or(dbz, |kept| kept.max(dbz)));
                    }
                }
                if let Some(Some(dbz)) = first_seen {
                    if lowest.is_none_or(|(kept_arc, _)| arc < kept_arc) {
                        lowest = Some((arc, dbz));
                    }
                }
            }
            (lowest.map_or(f32::NAN, |(_, value)| value), composite.unwrap_or(f32::NAN))
        })
        .unzip()
}

/// The frame's valid time from its `Times` entry (`2012-03-02_22:00:00`).
pub fn parse_valid(stamp: &str) -> Option<DateTime<Utc>> {
    NaiveDateTime::parse_from_str(stamp.trim(), "%Y-%m-%d_%H:%M:%S")
        .ok()
        .map(|naive| naive.and_utc())
}

/// The planes `names` ask for (`obs_radar_lowest_tilt`, `obs_radar_composite`)
/// over cells at `lat`/`lon` for a frame valid at `valid`, from the volumes
/// `spec` names; and notes saying which volumes were used.
pub(crate) fn planes(
    lat: &[f64],
    lon: &[f64],
    valid: DateTime<Utc>,
    names: &[String],
    spec: Option<&str>,
) -> (Vec<(String, Vec<f32>)>, Vec<String>) {
    let wanted: Vec<&str> = [LOWEST_TILT, COMPOSITE]
        .into_iter()
        .filter(|name| names.iter().any(|asked| asked == name))
        .collect();
    if wanted.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let Some(spec) = spec.filter(|spec| !spec.trim().is_empty()) else {
        return (
            Vec::new(),
            vec![format!(
                "var:{} needs radar volumes: name level II files or folders with --radar-volumes",
                wanted.join(", var:")
            )],
        );
    };
    let files = volume_files(spec);
    let chosen = nearest_volumes(&files, valid);
    if chosen.is_empty() {
        return (
            Vec::new(),
            vec![format!(
                "observed radar: none of the {} named volume file(s) starts within {} minutes of {}",
                files.len(),
                MAX_OFFSET_S / 60,
                valid.format("%Y-%m-%d %H:%M:%SZ")
            )],
        );
    }
    let mut notes = Vec::new();
    let decoded: Vec<_> = chosen
        .par_iter()
        .map(|(path, offset)| (rw_nexrad::grid_ref::decode_volume(path), path, *offset))
        .collect();
    let mut volumes = Vec::new();
    for (result, path, offset) in decoded {
        match result {
            Ok(volume) => {
                notes.push(format!(
                    "observed radar: {} volume {} ({:+} s from the frame)",
                    volume.site_id, volume.file_name, offset
                ));
                volumes.push(volume);
            }
            Err(err) => notes.push(format!("observed radar: {} not read: {err}", path.display())),
        }
    }
    let radars: Vec<Radar<'_>> = volumes
        .iter()
        .map(|volume| {
            let mut sweeps: Vec<Sweep<'_>> = volume.file.sweeps.iter().filter_map(Sweep::new).collect();
            sweeps.sort_by(|a, b| a.elevation_deg.total_cmp(&b.elevation_deg));
            Radar { lat: volume.site_lat, lon: volume.site_lon, alt: volume.site_alt, sweeps }
        })
        .collect();
    if radars.is_empty() {
        return (Vec::new(), notes);
    }
    let (lowest, composite) = grid(lat, lon, &radars);
    let planes = wanted
        .into_iter()
        .map(|name| {
            let values = if name == LOWEST_TILT { lowest.clone() } else { composite.clone() };
            (name.to_string(), values)
        })
        .collect();
    (planes, notes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_volume_nearest_the_frame_is_taken_per_radar_within_ten_minutes() {
        let files: Vec<PathBuf> = [
            "KJKL20120302_215412_V06.gz",
            "KJKL20120302_220147_V06.gz",
            "KLVX20120302_215800_V06.gz",
            "KILN20120302_223000_V06.gz",
            "not-a-volume.txt",
        ]
        .iter()
        .map(PathBuf::from)
        .collect();
        let valid = parse_valid("2012-03-02_22:00:00").unwrap();
        let chosen = nearest_volumes(&files, valid);
        let names: Vec<String> = chosen.iter().map(|(p, _)| p.display().to_string()).collect();
        assert_eq!(names, vec!["KJKL20120302_220147_V06.gz", "KLVX20120302_215800_V06.gz"]);
        assert_eq!(chosen[0].1, 107);
    }

    #[test]
    fn distance_and_bearing_are_right_on_known_points() {
        let (arc, bearing) = distance_and_bearing(37.0, -84.0, 38.0, -84.0);
        assert!((arc - 111_177.0).abs() < 200.0, "{arc}");
        assert!(bearing.abs() < 1e-9 || (bearing - 360.0).abs() < 1e-9);
        let (_, east) = distance_and_bearing(37.0, -84.0, 37.0, -83.0);
        assert!((east - 90.0).abs() < 0.5, "{east}");
    }

    #[test]
    fn a_frame_asking_for_no_radar_plane_reads_nothing_and_one_without_volumes_says_so() {
        let valid = parse_valid("2012-03-02_22:00:00").unwrap();
        let (got, notes) = planes(&[37.0], &[-84.0], valid, &["T2".into()], None);
        assert!(got.is_empty() && notes.is_empty());
        let (got, notes) = planes(&[37.0], &[-84.0], valid, &[COMPOSITE.into()], None);
        assert!(got.is_empty());
        assert!(notes[0].contains("--radar-volumes"), "{notes:?}");
    }

    use wx_radar::level2::{MomentData, RadialData};

    /// A sweep at `elevation` with 360 radials of 400 gates (250 m apart from
    /// 2125 m): `value(azimuth, gate)` gives each gate's reflectivity and code,
    /// and `rho` its correlation coefficient.
    fn sweep(elevation: f32, value: impl Fn(f32, usize) -> (f32, u8), rho: f32) -> Level2Sweep {
        let moment = |product, data: Vec<f32>, codes: Vec<u8>| MomentData {
            product,
            gate_count: data.len() as u16,
            first_gate_range: 2125,
            gate_size: 250,
            data,
            censor: codes,
        };
        Level2Sweep {
            elevation_number: 1,
            elevation_angle: elevation,
            nyquist_velocity: None,
            nyquist_radials_disagree: false,
            sweep_index: 0,
            start_status: 3,
            end_status: 4,
            cut_sector: 0,
            radials: (0..360)
                .map(|row| {
                    let azimuth = row as f32 + 0.5;
                    let (values, codes): (Vec<f32>, Vec<u8>) = (0..400).map(|gate| value(azimuth, gate)).unzip();
                    RadialData {
                        azimuth,
                        elevation,
                        azimuth_spacing: 1.0,
                        nyquist_velocity: None,
                        radial_status: 1,
                        collection_time_ms: 79_200_000,
                        collection_date: 15_402,
                        moments: vec![
                            moment(RadarProduct::Reflectivity, values, codes),
                            moment(RadarProduct::CorrelationCoefficient, vec![rho; 400], vec![censor::MEASURED; 400]),
                        ],
                    }
                })
                .collect(),
        }
    }

    fn radar<'a>(lat: f64, lon: f64, sweeps: &'a [Level2Sweep]) -> Radar<'a> {
        Radar { lat, lon, alt: 300.0, sweeps: sweeps.iter().filter_map(Sweep::new).collect() }
    }

    #[test]
    fn a_cell_takes_the_gate_its_beam_passes_over() {
        // Echo of 40 dBZ to the north-east (bearings 0-90), clear elsewhere.
        let sweeps = [sweep(0.5, |azimuth, _| if azimuth < 90.0 { (40.0, censor::MEASURED) } else { (f32::NAN, censor::BELOW_THRESHOLD) }, 0.99)];
        let radars = [radar(37.0, -84.0, &sweeps)];
        // 33 km north, 33 km south, 166 km north (past the 100 km of gates).
        let (lowest, composite) = grid(&[37.3, 36.7, 38.5], &[-84.0, -84.0, -84.0], &radars);
        assert_eq!((lowest[0], composite[0]), (40.0, 40.0));
        assert!(lowest[1].is_nan() && composite[1].is_nan(), "clear is drawn clear");
        assert!(lowest[2].is_nan() && composite[2].is_nan(), "past the last gate is not seen");
    }

    #[test]
    fn the_mosaic_takes_an_echo_over_a_nearer_radars_clear_and_the_highest_for_the_composite() {
        let clear = [sweep(0.5, |_, _| (f32::NAN, censor::BELOW_THRESHOLD), 0.99)];
        let rain = [sweep(0.5, |_, _| (30.0, censor::MEASURED), 0.99), sweep(1.5, |_, _| (45.0, censor::MEASURED), 0.99)];
        // The cell is 22 km from the clear radar and 44 km from the rainy one.
        let radars = [radar(37.0, -84.0, &clear), radar(37.6, -84.0, &rain)];
        let (lowest, composite) = grid(&[37.2], &[-84.0], &radars);
        assert_eq!(lowest[0], 30.0, "the lowest beam that held an echo");
        assert_eq!(composite[0], 45.0, "the highest echo in any beam");
    }

    #[test]
    fn a_non_weather_echo_is_skipped_so_the_beam_above_fills_the_cell() {
        let low = sweep(0.5, |_, _| (20.0, censor::MEASURED), 0.5);
        let high = sweep(1.5, |_, _| (35.0, censor::MEASURED), 0.99);
        let both = [low, high];
        let (lowest, _) = grid(&[37.2], &[-84.0], &[radar(37.0, -84.0, &both)]);
        assert_eq!(lowest[0], 35.0);
        let folded = [sweep(0.5, |_, _| (50.0, censor::RANGE_FOLDED), 0.99)];
        let (lowest, composite) = grid(&[37.2], &[-84.0], &[radar(37.0, -84.0, &folded)]);
        assert!(lowest[0].is_nan() && composite[0].is_nan(), "a range-folded gate is never used");
    }
}
