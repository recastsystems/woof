//! The legacy (Message-1) archive on real bytes.
//!
//! The fixture is the first 736 records of `1999/05/03/KTLX/
//! KTLX19990503_233134.gz` off `unidata-nexrad-level2` (sha256 of the
//! archived file 32b6c6ae...25e96f), re-gzipped: the volume header, the
//! 0.5-degree surveillance cut and its Doppler partner, and the two RDA
//! status messages among them.  The expansion is 1,789,976 bytes (sha256
//! 488e234d...62dc90).  That is the lowest split cut of the scan taken while
//! the Bridge Creek-Moore tornado was on the ground.
//!
//! The expected numbers were read from the same bytes by an independent
//! Python walk of the ICD 2620002 layout, not by this crate.  Before the
//! Message-1 decoder existed every one of these tests failed: the volume
//! decoded to nothing and `decode` refused it.

use std::path::{Path, PathBuf};

use rw_nexrad::decode::{build_pack, DecodeRequest};
use rw_nexrad::pack::{layout, read_volume};
use wx_radar::level2::{censor, Level2File};
use wx_radar::products::RadarProduct;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/legacy/KTLX19990503_233134.gz")
}

#[test]
fn the_1999_volume_frames_as_a_legacy_message_stream() {
    let source = std::fs::read(fixture()).unwrap();
    let (stream, framing) = read_volume(&source).unwrap();
    assert_eq!(stream.len(), 1_789_976);
    assert!(stream.starts_with(b"ARCHIVE2.026"));
    assert_eq!(framing.layout, layout::UNCOMPRESSED_MESSAGES);
    assert!(framing.gzip_wrapped);
    assert_eq!(framing.message_count, 736);
}

#[test]
fn the_1999_volume_decodes_to_its_lowest_split_cut() {
    let source = std::fs::read(fixture()).unwrap();
    let (stream, _) = read_volume(&source).unwrap();
    let file = Level2File::parse_strict(&stream).unwrap();
    assert_eq!(file.sweeps.len(), 2);

    let surveillance = &file.sweeps[0];
    assert_eq!(surveillance.elevation_number, 1);
    assert_eq!(surveillance.radials.len(), 367);
    assert_eq!((surveillance.start_status, surveillance.end_status), (3, 2));
    assert_eq!(surveillance.nyquist_velocity, None);
    let first = &surveillance.radials[0];
    assert_eq!(first.azimuth, 213.046_875);
    assert_eq!(first.elevation, 0.483_398_44);
    assert_eq!((first.collection_date, first.collection_time_ms), (10_715, 84_694_136));
    let reflectivity = &first.moments[0];
    assert_eq!(reflectivity.product, RadarProduct::Reflectivity);
    assert_eq!(
        (reflectivity.gate_count, reflectivity.first_gate_range, reflectivity.gate_size),
        (460, 0, 1000)
    );
    // Raw words 0, 82, 74, 111, 109, 64.
    assert!(reflectivity.data[0].is_nan());
    assert_eq!(&reflectivity.data[1..6], &[8.0, 4.0, 22.5, 21.5, -1.0]);

    let (mut measured, mut below, mut folded, mut peak) = (0usize, 0usize, 0usize, f32::MIN);
    for radial in &surveillance.radials {
        assert_eq!(radial.moments.len(), 1);
        let moment = &radial.moments[0];
        for (value, code) in moment.data.iter().zip(&moment.censor) {
            match *code {
                censor::MEASURED => {
                    measured += 1;
                    peak = peak.max(*value);
                }
                censor::BELOW_THRESHOLD => below += 1,
                censor::RANGE_FOLDED => folded += 1,
                other => panic!("censor code {other}"),
            }
        }
    }
    assert_eq!((measured, below, folded), (25_554, 143_266, 0));
    assert_eq!(peak, 63.5);

    let doppler = &file.sweeps[1];
    assert_eq!(doppler.elevation_number, 2);
    assert_eq!(doppler.radials.len(), 367);
    assert_eq!((doppler.start_status, doppler.end_status), (0, 2));
    assert_eq!(doppler.nyquist_velocity, Some(26.1));
    assert!(!doppler.nyquist_radials_disagree);
    assert_eq!(doppler.radials[0].azimuth, 220.693_36);
    let (mut measured, mut folded, mut low, mut high) = (0usize, 0usize, f32::MAX, f32::MIN);
    for radial in &doppler.radials {
        let products: Vec<_> = radial.moments.iter().map(|m| m.product).collect();
        assert_eq!(products, vec![RadarProduct::Velocity, RadarProduct::SpectrumWidth]);
        for moment in &radial.moments {
            // 920 gates from -375 m; the two behind the antenna are dropped.
            assert_eq!(
                (moment.gate_count, moment.first_gate_range, moment.gate_size),
                (918, 125, 250)
            );
        }
        let velocity = &radial.moments[0];
        for (value, code) in velocity.data.iter().zip(&velocity.censor) {
            match *code {
                censor::MEASURED => {
                    measured += 1;
                    low = low.min(*value);
                    high = high.max(*value);
                }
                censor::RANGE_FOLDED => folded += 1,
                _ => {}
            }
        }
    }
    assert_eq!((measured, folded), (99_085, 548));
    // Inside the 26.1 m/s Nyquist interval, as a 0.5 m/s coding must be.
    assert_eq!((low, high), (-26.0, 26.0));
}

fn request<'a>(path: &'a Path, stream: &'a [u8], source: &'a [u8]) -> DecodeRequest<'a> {
    let (_, framing) = read_volume(source).unwrap();
    DecodeRequest {
        volume_path: path,
        raw: stream,
        source,
        framing,
        moments: vec![RadarProduct::Reflectivity, RadarProduct::Velocity],
        max_range_km: 300.0,
        max_elevation_deg: 20.0,
        site_override: None,
        censor_flags: false,
    }
}

#[test]
fn the_1999_volume_packs_under_the_site_its_archive_key_names() {
    // The legacy header leaves bytes 20..24 zero, and wx_radar's fallback
    // reads `IVE2` out of `ARCHIVE2.026`.  The site comes from the key.
    let path = fixture();
    let source = std::fs::read(&path).unwrap();
    let (stream, _) = read_volume(&source).unwrap();
    let (meta, _payload) = build_pack(&request(&path, &stream, &source)).unwrap();
    assert_eq!(meta.site.id, "KTLX");
    assert_eq!(meta.site.source, "wx-radar-site-table");
    assert_eq!(meta.sweeps.len(), 2);

    // The same bytes under a name that is not an archive key name no site.
    let renamed = Path::new("volume.gz");
    let err = build_pack(&request(renamed, &stream, &source)).unwrap_err().to_string();
    assert!(err.contains("names no site"), "{err}");
}
