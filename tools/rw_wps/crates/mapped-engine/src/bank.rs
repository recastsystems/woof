//! One decode of a companion's files, shared by the members of an ensemble.
//!
//! The members of a REFS ensemble lay the same deterministic RRFS run over
//! their columns, and each read and unpacked its 248 whole-US records for
//! itself.  With `GPUWM_COMPANION_BANK` naming a folder, the first engine to
//! need a decode does it and writes what it kept; the others wait for it and
//! read that.  The folder belongs to one ensemble's preparation, which makes
//! it and removes it.
//!
//! An entry is keyed by the donor mapping, the fields, the bytes of the files
//! and the window it was cut to, so a member over another domain, or with
//! other files, never reads it.  An entry that cannot be written or read is
//! no entry: the engine decodes the files itself, as it does without a bank.
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use ndarray::{ArrayD, IxDyn};
use serde_json::{json, Value};

use crate::assemble::{DecodedCollection, DirectValue};
use crate::refusal::{Refusal, Result};

pub const ENVIRONMENT: &str = "GPUWM_COMPANION_BANK";
/// How many decodes will ask for each entry; the last one deletes it.
pub const READERS_ENVIRONMENT: &str = "GPUWM_COMPANION_BANK_READERS";
const SCHEMA: &str = "gpuwm-companion-bank-v1";
const CLOCK: &str = "%Y-%m-%dT%H:%M:%S%.f";

pub struct Bank {
    folder: PathBuf,
    readers: Option<u64>,
}

/// The identity of one decode: the same key is the same values.
pub fn key(
    mapping_sha256: &str,
    fields: &[String],
    files: &[String],
    digests: &BTreeMap<String, String>,
    within: Option<&crate::engine::CompanionWindow<'_>>,
) -> String {
    let mut names = fields.to_vec();
    names.sort();
    let document = json!({
        "schema": SCHEMA,
        "engine": crate::ENGINE_VERSION,
        "contract": crate::ABI_CONTRACT,
        "mapping": mapping_sha256,
        "fields": names,
        "files": files.iter().map(|path| digests.get(path)).collect::<Vec<_>>(),
        "window": within.map(|within| json!({
            "rows": within.window.rows, "columns": within.window.columns, "fields": within.fields,
            "latitude": crate::frames::axis_document(within.latitude)["sha256"],
            "longitude": crate::frames::axis_document(within.longitude)["sha256"]})),
    });
    crate::digest::bytes_sha256(document.to_string().as_bytes())
}

impl Bank {
    pub fn from_environment() -> Option<Self> {
        let folder = PathBuf::from(std::env::var_os(ENVIRONMENT).filter(|name| !name.is_empty())?);
        let readers = std::env::var(READERS_ENVIRONMENT).ok().and_then(|text| text.trim().parse().ok());
        folder.is_dir().then_some(Self { folder, readers })
    }

    /// The decode `key` names: read from the bank, or made by `decode` and
    /// left there.  One engine makes it; one that asks meanwhile waits.
    pub fn shared(
        &self,
        key: &str,
        files: &[String],
        progress: &mut dyn FnMut(Value),
        decode: impl FnOnce(&mut dyn FnMut(Value)) -> Result<std::result::Result<DecodedCollection, Refusal>>,
    ) -> Result<std::result::Result<DecodedCollection, Refusal>> {
        let entry = self.folder.join(key);
        // The lock goes with the process that holds it, so a member that
        // dies leaves no entry and no wait behind it.
        let lock = std::fs::OpenOptions::new().create(true).append(true).read(true)
            .open(entry.with_extension("lock")).ok()
            .filter(|file| file.lock().is_ok());
        if lock.is_some()
            && let Some(collection) = read(&entry, files) {
                progress(json!({"event": "companion_bank", "key": key, "action": "read"}));
                self.count(&entry, lock);
                return Ok(Ok(collection));
            }
        let decoded = decode(progress)?;
        if let (Some(_), Ok(collection)) = (&lock, &decoded)
            && self.readers != Some(1) {
                let kept = write(&entry, collection, files).is_ok();
                if !kept {
                    let _ = std::fs::remove_file(entry.with_extension("partial"));
                }
                progress(json!({"event": "companion_bank", "key": key,
                                "action": if kept { "write" } else { "not kept" }}));
                self.count(&entry, lock);
            }
        Ok(decoded)
    }

    /// Count one use of an entry, and delete it after the last.
    fn count(&self, entry: &Path, lock: Option<std::fs::File>) {
        let Some(mut lock) = lock else { return };
        let _ = lock.write_all(b"1");
        let used = lock.metadata().map(|data| data.len()).unwrap_or(0);
        if self.readers.is_some_and(|readers| used >= readers) {
            let _ = std::fs::remove_file(entry);
        }
    }
}

/// `path:index` with the path given by its place in the file list, because
/// each member can have the same bytes under a name of its own.
fn place(reference: &str, files: &[String]) -> Option<Value> {
    let (path, index) = reference.rsplit_once(':')?;
    Some(json!([files.iter().position(|file| file == path)?, index]))
}

fn write(entry: &Path, collection: &DecodedCollection, files: &[String]) -> std::io::Result<()> {
    let refused = |what: &str| std::io::Error::other(what.to_owned());
    let mut offset = 0u64;
    let mut fields: Vec<Value> = Vec::new();
    for ((time, member, name), value) in &collection.direct {
        let references = value.references.iter().map(|text| place(text, files))
            .collect::<Option<Vec<Value>>>()
            .ok_or_else(|| refused("a reference names no input file"))?;
        fields.push(json!({
            "time": time.format(CLOCK).to_string(), "member": member, "name": name,
            "cycle": value.source_cycle.format(CLOCK).to_string(), "axes": value.axes,
            "shape": value.values.shape(), "missing": value.missing_count,
            "references": references, "offset": offset}));
        offset += value.values.len() as u64;
    }
    let bits = |values: &[f64]| values.iter().map(|value| value.to_bits()).collect::<Vec<u64>>();
    let header = json!({
        "schema": SCHEMA, "values": offset, "fields": fields,
        "latitude": bits(&collection.latitude), "longitude": bits(&collection.longitude),
        "vertical": bits(&collection.vertical_values),
        "cycles": collection.source_cycles.iter().map(|((time, member), cycle)| json!([
            time.format(CLOCK).to_string(), member, cycle.format(CLOCK).to_string()])).collect::<Vec<_>>(),
        "grid_fingerprint": collection.grid_fingerprint,
        "hybrid_a": bits(&collection.hybrid_a), "hybrid_b": bits(&collection.hybrid_b),
        "pressure": collection.original_pressure_hpa.as_deref().map(bits),
    }).to_string();
    let partial = entry.with_extension("partial");
    if crate::space::available_bytes(entry.parent().unwrap_or(entry))
        .is_some_and(|free| free < offset.saturating_mul(8).saturating_mul(4)) {
        return Err(refused("the disk is nearly full"));
    }
    let mut file = std::fs::File::create(&partial)?;
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(header.as_bytes())?;
    let mut bytes: Vec<u8> = Vec::new();
    for value in collection.direct.values() {
        let values = value.values.as_standard_layout();
        for part in values.as_slice().expect("a standard-layout array is one slice").chunks(1 << 20) {
            bytes.clear();
            bytes.extend(part.iter().flat_map(|number| number.to_le_bytes()));
            file.write_all(&bytes)?;
        }
    }
    drop(file);
    std::fs::rename(&partial, entry)
}

/// The entry as it was written, `None` when there is none that is whole.
fn read(entry: &Path, files: &[String]) -> Option<DecodedCollection> {
    let mut file = std::fs::File::open(entry).ok()?;
    let mut length = [0u8; 8];
    file.read_exact(&mut length).ok()?;
    let length = u64::from_le_bytes(length);
    let total = file.metadata().ok()?.len();
    if length > total {
        return None;
    }
    let mut header = vec![0u8; usize::try_from(length).ok()?];
    file.read_exact(&mut header).ok()?;
    let header: Value = serde_json::from_slice(&header).ok()?;
    let start = 8 + length;
    if header["schema"].as_str() != Some(SCHEMA)
        || start + header["values"].as_u64()?.checked_mul(8)? != total {
        return None;
    }
    let clock = |value: &Value| chrono::NaiveDateTime::parse_from_str(value.as_str()?, CLOCK).ok();
    let member = |value: &Value| value.as_str().map(str::to_owned);
    let numbers = |value: &Value| value.as_array()?.iter()
        .map(|bits| bits.as_u64().map(f64::from_bits)).collect::<Option<Vec<f64>>>();
    let fields = header["fields"].as_array()?;
    let slots: Vec<Option<DirectValue>> = crate::threads::install(|| {
        use rayon::prelude::*;
        use std::io::Seek;
        fields.par_iter().map(|field| {
            let shape = field["shape"].as_array()?.iter()
                .map(|extent| extent.as_u64().and_then(|extent| usize::try_from(extent).ok()))
                .collect::<Option<Vec<usize>>>()?;
            let count: usize = shape.iter().product();
            let mut file = std::fs::File::open(entry).ok()?;
            file.seek(std::io::SeekFrom::Start(start + field["offset"].as_u64()? * 8)).ok()?;
            let mut values = Vec::with_capacity(count);
            let mut bytes = vec![0u8; count.min(1 << 20) * 8];
            while values.len() < count {
                let part = &mut bytes[..(count - values.len()).min(1 << 20) * 8];
                file.read_exact(part).ok()?;
                values.extend(part.chunks_exact(8).map(|word| f64::from_le_bytes(word.try_into().expect("eight bytes"))));
            }
            let references = field["references"].as_array()?.iter().map(|reference| {
                let path = files.get(usize::try_from(reference[0].as_u64()?).ok()?)?;
                Some(format!("{path}:{}", reference[1].as_str()?))
            }).collect::<Option<Vec<String>>>()?;
            Some(DirectValue {
                name: field["name"].as_str()?.to_owned(),
                valid_time: clock(&field["time"])?,
                member: member(&field["member"]),
                source_cycle: clock(&field["cycle"])?,
                axes: field["axes"].as_array()?.iter()
                    .map(|axis| axis.as_str().map(str::to_owned)).collect::<Option<Vec<String>>>()?,
                values: ArrayD::from_shape_vec(IxDyn(&shape), values).ok()?,
                missing_count: usize::try_from(field["missing"].as_u64()?).ok()?,
                references,
            })
        }).collect()
    });
    let mut direct = BTreeMap::new();
    for slot in slots {
        let value = slot?;
        direct.insert((value.valid_time, value.member.clone(), value.name.clone()), value);
    }
    let source_cycles = header["cycles"].as_array()?.iter()
        .map(|row| Some(((clock(&row[0])?, member(&row[1])), clock(&row[2])?)))
        .collect::<Option<BTreeMap<_, _>>>()?;
    Some(DecodedCollection {
        latitude: numbers(&header["latitude"])?,
        longitude: numbers(&header["longitude"])?,
        vertical_values: numbers(&header["vertical"])?,
        direct,
        source_cycles,
        grid_fingerprint: header["grid_fingerprint"].as_str()?.to_owned(),
        hybrid_a: numbers(&header["hybrid_a"])?,
        hybrid_b: numbers(&header["hybrid_b"])?,
        original_pressure_hpa: match &header["pressure"] {
            Value::Null => None,
            values => Some(numbers(values)?),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Dimension;

    fn collection(files: &[String]) -> DecodedCollection {
        let time = chrono::NaiveDateTime::parse_from_str("2026-12-20T13:00:00", CLOCK).unwrap();
        let cycle = chrono::NaiveDateTime::parse_from_str("2026-12-20T12:00:00", CLOCK).unwrap();
        let value = |name: &str, shape: &[usize], axes: &[&str], index: usize| DirectValue {
            name: name.into(), valid_time: time, member: None, source_cycle: cycle,
            axes: axes.iter().map(|axis| (*axis).to_owned()).collect(),
            values: ArrayD::from_shape_fn(IxDyn(shape), |at| {
                0.1 * (at.slice().iter().sum::<usize>() + index) as f64
            }),
            missing_count: index, references: vec![format!("{}:{index}", files[index])],
        };
        let mut warm = value("air_temperature", &[2, 2, 3], &["vertical", "y", "x"], 0);
        warm.values[[1, 1, 2]] = f64::NAN;
        let direct = [warm, value("snow_depth", &[4, 5], &["y", "x"], 1)].into_iter()
            .map(|value| ((time, None, value.name.clone()), value)).collect();
        DecodedCollection {
            latitude: vec![0.0, 3000.0, 6000.0, 9000.1], longitude: vec![0.0, 0.1, 0.2, 0.3, 0.4],
            vertical_values: vec![100.0, 200.0], direct,
            source_cycles: BTreeMap::from([((time, None), cycle)]), grid_fingerprint: "grid".into(),
            hybrid_a: vec![], hybrid_b: vec![0.5], original_pressure_hpa: Some(vec![100.0, 200.0]),
        }
    }

    #[test]
    fn the_second_member_reads_what_the_first_one_unpacked_and_the_last_removes_it() {
        let folder = std::env::temp_dir().join(format!("gpuwm-companion-bank-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let bank = Bank { folder: folder.clone(), readers: Some(3) };
        let mine = vec!["/first/a.grib2".to_owned(), "/first/b.grib2".to_owned()];
        let theirs = vec!["/second/a.grib2".to_owned(), "/second/b.grib2".to_owned()];
        let made = collection(&mine);
        let first = bank.shared("k", &mine, &mut |_| {}, |_| Ok(Ok(made.clone()))).unwrap().unwrap();
        for last in [false, true] {
            assert!(folder.join("k").exists());
            let second = bank.shared("k", &theirs, &mut |_| {}, |_| panic!("unpacked twice")).unwrap().unwrap();
            assert_eq!(folder.join("k").exists(), !last);
            for (key, value) in &first.direct {
                let read = &second.direct[key];
                assert_eq!(read.values.shape(), value.values.shape());
                assert!(read.values.iter().zip(&value.values).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert_eq!((read.missing_count, &read.axes, read.source_cycle),
                           (value.missing_count, &value.axes, value.source_cycle));
                assert_eq!(read.references[0], value.references[0].replace("/first/", "/second/"));
            }
            assert_eq!((&second.latitude, &second.longitude, &second.vertical_values, &second.source_cycles),
                       (&first.latitude, &first.longitude, &first.vertical_values, &first.source_cycles));
            assert_eq!((&second.hybrid_b, &second.original_pressure_hpa, &second.grid_fingerprint),
                       (&first.hybrid_b, &first.original_pressure_hpa, &first.grid_fingerprint));
        }
        // A file cut short is no entry: the files are read again.
        std::fs::write(folder.join("short"), b"12345678901234567890").unwrap();
        let mut asked = false;
        bank.shared("short", &mine, &mut |_| {}, |_| { asked = true; Ok(Ok(made.clone())) }).unwrap().unwrap();
        assert!(asked);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn another_window_or_other_bytes_is_another_entry() {
        let files = vec!["a".to_owned()];
        let digests = |text: &str| BTreeMap::from([("a".to_owned(), text.to_owned())]);
        let window = crate::window::Window {
            rows: [0, 2], columns: [0, 2], fields: Default::default(), source_shape: [4, 4] };
        let moved = crate::window::Window { rows: [1, 3], ..window.clone() };
        let within = |window| crate::engine::CompanionWindow {
            latitude: &[0.0], longitude: &[0.0], window, fields: Default::default() };
        let names = vec!["t".to_owned()];
        let keys = [
            key("m", &names, &files, &digests("1"), None),
            key("m", &names, &files, &digests("2"), None),
            key("m", &names, &files, &digests("1"), Some(&within(&window))),
            key("m", &names, &files, &digests("1"), Some(&within(&moved))),
        ];
        assert_eq!(keys.iter().collect::<std::collections::BTreeSet<_>>().len(), 4);
    }
}
