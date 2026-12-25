//! Times this program already read: a stopped extraction goes on from them, and a longer window
//! takes them from the file the shorter one wrote. Nothing here is read from the store again.
use super::{fail, Field, Result, SCHEMA};
use serde_json::{json, Value};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

const RECORD: &str = "arwen.regular-forcing-kept-time.v1";

/// What a kept time must share with the request before its values stand in for a read.
pub struct Frame<'a> {
    pub store: &'a str,
    pub levels: &'a [f64],
    pub latitude: &'a [f64],
    pub longitude: &'a [f64],
    pub fields: &'a [Field],
}

impl Frame<'_> {
    fn sizes(&self) -> Vec<usize> {
        let plane = self.latitude.len() * self.longitude.len();
        self.fields
            .iter()
            .map(|field| plane * if field.pressure { self.levels.len() } else { 1 })
            .collect()
    }
    fn identity(&self, time: &str) -> Value {
        json!({"schema": RECORD, "store": self.store, "time": time, "levels": self.levels,
               "latitude": self.latitude, "longitude": self.longitude,
               "fields": self.fields.iter()
                   .map(|f| json!([f.source, f.output, f.units, f.pressure])).collect::<Vec<_>>()})
    }
}

/// FNV-1a over the values' bytes: a file cut short or altered is read from the store again.
fn checksum(bytes: &[u8]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for word in bytes.chunks(8) {
        let mut padded = [0_u8; 8];
        padded[..word.len()].copy_from_slice(word);
        hash = (hash ^ u64::from_le_bytes(padded)).wrapping_mul(0x0000_0100_0000_01b3);
        hash ^= hash >> 32;
    }
    format!("{hash:016x}")
}

fn leaf(time: &str) -> String {
    format!("{}.time", time.chars().filter(char::is_ascii_digit).collect::<String>())
}

/// Keep one finished time under its own name. The rename is last, so a file that exists is whole.
pub fn keep(folder: &Path, frame: &Frame, time: &str, provisional: bool, fields: &[Vec<f64>]) -> Result<()> {
    fs::create_dir_all(folder)?;
    let bytes: Vec<u8> = fields.iter().flatten().flat_map(|value| value.to_le_bytes()).collect();
    let mut header = frame.identity(time);
    header["provisional"] = json!(provisional);
    header["checksum"] = json!(checksum(&bytes));
    let target = folder.join(leaf(time));
    let part = target.with_extension("part");
    let mut file = fs::File::create(&part)?;
    let header = serde_json::to_vec(&header)?;
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(&header)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    drop(file);
    fs::rename(part, target)?;
    Ok(())
}

/// One kept time's fields, or None when there is no such file or it is not this request's.
/// A time kept while its source was preliminary is read again once the source calls it final.
pub fn kept(folder: &Path, frame: &Frame, time: &str, provisional: bool) -> Option<Vec<Vec<f64>>> {
    let mut file = fs::File::open(folder.join(leaf(time))).ok()?;
    let mut size = [0_u8; 8];
    file.read_exact(&mut size).ok()?;
    let size = usize::try_from(u64::from_le_bytes(size)).ok().filter(|n| *n < 64 << 20)?;
    let mut header = vec![0_u8; size];
    file.read_exact(&mut header).ok()?;
    let mut header: Value = serde_json::from_slice(&header).ok()?;
    let sum = header.as_object_mut()?.remove("checksum")?;
    let was_provisional = header.as_object_mut()?.remove("provisional")?.as_bool()?;
    if header != frame.identity(time) || (was_provisional && !provisional) {
        return None;
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).ok()?;
    let sizes = frame.sizes();
    if bytes.len() != 8 * sizes.iter().sum::<usize>() || Some(checksum(&bytes).as_str()) != sum.as_str() {
        return None;
    }
    let mut values = bytes
        .chunks_exact(8)
        .map(|word| f64::from_le_bytes(word.try_into().expect("eight bytes")));
    Some(sizes.into_iter().map(|n| values.by_ref().take(n).collect()).collect())
}

/// A finished output of an earlier, shorter request.
pub struct Earlier {
    file: netcrust::File,
    seconds: Vec<f64>,
    provisional: Vec<String>,
}

impl Earlier {
    /// The file, when its store, grid, levels and fields are the request's; otherwise what differs.
    pub fn open(path: &PathBuf, frame: &Frame) -> Result<Self> {
        let file = netcrust::File::open(path)?;
        let text = |name: &str| {
            file.attribute(name).and_then(|a| a.as_string().map(str::to_owned)).unwrap_or_default()
        };
        if text("arwen_regular_forcing_schema") != SCHEMA || text("source_store") != frame.store {
            return fail("it was not written from this store");
        }
        for (name, wanted) in [("level", frame.levels), ("latitude", frame.latitude), ("longitude", frame.longitude)] {
            if file.read_f64(name)? != wanted {
                return fail(format!("its {name} differs"));
            }
        }
        for field in frame.fields {
            let variable = file
                .variable(&field.output)
                .ok_or_else(|| format!("it holds no {}", field.output))?;
            let said = |name: &str| variable.attribute(name).and_then(|a| a.as_string()).unwrap_or("").to_owned();
            if said("source_variable") != field.source || said("units") != field.units {
                return fail(format!("its {} came from another field", field.output));
            }
        }
        let provisional = serde_json::from_str(&text("source_provisional_times"))?;
        let seconds = file.read_f64("time")?;
        Ok(Self { file, seconds, provisional })
    }

    pub fn read(&self, frame: &Frame, seconds: f64, time: &str, provisional: bool) -> Option<Vec<Vec<f64>>> {
        let index = self.seconds.iter().position(|held| *held == seconds)? as u64;
        if !provisional && self.provisional.iter().any(|held| held == time) {
            return None;
        }
        frame
            .fields
            .iter()
            .zip(frame.sizes())
            .map(|(field, size)| {
                let values = self.file.read_array_f64_record_or_all(&field.output, index).ok()?.into_values();
                (values.len() == size).then_some(values)
            })
            .collect()
    }
}
