//! Reading a run folder's columns natively: by byte ranges, as the page does (the first 64 KiB, then only the blocks
//! the asked positions fall in). The sounding window's server path, the look and the bench use it.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::wcx::{decode_block, header_needs, parse_header, Header};
use crate::{fail, Result, FIRST_READ};

/// One open WCX1 file, with what was read of it.
pub struct ColumnFile {
    pub path: PathBuf,
    pub header: Header,
    file: File,
    /// Bytes read so far and range requests made (for the bench).
    pub bytes_read: u64,
    pub reads: u64,
}

impl ColumnFile {
    pub fn open(path: &Path) -> Result<ColumnFile> {
        let mut file = File::open(path).map_err(|e| crate::ColumnsError(format!("{}: {e}", path.display())))?;
        let size = file.metadata()?.len() as usize;
        let mut first = vec![0u8; FIRST_READ.min(size)];
        file.read_exact(&mut first)?;
        let (mut bytes_read, mut reads) = (first.len() as u64, 1);
        let need = header_needs(&first)?;
        if need > first.len() {
            first.resize(need.min(size), 0);
            file.seek(SeekFrom::Start(0))?;
            file.read_exact(&mut first)?;
            bytes_read += first.len() as u64;
            reads += 1;
            let need = header_needs(&first)?;
            if need > first.len() {
                first.resize(need.min(size), 0);
                file.seek(SeekFrom::Start(0))?;
                file.read_exact(&mut first)?;
                reads += 1;
            }
        }
        let header = parse_header(&first).map_err(|e| crate::ColumnsError(format!("{}: {e}", path.display())))?;
        if header.offsets.last().copied() != Some(size as u64) {
            return fail(format!("{}: the block table ends at {:?}, the file at {size}", path.display(), header.offsets.last()));
        }
        Ok(ColumnFile { path: path.to_path_buf(), header, file, bytes_read, reads })
    }

    fn read_range(&mut self, start: u64, end: u64) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; (end - start) as usize];
        self.file.seek(SeekFrom::Start(start))?;
        self.file.read_exact(&mut buf)?;
        self.bytes_read += end - start;
        self.reads += 1;
        Ok(buf)
    }

    /// The codes of block `b`, cell-major.
    pub fn block(&mut self, b: usize) -> Result<Vec<u16>> {
        let (s, e) = self.header.range(b);
        let blob = self.read_range(s, e)?;
        let (_, n) = self.header.cells_of(b);
        decode_block(&blob, n, self.header.levels)
    }

    /// Codes of several blocks, consecutive blocks read as one range (as the page coalesces them).
    pub fn blocks(&mut self, wanted: &[usize]) -> Result<BTreeMap<usize, Vec<u16>>> {
        let mut want: Vec<usize> = wanted.to_vec();
        want.sort_unstable();
        want.dedup();
        let mut out = BTreeMap::new();
        let mut i = 0;
        while i < want.len() {
            let mut j = i;
            while j + 1 < want.len() && want[j + 1] == want[j] + 1 {
                j += 1;
            }
            let (s, _) = self.header.range(want[i]);
            let (_, e) = self.header.range(want[j]);
            let bytes = self.read_range(s, e)?;
            for &b in &want[i..=j] {
                let (bs, be) = self.header.range(b);
                let (_, n) = self.header.cells_of(b);
                out.insert(b, decode_block(&bytes[(bs - s) as usize..(be - s) as usize], n, self.header.levels)?);
            }
            i = j + 1;
        }
        Ok(out)
    }

    /// Values (the field's shown units, NaN where none) for `positions` x levels, position-major.
    pub fn values(&mut self, positions: &[usize]) -> Result<Vec<f32>> {
        let l = self.header.levels;
        if let Some(&bad) = positions.iter().find(|&&p| p >= self.header.cells) {
            return fail(format!("position {bad} is outside the {} cells of {}", self.header.cells, self.path.display()));
        }
        let blocks = self.blocks(&positions.iter().map(|&p| p / self.header.block).collect::<Vec<_>>())?;
        let mut out = vec![0f32; positions.len() * l];
        for (j, &p) in positions.iter().enumerate() {
            let (b, i) = self.header.locate(p);
            let codes = &blocks[&b][i * l..(i + 1) * l];
            for k in 0..l {
                out[j * l + k] = self.header.coding[k].decode(codes[k]) as f32;
            }
        }
        Ok(out)
    }

    /// One position's codes.
    pub fn codes(&mut self, pos: usize) -> Result<Vec<u16>> {
        let l = self.header.levels;
        let (b, i) = self.header.locate(pos);
        Ok(self.block(b)?[i * l..(i + 1) * l].to_vec())
    }
}

/// A run folder's columns.
pub struct Run {
    pub root: PathBuf,
    pub index: Value,
}

impl Run {
    pub fn open(root: &Path) -> Result<Run> {
        let p = root.join("columns").join("index.json");
        let index: Value = serde_json::from_slice(
            &std::fs::read(&p).map_err(|e| crate::ColumnsError(format!("{}: {e} (this run has no columns)", p.display())))?,
        )?;
        if index.get("schema").and_then(Value::as_str) != Some(crate::INDEX_SCHEMA) {
            return fail(format!("{} is not {}", p.display(), crate::INDEX_SCHEMA));
        }
        Ok(Run { root: root.to_path_buf(), index })
    }

    pub fn hours_whole(&self) -> Vec<u32> {
        self.index
            .get("hoursWhole")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|h| h.as_u64().map(|h| h as u32)).collect())
            .unwrap_or_default()
    }

    /// The file of a field and hour, refused when the hour is not whole.
    pub fn field(&self, field: &str, hour: u32) -> Result<ColumnFile> {
        if !self.hours_whole().contains(&hour) {
            return fail(format!("hour {hour} of this run has no whole columns"));
        }
        let row = self
            .index
            .get("fields")
            .and_then(Value::as_array)
            .and_then(|a| a.iter().find(|f| f.get("id").and_then(Value::as_str) == Some(field)))
            .ok_or_else(|| crate::ColumnsError(format!("this run has no columns of {field}")))?;
        let file = row.get("file").and_then(Value::as_str).unwrap_or_default().replace("{H}", &format!("{hour:03}"));
        ColumnFile::open(&self.root.join(file))
    }

    pub fn heights(&self) -> Result<ColumnFile> {
        let file = self.index.pointer("/static/zgrid").and_then(Value::as_str).unwrap_or(crate::ZGRID_FILE);
        ColumnFile::open(&self.root.join(file))
    }

    /// The index's `static` numbers (fzm, fzp, topM).
    pub fn static_numbers(&self, key: &str) -> Vec<f64> {
        self.index
            .pointer(&format!("/static/{key}"))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default()
    }

    /// The cell file of the run (beside `columns/`), checked against the index's sha256.
    pub fn cells(&self) -> Result<crate::cells::Cells> {
        let bytes = std::fs::read(self.root.join("cells.wcc"))?;
        let want = self.index.get("cellsSha256").and_then(Value::as_str).unwrap_or_default();
        let have = sha256_hex(&bytes);
        if have != want {
            return fail(format!(
                "cells.wcc (sha256 {}) is not the cell file these columns were written for ({})",
                &have[..12],
                want.get(..12).unwrap_or(want)
            ));
        }
        crate::cells::read(&bytes)
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// One cell's sounding inputs from a run folder.
pub fn cell_inputs(run: &Run, hour: u32, pos: usize) -> Result<crate::column::CellInputs> {
    let get = |id: &str| -> Result<Vec<f64>> {
        Ok(run.field(id, hour)?.values(&[pos])?.into_iter().map(f64::from).collect())
    };
    let zi: Vec<f64> = run.heights()?.values(&[pos])?.into_iter().map(f64::from).collect();
    Ok(crate::column::CellInputs {
        p_hpa: get("pressure")?,
        t_k: get("temperature")?,
        qv_gkg: get("qv")?,
        u: get("u")?,
        v: get("v")?,
        w: get("w")?,
        zi,
    })
}
