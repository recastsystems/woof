//! Dependency-free NetCDF classic writer covering CDF-1, CDF-2 and CDF-5.
//!
//! [`crate::netcdf3`] emits the narrow slice the hour exporter needs: CDF-2,
//! fixed dimensions, `NC_FLOAT` only, no record dimension.  A wrfout frame
//! needs more than that — an unlimited `Time` dimension, an `NC_CHAR`
//! `Times(Time, DateStrLen)` stamp, `NC_INT` bookkeeping variables such as
//! `ITIMESTEP`, and (for a whole-mesh initial condition) 64-bit data offsets.
//! This module is that writer and shares its header serializer with
//! [`crate::netcdf3`].
//!
//! Still pure Rust and still no HDF5: the classic formats are big-endian byte
//! containers written straight against the Unidata "classic format"
//! specification.  Every width below was confirmed byte-for-byte against
//! files the netCDF-C library wrote (see the golden tests at the bottom of
//! this file), because the published grammar leaves room to misread which
//! fields widen in CDF-5 and which do not.
//!
//! ## Byte layout (everything BIG-ENDIAN)
//! ```text
//! header   := magic numrecs dim_list gatt_list var_list
//! magic    := 'C' 'D' 'F' VERSION      // 0x01 CDF-1, 0x02 CDF-2, 0x05 CDF-5
//! numrecs  := NON_NEG                  // count of records actually written
//! dim_list := ABSENT | NC_DIMENSION(0x0A) nelems [dim ...]
//!   dim    := name dim_length          // dim_length 0 marks the record dim
//! att_list := ABSENT | NC_ATTRIBUTE(0x0C) nelems [attr ...]
//!   attr   := name nc_type(u32) nelems [values, zero-padded to 4]
//! var_list := ABSENT | NC_VARIABLE(0x0B) nelems [var ...]
//!   var    := name ndims [dimid ...] vatt_list nc_type(u32) vsize begin
//! ABSENT   := 0x0000_0000 nelems(=0)
//! name     := nelems(byte length, NOT counting padding) bytes pad-to-4
//! ```
//!
//! ### What widens in CDF-5
//! `NON_NEG` — that is `numrecs`, every list `nelems`, every name length,
//! `dim_length`, every `dimid`, each attribute's value count, and `vsize` —
//! is a 4-byte field in CDF-1/CDF-2 and an 8-byte field in CDF-5.  `begin`
//! (`OFFSET`) is 4 bytes in CDF-1 and 8 bytes in CDF-2 and CDF-5.  The
//! component tags (`NC_DIMENSION`/`NC_ATTRIBUTE`/`NC_VARIABLE`, the leading
//! word of `ABSENT`) and `nc_type` stay 4 bytes in all three.  A CDF-5
//! `ABSENT` is therefore 12 bytes, not 8 — the tag stays narrow while its
//! `nelems` widens.
//!
//! ### Data section
//! Fixed-size variables come first, in definition order, each at its own
//! `begin`.  The record section follows: record `r` of every record variable
//! sits contiguously, in definition order, and the whole group repeats.
//! `vsize` for a record variable is one record's slab — the product of its
//! non-record dimension lengths times the type size, rounded up to a multiple
//! of 4.  The one exception the specification carves out is honoured here:
//! when a file has exactly one record variable and that variable is
//! `NC_CHAR`, `NC_BYTE` or `NC_SHORT`, its slabs are *not* padded.
//!
//! ## Write discipline
//! The record and fixed sections interleave, so this writer seeks rather than
//! streams: [`NcClassicWriter::create`] lays out the whole file from the
//! schema and the declared record count, then each
//! [`put`](NcClassicWriter::put) /
//! [`put_record`](NcClassicWriter::put_record) call writes one slab at its
//! computed offset in any order the caller finds convenient.
//! [`finish`](NcClassicWriter::finish) refuses unless every declared slab was
//! written — a half-filled frame is a caller bug, never a file to ship — then
//! flushes and `fsync`s.  As with [`crate::netcdf3`] the destination is
//! written in place; on failure the partial file is the caller's to discard.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;

use crate::error::{RwResult, RwStoreError};

// Component tags from the classic format grammar.
const NC_DIMENSION: u32 = 0x0000_000A;
const NC_VARIABLE: u32 = 0x0000_000B;
const NC_ATTRIBUTE: u32 = 0x0000_000C;
const ABSENT_TAG: u32 = 0x0000_0000;

/// Which of the three classic on-disk formats to emit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcFormat {
    /// CDF-1: 32-bit offsets. Whole file must stay under ~2 GiB.
    Classic,
    /// CDF-2: 64-bit offsets, 32-bit sizes. What [`crate::netcdf3`] writes.
    Offset64,
    /// CDF-5: 64-bit offsets *and* 64-bit sizes. What the MPAS initial
    /// conditions use, and the only classic format that carries a variable
    /// larger than 4 GiB.
    Data64,
}

impl NcFormat {
    fn version_byte(self) -> u8 {
        match self {
            NcFormat::Classic => 1,
            NcFormat::Offset64 => 2,
            NcFormat::Data64 => 5,
        }
    }

    /// Byte width of a `NON_NEG` field (counts, lengths, dimids, `vsize`).
    fn nonneg_width(self) -> usize {
        match self {
            NcFormat::Classic | NcFormat::Offset64 => 4,
            NcFormat::Data64 => 8,
        }
    }

    /// Byte width of an `OFFSET` field (a variable's `begin`).
    fn offset_width(self) -> usize {
        match self {
            NcFormat::Classic => 4,
            NcFormat::Offset64 | NcFormat::Data64 => 8,
        }
    }

    /// Largest byte offset this format's `begin` field can name.
    fn max_offset(self) -> u64 {
        match self {
            NcFormat::Classic => u32::MAX as u64,
            NcFormat::Offset64 | NcFormat::Data64 => u64::MAX,
        }
    }

    /// Human name used in refusal messages.
    fn label(self) -> &'static str {
        match self {
            NcFormat::Classic => "CDF-1",
            NcFormat::Offset64 => "CDF-2",
            NcFormat::Data64 => "CDF-5",
        }
    }
}

/// External data type of a variable or attribute value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcType {
    /// `NC_CHAR` — 8-bit characters, 1 byte each.
    Char,
    /// `NC_SHORT` — 16-bit signed.
    Short,
    /// `NC_INT` — 32-bit signed.
    Int,
    /// `NC_FLOAT` — IEEE single precision.
    Float,
    /// `NC_DOUBLE` — IEEE double precision.
    Double,
}

impl NcType {
    fn tag(self) -> u32 {
        match self {
            NcType::Char => 2,
            NcType::Short => 3,
            NcType::Int => 4,
            NcType::Float => 5,
            NcType::Double => 6,
        }
    }

    fn size(self) -> u64 {
        match self {
            NcType::Char => 1,
            NcType::Short => 2,
            NcType::Int => 4,
            NcType::Float => 4,
            NcType::Double => 8,
        }
    }

    fn name(self) -> &'static str {
        match self {
            NcType::Char => "NC_CHAR",
            NcType::Short => "NC_SHORT",
            NcType::Int => "NC_INT",
            NcType::Float => "NC_FLOAT",
            NcType::Double => "NC_DOUBLE",
        }
    }

    /// The specification's "single record variable" no-padding exception
    /// applies only to these types.
    fn unpadded_when_sole_record_var(self) -> bool {
        matches!(self, NcType::Char | NcType::Short)
    }
}

/// An attribute value. The variant chooses the emitted `nc_type`.
#[derive(Debug, Clone, PartialEq)]
pub enum NcAttrValue {
    /// `NC_CHAR`. Emitted as raw UTF-8 bytes with no trailing NUL.
    Text(String),
    /// `NC_INT`.
    Ints(Vec<i32>),
    /// `NC_FLOAT`.
    Floats(Vec<f32>),
    /// `NC_DOUBLE`.
    Doubles(Vec<f64>),
}

impl NcAttrValue {
    fn nc_type(&self) -> NcType {
        match self {
            NcAttrValue::Text(_) => NcType::Char,
            NcAttrValue::Ints(_) => NcType::Int,
            NcAttrValue::Floats(_) => NcType::Float,
            NcAttrValue::Doubles(_) => NcType::Double,
        }
    }

    /// Element count as the `nelems` field reports it: bytes for text,
    /// values for everything else.
    fn nelems(&self) -> u64 {
        match self {
            NcAttrValue::Text(s) => s.len() as u64,
            NcAttrValue::Ints(v) => v.len() as u64,
            NcAttrValue::Floats(v) => v.len() as u64,
            NcAttrValue::Doubles(v) => v.len() as u64,
        }
    }
}

/// A single named attribute (global, or attached to a variable).
#[derive(Debug, Clone, PartialEq)]
pub struct NcAttr {
    pub name: String,
    pub value: NcAttrValue,
}

impl NcAttr {
    pub fn text(name: impl Into<String>, value: impl Into<String>) -> Self {
        NcAttr {
            name: name.into(),
            value: NcAttrValue::Text(value.into()),
        }
    }

    pub fn int(name: impl Into<String>, value: i32) -> Self {
        NcAttr {
            name: name.into(),
            value: NcAttrValue::Ints(vec![value]),
        }
    }

    pub fn float(name: impl Into<String>, value: f32) -> Self {
        NcAttr {
            name: name.into(),
            value: NcAttrValue::Floats(vec![value]),
        }
    }

    pub fn floats(name: impl Into<String>, value: Vec<f32>) -> Self {
        NcAttr {
            name: name.into(),
            value: NcAttrValue::Floats(value),
        }
    }

    pub fn doubles(name: impl Into<String>, value: Vec<f64>) -> Self {
        NcAttr {
            name: name.into(),
            value: NcAttrValue::Doubles(value),
        }
    }
}

/// A dimension. Its index in the `dims` vector passed to
/// [`NcClassicWriter::create`] is its dimid. At most one may be `unlimited`,
/// and the format requires it to be the first dimension of any variable that
/// uses it.
#[derive(Debug, Clone)]
pub struct NcDim {
    pub name: String,
    /// Length for a fixed dimension; ignored when `unlimited` is set.
    pub len: usize,
    pub unlimited: bool,
}

impl NcDim {
    pub fn fixed(name: impl Into<String>, len: usize) -> Self {
        NcDim {
            name: name.into(),
            len,
            unlimited: false,
        }
    }

    pub fn record(name: impl Into<String>) -> Self {
        NcDim {
            name: name.into(),
            len: 0,
            unlimited: true,
        }
    }
}

/// A variable definition. `dimids` indexes into the `dims` vector, row-major
/// (the last dimid varies fastest in the data).
#[derive(Debug, Clone)]
pub struct NcVarDef {
    pub name: String,
    pub ty: NcType,
    pub dimids: Vec<usize>,
    pub attrs: Vec<NcAttr>,
}

impl NcVarDef {
    pub fn new(name: impl Into<String>, ty: NcType, dimids: Vec<usize>) -> Self {
        NcVarDef {
            name: name.into(),
            ty,
            dimids,
            attrs: Vec::new(),
        }
    }

    pub fn with_attrs(mut self, attrs: Vec<NcAttr>) -> Self {
        self.attrs = attrs;
        self
    }
}

/// One slab of variable data handed to the writer. The variant must match the
/// variable's declared [`NcType`]; a mismatch is refused, never coerced.
#[derive(Debug, Clone, Copy)]
pub enum NcData<'a> {
    /// `NC_CHAR` payload as raw bytes. Short slabs are NUL-filled to the
    /// declared length, which is how a 19-byte timestamp lands in a
    /// `Times(Time, DateStrLen=19)` slot.
    Chars(&'a [u8]),
    Shorts(&'a [i16]),
    Ints(&'a [i32]),
    Floats(&'a [f32]),
    Doubles(&'a [f64]),
}

impl NcData<'_> {
    fn nc_type(&self) -> NcType {
        match self {
            NcData::Chars(_) => NcType::Char,
            NcData::Shorts(_) => NcType::Short,
            NcData::Ints(_) => NcType::Int,
            NcData::Floats(_) => NcType::Float,
            NcData::Doubles(_) => NcType::Double,
        }
    }

    fn len(&self) -> usize {
        match self {
            NcData::Chars(v) => v.len(),
            NcData::Shorts(v) => v.len(),
            NcData::Ints(v) => v.len(),
            NcData::Floats(v) => v.len(),
            NcData::Doubles(v) => v.len(),
        }
    }

    /// Big-endian encode into `buf`, which the caller sized and zeroed.
    fn encode_into(&self, buf: &mut Vec<u8>) {
        match self {
            NcData::Chars(v) => buf.extend_from_slice(v),
            NcData::Shorts(v) => {
                for &x in *v {
                    buf.extend_from_slice(&x.to_be_bytes());
                }
            }
            NcData::Ints(v) => {
                for &x in *v {
                    buf.extend_from_slice(&x.to_be_bytes());
                }
            }
            NcData::Floats(v) => {
                for &x in *v {
                    buf.extend_from_slice(&x.to_be_bytes());
                }
            }
            NcData::Doubles(v) => {
                for &x in *v {
                    buf.extend_from_slice(&x.to_be_bytes());
                }
            }
        }
    }
}

impl NcData<'_> {
    /// The big-endian bytes of values `range` (as `encode_into` gives them) into `out`, which holds exactly
    /// `range.len()` values' bytes.
    fn encode_range(&self, range: std::ops::Range<usize>, out: &mut [u8]) {
        macro_rules! be {
            ($v:expr, $w:expr) => {
                for (d, x) in out.chunks_exact_mut($w).zip(&$v[range]) {
                    d.copy_from_slice(&x.to_be_bytes());
                }
            };
        }
        match self {
            NcData::Chars(v) => out.copy_from_slice(&v[range]),
            NcData::Shorts(v) => be!(v, 2),
            NcData::Ints(v) => be!(v, 4),
            NcData::Floats(v) => be!(v, 4),
            NcData::Doubles(v) => be!(v, 8),
        }
    }
}

/// An owned slab, for producers that build their values on a worker.
#[derive(Debug, Clone)]
pub enum NcOwned {
    Chars(Vec<u8>),
    Shorts(Vec<i16>),
    Ints(Vec<i32>),
    Floats(Vec<f32>),
    Doubles(Vec<f64>),
}

impl NcOwned {
    pub fn as_data(&self) -> NcData<'_> {
        match self {
            NcOwned::Chars(v) => NcData::Chars(v),
            NcOwned::Shorts(v) => NcData::Shorts(v),
            NcOwned::Ints(v) => NcData::Ints(v),
            NcOwned::Floats(v) => NcData::Floats(v),
            NcOwned::Doubles(v) => NcData::Doubles(v),
        }
    }
}

/// What a [`NcClassicWriter::put_parallel`] producer hands back: data the
/// caller already holds, data the worker built, or bytes another classic file
/// already stores in this file's encoding.
pub enum NcSlab<'a> {
    Borrowed(NcData<'a>),
    Owned(NcOwned),
    Copy(NcCopy<'a>),
    /// Explicit typed positive-zero words in a fresh classic file.
    Zero { ty: NcType, len: usize },
}

/// `elems` values of type `ty` stored big-endian at `offset` in `file` (another classic
/// NetCDF file, e.g. a variable's whole slab there), copied byte for byte.
///
/// Carried variables already have the destination encoding. A positional
/// kernel copy avoids temporary decoded and encoded arrays.
pub struct NcCopy<'a> {
    pub file: &'a File,
    pub offset: u64,
    pub ty: NcType,
    pub elems: u64,
}

impl NcSlab<'_> {
    fn data(&self) -> Option<NcData<'_>> {
        match self {
            NcSlab::Borrowed(d) => Some(*d),
            NcSlab::Owned(o) => Some(o.as_data()),
            NcSlab::Copy(_) | NcSlab::Zero { .. } => None,
        }
    }
}

/// Copy `len` bytes from `src` at `from` to `dst` at `to`.  With `skip_holes` (the destination
/// range is known zero), stretches the source stores as holes are left as the destination's own
/// zeros, as the encoded path leaves an all-zero slab. Stored zeros that occupy
/// data blocks still use the ordinary copy path.
/// A source shorter than the range is refused, never read as zeros.
fn copy_range(src: &File, from: u64, dst: &File, to: u64, len: u64, skip_holes: bool) -> std::io::Result<()> {
    let end = from
        .checked_add(len)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "copy range overflows"))?;
    if src.metadata()?.len() < end {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "copy source ends before the declared slab",
        ));
    }
    #[cfg(target_os = "linux")]
    if skip_holes {
        if let Some(segments) = data_segments(src, from, end) {
            for (a, b) in segments {
                copy_bytes(src, a, dst, to + (a - from), b - a)?;
            }
            return Ok(());
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = skip_holes;
    copy_bytes(src, from, dst, to, len)
}

/// The stored (non-hole) stretches of `src` within `[from, end)`, or `None` where the filesystem
/// does not report holes (the caller then copies everything).  `lseek` is called with explicit
/// offsets and only its result is used, so workers sharing the descriptor do not interfere.
#[cfg(target_os = "linux")]
fn data_segments(src: &File, from: u64, end: u64) -> Option<Vec<(u64, u64)>> {
    use std::os::fd::AsRawFd;
    // A separately opened description keeps the caller's cursor unchanged.
    // Copying itself uses explicit offsets, and this handle is local to one worker.
    let reader = File::open(format!("/proc/self/fd/{}", src.as_raw_fd())).ok()?;
    let fd = reader.as_raw_fd();
    let mut segments = Vec::new();
    let mut at = from;
    while at < end {
        // SAFETY: plain lseek on a descriptor open for the borrow.
        let data = unsafe { libc::lseek(fd, at as libc::off_t, libc::SEEK_DATA) };
        if data < 0 {
            return match std::io::Error::last_os_error().raw_os_error() {
                Some(libc::ENXIO) => Some(segments), // no stored byte after `at`: the rest is a hole
                _ => None,
            };
        }
        let data = data as u64;
        if data >= end {
            break;
        }
        // SAFETY: as above.
        let hole = unsafe { libc::lseek(fd, data as libc::off_t, libc::SEEK_HOLE) };
        if hole < 0 {
            return None;
        }
        let stop = (hole as u64).min(end);
        if stop <= data { return None; }
        segments.push((data, stop));
        at = stop;
    }
    Some(segments)
}

/// Copy `len` bytes: the kernel's `copy_file_range` where it takes the pair (no user buffer), else
/// bounded positional reads and writes.  Neither file's cursor moves.
fn copy_bytes(src: &File, from: u64, dst: &File, to: u64, len: u64) -> std::io::Result<()> {
    // Kernel copying also consumes a core. Independent positional ranges
    // share the existing pool instead of copying a whole large field on one
    // caller. Fallback scratch remains bounded to 8 MiB per active worker.
    const CHUNK: u64 = 32 << 20;
    if len > CHUNK {
        use rayon::prelude::*;
        return (0..len.div_ceil(CHUNK)).into_par_iter().try_for_each(|i| {
            let offset = i * CHUNK;
            copy_bytes_serial(src, from + offset, dst, to + offset, (len - offset).min(CHUNK))
        });
    }
    copy_bytes_serial(src, from, dst, to, len)
}

fn copy_bytes_serial(src: &File, from: u64, dst: &File, to: u64, len: u64) -> std::io::Result<()> {
    let mut done = 0u64;
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        while done < len {
            let mut off_in = (from + done) as libc::loff_t;
            let mut off_out = (to + done) as libc::loff_t;
            let want = (len - done).min(1 << 30) as usize;
            // SAFETY: both descriptors are open for the borrow; the offsets are ours, so neither
            // file position is read or changed.
            let n = unsafe {
                libc::copy_file_range(src.as_raw_fd(), &mut off_in, dst.as_raw_fd(), &mut off_out, want, 0)
            };
            if n > 0 {
                done += n as u64;
                continue;
            }
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "copy source ends before the declared slab",
                ));
            }
            let error = std::io::Error::last_os_error();
            match error.raw_os_error() {
                Some(libc::EINTR) => continue,
                // A pair the kernel does not copy (another filesystem, an old kernel, a special
                // file): the same bytes go through a bounded buffer below.
                Some(libc::EXDEV | libc::EINVAL | libc::ENOSYS | libc::EOPNOTSUPP | libc::EPERM | libc::EBADF)
                    if done == 0 =>
                {
                    break
                }
                _ => return Err(error),
            }
        }
    }
    let mut buf = vec![0u8; (len - done).min(8 << 20) as usize];
    while done < len {
        let n = (len - done).min(buf.len() as u64) as usize;
        read_exact_at(src, &mut buf[..n], from + done)?;
        write_all_at(dst, &buf[..n], to + done)?;
        done += n as u64;
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

/// Positional write: no shared cursor, so workers can write disjoint slabs at once.
#[cfg(unix)]
fn write_all_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, buf, offset)
}

#[cfg(windows)]
fn write_all_at(file: &File, mut buf: &[u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_write(buf, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        buf = &buf[n..];
        offset += n as u64;
    }
    Ok(())
}

/// Bytes one worker encodes and writes at a time.
const WRITE_PIECE_BYTES: usize = 8 << 20;

/// Encode `data` (checked against `layout`) and write it at `at`: the bytes `encode_into` gives plus the slab's zero
/// padding, the same file contents as one buffer of the whole slab written at once.
///
/// THE BREAKAGE THIS PREVENTS (30 Nov 2026, North America 3 km start, 13.4 M cells): every slab was first encoded into
/// a buffer of its whole size (3.2 GB for a cell 3-D float, 9.7 GB for the edge field `u`, beside the values) and then
/// copied into the file by one `pwrite` on one thread, so a 190 GB start spent its write on one core and held an extra
/// slab of memory per field in flight. Pieces of `piece_bytes` are encoded and written by rayon workers at their own
/// offsets: memory is one piece per worker, and the copy into the page cache runs on every worker.
///
/// With `skip_zero` (the range still holds the zeros `create` defined and no write has failed), an all-zero piece is
/// left unwritten, as an all-zero slab was; the file reads the same either way. Without it every byte is written,
/// the padding included.
///
/// Pieces are encoded side by side, but `lock` lets one worker at a time copy into the file: a buffered write takes
/// the file's own lock in the kernel anyway (ext4 and XFS), and many workers queued there spin on it. Measured on
/// conus3km (a development machine, 12 threads): unordered piece writes took the artifact write from 10.2 s to 20.5 s at 5.2 cores;
/// the boundary files, one writer each, did not slow.
fn write_encoded_pieces(
    file: &File,
    layout: &VarLayout,
    data: &NcData<'_>,
    at: u64,
    skip_zero: bool,
    piece_bytes: usize,
    lock: &std::sync::Mutex<()>,
) -> std::io::Result<()> {
    use rayon::prelude::*;
    let width = layout.ty.size() as usize;
    let n = data.len();
    let per = (piece_bytes / width).max(1);
    (0..n.div_ceil(per)).into_par_iter().try_for_each(|i| {
        let a = i * per;
        let b = (a + per).min(n);
        let mut buf = vec![0u8; (b - a) * width];
        data.encode_range(a..b, &mut buf);
        if !skip_zero || buf.iter().any(|&byte| byte != 0) {
            let _one_writer = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            write_all_at(file, &buf, at + (a * width) as u64)?;
        }
        Ok::<(), std::io::Error>(())
    })?;
    if !skip_zero && layout.slab_stride > layout.slab_bytes {
        let pad = vec![0u8; (layout.slab_stride - layout.slab_bytes) as usize];
        let _one_writer = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        write_all_at(file, &pad, at + layout.slab_bytes)?;
    }
    Ok(())
}

/// The type and length checks every slab passes before it is written.
fn check_slab(layout: &VarLayout, data: &NcData<'_>) -> RwResult<()> {
    if data.nc_type() != layout.ty {
        return Err(RwStoreError::Format(format!(
            "netcdf_classic: variable '{}' is {} but was handed {} data",
            layout.name,
            layout.ty.name(),
            data.nc_type().name()
        )));
    }
    if data.len() as u64 != layout.slab_elems {
        return Err(RwStoreError::Format(format!(
            "netcdf_classic: variable '{}' expects {} value(s) per slab but got {}",
            layout.name,
            layout.slab_elems,
            data.len()
        )));
    }
    Ok(())
}

/// Round `n` up to the next multiple of 4.
#[inline]
fn pad4(n: u64) -> u64 {
    (n + 3) & !3
}

/// Per-variable layout the writer resolves once at `create` time.
#[derive(Debug, Clone)]
struct VarLayout {
    name: String,
    ty: NcType,
    /// True when the variable's first dimension is the record dimension.
    is_record: bool,
    /// Elements in one slab: the whole array for a fixed variable, one
    /// record's worth for a record variable.
    slab_elems: u64,
    /// Unpadded byte length of one slab.
    slab_bytes: u64,
    /// Byte length one slab occupies in the file, padding included.
    slab_stride: u64,
    /// File offset of the variable's data (record 0 for a record variable).
    begin: u64,
}

/// Seeking classic-format writer. Create it with the full schema and the
/// record count, push each slab, then [`finish`](NcClassicWriter::finish).
#[derive(Debug)]
pub struct NcClassicWriter {
    file: File,
    format: NcFormat,
    layouts: Vec<VarLayout>,
    by_name: BTreeMap<String, usize>,
    /// Bytes between record `r` and record `r + 1` of the same variable.
    record_stride: u64,
    num_records: u64,
    /// One flag per slab: `written[i]` has 1 entry for a fixed variable and
    /// `num_records` entries for a record variable.
    written: Vec<Vec<bool>>,
    /// A failed write can leave bytes in a slab that a caller retries.
    partial_write_failed: bool,
    /// Total file length, so `finish` can size the file even when the last
    /// slab written is not the last slab in the layout.
    file_len: u64,
}

impl NcClassicWriter {
    /// Lay out and open a classic-format file.
    ///
    /// `num_records` is the number of records the file will carry; it is
    /// fixed at creation because the header records it and the data section
    /// is laid out around it. A file with no record dimension takes 0.
    pub fn create(
        path: &Path,
        format: NcFormat,
        dims: Vec<NcDim>,
        gattrs: Vec<NcAttr>,
        vars: Vec<NcVarDef>,
        num_records: u64,
    ) -> RwResult<Self> {
        Self::create_with_min_header(path, format, dims, gattrs, vars, num_records, 0)
    }

    /// [`create`](NcClassicWriter::create), with the data section starting no
    /// earlier than `min_header_bytes`.
    ///
    /// A header shorter than the floor is zero-padded up to it, which is the
    /// classic format's own reserved-header-space convention (`h_minfree`);
    /// readers never parse the pad because every variable's `begin` points
    /// past it.  This exists so a file can be laid out with the same data
    /// offsets as one written by a producer that reserves header space —
    /// PIO/SMIOL pads MPAS headers this way — making the data sections of the
    /// two files comparable byte-for-byte at equal offsets.  A floor of 0 is
    /// exactly [`create`](NcClassicWriter::create).
    #[allow(clippy::too_many_arguments)]
    pub fn create_with_min_header(
        path: &Path,
        format: NcFormat,
        dims: Vec<NcDim>,
        gattrs: Vec<NcAttr>,
        vars: Vec<NcVarDef>,
        num_records: u64,
        min_header_bytes: u64,
    ) -> RwResult<Self> {
        let record_dimid = validate_defs(&dims, &gattrs, &vars, num_records)?;

        // Slab geometry, before offsets are known.
        let mut layouts: Vec<VarLayout> = Vec::with_capacity(vars.len());
        for var in &vars {
            let is_record = record_dimid.is_some_and(|rd| var.dimids.first() == Some(&rd));
            let mut elems: u64 = 1;
            for (axis, &dimid) in var.dimids.iter().enumerate() {
                if is_record && axis == 0 {
                    continue;
                }
                let len = dims[dimid].len as u64;
                elems = elems.checked_mul(len).ok_or_else(|| {
                    RwStoreError::Format(format!(
                        "netcdf_classic: variable '{}' slab element count overflows u64",
                        var.name
                    ))
                })?;
            }
            let slab_bytes = elems.checked_mul(var.ty.size()).ok_or_else(|| {
                RwStoreError::Format(format!(
                    "netcdf_classic: variable '{}' slab byte size overflows u64",
                    var.name
                ))
            })?;
            layouts.push(VarLayout {
                name: var.name.clone(),
                ty: var.ty,
                is_record,
                slab_elems: elems,
                slab_bytes,
                slab_stride: pad4(slab_bytes),
                begin: 0,
            });
        }

        // The specification's single-record-variable exception: one record
        // variable of a sub-word type means its slabs are not padded.
        let record_var_count = layouts.iter().filter(|l| l.is_record).count();
        if record_var_count == 1 {
            if let Some(l) = layouts.iter_mut().find(|l| l.is_record) {
                if l.ty.unpadded_when_sole_record_var() {
                    l.slab_stride = l.slab_bytes;
                }
            }
        }

        // CDF-1 and CDF-2 report vsize in a 32-bit field. A slab that does not
        // fit is a real limit of the requested format, not a field to clamp:
        // the file is written as CDF-5, whose 64-bit vsize carries it (NOAA's
        // own conus3km grid and static files are CDF-5 for the same reason).
        // A schema whose slabs all fit keeps the requested format, so every
        // file that could be written before is written byte for byte as it
        // was. The caller reads the chosen format back with `format()`.
        // A dimension longer than the 32-bit signed NON_NEG field of CDF-1/2
        // widens the same way, rather than being truncated by `put_nonneg`.
        let mut format = format;
        if format.nonneg_width() == 4
            && (layouts.iter().any(|l| l.slab_stride > u32::MAX as u64)
                || dims.iter().any(|d| d.len as u64 > i32::MAX as u64))
        {
            format = NcFormat::Data64;
        }

        // Two-pass header serialization. Pass 1 measures with placeholder
        // begins; every width is fixed, so pass 2 has the same length.
        let slab_strides: Vec<u64> = layouts.iter().map(|layout| layout.slab_stride).collect();
        let placeholder: Vec<u64> = vec![0; layouts.len()];
        let header_pass1 =
            serialize_header(format, &dims, &gattrs, &vars, &slab_strides, &placeholder, 0);
        let header_len = (header_pass1.len() as u64).max(min_header_bytes);

        // Fixed variables first, in definition order, then the record section.
        let mut cursor = header_len;
        for layout in layouts.iter_mut().filter(|l| !l.is_record) {
            layout.begin = cursor;
            cursor = cursor.checked_add(layout.slab_stride).ok_or_else(|| {
                RwStoreError::Format("netcdf_classic: data section size overflows u64".to_string())
            })?;
        }
        let record_origin = cursor;
        let mut record_stride: u64 = 0;
        for layout in layouts.iter_mut().filter(|l| l.is_record) {
            layout.begin = record_origin + record_stride;
            record_stride = record_stride.checked_add(layout.slab_stride).ok_or_else(|| {
                RwStoreError::Format("netcdf_classic: record size overflows u64".to_string())
            })?;
        }
        let file_len = record_origin
            .checked_add(record_stride.saturating_mul(num_records))
            .ok_or_else(|| {
                RwStoreError::Format("netcdf_classic: file length overflows u64".to_string())
            })?;

        // Every `begin` must be nameable in this format's offset field. The
        // last byte of the file is the binding constraint, so check that.
        let last_byte = file_len.saturating_sub(1);
        if last_byte > format.max_offset() {
            return Err(RwStoreError::Format(format!(
                "netcdf_classic: file would reach offset {last_byte}, past what {}'s offset field carries; write CDF-2 or CDF-5 instead",
                format.label()
            )));
        }

        let begins: Vec<u64> = layouts.iter().map(|l| l.begin).collect();
        let header_pass2 = serialize_header(
            format,
            &dims,
            &gattrs,
            &vars,
            &slab_strides,
            &begins,
            num_records,
        );
        debug_assert_eq!(
            header_pass2.len(),
            header_pass1.len(),
            "netcdf_classic: header length changed between passes"
        );
        debug_assert!(
            header_pass2.len() as u64 <= header_len,
            "netcdf_classic: serialized header overran its padded floor"
        );

        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        file.write_all(&header_pass2)?;
        // Size the file up front so unwritten padding is real zero bytes and
        // every seek lands inside the file.
        file.set_len(file_len)?;

        let mut by_name = BTreeMap::new();
        for (i, layout) in layouts.iter().enumerate() {
            by_name.insert(layout.name.clone(), i);
        }
        let written = layouts
            .iter()
            .map(|l| {
                if l.is_record {
                    vec![false; num_records as usize]
                } else {
                    vec![false]
                }
            })
            .collect();

        Ok(NcClassicWriter {
            file,
            format,
            layouts,
            by_name,
            record_stride,
            num_records,
            written,
            partial_write_failed: false,
            file_len,
        })
    }

    /// The on-disk format this writer is emitting.
    pub fn format(&self) -> NcFormat {
        self.format
    }

    /// Total byte length of the file being written.
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Write a fixed-size variable's whole array.
    pub fn put(&mut self, name: &str, data: NcData<'_>) -> RwResult<()> {
        let idx = self.index_of(name)?;
        if self.layouts[idx].is_record {
            return Err(RwStoreError::Format(format!(
                "netcdf_classic: '{name}' is a record variable; use put_record with a record index"
            )));
        }
        self.write_slab(idx, 0, data)
    }

    /// Write one record's slab of a record variable.
    pub fn put_record(&mut self, name: &str, record: u64, data: NcData<'_>) -> RwResult<()> {
        let idx = self.index_of(name)?;
        if !self.layouts[idx].is_record {
            return Err(RwStoreError::Format(format!(
                "netcdf_classic: '{name}' is a fixed-size variable; use put"
            )));
        }
        if record >= self.num_records {
            return Err(RwStoreError::Format(format!(
                "netcdf_classic: '{name}' record {record} is past the {} record(s) this file declares",
                self.num_records
            )));
        }
        self.write_slab(idx, record, data)
    }

    /// Convenience for the common `Times(Time, DateStrLen)` stamp: writes the
    /// text NUL-filled to the variable's declared width, refusing a stamp
    /// that does not fit rather than truncating it.
    pub fn put_record_text(&mut self, name: &str, record: u64, text: &str) -> RwResult<()> {
        let idx = self.index_of(name)?;
        let width = self.layouts[idx].slab_elems as usize;
        let bytes = text.as_bytes();
        if bytes.len() > width {
            return Err(RwStoreError::Format(format!(
                "netcdf_classic: '{name}' holds {width} character(s) per record but '{text}' is {} byte(s)",
                bytes.len()
            )));
        }
        let mut padded = vec![0u8; width];
        padded[..bytes.len()].copy_from_slice(bytes);
        self.put_record(name, record, NcData::Chars(&padded))
    }

    fn index_of(&self, name: &str) -> RwResult<usize> {
        self.by_name.get(name).copied().ok_or_else(|| {
            RwStoreError::Format(format!("netcdf_classic: no variable named '{name}'"))
        })
    }

    /// Write many slabs at once on rayon workers.
    ///
    /// `jobs[i]` names a variable and, for a record variable, its record;
    /// `produce(i)` builds that slab on a worker, which encodes it and writes
    /// it at the slab's own offset.  Every slab has a fixed offset and the
    /// file was sized at create, so the file holds the same bytes as calling
    /// `put`/`put_record` for each job in turn.  Names, records and repeats
    /// are checked before any worker starts.
    pub fn put_parallel<'a, F>(&mut self, jobs: &[(&str, Option<u64>)], produce: F) -> RwResult<()>
    where
        F: Fn(usize) -> RwResult<NcSlab<'a>> + Sync,
    {
        use rayon::prelude::*;
        let mut targets = Vec::with_capacity(jobs.len());
        let mut seen = BTreeSet::new();
        for &(name, record) in jobs {
            let idx = self.index_of(name)?;
            let record = match (self.layouts[idx].is_record, record) {
                (true, Some(r)) if r < self.num_records => r,
                (true, Some(r)) => {
                    return Err(RwStoreError::Format(format!(
                        "netcdf_classic: '{name}' record {r} is past the {} record(s) this file declares",
                        self.num_records
                    )))
                }
                (true, None) => {
                    return Err(RwStoreError::Format(format!(
                        "netcdf_classic: '{name}' is a record variable; use put_record with a record index"
                    )))
                }
                (false, None) => 0,
                (false, Some(_)) => {
                    return Err(RwStoreError::Format(format!(
                        "netcdf_classic: '{name}' is a fixed-size variable; use put"
                    )))
                }
            };
            if self.written[idx][record as usize] || !seen.insert((idx, record)) {
                return Err(RwStoreError::Format(format!(
                    "netcdf_classic: variable '{name}' record {record} was already written"
                )));
            }
            targets.push((idx, record));
        }
        let file = &self.file;
        let layouts = &self.layouts;
        let record_stride = self.record_stride;
        let sparse_zero_safe = !self.partial_write_failed;
        let write_lock = std::sync::Mutex::new(());
        let write_lock = &write_lock;
        let result = targets
            .par_iter()
            .enumerate()
            .try_for_each(|(i, &(idx, record))| -> RwResult<()> {
                let slab = produce(i)?;
                let layout = &layouts[idx];
                let at = layout.begin + record * record_stride;
                let Some(data) = slab.data() else {
                    if let NcSlab::Zero { ty, len } = &slab {
                        if *ty != layout.ty || *len as u64 != layout.slab_elems {
                            return Err(RwStoreError::Format(format!("netcdf_classic: zero slab '{}' type or length differs from its declaration", layout.name)));
                        }
                        if !sparse_zero_safe {
                            let bytes=vec![0u8;(layout.slab_stride.min(8 << 20)) as usize];
                            let mut done=0;
                            while done<layout.slab_stride {
                                let n=(layout.slab_stride-done).min(bytes.len() as u64) as usize;
                                write_all_at(file,&bytes[..n],at+done)?;done+=n as u64;
                            }
                        }
                        return Ok(());
                    }
                    let NcSlab::Copy(copy) = &slab else { unreachable!("only a copy has no data") };
                    if copy.ty != layout.ty || copy.elems != layout.slab_elems {
                        return Err(RwStoreError::Format(format!(
                            "netcdf_classic: variable '{}' is {} x {} but the copied range is {} x {}",
                            layout.name,
                            layout.slab_elems,
                            layout.ty.name(),
                            copy.elems,
                            copy.ty.name()
                        )));
                    }
                    copy_range(copy.file, copy.offset, file, at, layout.slab_bytes, sparse_zero_safe)?;
                    // Alignment padding is zero from create(); after a failed write it is rewritten.
                    if !sparse_zero_safe && layout.slab_stride > layout.slab_bytes {
                        let pad = vec![0u8; (layout.slab_stride - layout.slab_bytes) as usize];
                        write_all_at(file, &pad, at + layout.slab_bytes)?;
                    }
                    return Ok(());
                };
                check_slab(layout, &data)?;
                // Test stored bits before encoding an all-zero field.
                let zero = match data {
                    NcData::Chars(v) => v.par_chunks(1 << 18).all(|c| c.iter().all(|&x| x == 0)),
                    NcData::Shorts(v) => v.par_chunks(1 << 16).all(|c| c.iter().all(|&x| x == 0)),
                    NcData::Ints(v) => v.par_chunks(1 << 16).all(|c| c.iter().all(|&x| x == 0)),
                    NcData::Floats(v) => v.par_chunks(1 << 16).all(|c| c.iter().all(|x| x.to_bits() == 0)),
                    NcData::Doubles(v) => v.par_chunks(1 << 16).all(|c| c.iter().all(|x| x.to_bits() == 0)),
                };
                if sparse_zero_safe && zero {return Ok(());}
                // create() truncates and set_len defines zero bytes throughout.
                // Successful slabs cannot be written twice. After any failed
                // write, retries must physically overwrite even zero payloads.
                write_encoded_pieces(file, layout, &data, at, sparse_zero_safe, WRITE_PIECE_BYTES, write_lock)?;
                Ok(())
            });
        if result.is_err() {
            self.partial_write_failed = true;
        }
        result?;
        for (idx, record) in targets {
            self.written[idx][record as usize] = true;
        }
        Ok(())
    }

    fn write_slab(&mut self, idx: usize, record: u64, data: NcData<'_>) -> RwResult<()> {
        let layout = &self.layouts[idx];
        check_slab(layout, &data)?;
        if self.written[idx][record as usize] {
            return Err(RwStoreError::Format(format!(
                "netcdf_classic: variable '{}' record {record} was already written",
                layout.name
            )));
        }

        let offset = layout.begin + record * self.record_stride;
        // Every byte is written, padding included, as one whole-slab write did; in pieces on every worker
        // (see `write_encoded_pieces`), with no buffer of the whole slab.
        let lock = std::sync::Mutex::new(());
        if let Err(error) = write_encoded_pieces(&self.file, layout, &data, offset, false, WRITE_PIECE_BYTES, &lock) {
            self.partial_write_failed = true;
            return Err(error.into());
        }
        self.written[idx][record as usize] = true;
        Ok(())
    }

    /// Verify every declared slab was written, then flush and `fsync`.
    pub fn finish(self) -> RwResult<()> {
        let file = self.finish_unsynced()?;
        file.sync_all()?;
        Ok(())
    }

    /// [`finish`](Self::finish) without the `fsync`: verify every declared
    /// slab was written, flush, and hand the file back so the caller can
    /// `sync_all` it off its critical path (and must, before it reports the
    /// file as durable).
    pub fn finish_unsynced(mut self) -> RwResult<File> {
        let mut missing: Vec<String> = Vec::new();
        for (idx, flags) in self.written.iter().enumerate() {
            let name = &self.layouts[idx].name;
            if self.layouts[idx].is_record {
                for (record, done) in flags.iter().enumerate() {
                    if !done {
                        missing.push(format!("{name}[record {record}]"));
                    }
                }
            } else if !flags[0] {
                missing.push(name.clone());
            }
        }
        if !missing.is_empty() {
            let shown = missing
                .iter()
                .take(8)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            let tail = if missing.len() > 8 {
                format!(" (and {} more)", missing.len() - 8)
            } else {
                String::new()
            };
            return Err(RwStoreError::Format(format!(
                "netcdf_classic: finish called with {} slab(s) never written: {shown}{tail}",
                missing.len()
            )));
        }
        self.file.flush()?;
        Ok(self.file)
    }
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// First char must be a letter or underscore; the rest are restricted to the
/// NC-safe subset `[A-Za-z0-9_+.@-]`. Rejects (never renames) on violation.
pub(crate) fn name_is_valid(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '+' | '.' | '@' | '-'))
}

fn check_name(kind: &str, name: &str) -> RwResult<()> {
    if name.is_empty() {
        return Err(RwStoreError::Format(format!(
            "netcdf_classic: {kind} name is empty"
        )));
    }
    if !name_is_valid(name) {
        return Err(RwStoreError::Format(format!(
            "netcdf_classic: {kind} name '{name}' is not NC-safe (must start [A-Za-z_], rest [A-Za-z0-9_+.@-])"
        )));
    }
    Ok(())
}

fn check_attrs(scope: &str, attrs: &[NcAttr]) -> RwResult<()> {
    let mut seen: Vec<&str> = Vec::with_capacity(attrs.len());
    for attr in attrs {
        check_name("attribute", &attr.name)?;
        if seen.contains(&attr.name.as_str()) {
            return Err(RwStoreError::Format(format!(
                "netcdf_classic: duplicate attribute name '{}' in {scope}",
                attr.name
            )));
        }
        seen.push(&attr.name);
    }
    Ok(())
}

/// Returns the record dimension's dimid, when the schema declares one.
fn validate_defs(
    dims: &[NcDim],
    gattrs: &[NcAttr],
    vars: &[NcVarDef],
    num_records: u64,
) -> RwResult<Option<usize>> {
    let mut dim_names: Vec<&str> = Vec::with_capacity(dims.len());
    let mut record_dimid: Option<usize> = None;
    for (dimid, dim) in dims.iter().enumerate() {
        check_name("dimension", &dim.name)?;
        if dim.unlimited {
            if let Some(prior) = record_dimid {
                return Err(RwStoreError::Format(format!(
                    "netcdf_classic: dimensions '{}' and '{}' are both unlimited; the classic format allows one",
                    dims[prior].name, dim.name
                )));
            }
            record_dimid = Some(dimid);
        } else if dim.len == 0 {
            return Err(RwStoreError::Format(format!(
                "netcdf_classic: fixed dimension '{}' has length 0 (set unlimited to make it the record dimension)",
                dim.name
            )));
        }
        if dim_names.contains(&dim.name.as_str()) {
            return Err(RwStoreError::Format(format!(
                "netcdf_classic: duplicate dimension name '{}'",
                dim.name
            )));
        }
        dim_names.push(&dim.name);
    }

    if record_dimid.is_none() && num_records > 0 {
        return Err(RwStoreError::Format(format!(
            "netcdf_classic: {num_records} record(s) declared but no dimension is unlimited"
        )));
    }

    check_attrs("global attributes", gattrs)?;

    let mut var_names: Vec<&str> = Vec::with_capacity(vars.len());
    for var in vars {
        check_name("variable", &var.name)?;
        if var_names.contains(&var.name.as_str()) {
            return Err(RwStoreError::Format(format!(
                "netcdf_classic: duplicate variable name '{}'",
                var.name
            )));
        }
        var_names.push(&var.name);
        let mut seen_dims: Vec<usize> = Vec::with_capacity(var.dimids.len());
        for (axis, &dimid) in var.dimids.iter().enumerate() {
            if dimid >= dims.len() {
                return Err(RwStoreError::Format(format!(
                    "netcdf_classic: variable '{}' references dimid {} but only {} dimension(s) exist",
                    var.name,
                    dimid,
                    dims.len()
                )));
            }
            if seen_dims.contains(&dimid) {
                return Err(RwStoreError::Format(format!(
                    "netcdf_classic: variable '{}' uses dimension '{}' twice",
                    var.name, dims[dimid].name
                )));
            }
            seen_dims.push(dimid);
            if Some(dimid) == record_dimid && axis != 0 {
                return Err(RwStoreError::Format(format!(
                    "netcdf_classic: variable '{}' puts the record dimension '{}' at axis {axis}; the classic format requires it first",
                    var.name, dims[dimid].name
                )));
            }
        }
        check_attrs(&format!("variable '{}'", var.name), &var.attrs)?;
    }

    Ok(record_dimid)
}

// ---------------------------------------------------------------------------
// Header serialization
// ---------------------------------------------------------------------------

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_be_bytes());
}

/// Emit a `NON_NEG` field at this format's width.
fn put_nonneg(buf: &mut Vec<u8>, format: NcFormat, v: u64) {
    if format.nonneg_width() == 4 {
        buf.extend_from_slice(&(v as u32).to_be_bytes());
    } else {
        buf.extend_from_slice(&v.to_be_bytes());
    }
}

/// Emit an `OFFSET` field at this format's width.
fn put_offset(buf: &mut Vec<u8>, format: NcFormat, v: u64) {
    if format.offset_width() == 4 {
        buf.extend_from_slice(&(v as u32).to_be_bytes());
    } else {
        buf.extend_from_slice(&v.to_be_bytes());
    }
}

fn pad_to_4(buf: &mut Vec<u8>) {
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
}

/// Emit `name := nelems bytes pad-to-4`. `nelems` is the byte length and does
/// NOT include the padding.
fn put_name(buf: &mut Vec<u8>, format: NcFormat, name: &str) {
    let bytes = name.as_bytes();
    put_nonneg(buf, format, bytes.len() as u64);
    buf.extend_from_slice(bytes);
    pad_to_4(buf);
}

fn put_attr(buf: &mut Vec<u8>, format: NcFormat, attr: &NcAttr) {
    put_name(buf, format, &attr.name);
    put_u32(buf, attr.value.nc_type().tag());
    put_nonneg(buf, format, attr.value.nelems());
    match &attr.value {
        NcAttrValue::Text(s) => buf.extend_from_slice(s.as_bytes()),
        NcAttrValue::Ints(v) => {
            for &x in v {
                buf.extend_from_slice(&x.to_be_bytes());
            }
        }
        NcAttrValue::Floats(v) => {
            for &x in v {
                buf.extend_from_slice(&x.to_be_bytes());
            }
        }
        NcAttrValue::Doubles(v) => {
            for &x in v {
                buf.extend_from_slice(&x.to_be_bytes());
            }
        }
    }
    pad_to_4(buf);
}

/// Emit an att_list (global or per-var). Empty ⇒ ABSENT: a 4-byte zero tag
/// followed by a zero `nelems` at this format's width.
fn put_att_list(buf: &mut Vec<u8>, format: NcFormat, attrs: &[NcAttr]) {
    if attrs.is_empty() {
        put_u32(buf, ABSENT_TAG);
        put_nonneg(buf, format, 0);
        return;
    }
    put_u32(buf, NC_ATTRIBUTE);
    put_nonneg(buf, format, attrs.len() as u64);
    for attr in attrs {
        put_attr(buf, format, attr);
    }
}

pub(crate) fn serialize_header(
    format: NcFormat,
    dims: &[NcDim],
    gattrs: &[NcAttr],
    vars: &[NcVarDef],
    slab_strides: &[u64],
    begins: &[u64],
    num_records: u64,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(512);

    buf.extend_from_slice(b"CDF");
    buf.push(format.version_byte());
    put_nonneg(&mut buf, format, num_records);

    if dims.is_empty() {
        put_u32(&mut buf, ABSENT_TAG);
        put_nonneg(&mut buf, format, 0);
    } else {
        put_u32(&mut buf, NC_DIMENSION);
        put_nonneg(&mut buf, format, dims.len() as u64);
        for dim in dims {
            put_name(&mut buf, format, &dim.name);
            // The record dimension is written with length 0; readers take the
            // real count from numrecs.
            let len = if dim.unlimited { 0 } else { dim.len as u64 };
            put_nonneg(&mut buf, format, len);
        }
    }

    put_att_list(&mut buf, format, gattrs);

    if vars.is_empty() {
        put_u32(&mut buf, ABSENT_TAG);
        put_nonneg(&mut buf, format, 0);
    } else {
        put_u32(&mut buf, NC_VARIABLE);
        put_nonneg(&mut buf, format, vars.len() as u64);
        for (i, var) in vars.iter().enumerate() {
            put_name(&mut buf, format, &var.name);
            put_nonneg(&mut buf, format, var.dimids.len() as u64);
            for &dimid in &var.dimids {
                put_nonneg(&mut buf, format, dimid as u64);
            }
            put_att_list(&mut buf, format, &var.attrs);
            put_u32(&mut buf, var.ty.tag());
            put_nonneg(&mut buf, format, slab_strides[i]);
            put_offset(&mut buf, format, begins[i]);
        }
    }

    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Golden files written by the netCDF-C library (via python-netCDF4) with
    /// `tests/goldens/make_goldens.py`. The schema below reproduces them
    /// exactly; a byte difference means this writer's grammar drifted from
    /// the reference implementation.
    const GOLDEN_CDF1: &[u8] = include_bytes!("../tests/goldens/golden_cdf1.nc");
    const GOLDEN_CDF2: &[u8] = include_bytes!("../tests/goldens/golden_cdf2.nc");
    const GOLDEN_CDF5: &[u8] = include_bytes!("../tests/goldens/golden_cdf5.nc");

    fn tmp_path(name: &str) -> std::path::PathBuf {
        // Parallel tests read one clock tick on the 2.8.6 windows-2025 runner and collided on this name; the counter keeps each call distinct.
        static NEXT_SCRATCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let mut p = std::env::temp_dir();
        p.push(format!(
            "rw-store-nc-classic-{}-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            name,
            NEXT_SCRATCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        ));
        p
    }

    fn golden_schema() -> (Vec<NcDim>, Vec<NcAttr>, Vec<NcVarDef>) {
        let dims = vec![
            NcDim::record("Time"),
            NcDim::fixed("DateStrLen", 19),
            NcDim::fixed("west_east", 3),
            NcDim::fixed("south_north", 2),
        ];
        let gattrs = vec![
            NcAttr::text("TITLE", " OUTPUT FROM GOLDEN"),
            NcAttr::float("DX", 22000.0),
            NcAttr::int("MAP_PROJ", 1),
        ];
        let vars = vec![
            NcVarDef::new("Times", NcType::Char, vec![0, 1]),
            NcVarDef::new("ITIMESTEP", NcType::Int, vec![0]),
            NcVarDef::new("XLAT", NcType::Float, vec![0, 3, 2]).with_attrs(vec![
                NcAttr::text("units", "degree_north"),
                NcAttr::int("FieldType", 104),
            ]),
            NcVarDef::new("HGT_M", NcType::Float, vec![3, 2]),
        ];
        (dims, gattrs, vars)
    }

    fn write_golden(path: &Path, format: NcFormat) {
        let (dims, gattrs, vars) = golden_schema();
        let mut w = NcClassicWriter::create(path, format, dims, gattrs, vars, 2).unwrap();
        let hgt: Vec<f32> = (0..6).map(|i| i as f32 * 0.5).collect();
        w.put("HGT_M", NcData::Floats(&hgt)).unwrap();
        for (r, stamp) in ["2026-08-10_13:00:00", "2026-08-10_14:00:00"]
            .iter()
            .enumerate()
        {
            let r = r as u64;
            w.put_record_text("Times", r, stamp).unwrap();
            w.put_record("ITIMESTEP", r, NcData::Ints(&[100 + r as i32]))
                .unwrap();
            let xlat: Vec<f32> = (0..6).map(|i| i as f32 + r as f32 * 10.0).collect();
            w.put_record("XLAT", r, NcData::Floats(&xlat)).unwrap();
        }
        w.finish().unwrap();
    }

    fn assert_bytes_eq(got: &[u8], want: &[u8], label: &str) {
        if got == want {
            return;
        }
        assert_eq!(
            got.len(),
            want.len(),
            "{label}: length {} != golden {}",
            got.len(),
            want.len()
        );
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert_eq!(a, b, "{label}: first byte difference at offset 0x{i:04x}");
        }
    }

    #[test]
    fn cdf1_matches_the_netcdf_c_golden_byte_for_byte() {
        let p = tmp_path("cdf1.nc");
        write_golden(&p, NcFormat::Classic);
        let got = std::fs::read(&p).unwrap();
        assert_bytes_eq(&got, GOLDEN_CDF1, "cdf1");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn put_parallel_writes_the_cdf2_golden_byte_for_byte() {
        let p = tmp_path("cdf2-par.nc");
        let (dims, gattrs, vars) = golden_schema();
        let mut w = NcClassicWriter::create(&p, NcFormat::Offset64, dims, gattrs, vars, 2).unwrap();
        let hgt: Vec<f32> = (0..6).map(|i| i as f32 * 0.5).collect();
        let stamps = ["2026-08-10_13:00:00", "2026-08-10_14:00:00"];
        let jobs: Vec<(&str, Option<u64>)> = vec![
            ("XLAT", Some(1)), ("HGT_M", None), ("Times", Some(0)), ("ITIMESTEP", Some(1)),
            ("XLAT", Some(0)), ("Times", Some(1)), ("ITIMESTEP", Some(0)),
        ];
        w.put_parallel(&jobs, |i| {
            let (name, r) = jobs[i];
            let r = r.unwrap_or(0);
            Ok(match name {
                "HGT_M" => NcSlab::Borrowed(NcData::Floats(&hgt)),
                "Times" => NcSlab::Owned(NcOwned::Chars(stamps[r as usize].as_bytes().to_vec())),
                "ITIMESTEP" => NcSlab::Owned(NcOwned::Ints(vec![100 + r as i32])),
                _ => NcSlab::Owned(NcOwned::Floats((0..6).map(|i| i as f32 + r as f32 * 10.0).collect())),
            })
        })
        .unwrap();
        w.finish().unwrap();
        let got = std::fs::read(&p).unwrap();
        assert_bytes_eq(&got, GOLDEN_CDF2, "cdf2 put_parallel");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn sparse_zero_slabs_preserve_stored_words() {
        let serial = tmp_path("zero-serial.nc");
        let parallel = tmp_path("zero-parallel.nc");
        let arrays = [vec![0.0f32; 7], vec![-0.0, f32::from_bits(0x7fc01234), 0., 1., 0., 0., 0.]];
        for (path, sparse) in [(&serial, false), (&parallel, true)] {
            let mut writer = NcClassicWriter::create(path, NcFormat::Data64,
                vec![NcDim::fixed("n", 7)], vec![],
                vec![NcVarDef::new("zero", NcType::Float, vec![0]),
                     NcVarDef::new("bits", NcType::Float, vec![0]),
                     NcVarDef::new("declared", NcType::Int, vec![0])], 0).unwrap();
            if sparse {
                writer.put_parallel(&[("zero", None), ("bits", None), ("declared", None)], |i| {
                    Ok(if i == 2 { NcSlab::Zero {ty: NcType::Int, len: 7} }
                       else { NcSlab::Borrowed(NcData::Floats(&arrays[i])) })
                }).unwrap();
            } else {
                writer.put("zero", NcData::Floats(&arrays[0])).unwrap();
                writer.put("bits", NcData::Floats(&arrays[1])).unwrap();
                writer.put("declared", NcData::Ints(&[0; 7])).unwrap();
            }
            writer.finish().unwrap();
        }
        assert_eq!(std::fs::read(&serial).unwrap(), std::fs::read(&parallel).unwrap());
        std::fs::remove_file(serial).unwrap();
        std::fs::remove_file(parallel).unwrap();
    }

    #[test]
    fn copied_slabs_write_the_same_file_as_encoded_slabs() {
        // Source: a classic file holding `big` (fixed) and `rec` (records 0 and 1) at known offsets.
        let n = 300_001usize;
        let big: Vec<f32> = (0..n).map(|i| if i % 7 == 0 { -0.0 } else { i as f32 * 0.5 - 3.0 }).collect();
        let rec: [Vec<i32>; 2] = [(0..5).collect(), (10..15).collect()];
        let schema = || {
            (
                vec![NcDim::record("Time"), NcDim::fixed("n", n), NcDim::fixed("m", 5)],
                vec![
                    NcVarDef::new("big", NcType::Float, vec![1]),
                    NcVarDef::new("rec", NcType::Int, vec![0, 2]),
                    NcVarDef::new("other", NcType::Short, vec![0, 2]),
                ],
            )
        };
        let source = tmp_path("copy-src.nc");
        let (dims, vars) = schema();
        let mut w = NcClassicWriter::create(&source, NcFormat::Data64, dims, vec![], vars, 2).unwrap();
        w.put("big", NcData::Floats(&big)).unwrap();
        for r in 0..2u64 {
            w.put_record("rec", r, NcData::Ints(&rec[r as usize])).unwrap();
            w.put_record("other", r, NcData::Shorts(&[1, 2, 3, 4, 5])).unwrap();
        }
        let (big_at, rec_at, stride) =
            (w.layouts[w.by_name["big"]].begin, w.layouts[w.by_name["rec"]].begin, w.record_stride);
        w.finish().unwrap();
        let encoded = tmp_path("copy-encoded.nc");
        let copied = tmp_path("copy-copied.nc");
        std::fs::write(&copied, vec![0xa5; 3 << 20]).unwrap();
        let src = File::open(&source).unwrap();
        let jobs: [(&str, Option<u64>); 5] =
            [("rec", Some(1)), ("big", None), ("rec", Some(0)), ("other", Some(0)), ("other", Some(1))];
        for (path, copy) in [(&encoded, false), (&copied, true)] {
            let (dims, vars) = schema();
            let mut w = NcClassicWriter::create(path, NcFormat::Data64, dims, vec![], vars, 2).unwrap();
            w.put_parallel(&jobs, |i| {
                Ok(match (jobs[i], copy) {
                    (("big", _), true) => {
                        NcSlab::Copy(NcCopy { file: &src, offset: big_at, ty: NcType::Float, elems: n as u64 })
                    }
                    (("big", _), false) => NcSlab::Borrowed(NcData::Floats(&big)),
                    (("rec", Some(r)), true) => NcSlab::Copy(NcCopy {
                        file: &src,
                        offset: rec_at + r * stride,
                        ty: NcType::Int,
                        elems: 5,
                    }),
                    (("rec", Some(r)), false) => NcSlab::Borrowed(NcData::Ints(&rec[r as usize])),
                    _ => NcSlab::Owned(NcOwned::Shorts(vec![1, 2, 3, 4, 5])),
                })
            })
            .unwrap();
            w.finish().unwrap();
        }
        let (a, b) = (std::fs::read(&encoded).unwrap(), std::fs::read(&copied).unwrap());
        assert_eq!(a.len(), b.len());
        assert!(a == b, "copied slabs differ from encoded slabs");
        assert!(a == std::fs::read(&source).unwrap(), "both equal the source file");
        // A range of the wrong type or length is refused by name, not written.
        let (dims, vars) = schema();
        let mut w = NcClassicWriter::create(&encoded, NcFormat::Data64, dims, vec![], vars, 2).unwrap();
        let err = w
            .put_parallel(&[("big", None)], |_| {
                Ok(NcSlab::Copy(NcCopy { file: &src, offset: big_at, ty: NcType::Int, elems: n as u64 }))
            })
            .unwrap_err();
        assert!(err.to_string().contains("copied range"), "{err}");
        for p in [&source, &encoded, &copied] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn copied_hole_ranges_stay_unwritten_and_short_sources_are_refused() {
        use std::io::{Seek, SeekFrom, Write};
        let n = 3usize << 20; // 12 MiB of floats: whole 4 KiB blocks of hole in the middle
        let source = tmp_path("hole-src.bin");
        {
            let mut f = File::create(&source).unwrap();
            f.write_all(&[0x3f; 4 << 20]).unwrap();
            f.seek(SeekFrom::Start(8 << 20)).unwrap();
            f.write_all(&[0x40; 4 << 20]).unwrap(); // [4 MiB, 8 MiB) is a hole
        }
        let schema = || (vec![NcDim::fixed("n", n)], vec![NcVarDef::new("v", NcType::Float, vec![0])]);
        let out = tmp_path("hole-dst.nc");
        let (dims, vars) = schema();
        let mut w = NcClassicWriter::create(&out, NcFormat::Data64, dims, vec![], vars, 0).unwrap();
        let src = File::open(&source).unwrap();
        w.put_parallel(&[("v", None)], |_| {
            Ok(NcSlab::Copy(NcCopy { file: &src, offset: 0, ty: NcType::Float, elems: n as u64 }))
        })
        .unwrap();
        let begin = w.layouts[0].begin as usize;
        w.finish().unwrap();
        let bytes = std::fs::read(&out).unwrap();
        assert!(bytes[begin..] == std::fs::read(&source).unwrap()[..], "copied bytes differ");
        let alloc = std::fs::metadata(&out).map(|m| std::os::unix::fs::MetadataExt::blocks(&m) * 512).unwrap();
        let hole_backed = std::fs::metadata(&source).map(|m| std::os::unix::fs::MetadataExt::blocks(&m) * 512).unwrap();
        if hole_backed < (12 << 20) {
            // The filesystem keeps holes: the destination must not allocate the hole either.
            assert!(alloc < (12 << 20), "the hole was written: {alloc} bytes allocated");
        }
        // A source shorter than the slab is refused by name, never read as zeros.
        let (dims, vars) = schema();
        let mut w = NcClassicWriter::create(&out, NcFormat::Data64, dims, vec![], vars, 0).unwrap();
        let err = w
            .put_parallel(&[("v", None)], |_| {
                Ok(NcSlab::Copy(NcCopy { file: &src, offset: 8, ty: NcType::Float, elems: n as u64 }))
            })
            .unwrap_err();
        assert!(err.to_string().contains("ends before"), "{err}");
        for p in [&source, &out] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn parallel_zero_slabs_replace_old_files_and_preserve_negative_zero() {
        let p = tmp_path("zero-par.nc");
        std::fs::write(&p, vec![0xff; 100_000]).unwrap();
        let dims = vec![NcDim::fixed("n", 4097)];
        let vars = vec![NcVarDef::new("zero", NcType::Float, vec![0]),
                        NcVarDef::new("negative_zero", NcType::Float, vec![0])];
        let mut w = NcClassicWriter::create(&p, NcFormat::Data64, dims, vec![], vars, 0).unwrap();
        let jobs = [("zero", None), ("negative_zero", None)];
        w.put_parallel(&jobs, |i| Ok(NcSlab::Owned(NcOwned::Floats(vec![if i==0 {0.0} else {-0.0};4097])))).unwrap();
        assert!(w.put("zero", NcData::Floats(&vec![1.0;4097])).unwrap_err().to_string().contains("already written"));
        assert!(w.put_parallel(&[("zero",None)], |_| Ok(NcSlab::Owned(NcOwned::Floats(vec![0.;4097])))).is_err());
        let offsets:Vec<u64> = w.layouts.iter().map(|l|l.begin).collect();
        w.finish().unwrap();
        let got=std::fs::read(&p).unwrap();
        assert!(got[offsets[0] as usize..offsets[0] as usize+4097*4].iter().all(|&v|v==0));
        for word in got[offsets[1] as usize..offsets[1] as usize+4097*4].chunks_exact(4) {
            assert_eq!(word, &(-0.0f32).to_be_bytes());
        }
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn failed_parallel_batch_retry_zeroes_partial_nonzero_payload() {
        let p=tmp_path("retry-zero-par.nc");
        let vars=vec![NcVarDef::new("a",NcType::Float,vec![0]), NcVarDef::new("b",NcType::Float,vec![0])];
        let mut w=NcClassicWriter::create(&p,NcFormat::Data64,vec![NcDim::fixed("n",2)],vec![],vars,0).unwrap();
        let jobs=[("a",None),("b",None)];
        rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
            assert!(w.put_parallel(&jobs, |i| if i==0 {
                Ok(NcSlab::Owned(NcOwned::Floats(vec![7.,8.])))
            } else {Err(RwStoreError::Format("injected producer error".into()))}).is_err());
        });
        let begin=w.layouts[0].begin as usize;
        assert_eq!(&std::fs::read(&p).unwrap()[begin..begin+4], &7.0f32.to_be_bytes());
        w.put_parallel(&jobs, |_| Ok(NcSlab::Owned(NcOwned::Floats(vec![0.;2])))).unwrap();
        w.finish().unwrap();
        assert!(std::fs::read(&p).unwrap()[begin..begin+16].iter().all(|&v|v==0));
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn cdf2_matches_the_netcdf_c_golden_byte_for_byte() {
        let p = tmp_path("cdf2.nc");
        write_golden(&p, NcFormat::Offset64);
        let got = std::fs::read(&p).unwrap();
        assert_bytes_eq(&got, GOLDEN_CDF2, "cdf2");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn cdf5_matches_the_netcdf_c_golden_byte_for_byte() {
        let p = tmp_path("cdf5.nc");
        write_golden(&p, NcFormat::Data64);
        let got = std::fs::read(&p).unwrap();
        assert_bytes_eq(&got, GOLDEN_CDF5, "cdf5");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn magic_and_numrecs_carry_the_declared_format_and_record_count() {
        for (format, version) in [
            (NcFormat::Classic, 1u8),
            (NcFormat::Offset64, 2),
            (NcFormat::Data64, 5),
        ] {
            let p = tmp_path("magic.nc");
            write_golden(&p, format);
            let bytes = std::fs::read(&p).unwrap();
            assert_eq!(&bytes[0..3], b"CDF");
            assert_eq!(bytes[3], version, "{:?} version byte", format);
            let n = if format.nonneg_width() == 4 {
                u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as u64
            } else {
                u64::from_be_bytes(bytes[4..12].try_into().unwrap())
            };
            assert_eq!(n, 2, "{:?} numrecs", format);
            let _ = std::fs::remove_file(&p);
        }
    }

    #[test]
    fn a_record_free_schema_writes_a_fixed_only_file() {
        let p = tmp_path("norec.nc");
        let dims = vec![NcDim::fixed("y", 2), NcDim::fixed("x", 3)];
        let vars = vec![NcVarDef::new("field", NcType::Float, vec![0, 1])];
        let mut w =
            NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), vars, 0).unwrap();
        w.put("field", NcData::Floats(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            .unwrap();
        let len = w.file_len();
        w.finish().unwrap();
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(bytes.len() as u64, len);
        assert_eq!(u32::from_be_bytes(bytes[4..8].try_into().unwrap()), 0);
        assert_eq!(&bytes[bytes.len() - 4..], &6.0f32.to_be_bytes());
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn char_slabs_are_nul_filled_to_the_declared_width() {
        let p = tmp_path("shortstamp.nc");
        let dims = vec![NcDim::record("Time"), NcDim::fixed("DateStrLen", 19)];
        let vars = vec![
            NcVarDef::new("Times", NcType::Char, vec![0, 1]),
            NcVarDef::new("step", NcType::Int, vec![0]),
        ];
        let mut w =
            NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), vars, 1).unwrap();
        w.put_record_text("Times", 0, "2026").unwrap();
        w.put_record("step", 0, NcData::Ints(&[7])).unwrap();
        w.finish().unwrap();
        let bytes = std::fs::read(&p).unwrap();
        let tail = &bytes[bytes.len() - 24..];
        assert_eq!(&tail[0..4], b"2026");
        assert!(tail[4..20].iter().all(|&b| b == 0), "stamp not NUL-filled");
        assert_eq!(&tail[20..24], &7i32.to_be_bytes());
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn a_stamp_wider_than_the_variable_is_refused_not_truncated() {
        let p = tmp_path("longstamp.nc");
        let dims = vec![NcDim::record("Time"), NcDim::fixed("DateStrLen", 4)];
        let vars = vec![NcVarDef::new("Times", NcType::Char, vec![0, 1])];
        let mut w =
            NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), vars, 1).unwrap();
        let err = w
            .put_record_text("Times", 0, "2026-08-10_13:00:00")
            .unwrap_err()
            .to_string();
        assert!(err.contains("holds 4 character(s)"), "{err}");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn the_sole_record_variable_exception_drops_slab_padding() {
        // One NC_CHAR record variable of odd width: the spec says its slabs
        // are not padded, so two records occupy exactly 2 x 19 bytes.
        let p = tmp_path("sole.nc");
        let dims = vec![NcDim::record("Time"), NcDim::fixed("DateStrLen", 19)];
        let vars = vec![NcVarDef::new("Times", NcType::Char, vec![0, 1])];
        let mut w =
            NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), vars, 2).unwrap();
        let len = w.file_len();
        w.put_record_text("Times", 0, "2026-08-10_13:00:00").unwrap();
        w.put_record_text("Times", 1, "2026-08-10_14:00:00").unwrap();
        w.finish().unwrap();
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(bytes.len() as u64, len);
        assert_eq!(
            &bytes[bytes.len() - 38..bytes.len() - 19],
            b"2026-08-10_13:00:00"
        );
        assert_eq!(&bytes[bytes.len() - 19..], b"2026-08-10_14:00:00");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn a_float_record_variable_alone_still_pads_by_the_word_rule() {
        // NC_FLOAT is not one of the exception types, so the padding rule
        // stays in force even when it is the only record variable.
        let p = tmp_path("solefloat.nc");
        let dims = vec![NcDim::record("Time"), NcDim::fixed("n", 3)];
        let vars = vec![NcVarDef::new("v", NcType::Float, vec![0, 1])];
        let mut w =
            NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), vars, 2).unwrap();
        w.put_record("v", 0, NcData::Floats(&[1.0, 2.0, 3.0]))
            .unwrap();
        w.put_record("v", 1, NcData::Floats(&[4.0, 5.0, 6.0]))
            .unwrap();
        let len = w.file_len();
        w.finish().unwrap();
        assert_eq!(std::fs::read(&p).unwrap().len() as u64, len);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn slabs_may_be_written_in_any_order() {
        let p_fwd = tmp_path("fwd.nc");
        let p_rev = tmp_path("rev.nc");
        write_golden(&p_fwd, NcFormat::Data64);

        let (dims, gattrs, vars) = golden_schema();
        let mut w =
            NcClassicWriter::create(&p_rev, NcFormat::Data64, dims, gattrs, vars, 2).unwrap();
        for r in (0..2u64).rev() {
            let xlat: Vec<f32> = (0..6).map(|i| i as f32 + r as f32 * 10.0).collect();
            w.put_record("XLAT", r, NcData::Floats(&xlat)).unwrap();
            w.put_record("ITIMESTEP", r, NcData::Ints(&[100 + r as i32]))
                .unwrap();
            let stamp = if r == 0 {
                "2026-08-10_13:00:00"
            } else {
                "2026-08-10_14:00:00"
            };
            w.put_record_text("Times", r, stamp).unwrap();
        }
        let hgt: Vec<f32> = (0..6).map(|i| i as f32 * 0.5).collect();
        w.put("HGT_M", NcData::Floats(&hgt)).unwrap();
        w.finish().unwrap();

        assert_eq!(
            std::fs::read(&p_fwd).unwrap(),
            std::fs::read(&p_rev).unwrap()
        );
        let _ = std::fs::remove_file(&p_fwd);
        let _ = std::fs::remove_file(&p_rev);
    }

    #[test]
    fn finish_refuses_when_a_slab_was_never_written() {
        let p = tmp_path("partial.nc");
        let dims = vec![NcDim::record("Time"), NcDim::fixed("n", 2)];
        let vars = vec![NcVarDef::new("v", NcType::Float, vec![0, 1])];
        let mut w =
            NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), vars, 2).unwrap();
        w.put_record("v", 0, NcData::Floats(&[1.0, 2.0])).unwrap();
        let err = w.finish().unwrap_err().to_string();
        assert!(err.contains("v[record 1]"), "{err}");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn a_type_mismatch_is_refused_rather_than_coerced() {
        let p = tmp_path("typemix.nc");
        let dims = vec![NcDim::fixed("n", 2)];
        let vars = vec![NcVarDef::new("v", NcType::Float, vec![0])];
        let mut w =
            NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), vars, 0).unwrap();
        let err = w.put("v", NcData::Ints(&[1, 2])).unwrap_err().to_string();
        assert!(err.contains("is NC_FLOAT but was handed NC_INT"), "{err}");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn a_wrong_length_slab_is_refused() {
        let p = tmp_path("badlen.nc");
        let dims = vec![NcDim::fixed("n", 3)];
        let vars = vec![NcVarDef::new("v", NcType::Float, vec![0])];
        let mut w =
            NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), vars, 0).unwrap();
        let err = w
            .put("v", NcData::Floats(&[1.0, 2.0]))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("expects 3 value(s) per slab but got 2"),
            "{err}"
        );
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn writing_the_same_slab_twice_is_refused() {
        let p = tmp_path("twice.nc");
        let dims = vec![NcDim::fixed("n", 1)];
        let vars = vec![NcVarDef::new("v", NcType::Float, vec![0])];
        let mut w =
            NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), vars, 0).unwrap();
        w.put("v", NcData::Floats(&[1.0])).unwrap();
        let err = w.put("v", NcData::Floats(&[2.0])).unwrap_err().to_string();
        assert!(err.contains("already written"), "{err}");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn the_record_dimension_must_come_first() {
        let p = tmp_path("recaxis.nc");
        let dims = vec![NcDim::fixed("n", 2), NcDim::record("Time")];
        let vars = vec![NcVarDef::new("v", NcType::Float, vec![0, 1])];
        let err = NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), vars, 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("requires it first"), "{err}");
    }

    #[test]
    fn two_unlimited_dimensions_are_refused() {
        let p = tmp_path("tworec.nc");
        let dims = vec![NcDim::record("Time"), NcDim::record("Also")];
        let err = NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), Vec::new(), 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("both unlimited"), "{err}");
    }

    #[test]
    fn records_without_a_record_dimension_are_refused() {
        let p = tmp_path("norecdim.nc");
        let dims = vec![NcDim::fixed("n", 2)];
        let err = NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), Vec::new(), 3)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no dimension is unlimited"), "{err}");
    }

    #[test]
    fn an_unsafe_name_is_refused_never_renamed() {
        let p = tmp_path("badname.nc");
        let dims = vec![NcDim::fixed("n", 2)];
        let vars = vec![NcVarDef::new("2bad", NcType::Float, vec![0])];
        let err = NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), vars, 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not NC-safe"), "{err}");
    }

    /// Read one big-endian unsigned field of `width` bytes at `*at`.
    fn read_be(bytes: &[u8], at: &mut usize, width: usize) -> u64 {
        let mut v = 0u64;
        for &b in &bytes[*at..*at + width] {
            v = (v << 8) | b as u64;
        }
        *at += width;
        v
    }

    #[test]
    fn a_slab_past_the_32_bit_vsize_field_is_written_as_cdf5_and_reads_back() {
        // The schema of the defect, shrunk only in the dimensions that do not
        // matter: weightsOnEdge(nEdges, maxEdges2) as doubles, 2^29 + 8
        // elements = 4 GiB + 64 bytes in one slab, past CDF-2's 32-bit vsize.
        // A CDF-2 request is written as CDF-5; the header names the 64-bit
        // vsize and begin, and the data reads back at that begin.
        let p = tmp_path("cdf5-large.nc");
        let max_edges2 = 8usize;
        let n_edges = (1usize << 26) + 1;
        let elems = n_edges * max_edges2;
        let want_vsize = (elems * 8) as u64;
        assert!(want_vsize > u32::MAX as u64);
        let dims = vec![
            NcDim::fixed("nEdges", n_edges),
            NcDim::fixed("maxEdges2", max_edges2),
        ];
        let vars = vec![
            NcVarDef::new("indexToEdgeID", NcType::Int, vec![0]),
            NcVarDef::new("weightsOnEdge", NcType::Double, vec![0, 1]),
        ];
        let mut w =
            NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), vars, 0).unwrap();
        assert_eq!(w.format(), NcFormat::Data64, "a CDF-2 request past 4 GiB of vsize widens");
        let ids: Vec<i32> = (1..=n_edges as i32).collect();
        w.put("indexToEdgeID", NcData::Ints(&ids)).unwrap();
        drop(ids);
        // A pattern that differs in every word, so an offset or stride slip shows.
        let weights: Vec<f64> = (0..elems).map(|i| i as f64 * 0.25 - 7.0).collect();
        w.put("weightsOnEdge", NcData::Doubles(&weights)).unwrap();
        w.finish().unwrap();

        let file = File::open(&p).unwrap();
        let len = file.metadata().unwrap().len();
        let mut head = vec![0u8; 4096];
        read_exact_at(&file, &mut head, 0).unwrap();
        assert_eq!(&head[0..4], b"CDF\x05", "magic carries CDF-5");
        // Walk the CDF-5 header: numrecs, dim_list, gatt_list (absent), var_list.
        let mut at = 4;
        assert_eq!(read_be(&head, &mut at, 8), 0, "numrecs");
        assert_eq!(read_be(&head, &mut at, 4), NC_DIMENSION as u64);
        let ndims = read_be(&head, &mut at, 8);
        assert_eq!(ndims, 2);
        let mut dim_lens = Vec::new();
        for _ in 0..ndims {
            let nlen = read_be(&head, &mut at, 8) as usize;
            at += pad4(nlen as u64) as usize;
            dim_lens.push(read_be(&head, &mut at, 8));
        }
        assert_eq!(dim_lens, vec![n_edges as u64, max_edges2 as u64]);
        assert_eq!(read_be(&head, &mut at, 4), ABSENT_TAG as u64, "no global attributes");
        assert_eq!(read_be(&head, &mut at, 8), 0);
        assert_eq!(read_be(&head, &mut at, 4), NC_VARIABLE as u64);
        let nvars = read_be(&head, &mut at, 8);
        assert_eq!(nvars, 2);
        let mut found = Vec::new();
        for _ in 0..nvars {
            let nlen = read_be(&head, &mut at, 8) as usize;
            let name = String::from_utf8(head[at..at + nlen].to_vec()).unwrap();
            at += pad4(nlen as u64) as usize;
            let nd = read_be(&head, &mut at, 8);
            for _ in 0..nd {
                read_be(&head, &mut at, 8);
            }
            assert_eq!(read_be(&head, &mut at, 4), ABSENT_TAG as u64);
            assert_eq!(read_be(&head, &mut at, 8), 0);
            let _ty = read_be(&head, &mut at, 4);
            let vsize = read_be(&head, &mut at, 8);
            let begin = read_be(&head, &mut at, 8);
            found.push((name, vsize, begin));
        }
        let (ref name, vsize, begin) = found[1];
        assert_eq!(name, "weightsOnEdge");
        assert_eq!(vsize, want_vsize, "the 64-bit vsize carries the whole slab");
        assert_eq!(begin + vsize, len, "the slab ends the file");
        assert_eq!(found[0].1, (n_edges as u64 * 4 + 3) / 4 * 4);
        // Read the slab back at its begin and compare every word.
        let mut back = vec![0u8; want_vsize as usize];
        read_exact_at(&file, &mut back, begin).unwrap();
        for (i, chunk) in back.chunks_exact(8).enumerate() {
            let got = f64::from_be_bytes(chunk.try_into().unwrap());
            assert!(got.to_bits() == weights[i].to_bits(), "weightsOnEdge[{i}]: {got} != {}", weights[i]);
        }
        let mut first_id = [0u8; 4];
        read_exact_at(&file, &mut first_id, found[0].2).unwrap();
        assert_eq!(i32::from_be_bytes(first_id), 1);
        drop(file);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn a_classic_request_past_the_32_bit_vsize_field_also_widens_to_cdf5() {
        let p = tmp_path("cdf1-large.nc");
        let dims = vec![NcDim::fixed("n", 1 << 30)];
        let vars = vec![NcVarDef::new("v", NcType::Float, vec![0])];
        let w = NcClassicWriter::create(&p, NcFormat::Classic, dims, Vec::new(), vars, 0).unwrap();
        assert_eq!(w.format(), NcFormat::Data64);
        drop(w);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn a_schema_that_fits_cdf2_keeps_cdf2_byte_for_byte() {
        // The widening only acts past 4 GiB of vsize: a slab of exactly the
        // largest CDF-2 vsize stays CDF-2, and the netCDF-C golden is unchanged.
        let p = tmp_path("cdf2-edge.nc");
        let dims = vec![NcDim::fixed("n", (u32::MAX as usize) / 4)];
        let vars = vec![NcVarDef::new("v", NcType::Float, vec![0])];
        let w = NcClassicWriter::create(&p, NcFormat::Offset64, dims, Vec::new(), vars, 0).unwrap();
        assert_eq!(w.format(), NcFormat::Offset64);
        drop(w);
        let _ = std::fs::remove_file(&p);
        let p = tmp_path("cdf2-small.nc");
        write_golden(&p, NcFormat::Offset64);
        assert_bytes_eq(&std::fs::read(&p).unwrap(), GOLDEN_CDF2, "cdf2 after widening fix");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn a_file_past_the_32_bit_offset_field_names_a_wider_format() {
        let p = tmp_path("toofar.nc");
        let dims = vec![NcDim::fixed("n", 1 << 29)];
        let vars = vec![
            NcVarDef::new("a", NcType::Float, vec![0]),
            NcVarDef::new("b", NcType::Float, vec![0]),
        ];
        let err = NcClassicWriter::create(&p, NcFormat::Classic, dims, Vec::new(), vars, 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("write CDF-2 or CDF-5 instead"), "{err}");
    }

    #[test]
    fn double_and_short_variables_round_trip_their_bytes() {
        let p = tmp_path("widetypes.nc");
        let dims = vec![NcDim::fixed("n", 2)];
        let vars = vec![
            NcVarDef::new("d", NcType::Double, vec![0]),
            NcVarDef::new("s", NcType::Short, vec![0]),
        ];
        let mut w =
            NcClassicWriter::create(&p, NcFormat::Data64, dims, Vec::new(), vars, 0).unwrap();
        w.put("d", NcData::Doubles(&[1.5, -2.25])).unwrap();
        w.put("s", NcData::Shorts(&[7, -9])).unwrap();
        w.finish().unwrap();
        let bytes = std::fs::read(&p).unwrap();
        let n = bytes.len();
        assert_eq!(&bytes[n - 20..n - 12], &1.5f64.to_be_bytes());
        assert_eq!(&bytes[n - 12..n - 4], &(-2.25f64).to_be_bytes());
        assert_eq!(&bytes[n - 4..n - 2], &7i16.to_be_bytes());
        assert_eq!(&bytes[n - 2..], &(-9i16).to_be_bytes());
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn slabs_written_in_pieces_are_the_whole_slab_bytes() {
        // Values crossing many pieces, a zero run spanning whole pieces, and odd lengths whose
        // padding the writer must leave (or write) as zeros: every route gives the same file.
        let n = 1001usize;
        let floats: Vec<f32> =
            (0..n).map(|i| if (200..600).contains(&i) { 0.0 } else { i as f32 * 0.37 - 50.0 }).collect();
        let doubles: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let shorts: Vec<i16> = (0..n).map(|i| (i as i16).wrapping_mul(-7)).collect();
        let chars: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
        let data = [
            ("f", NcData::Floats(&floats)),
            ("d", NcData::Doubles(&doubles)),
            ("s", NcData::Shorts(&shorts)),
            ("c", NcData::Chars(&chars)),
        ];
        let create = |p: &std::path::Path| {
            NcClassicWriter::create(
                p,
                NcFormat::Data64,
                vec![NcDim::fixed("n", n)],
                Vec::new(),
                vec![
                    NcVarDef::new("f", NcType::Float, vec![0]),
                    NcVarDef::new("d", NcType::Double, vec![0]),
                    NcVarDef::new("s", NcType::Short, vec![0]),
                    NcVarDef::new("c", NcType::Char, vec![0]),
                ],
                0,
            )
            .unwrap()
        };
        let by_put = tmp_path("pieces-put.nc");
        let mut w = create(&by_put);
        for (name, d) in data {
            w.put(name, d).unwrap();
        }
        w.finish().unwrap();
        let by_parallel = tmp_path("pieces-par.nc");
        let mut w = create(&by_parallel);
        let keys: Vec<(&str, Option<u64>)> = data.iter().map(|(name, _)| (*name, None)).collect();
        w.put_parallel(&keys, |i| Ok(NcSlab::Borrowed(data[i].1))).unwrap();
        w.finish().unwrap();
        let reference = std::fs::read(&by_put).unwrap();
        assert_bytes_eq(&std::fs::read(&by_parallel).unwrap(), &reference, "put_parallel against put");
        // Each slab region is exactly encode_into's bytes, then zero padding.
        let w = create(&tmp_path("pieces-layout.nc"));
        for (i, (name, d)) in data.iter().enumerate() {
            let layout = &w.layouts[i];
            assert_eq!(layout.name, *name);
            let mut expected = Vec::new();
            d.encode_into(&mut expected);
            expected.resize(layout.slab_stride as usize, 0);
            let at = layout.begin as usize;
            assert_eq!(&reference[at..at + expected.len()], &expected[..], "{name} region");
        }
        // Tiny pieces (12 bytes: a value straddles no piece, many pieces are all zero), with and
        // without leaving zero pieces unwritten, over a file whose bytes start as garbage where the
        // non-sparse route must overwrite them.
        for skip_zero in [true, false] {
            let p = tmp_path("pieces-small.nc");
            let mut w = create(&p);
            if !skip_zero {
                let garbage = vec![0xA5u8; w.file_len() as usize - w.layouts[0].begin as usize];
                write_all_at(&w.file, &garbage, w.layouts[0].begin).unwrap();
            }
            for (i, (_, d)) in data.iter().enumerate() {
                let layout = w.layouts[i].clone();
                write_encoded_pieces(&w.file, &layout, d, layout.begin, skip_zero, 12, &std::sync::Mutex::new(())).unwrap();
                w.written[i][0] = true;
            }
            w.finish().unwrap();
            assert_bytes_eq(&std::fs::read(&p).unwrap(), &reference, "12-byte pieces");
            let _ = std::fs::remove_file(&p);
        }
        let _ = std::fs::remove_file(&by_put);
        let _ = std::fs::remove_file(&by_parallel);
    }
}
