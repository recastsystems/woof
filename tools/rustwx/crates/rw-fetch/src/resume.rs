//! A pinned static object fetched over many ranged streams that survives a
//! stopped process.
//!
//! The breakage this replaces: `asset` streamed a pinned object through a
//! private `.part-<pid>-<stamp>` file and deleted it on any failure, so a
//! 2.28 GB land-cover file cut off at 1.9 GB started again from byte 0, and
//! a second machine had to carry the file by hand (3 Dec 2026).
//!
//! The object is cut into fixed chunks.  Each chunk is fetched with one
//! range GET and written at its own offset in `<output>.rwpart`; the chunks
//! already on disk are listed in `<output>.rwpart.json` beside the pin they
//! belong to.  A later call with the same pin (from any source URL, because
//! every source must serve the same bytes) fetches only the missing chunks.
//! Nothing is published until the whole file hashes to the pin: a chunk a
//! bad source served wrong is caught there, and then the partial is dropped.
//!
//! One writer per partial: the partial file is locked for the whole call
//! (`File::try_lock`), so two callers never interleave their bytes (the
//! two-writer corruption seen on the same file on 3 Dec 2026).  A second
//! caller waits for the first and takes its file; the first may live in a
//! process with another temporary folder, where the Python lock does not
//! reach (two first starts of one install, 23 Dec 2026: the second stopped).
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use wx_core::download::DownloadClient;

use crate::net::TransferFault;
use crate::stream::Receipt;

/// Bytes per range request.  Small enough that a stopped process loses at
/// most one chunk per stream, large enough that a 2 GB object is about 70
/// requests.
pub const CHUNK_BYTES: u64 = 32 * 1024 * 1024;

pub fn partial_path(path: &Path) -> PathBuf {
    path.with_file_name(format!("{}.rwpart", path.file_name().unwrap().to_string_lossy()))
}

pub fn state_path(path: &Path) -> PathBuf {
    path.with_file_name(format!("{}.rwpart.json", path.file_name().unwrap().to_string_lossy()))
}

#[derive(serde::Serialize, serde::Deserialize, PartialEq, Debug)]
struct State {
    bytes: u64,
    sha256: String,
    chunk_bytes: u64,
    done: BTreeSet<u64>,
}

fn read_state(path: &Path, bytes: u64, sha256: &str, partial_len: u64) -> BTreeSet<u64> {
    let Ok(text) = fs::read_to_string(state_path(path)) else { return BTreeSet::new() };
    let Ok(state) = serde_json::from_str::<State>(&text) else { return BTreeSet::new() };
    // Chunks recorded under another pin, another chunk size, or for a
    // partial that is not the object's length are not these bytes.
    if state.bytes != bytes || state.sha256 != sha256 || state.chunk_bytes != CHUNK_BYTES
        || partial_len != bytes {
        return BTreeSet::new();
    }
    state.done
}

fn write_state(path: &Path, bytes: u64, sha256: &str, done: &BTreeSet<u64>) -> Result<(), String> {
    let state = State { bytes, sha256: sha256.to_owned(), chunk_bytes: CHUNK_BYTES, done: done.clone() };
    let target = state_path(path);
    let staging = target.with_extension("json.tmp");
    let text = serde_json::to_string(&state).map_err(|e| e.to_string())?;
    let mut file = File::create(&staging).map_err(|e| format!("{}: {e}", staging.display()))?;
    file.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    fs::rename(&staging, &target).map_err(|e| format!("{}: {e}", target.display()))
}

#[cfg(unix)]
fn write_at(file: &File, bytes: &[u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(bytes, offset)
}

#[cfg(windows)]
fn write_at(file: &File, mut bytes: &[u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !bytes.is_empty() {
        let n = file.seek_write(bytes, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::WriteZero, "short positioned write"));
        }
        bytes = &bytes[n..];
        offset += n as u64;
    }
    Ok(())
}

fn hash_file(file: &mut File) -> Result<String, String> {
    use std::io::Seek;
    file.seek(std::io::SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if n == 0 { break; }
        digest.update(&buffer[..n]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

/// How long a holder may move nothing before the caller behind it gives up: a process stopped by
/// hand keeps its lock for ever.  `GPUWM_FETCH_LOCK_TIMEOUT_S`, as in the Python lock.
fn idle_budget() -> Duration {
    let named = std::env::var("GPUWM_FETCH_LOCK_TIMEOUT_S").ok().and_then(|v| v.parse::<f64>().ok());
    Duration::from_secs_f64(named.filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(1800.0))
}

/// The partial of `path`, locked by this call; or None when the caller waited for published `path`.
fn own_partial(path: &Path, idle: Duration) -> Result<Option<File>, TransferFault> {
    let partial = partial_path(path);
    let refused = |what: &str, e: std::io::Error| TransferFault::Refused(format!("could not {what} {}: {e}", partial.display()));
    let mark = || [&partial, &state_path(path)].map(|p| fs::metadata(p).ok().map(|m| (m.len(), m.modified().ok())));
    let (mut last, mut since, mut waited) = (mark(), Instant::now(), false);
    loop {
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&partial)
            .map_err(|e| refused("open", e))?;
        match file.try_lock() {
            Ok(()) if path.exists() => {                    // the holder published it just before it let go
                drop(file);
                let _ = fs::remove_file(&partial);
                return Ok(None);
            }
            // The holder unlinks its partial before it lets go: a lock on that lost file guards nothing.
            Ok(()) if !names(&partial, &file) => continue,
            Ok(()) => return Ok(Some(file)),
            Err(fs::TryLockError::Error(e)) => return Err(refused("lock", e)),
            Err(fs::TryLockError::WouldBlock) => {}
        }
        drop(file);
        let now = mark();
        if now != last { (last, since) = (now, Instant::now()); }
        if since.elapsed() >= idle {
            return Err(TransferFault::Refused(format!(
                "another fetch holds {} and has written nothing for {} s; let it finish or stop it, then ask again",
                partial.display(), idle.as_secs())));
        }
        if !waited { eprintln!("another fetch is writing {}; waiting for it", partial.display()); waited = true; }
        std::thread::sleep(Duration::from_millis(200).min(idle));
    }
}

#[cfg(unix)]
fn names(path: &Path, file: &File) -> bool {
    use std::os::unix::fs::MetadataExt;
    matches!((fs::metadata(path), file.metadata()), (Ok(a), Ok(b)) if a.ino() == b.ino() && a.dev() == b.dev())
}
#[cfg(not(unix))]
fn names(path: &Path, _file: &File) -> bool { path.exists() }

/// What one call did: the receipt when the object was published, and how
/// many bytes this call moved versus found already on disk.
pub struct Outcome {
    pub receipt: Receipt,
    pub resumed_bytes: u64,
    pub fetched_bytes: u64,
    pub streams: usize,
}

/// Fetch `url` into `path`, held to `bytes` and `sha256`, resuming the
/// chunks an earlier call left in `<path>.rwpart`.
pub fn fetch(client: &DownloadClient, url: &str, path: &Path, bytes: u64, sha256: &str,
    on_chunk: &(dyn Fn(u64) + Sync)) -> Result<Outcome, TransferFault> {
    fetch_part(client, url, path, None, bytes, sha256, on_chunk)
}

/// [`fetch`], or with `offset` only the `bytes` that start there in a longer
/// object; the pin is then those bytes' own.
pub fn fetch_part(client: &DownloadClient, url: &str, path: &Path, offset: Option<u64>,
    bytes: u64, sha256: &str, on_chunk: &(dyn Fn(u64) + Sync)) -> Result<Outcome, TransferFault> {
    if path.exists() {
        return Err(TransferFault::Refused(format!("refusing to replace an existing file: {}", path.display())));
    }
    let length = client.object_length(url)?.ok_or_else(|| TransferFault::Refused(format!(
        "{url}: object length is unavailable; the size pin cannot exclude appended or truncated static bytes")))?;
    let base = offset.unwrap_or(0);
    if offset.is_some() && base.checked_add(bytes).is_none_or(|end| end > length) {
        return Err(TransferFault::Refused(format!(
            "{url}: pin refused: object has {length} bytes, and the {bytes} asked for start at {base}")));
    }
    if offset.is_none() && length != bytes {
        return Err(TransferFault::Refused(format!(
            "{url}: pin refused: object has {length} bytes, expected {bytes}; appended or truncated static bytes must not be published")));
    }
    let partial = partial_path(path);
    let Some(mut file) = own_partial(path, idle_budget())? else {
        let (held, digest) = crate::assets::hash(path).map_err(TransferFault::Refused)?;
        if held != bytes || digest != sha256 {
            return Err(TransferFault::Refused(format!(
                "refusing to replace an existing file: {} ({held} bytes SHA-256 {digest}, expected {bytes} bytes SHA-256 {sha256})",
                path.display())));
        }
        let publication = crate::stream::publication(path).map_err(TransferFault::Refused)?;
        return Ok(Outcome {
            receipt: Receipt { bytes, sha256: digest, grib2_messages: 0, last_byte_unix: crate::stream::unix_now(), publication },
            resumed_bytes: bytes, fetched_bytes: 0, streams: 1,
        });
    };
    let partial_len = file.metadata().map_err(|e| TransferFault::Refused(e.to_string()))?.len();
    let done = read_state(path, bytes, sha256, partial_len);
    if done.is_empty() {
        file.set_len(0).and_then(|_| file.set_len(bytes))
            .map_err(|e| TransferFault::Refused(format!("could not size {}: {e}", partial.display())))?;
    }
    let chunks = bytes.div_ceil(CHUNK_BYTES);
    let span = |index: u64| (index * CHUNK_BYTES, ((index + 1) * CHUNK_BYTES).min(bytes) - 1);
    let resumed_bytes: u64 = done.iter().map(|&i| { let (s, e) = span(i); e - s + 1 }).sum();
    let pending: Vec<u64> = (0..chunks).filter(|i| !done.contains(i)).collect();
    let width = client.streams_for(url).max(1).min(pending.len().max(1));
    let done = Mutex::new(done);
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let first_error: Mutex<Option<TransferFault>> = Mutex::new(None);
    let fetched = std::sync::atomic::AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..width {
            scope.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let slot = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&index) = pending.get(slot) else { break };
                    let (start, end) = span(index);
                    let result = client.get_ranges(url, &[(base + start, base + end)]).map_err(TransferFault::from)
                        .and_then(|body| if body.len() as u64 != end - start + 1 {
                            Err(TransferFault::Refused(format!(
                                "{url}: range {start}-{end} answered {} bytes", body.len())))
                        } else { Ok(body) })
                        .and_then(|body| write_at(&file, &body, start).map(|_| body.len())
                            .map_err(|e| TransferFault::Refused(format!("could not write {}: {e}", partial.display()))));
                    match result {
                        Ok(n) => {
                            fetched.fetch_add(n as u64, Ordering::Relaxed);
                            on_chunk(n as u64);
                            let mut held = done.lock().unwrap();
                            held.insert(index);
                            // The chunk is recorded only after its bytes are
                            // written; a crash between the two refetches it.
                            if let Err(e) = file.sync_data().map_err(|e| e.to_string())
                                .and_then(|_| write_state(path, bytes, sha256, &held)) {
                                stop.store(true, Ordering::Relaxed);
                                first_error.lock().unwrap().get_or_insert(TransferFault::Refused(e));
                            }
                        }
                        Err(error) => {
                            stop.store(true, Ordering::Relaxed);
                            first_error.lock().unwrap().get_or_insert(error);
                        }
                    }
                }
            });
        }
    });
    if let Some(error) = first_error.into_inner().unwrap() {
        // The chunks already written stay for the next call.
        return Err(error);
    }
    file.sync_all().map_err(|e| TransferFault::Refused(e.to_string()))?;
    let digest = hash_file(&mut file).map_err(TransferFault::Refused)?;
    if digest != sha256 {
        drop(file);
        let _ = fs::remove_file(&partial);
        let _ = fs::remove_file(state_path(path));
        return Err(TransferFault::Refused(format!(
            "{url}: pinned object refused: received {bytes} bytes SHA-256 {digest}, expected SHA-256 {sha256}; the partial was dropped")));
    }
    // Atomic no-replace publication, as the streamed route does.
    fs::hard_link(&partial, path).map_err(|e| TransferFault::Refused(format!(
        "could not publish {} without replacing existing bytes: {e}", path.display())))?;
    let _ = fs::remove_file(state_path(path));
    let _ = fs::remove_file(&partial);
    drop(file);
    let publication = crate::stream::publication(path).map_err(TransferFault::Refused)?;
    Ok(Outcome {
        receipt: Receipt { bytes, sha256: digest, grib2_messages: 0,
            last_byte_unix: crate::stream::unix_now(), publication },
        resumed_bytes,
        fetched_bytes: fetched.into_inner(),
        streams: width,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::Arc;

    /// A local origin that answers HEAD and single-range GETs for `body`,
    /// and refuses every request whose range starts at or after `fail_from`
    /// while `failing` is set.
    fn origin(body: Arc<Vec<u8>>, fail_from: u64, failing: Arc<AtomicBool>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let body = body.clone();
                let failing = failing.clone();
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    loop {
                        let mut request = String::new();
                        if reader.read_line(&mut request).unwrap_or(0) == 0 { return; }
                        let mut range = None;
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).unwrap_or(0) == 0 { return; }
                            let line = line.trim_end();
                            if line.is_empty() { break; }
                            if let Some(value) = line.strip_prefix("Range: bytes=").or_else(|| line.strip_prefix("range: bytes=")) {
                                let (a, b) = value.split_once('-').unwrap();
                                let a: u64 = a.parse().unwrap();
                                let b: u64 = if b.is_empty() { body.len() as u64 - 1 } else { b.parse().unwrap() };
                                range = Some((a, b.min(body.len() as u64 - 1)));
                            }
                        }
                        let head = request.starts_with("HEAD");
                        let total = body.len() as u64;
                        let reply = match range {
                            Some((a, _)) if failing.load(Ordering::Relaxed) && a >= fail_from => {
                                b"HTTP/1.1 403 Forbidden\r\ncontent-length: 0\r\n\r\n".to_vec()
                            }
                            Some((a, b)) => {
                                let mut r = format!("HTTP/1.1 206 Partial Content\r\naccept-ranges: bytes\r\ncontent-range: bytes {a}-{b}/{total}\r\ncontent-length: {}\r\n\r\n", b - a + 1).into_bytes();
                                if !head { r.extend_from_slice(&body[a as usize..=b as usize]); }
                                r
                            }
                            None => {
                                let mut r = format!("HTTP/1.1 200 OK\r\naccept-ranges: bytes\r\ncontent-length: {total}\r\n\r\n").into_bytes();
                                if !head { r.extend_from_slice(&body); }
                                r
                            }
                        };
                        if stream.write_all(&reply).is_err() { return; }
                    }
                });
            }
        });
        format!("http://{address}/object.bin")
    }

    fn body(len: usize) -> Arc<Vec<u8>> {
        Arc::new((0..len).map(|i| (i * 7 + i / 251) as u8).collect())
    }

    fn sha(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    #[test]
    fn a_stopped_fetch_resumes_only_the_missing_chunks() {
        let data = body((CHUNK_BYTES * 3 + 12345) as usize);
        let failing = Arc::new(AtomicBool::new(true));
        let url = origin(data.clone(), CHUNK_BYTES * 2, failing.clone());
        let dir = std::env::temp_dir().join(format!("rw-resume-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let out = dir.join("object.bin");
        let fetcher = crate::net::Fetcher::for_test();
        let pin = sha(&data);
        let first = fetch(fetcher.client(), &url, &out, data.len() as u64, &pin, &|_| {});
        assert!(first.is_err(), "the origin refused the last chunks");
        assert!(!out.exists(), "nothing is published before the pin holds");
        assert!(partial_path(&out).exists() && state_path(&out).exists(), "the written chunks are kept");
        failing.store(false, Ordering::Relaxed);
        let second = fetch(fetcher.client(), &url, &out, data.len() as u64, &pin, &|_| {})
            .unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(second.resumed_bytes, CHUNK_BYTES * 2, "the first two chunks came from disk");
        assert_eq!(second.fetched_bytes, CHUNK_BYTES + 12345);
        assert_eq!(fs::read(&out).unwrap(), *data);
        assert!(!partial_path(&out).exists() && !state_path(&out).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn part_of_a_longer_object_is_fetched_under_its_own_pin() {
        let dir = std::env::temp_dir().join(format!("rw-part-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let whole = body(3 * CHUNK_BYTES as usize + 77);
        let url = origin(whole.clone(), u64::MAX, Arc::new(AtomicBool::new(false)));
        let fetcher = crate::net::Fetcher::for_test();
        let (offset, bytes) = (1234u64, 2 * CHUNK_BYTES + 5);
        let want = &whole[offset as usize..(offset + bytes) as usize];
        let path = dir.join("part.bin");
        fetch_part(fetcher.client(), &url, &path, Some(offset), bytes, &sha(want), &|_| {})
            .unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(fs::read(&path).unwrap(), want);
        let beyond = dir.join("beyond.bin");
        assert!(fetch_part(fetcher.client(), &url, &beyond, Some(offset), whole.len() as u64,
                           &sha(want), &|_| {}).is_err());
        assert!(!beyond.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wrong_bytes_are_never_published_and_the_partial_is_dropped() {
        let data = body(1000);
        let url = origin(data.clone(), u64::MAX, Arc::new(AtomicBool::new(false)));
        let dir = std::env::temp_dir().join(format!("rw-resume-bad-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let out = dir.join("object.bin");
        let fetcher = crate::net::Fetcher::for_test();
        let wrong = "0".repeat(64);
        let error = fetch(fetcher.client(), &url, &out, 1000, &wrong, &|_| {}).err().unwrap();
        assert!(matches!(error, TransferFault::Refused(ref t) if t.contains("pinned object refused")), "{error:?}");
        assert!(!out.exists() && !partial_path(&out).exists() && !state_path(&out).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn two_first_fetches_of_one_object_both_end_with_it() {
        // 23 Dec 2026: two processes with their own temporary folders (so their own Python lock)
        // prepared one install; the second stopped with "another fetch is writing".
        let data = body(3 * CHUNK_BYTES as usize + 5);
        let url = origin(data.clone(), u64::MAX, Arc::new(AtomicBool::new(false)));
        let dir = std::env::temp_dir().join(format!("rw-resume-two-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (out, pin) = (dir.join("object.bin"), sha(&data));
        let started = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            let calls: Vec<_> = (0..4).map(|_| scope.spawn(|| {
                let fetcher = crate::net::Fetcher::for_test();
                started.wait();
                fetch(fetcher.client(), &url, &out, data.len() as u64, &pin, &|_| {}).map(|o| o.fetched_bytes)
            })).collect();
            let moved: Vec<_> = calls.into_iter().map(|c| c.join().unwrap()).collect();
            // A call that comes when all is done meets the old rule: it replaces nothing.
            let ok: Vec<u64> = moved.iter().filter_map(|r| r.as_ref().ok().copied()).collect();
            assert_eq!(ok.iter().sum::<u64>(), data.len() as u64, "{ok:?}");
            assert!(moved.iter().all(|r| match r { Ok(_) => true,
                Err(TransferFault::Refused(t)) => t.contains("refusing to replace"), _ => false }));
            assert!(ok.len() >= 2, "{ok:?}");
        });
        assert_eq!(fs::read(&out).unwrap(), *data);
        assert!(!partial_path(&out).exists() && !state_path(&out).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_holder_that_writes_nothing_is_not_waited_for_without_end() {
        let data = body(1000);
        let url = origin(data.clone(), u64::MAX, Arc::new(AtomicBool::new(false)));
        let dir = std::env::temp_dir().join(format!("rw-resume-lock-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let out = dir.join("object.bin");
        let holder = OpenOptions::new().read(true).write(true).create(true).truncate(false)
            .open(partial_path(&out)).unwrap();
        holder.lock().unwrap();
        let error = own_partial(&out, Duration::from_millis(300)).err().unwrap();
        assert!(matches!(error, TransferFault::Refused(ref t) if t.contains("has written nothing")), "{error:?}");
        drop(holder);
        let fetcher = crate::net::Fetcher::for_test();
        fetch(fetcher.client(), &url, &out, 1000, &sha(&data), &|_| {}).unwrap_or_else(|e| panic!("{e:?}"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_size_that_differs_from_the_pin_is_refused_before_any_byte_moves() {
        let data = body(1000);
        let url = origin(data.clone(), u64::MAX, Arc::new(AtomicBool::new(false)));
        let dir = std::env::temp_dir().join(format!("rw-resume-size-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let out = dir.join("object.bin");
        let fetcher = crate::net::Fetcher::for_test();
        let error = fetch(fetcher.client(), &url, &out, 999, &sha(&data), &|_| {}).err().unwrap();
        assert!(matches!(error, TransferFault::Refused(ref t) if t.contains("expected 999")), "{error:?}");
        assert!(!partial_path(&out).exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
