//! `rw_rrfs_upp`: RRFS v2's GRIB2 field set (prslev / natlev / testbed
//! files) from WRF-shaped frames on the output grid (MPASSIT layout).
//!
//! usage: rw_rrfs_upp --out DIR [--dt SECONDS] [--bits N] [--post-device gpu|auto|cpu]
//!                    [--prefix NAME] [--bucket-seconds S] [--profile-json FILE]
//!                    [--file-name PATTERN] --frames F1 [F2 ...]
//!
//! `--profile-json` replaces the built-in RRFS field set with one read at run
//! time (same schema; NAM's awphys set is one); `--file-name` writes every
//! message of a frame, in profile order, to one file
//! (`nam.t{HH}z.awphys{FF}.tm00.grib2`).
//!
//! Frames are processed in the order given (bucket fields difference
//! consecutive frames); each frame uses every core and the GPU.  A manifest
//! (`rrfs-upp-manifest.json`) records every file, every field's status and
//! per-stage wall time.

/// `GPUWM_BRIDGE_SOURCE_REV=<40-hex commit>`, embedded so the release cut
/// can prove a staged binary matches the commit being released.
pub static GPUWM_BRIDGE_SOURCE_REV_STAMP: &str = concat!("GPUWM_BRIDGE_SOURCE_REV=", env!("GPUWM_BRIDGE_SOURCE_REV"));

#[cfg(any(windows, target_os = "linux"))]
fn main() {
    let _ = std::hint::black_box(GPUWM_BRIDGE_SOURCE_REV_STAMP);
    use rw_grib2export::rrfs_upp::{self, Carry, Options};
    let mut opts = Options {
        out: std::path::PathBuf::from("."),
        dt_seconds: None,
        bucket_seconds: 3600,
        bits: 16,
        post_device: "gpu".into(),
        prefix: "hexrrfs".into(),
        profile_json: None,
        file_name: None,
    };
    let mut print_profile = false;
    let mut frames: Vec<std::path::PathBuf> = Vec::new();
    let mut args = std::env::args().skip(1).peekable();
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| { eprintln!("{a} needs a value"); std::process::exit(2) });
        match a.as_str() {
            "--out" => opts.out = val().into(),
            "--dt" => opts.dt_seconds = Some(val().parse().expect("--dt seconds")),
            "--bits" => opts.bits = val().parse().expect("--bits"),
            "--post-device" => opts.post_device = val(),
            "--prefix" => opts.prefix = val(),
            "--bucket-seconds" => opts.bucket_seconds = val().parse().expect("--bucket-seconds"),
            "--profile-json" => opts.profile_json = Some(val().into()),
            "--file-name" => opts.file_name = Some(val()),
            "--frames" => {
                while let Some(n) = args.peek() {
                    if n.starts_with("--") { break; }
                    frames.push(args.next().unwrap().into());
                }
            }
            "--profile" => print_profile = true,
            // the profile features this build reads (woof-nam checks before a nest product run): two-field U/V
            // messages (pair_next), the output-grid mask (mask_carrier), conformal ABSV and the NAM nest arms
            "--capabilities" => {
                println!("pair_next mask_carrier absv_conformal nam_hiresf_1 nam_inventory_1");
                return;
            }
            other => { eprintln!("unknown flag {other}"); std::process::exit(2) }
        }
    }
    let prof = match rrfs_upp::load_profile(opts.profile_json.as_deref()) {
        Ok(p) => p,
        Err(e) => { eprintln!("{e}"); std::process::exit(2) }
    };
    if print_profile {
        // Print the field set and exit.
        for f in &prof.fields {
            println!("{}\t{}\t{}.{}.{}\t{}\t{:?}", f.datset, f.shortname, f.discipline, f.category, f.number, f.level_type, f.levels);
        }
        return;
    }
    if frames.is_empty() {
        eprintln!("--frames is required");
        std::process::exit(2);
    }
    let gpu = match rw_grib2export::rrfs_gpu::RrfsGpu::open(0) {
        Ok(g) => g,
        Err(e) => { eprintln!("the RRFS extras need a CUDA device: {e}"); std::process::exit(3) }
    };
    let choice = match opts.post_device.as_str() { "cpu" => rw_post::PostDevice::Cpu, "auto" => rw_post::PostDevice::Auto, _ => rw_post::PostDevice::Gpu };
    let mut devices = rw_grib2export::export::Devices::new(choice);
    let mut carry = Carry::default();
    let mut records = Vec::new();
    let t0 = std::time::Instant::now();
    for f in &frames {
        match rrfs_upp::export_frame(f, &opts, &mut devices, Some(&gpu), &mut carry) {
            Ok(r) => {
                println!("{}", serde_json::json!({"event": "frame", "source": f.display().to_string(), "seconds": r["seconds"], "files": r["files"]}));
                records.push(r);
            }
            Err(e) => { eprintln!("{}: {e}", f.display()); std::process::exit(1) }
        }
    }
    let manifest = serde_json::json!({"profile": prof.name, "frames": records, "seconds": t0.elapsed().as_secs_f64()});
    std::fs::write(opts.out.join("rrfs-upp-manifest.json"), serde_json::to_string_pretty(&manifest).unwrap()).expect("write manifest");
}

#[cfg(not(any(windows, target_os = "linux")))]
fn main() {
    let _ = std::hint::black_box(GPUWM_BRIDGE_SOURCE_REV_STAMP);
}
