//! A processor-only `rw_rrfs_upp` export: every record of the profile that does not read the RRFS extras
//! kernels, written with the same identities and packing as the writer's, on a machine with no CUDA device (the
//! WOOF post runs on the CPU). Records that read the extras are left out and named in the manifest.
//!
//! usage: cargo run --release --example frame_cpu -- --out DIR --profile-json FILE [--file-name PATTERN]
//!                                                   [--dt SECONDS] [--bits N] --frames F1 [F2 ...]

#[cfg(any(windows, target_os = "linux"))]
fn main() {
    use rw_grib2export::rrfs_upp::{self, Carry, Options};
    let mut opts = Options {
        out: std::path::PathBuf::from("."),
        dt_seconds: None,
        bucket_seconds: 3600,
        bits: 16,
        post_device: "cpu".into(),
        prefix: "hexrrfs".into(),
        profile_json: None,
        file_name: None,
    };
    let mut frames: Vec<std::path::PathBuf> = Vec::new();
    let mut args = std::env::args().skip(1).peekable();
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| { eprintln!("{a} needs a value"); std::process::exit(2) });
        match a.as_str() {
            "--out" => opts.out = val().into(),
            "--dt" => opts.dt_seconds = Some(val().parse().expect("--dt seconds")),
            "--bits" => opts.bits = val().parse().expect("--bits"),
            "--profile-json" => opts.profile_json = Some(val().into()),
            "--file-name" => opts.file_name = Some(val()),
            "--frames" => {
                while let Some(n) = args.peek() {
                    if n.starts_with("--") { break; }
                    frames.push(args.next().unwrap().into());
                }
            }
            other => { eprintln!("unknown flag {other}"); std::process::exit(2) }
        }
    }
    if frames.is_empty() {
        eprintln!("--frames is required");
        std::process::exit(2);
    }
    let mut devices = rw_grib2export::export::Devices::new(rw_post::PostDevice::Cpu);
    let mut carry = Carry::default();
    let mut records = Vec::new();
    for f in &frames {
        match rrfs_upp::export_frame(f, &opts, &mut devices, None, &mut carry) {
            Ok(r) => {
                println!("{}", serde_json::json!({"event": "frame", "source": f.display().to_string(), "seconds": r["seconds"], "files": r["files"]}));
                records.push(r);
            }
            Err(e) => { eprintln!("{}: {e}", f.display()); std::process::exit(1) }
        }
    }
    let manifest = serde_json::json!({"frames": records});
    std::fs::write(opts.out.join("rrfs-upp-manifest.json"), serde_json::to_string_pretty(&manifest).unwrap()).expect("write manifest");
}

#[cfg(not(any(windows, target_os = "linux")))]
fn main() {}
