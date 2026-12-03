// SPDX-License-Identifier: Apache-2.0
// cuda-ad-gen: writes the tangent-linear and adjoint versions of a CUDA kernel
// source, for gpuwm.ad. A developer and CI tool; it never ships in a wheel.
mod codegen;
mod compiled_rev;
mod json;
mod lexer;
mod parser;
mod refuse;

use codegen::{generate_metadata_json, generate_source_with_options, AdMode, Provenance};
use parser::{parse_cuda, TopItem};
use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::Path;
use std::process;

fn usage() {
    eprintln!(
        "cuda-ad-gen -- tangent-linear and adjoint CUDA from a kernel source (Apache-2.0)\n\
         \n\
         USAGE:\n\
           cuda-ad-gen --input <kernel.cu> [--kernel <name> ... | --all] [--spec <arg_spec.json>]\n\
                       --out-dir <dir> [--scalar-type auto|real|float|double] [--stem <name>]\n\
                       [--source-label <relative/path.cu>] [--source-sha256 <hex>] [--notice <text>]\n\
                       [--strip-comments]\n\
         \n\
         OUTPUTS:\n\
           <out-dir>/<stem>_tl.cu        tangent-linear CUDA (ad::Dual<AD_REAL>)\n\
           <out-dir>/<stem>_ad.cu        reverse-mode CUDA (ad::RevVar<AD_REAL> on a per-thread tape)\n\
           <out-dir>/<stem>_ad_meta.json kernel signatures and argument roles\n\
         \n\
         REFUSALS (exit 3, nothing written): casts of active values to another floating\n\
         type, fast-math intrinsics, warp shuffles and votes, atomics, frexp/ldexp/fmod and\n\
         relatives, active __shared__ arrays.\n"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut input: Option<String> = None;
    let mut kernels: HashSet<String> = HashSet::new();
    let mut all = false;
    let mut spec_path: Option<String> = None;
    let mut out_dir: Option<String> = None;
    let mut scalar_type: Option<String> = None;
    let mut stem_override: Option<String> = None;
    let mut source_label_override: Option<String> = None;
    let mut source_sha256: Option<String> = None;
    let mut notice: Option<String> = None;
    let mut strip_comments = false;
    let mut allow_widening = false;
    let mut compiled_rev_rrtmgp = false;
    let mut out_file: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                usage();
                process::exit(0);
            }
            "--input" | "-i" => {
                i += 1;
                input = args.get(i).cloned();
            }
            "--kernel" | "-k" => {
                i += 1;
                if let Some(k) = args.get(i) {
                    kernels.insert(k.clone());
                }
            }
            "--all" => {
                all = true;
            }
            "--spec" => {
                i += 1;
                spec_path = args.get(i).cloned();
            }
            "--out-dir" | "-o" => {
                i += 1;
                out_dir = args.get(i).cloned();
            }
            "--scalar-type" => {
                i += 1;
                scalar_type = args.get(i).cloned();
            }
            "--stem" => {
                i += 1;
                stem_override = args.get(i).cloned();
            }
            "--source-label" => {
                i += 1;
                source_label_override = args.get(i).cloned();
            }
            "--source-sha256" => {
                i += 1;
                source_sha256 = args.get(i).cloned();
            }
            "--notice" => {
                i += 1;
                notice = args.get(i).cloned();
            }
            "--strip-comments" => {
                // The forward source's comments are not copied; the banner still
                // names the source, its sha256 and its notice.
                strip_comments = true;
            }
            "--allow-widening" => {
                allow_widening = true;
            }
            "--compiled-rev-rrtmgp" => {
                compiled_rev_rrtmgp = true;
            }
            "--out" => {
                i += 1;
                out_file = args.get(i).cloned();
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                usage();
                process::exit(2);
            }
        }
        i += 1;
    }

    let input_path = match input {
        Some(p) => p,
        None => {
            eprintln!("Error: --input is required");
            usage();
            process::exit(2);
        }
    };
    let out_dir = out_dir.unwrap_or_else(|| ".".to_string());

    if let Some(label) = &source_label_override {
        if label.starts_with('/') || label.contains(':') || label.contains('\\') {
            eprintln!("Error: --source-label must be a relative path with forward slashes, got '{}'", label);
            process::exit(2);
        }
    }
    if let Some(h) = &source_sha256 {
        if h.len() != 64 || !h.chars().all(|c| c.is_ascii_hexdigit()) {
            eprintln!("Error: --source-sha256 must be 64 hexadecimal digits");
            process::exit(2);
        }
    }

    let src = fs::read_to_string(&input_path).unwrap_or_else(|e| {
        eprintln!("Failed to read '{}': {}", input_path, e);
        process::exit(1);
    });

    if compiled_rev_rrtmgp {
        let default_label = Path::new(&input_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("gfs_rrtmgp.cu")
            .to_string();
        let source_label = source_label_override.unwrap_or(default_label);
        let generated = compiled_rev::generate_rrtmgp_solvers_rev(&src, &source_label, source_sha256.as_deref())
            .unwrap_or_else(|e| {
                eprintln!("cuda-ad-gen (--compiled-rev-rrtmgp) failed: {}", e);
                process::exit(1);
            });
        let target = match out_file {
            Some(f) => std::path::PathBuf::from(f),
            None => Path::new(&out_dir).join("gfs_rad_rev_solvers_gen.cuh"),
        };
        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).expect("create parent dir");
            }
        }
        fs::write(&target, &generated).expect("write compiled-rev output");
        println!("[cuda-ad-gen] compiled-rev-rrtmgp {} -> {}", source_label, target.display());
        return;
    }

    let spec_val = if let Some(sp) = &spec_path {
        let s = fs::read_to_string(sp).unwrap_or_else(|e| {
            eprintln!("Failed to read spec '{}': {}", sp, e);
            process::exit(1);
        });
        match json::parse_json(&s) {
            Ok(v) => Some(v),
            Err(e) => {
                eprintln!("Failed to parse spec '{}': {}", sp, e);
                process::exit(1);
            }
        }
    } else {
        None
    };

    let mut toks = lexer::tokenize(&src);
    if strip_comments {
        // Each comment becomes whitespace (its line breaks kept), so no two
        // tokens join and refusal line numbers still match the forward file.
        for t in toks.iter_mut() {
            if t.kind == lexer::TokKind::Comment {
                let breaks = t.text.matches('\n').count();
                t.text = if breaks > 0 { "\n".repeat(breaks) } else { " ".to_string() };
                t.kind = lexer::TokKind::Whitespace;
            }
        }
    }
    let unit = parse_cuda(&toks, scalar_type.as_deref(), spec_val.as_ref()).unwrap_or_else(|e| {
        eprintln!("Parse error in '{}': {}", input_path, e);
        process::exit(1);
    });

    let found_kernels: Vec<String> = unit
        .items
        .iter()
        .filter_map(|it| match it {
            TopItem::GlobalKernel { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();

    if found_kernels.is_empty() {
        eprintln!("Error: no __global__ kernels found in '{}'", input_path);
        process::exit(1);
    }

    let selected = if all || kernels.is_empty() {
        None
    } else {
        for k in &kernels {
            if !found_kernels.contains(k) {
                eprintln!(
                    "Error: kernel '{}' not found in '{}' (found: {:?})",
                    k, input_path, found_kernels
                );
                process::exit(1);
            }
        }
        Some(kernels)
    };

    let default_stem = Path::new(&input_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("kernel")
        .to_string();
    let stem = stem_override.unwrap_or(default_stem);
    let default_label = Path::new(&input_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("kernel.cu")
        .to_string();
    let source_label = source_label_override.unwrap_or(default_label);

    // Every helper and kernel body is rewritten, so the whole unit is scanned.
    let refusals = refuse::scan_unit_with_options_selected(&toks, &unit, selected.as_ref(), allow_widening);
    if !refusals.is_empty() {
        for r in &refusals {
            eprintln!("cuda-ad-gen: refused {}:{}: {}", source_label, r.line, r.what);
        }
        eprintln!(
            "cuda-ad-gen: {} construct(s) cannot be differentiated by operator overloading; nothing written",
            refusals.len()
        );
        process::exit(3);
    }

    fs::create_dir_all(&out_dir).unwrap_or_else(|e| {
        eprintln!("Failed to create out-dir '{}': {}", out_dir, e);
        process::exit(1);
    });

    let prov = Provenance {
        label: &source_label,
        sha256: source_sha256.as_deref(),
        notice: notice.as_deref(),
    };
    let tl_src = generate_source_with_options(&prov, &stem, &toks, &unit, selected.as_ref(), AdMode::TangentLinear, allow_widening);
    let ad_src = generate_source_with_options(&prov, &stem, &toks, &unit, selected.as_ref(), AdMode::Reverse, allow_widening);
    let meta_json = generate_metadata_json(&prov, &unit, selected.as_ref());

    let tl_path = Path::new(&out_dir).join(format!("{}_tl.cu", stem));
    let ad_path = Path::new(&out_dir).join(format!("{}_ad.cu", stem));
    let meta_path = Path::new(&out_dir).join(format!("{}_ad_meta.json", stem));

    fs::write(&tl_path, &tl_src).expect("write _tl.cu");
    fs::write(&ad_path, &ad_src).expect("write _ad.cu");
    fs::write(&meta_path, &meta_json).expect("write _ad_meta.json");

    println!(
        "[cuda-ad-gen] {} (scalar={}) -> kernels={:?}\n  TL:   {}\n  AD:   {}\n  META: {}",
        source_label,
        unit.scalar_type,
        found_kernels,
        tl_path.display(),
        ad_path.display(),
        meta_path.display()
    );
}
