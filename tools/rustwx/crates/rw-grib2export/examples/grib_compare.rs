//! Record-by-record comparison of two GRIB2 files, decoded by ecCodes.
//!
//! `cargo run --example grib_compare -- REFERENCE OURS [--out report.tsv] [--summary summary.json]
//! [--headers-only] [--fail-on-diff]`
//!
//! Both files are decoded by the ecCodes command-line tools (`grib_get`, `grib_get_data`;
//! ecCodes is Apache-2.0 and independent of the wx-core packer the writer uses). Set
//! `GRIB_GET` / `GRIB_GET_DATA` to use other copies of the tools.
//!
//! * Records are paired by identity (discipline, category, number, product template, both
//!   fixed surfaces with their values, statistical process and window length; the n-th
//!   occurrence of an identity pairs with the n-th), in the reference file's order. Records
//!   found in one file only are listed as `ref_only` / `ours_only`.
//! * Sections 0, 1, 3, 4, 5 and 6 are compared key by key (WMO-No. 306, FM 92 GRIB Edition 2).
//!   The keys are listed in [`SECTIONS`]. Section 5 keys that the packer chooses from the
//!   data range once the decimal scale factor is fixed (binary scale factor, bits per value,
//!   width of the extra descriptors of spatial differencing) are reported in a separate
//!   column, because they follow the values, not the record definition.
//! * Section 7 is compared point by point on the common grid: bias, mean absolute
//!   difference, RMS difference, largest absolute difference and correlation over the points
//!   both files carry, the missing count of each file and the number of points missing in
//!   one file only (the section 6 bitmap compared point by point).
//!
//! One file compared with itself shows no difference in any column.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdout, Command, Stdio};

/// Keys compared per section. `shortName` is read for the report only.
const SECTIONS: &[(&str, &[&str])] = &[
    ("0", &["discipline", "editionNumber"]),
    (
        "1",
        &[
            "centre",
            "subCentre",
            "tablesVersion",
            "localTablesVersion",
            "significanceOfReferenceTime",
            "dataDate",
            "dataTime",
            "productionStatusOfProcessedData",
            "typeOfProcessedData",
        ],
    ),
    (
        "3",
        &[
            "sourceOfGridDefinition",
            "numberOfDataPoints",
            "interpretationOfNumberOfPoints",
            "gridDefinitionTemplateNumber",
            "shapeOfTheEarth",
            "scaleFactorOfRadiusOfSphericalEarth",
            "scaledValueOfRadiusOfSphericalEarth",
            "scaleFactorOfEarthMajorAxis",
            "scaledValueOfEarthMajorAxis",
            "scaleFactorOfEarthMinorAxis",
            "scaledValueOfEarthMinorAxis",
            "Ni",
            "Nj",
            "Nx",
            "Ny",
            "basicAngleOfTheInitialProductionDomain",
            "latitudeOfFirstGridPoint",
            "longitudeOfFirstGridPoint",
            "latitudeOfLastGridPoint",
            "longitudeOfLastGridPoint",
            "LaD",
            "LoV",
            "Latin1",
            "Latin2",
            "latitudeOfSouthernPole",
            "longitudeOfSouthernPole",
            "angleOfRotation",
            "orientationOfTheGrid",
            "Dx",
            "Dy",
            "Di",
            "Dj",
            "iDirectionIncrement",
            "jDirectionIncrement",
            "projectionCentreFlag",
            "resolutionAndComponentFlags",
            "scanningMode",
        ],
    ),
    (
        "4",
        &[
            "NV",
            "productDefinitionTemplateNumber",
            "parameterCategory",
            "parameterNumber",
            "typeOfGeneratingProcess",
            "backgroundProcess",
            "generatingProcessIdentifier",
            "hoursAfterDataCutoff",
            "minutesAfterDataCutoff",
            "indicatorOfUnitOfTimeRange",
            "forecastTime",
            "typeOfFirstFixedSurface",
            "scaleFactorOfFirstFixedSurface",
            "scaledValueOfFirstFixedSurface",
            "typeOfSecondFixedSurface",
            "scaleFactorOfSecondFixedSurface",
            "scaledValueOfSecondFixedSurface",
            "aerosolType",
            "yearOfEndOfOverallTimeInterval",
            "monthOfEndOfOverallTimeInterval",
            "dayOfEndOfOverallTimeInterval",
            "hourOfEndOfOverallTimeInterval",
            "minuteOfEndOfOverallTimeInterval",
            "secondOfEndOfOverallTimeInterval",
            "numberOfTimeRange",
            "numberOfMissingInStatisticalProcess",
            "typeOfStatisticalProcessing",
            "typeOfTimeIncrement",
            "indicatorOfUnitForTimeRange",
            "lengthOfTimeRange",
            "indicatorOfUnitForTimeIncrement",
            "timeIncrement",
        ],
    ),
    (
        "5",
        &[
            "dataRepresentationTemplateNumber",
            "decimalScaleFactor",
            "typeOfOriginalFieldValues",
            "groupSplittingMethodUsed",
            "missingValueManagementUsed",
            "orderOfSpatialDifferencing",
            "binaryScaleFactor",
            "bitsPerValue",
            "numberOfOctetsExtraDescriptors",
        ],
    ),
    ("6", &["bitMapIndicator"]),
];

/// Section 5 keys the packer sets from the data range (see the module header).
const DATA_DEPENDENT: &[&str] = &["binaryScaleFactor", "bitsPerValue", "numberOfOctetsExtraDescriptors"];

/// Keys that make a record's identity.
const IDENTITY: &[&str] = &[
    "discipline",
    "parameterCategory",
    "parameterNumber",
    "productDefinitionTemplateNumber",
    "typeOfFirstFixedSurface",
    "@level1",
    "typeOfSecondFixedSurface",
    "@level2",
    "aerosolType",
    "typeOfStatisticalProcessing",
    "lengthOfTimeRange",
];

fn tool(var: &str, default: &str) -> String {
    std::env::var(var).unwrap_or_else(|_| default.to_string())
}

struct Header {
    short: String,
    vals: Vec<String>,
}

fn all_keys() -> Vec<&'static str> {
    SECTIONS.iter().flat_map(|(_, k)| k.iter().copied()).collect()
}

fn read_headers(path: &str, keys: &[&str]) -> Vec<Header> {
    // `:i`: every key as its coded integer, so a local code reads the same as a WMO one.
    let mut p = vec!["shortName".to_string()];
    p.extend(keys.iter().map(|k| format!("{k}:i")));
    let out = Command::new(tool("GRIB_GET", "grib_get"))
        .args(["-f", "-p", &p.join(","), path])
        .stderr(Stdio::null())
        .output()
        .unwrap_or_else(|e| panic!("grib_get on {path}: {e}"));
    assert!(out.status.success(), "grib_get on {path} failed");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| {
            let mut t = l.split_whitespace().map(str::to_string);
            let short = t.next().unwrap_or_default();
            let vals: Vec<String> = t.collect();
            assert_eq!(vals.len(), keys.len(), "{path}: unexpected grib_get line {l:?}");
            Header { short, vals }
        })
        .collect()
}

/// A fixed surface's value: scaled value / 10^scale factor, or the coded text when missing.
fn level(h: &Header, ix: &HashMap<&str, usize>, scale: &str, value: &str) -> String {
    let s = &h.vals[ix[scale]];
    let v = &h.vals[ix[value]];
    match (s.parse::<i32>(), v.parse::<f64>()) {
        (Ok(s), Ok(v)) => format!("{:.6e}", v / 10f64.powi(s)),
        _ => format!("{s}:{v}"),
    }
}

fn identity(h: &Header, ix: &HashMap<&str, usize>) -> String {
    IDENTITY
        .iter()
        .map(|k| match *k {
            "@level1" => level(h, ix, "scaleFactorOfFirstFixedSurface", "scaledValueOfFirstFixedSurface"),
            "@level2" => level(h, ix, "scaleFactorOfSecondFixedSurface", "scaledValueOfSecondFixedSurface"),
            k => h.vals[ix[k]].clone(),
        })
        .collect::<Vec<_>>()
        .join("|")
}

/// The values of a file's messages, in file order, from one `grib_get_data` pass.
struct Values {
    path: String,
    child: Option<Child>,
    reader: Option<BufReader<ChildStdout>>,
    /// Index of the next message the stream yields.
    pos: usize,
    line: String,
}

impl Values {
    fn new(path: &str) -> Self {
        let mut v = Values { path: path.to_string(), child: None, reader: None, pos: 0, line: String::new() };
        v.spawn();
        v
    }

    fn spawn(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        let mut child = Command::new(tool("GRIB_GET_DATA", "grib_get_data"))
            .args(["-m", "nan", "-F", "%.12g", &self.path])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap_or_else(|e| panic!("grib_get_data on {}: {e}", self.path));
        let mut reader = BufReader::with_capacity(1 << 20, child.stdout.take().unwrap());
        self.line.clear();
        reader.read_line(&mut self.line).unwrap();
        assert!(self.line.contains("atitude"), "{}: grib_get_data did not start with a header", self.path);
        self.child = Some(child);
        self.reader = Some(reader);
        self.pos = 0;
    }

    /// Reads (or, with `keep` false, skips) the next message.
    fn next(&mut self, keep: bool) -> Vec<f64> {
        let reader = self.reader.as_mut().unwrap();
        let mut out = Vec::new();
        loop {
            self.line.clear();
            if reader.read_line(&mut self.line).unwrap() == 0 || self.line.contains("atitude") {
                break;
            }
            if keep {
                let tok = self.line.split_whitespace().last().unwrap_or("");
                let v: f64 = tok.parse().unwrap_or_else(|_| panic!("{}: value {tok:?}", self.path));
                out.push(v);
            }
        }
        self.pos += 1;
        out
    }

    fn get(&mut self, idx: usize) -> Vec<f64> {
        if idx < self.pos {
            self.spawn();
        }
        while self.pos < idx {
            self.next(false);
        }
        self.next(true)
    }
}

impl Drop for Values {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

#[derive(Default)]
struct Stats {
    n: usize,
    miss_ref: usize,
    miss_ours: usize,
    miss_one: usize,
    bias: f64,
    mae: f64,
    rms: f64,
    maxabs: f64,
    corr: f64,
}

fn stats(r: &[f64], o: &[f64]) -> Option<Stats> {
    if r.len() != o.len() {
        return None;
    }
    let mut s = Stats::default();
    let (mut sr, mut so, mut srr, mut soo, mut sro, mut sd, mut sad, mut sdd) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (&a, &b) in r.iter().zip(o) {
        let (ma, mb) = (a.is_nan(), b.is_nan());
        s.miss_ref += ma as usize;
        s.miss_ours += mb as usize;
        if ma != mb {
            s.miss_one += 1;
        }
        if ma || mb {
            continue;
        }
        let d = b - a;
        s.n += 1;
        sr += a;
        so += b;
        srr += a * a;
        soo += b * b;
        sro += a * b;
        sd += d;
        sad += d.abs();
        sdd += d * d;
        s.maxabs = s.maxabs.max(d.abs());
    }
    if s.n > 0 {
        let n = s.n as f64;
        s.bias = sd / n;
        s.mae = sad / n;
        s.rms = (sdd / n).sqrt();
        let vr = srr / n - (sr / n).powi(2);
        let vo = soo / n - (so / n).powi(2);
        let cov = sro / n - (sr / n) * (so / n);
        s.corr = if s.maxabs == 0.0 {
            1.0
        } else if vr > 0.0 && vo > 0.0 {
            cov / (vr * vo).sqrt()
        } else {
            f64::NAN
        };
    }
    Some(s)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut files = Vec::new();
    let (mut out_path, mut summary_path, mut headers_only, mut fail_on_diff) = (None, None, false, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" => out_path = it.next().cloned(),
            "--summary" => summary_path = it.next().cloned(),
            "--headers-only" => headers_only = true,
            "--fail-on-diff" => fail_on_diff = true,
            f => files.push(f.to_string()),
        }
    }
    if files.len() != 2 {
        eprintln!("usage: grib_compare REFERENCE OURS [--out report.tsv] [--summary summary.json] [--headers-only] [--fail-on-diff]");
        std::process::exit(2);
    }
    let keys = all_keys();
    let ix: HashMap<&str, usize> = keys.iter().enumerate().map(|(i, k)| (*k, i)).collect();
    let section_of: Vec<&str> = SECTIONS.iter().flat_map(|(s, k)| k.iter().map(move |_| *s)).collect();
    let ref_h = read_headers(&files[0], &keys);
    let our_h = read_headers(&files[1], &keys);

    // Pair by identity, n-th occurrence with n-th occurrence.
    let mut by_id: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, h) in ref_h.iter().enumerate() {
        by_id.entry(identity(h, &ix)).or_default().push(i);
    }
    let mut used: HashMap<String, usize> = HashMap::new();
    let mut pair_of_ref: Vec<Option<usize>> = vec![None; ref_h.len()];
    let mut ours_only = Vec::new();
    for (j, h) in our_h.iter().enumerate() {
        let id = identity(h, &ix);
        let k = used.entry(id.clone()).or_default();
        match by_id.get(&id).and_then(|v| v.get(*k)) {
            Some(&i) => {
                pair_of_ref[i] = Some(j);
                *k += 1;
            }
            None => ours_only.push(j),
        }
    }

    let mut out: Box<dyn Write> = match &out_path {
        Some(p) => Box::new(std::io::BufWriter::new(std::fs::File::create(p).unwrap())),
        None => Box::new(std::io::BufWriter::new(std::io::stdout())),
    };
    writeln!(
        out,
        "status\tref\tours\tshortName\tidentity\theader_diff\tdata_dependent_diff\tn\tmiss_ref\tmiss_ours\tmiss_one\tbias\tmae\trms\tmaxabs\tcorr"
    )
    .unwrap();
    let mut rv = (!headers_only).then(|| Values::new(&files[0]));
    let mut ov = (!headers_only).then(|| Values::new(&files[1]));
    let (mut matched, mut ref_only, mut header_diff, mut dd_diff, mut value_diff, mut bitmap_diff) = (0, 0, 0, 0, 0, 0);
    let mut header_keys: HashMap<String, usize> = HashMap::new();
    for (i, pj) in pair_of_ref.iter().enumerate() {
        let r = &ref_h[i];
        let id = identity(r, &ix);
        let Some(j) = *pj else {
            ref_only += 1;
            writeln!(out, "ref_only\t{}\t-\t{}\t{id}\t-\t-\t\t\t\t\t\t\t\t\t", i + 1, r.short).unwrap();
            continue;
        };
        matched += 1;
        let o = &our_h[j];
        let (mut hd, mut dd) = (Vec::new(), Vec::new());
        for (k, key) in keys.iter().enumerate() {
            if r.vals[k] != o.vals[k] {
                let item = format!("s{}:{key}={}/{}", section_of[k], r.vals[k], o.vals[k]);
                if DATA_DEPENDENT.contains(key) {
                    dd.push(item);
                } else {
                    *header_keys.entry(format!("s{}:{key}", section_of[k])).or_default() += 1;
                    hd.push(item);
                }
            }
        }
        header_diff += !hd.is_empty() as usize;
        dd_diff += !dd.is_empty() as usize;
        let cols = match (&mut rv, &mut ov) {
            (Some(rv), Some(ov)) => {
                let a = rv.get(i);
                let b = ov.get(j);
                match stats(&a, &b) {
                    Some(s) => {
                        value_diff += (s.maxabs > 0.0) as usize;
                        bitmap_diff += (s.miss_one > 0) as usize;
                        format!(
                            "{}\t{}\t{}\t{}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6}",
                            s.n, s.miss_ref, s.miss_ours, s.miss_one, s.bias, s.mae, s.rms, s.maxabs, s.corr
                        )
                    }
                    None => {
                        value_diff += 1;
                        format!("grid sizes differ: {} / {}\t\t\t\t\t\t\t\t", a.len(), b.len())
                    }
                }
            }
            _ => "\t\t\t\t\t\t\t\t".to_string(),
        };
        let list = |v: &Vec<String>| if v.is_empty() { "-".to_string() } else { v.join(" ") };
        writeln!(out, "matched\t{}\t{}\t{}\t{id}\t{}\t{}\t{cols}", i + 1, j + 1, r.short, list(&hd), list(&dd)).unwrap();
    }
    for &j in &ours_only {
        let o = &our_h[j];
        writeln!(out, "ours_only\t-\t{}\t{}\t{}\t-\t-\t\t\t\t\t\t\t\t\t", j + 1, o.short, identity(o, &ix)).unwrap();
    }
    out.flush().unwrap();
    let mut hk: Vec<_> = header_keys.into_iter().collect();
    hk.sort();
    let summary = serde_json::json!({
        "reference": files[0], "ours": files[1],
        "decoder": "ecCodes command-line tools (grib_get, grib_get_data)",
        "records_reference": ref_h.len(), "records_ours": our_h.len(),
        "matched": matched, "reference_only": ref_only, "ours_only": ours_only.len(),
        "records_with_header_differences": header_diff,
        "header_difference_keys": hk.iter().map(|(k, n)| serde_json::json!({"key": k, "records": n})).collect::<Vec<_>>(),
        "records_with_data_dependent_section5_differences": dd_diff,
        "values_compared": !headers_only,
        "records_with_value_differences": value_diff,
        "records_with_bitmap_differences": bitmap_diff,
    });
    let text = serde_json::to_string_pretty(&summary).unwrap();
    match &summary_path {
        Some(p) => std::fs::write(p, text + "\n").unwrap(),
        None => eprintln!("{text}"),
    }
    let any = ref_only + ours_only.len() + header_diff + value_diff + bitmap_diff;
    if fail_on_diff && any > 0 {
        std::process::exit(1);
    }
}
