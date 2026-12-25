//! The product table: one row per record of NCEP's HREF files, in NCEP's
//! file order, with the section 4 identity copied from the archived files
//! and the method that computes it (gpuwm/data/ncep_suite/href_conus_v3.tsv).

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct Row {
    /// "hourly" rows are used at hours not divisible by 3, "three" rows at
    /// hours divisible by 3 (NCEP's two variable tables).
    pub set: String,
    pub file: String,
    pub seq: usize,
    pub disc: u8,
    pub pdt: u16,
    pub cat: u8,
    pub num: u8,
    pub tgp: u8,
    pub s1: (u8, u8, i64),
    pub s2: (u8, u8, i64),
    pub dcode: u8,
    pub ptype: u8,
    pub lower: (u8, i32),
    pub upper: (u8, i32),
    /// Statistical window (hours) for templates 4.9/4.12, else 0.
    pub win: u32,
    pub e: i16,
    pub d: i16,
    pub method: String,
    pub input: String,
    pub op: String,
    pub t1: f32,
    pub t2: f32,
    pub nbr: f32,
    pub gnbr: i32,
    pub gsig: f32,
    pub name: String,
    pub level: String,
    pub extra: String,
}

impl Row {
    /// Member field this row reads (window rows read the window sum).
    pub fn key(&self) -> String {
        if self.win > 0 {
            format!("{}_{}h", self.input, self.win)
        } else {
            self.input.clone()
        }
    }

    pub fn active(&self, fh: u32) -> bool {
        let three = fh % 3 == 0;
        let set_ok = if three { self.set == "three" } else { self.set == "hourly" };
        set_ok && (if self.win == 0 { true } else { fh >= self.win })
    }
}

pub fn load(text: &str) -> Result<Vec<Row>, String> {
    let mut lines = text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    let header: Vec<&str> = lines.next().ok_or("empty table")?.split('\t').collect();
    let col: HashMap<&str, usize> = header.iter().enumerate().map(|(i, h)| (*h, i)).collect();
    let mut rows = Vec::new();
    for (ln, line) in lines.enumerate() {
        let f: Vec<&str> = line.split('\t').collect();
        let g = |k: &str| -> Result<&str, String> {
            let i = *col.get(k).ok_or(format!("table has no column {k}"))?;
            f.get(i).copied().ok_or(format!("row {} lacks column {k}", ln + 2))
        };
        macro_rules! p {
            ($k:expr) => {
                g($k)?.parse().map_err(|e| format!("row {} column {}: {e}", ln + 2, $k))?
            };
        }
        rows.push(Row {
            set: g("set")?.to_string(),
            file: g("file")?.to_string(),
            seq: p!("seq"),
            disc: p!("disc"),
            pdt: p!("pdt"),
            cat: p!("cat"),
            num: p!("num"),
            tgp: p!("tgp"),
            s1: (p!("s1t"), p!("s1s"), p!("s1v")),
            s2: (p!("s2t"), p!("s2s"), p!("s2v")),
            dcode: p!("dcode"),
            ptype: p!("ptype"),
            lower: (p!("lsc"), p!("lval")),
            upper: (p!("usc"), p!("uval")),
            win: p!("win"),
            e: p!("E"),
            d: p!("D"),
            method: g("method")?.to_string(),
            input: g("input")?.to_string(),
            op: g("op")?.to_string(),
            t1: p!("t1"),
            t2: p!("t2"),
            nbr: p!("nbr"),
            gnbr: p!("gnbr"),
            gsig: p!("gsig"),
            name: g("name")?.to_string(),
            level: g("level")?.to_string(),
            extra: g("extra")?.to_string(),
        });
    }
    Ok(rows)
}

/// wgrib2-style time text of a record.
pub fn time_text(fh: u32, win: u32, stat: &str) -> String {
    if win == 0 {
        // wgrib2 writes a zero-hour forecast as "anl"
        return if fh == 0 { "anl".into() } else { format!("{fh} hour fcst") };
    }
    let a = fh - win;
    if a % 24 == 0 && fh % 24 == 0 {
        format!("{}-{} day {stat} fcst", a / 24, fh / 24)
    } else {
        format!("{a}-{fh} hour {stat} fcst")
    }
}
