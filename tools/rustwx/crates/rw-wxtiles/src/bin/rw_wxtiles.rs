//! `rw_wxtiles pack --root DIR --grids g,p,c [--run-json FILE] [--inside FILE]`: join every grid's parts into one
//! `.wpk` per plane-hour and write the manifest. `--inside` names the views' reader rule (`pack::Readers`: the views
//! a globe is cut into, each with the box it is read in); without it two grids that wrote one texel keep the later's. `rw_wxtiles probe --root DIR --plane P --hour H --lat LAT --lon LON`:
//! the value a texel holds at a place, for checking a readout.

use std::path::PathBuf;
use std::time::Instant;

use rw_wxtiles::codec::{Delta, decode_tile};
use rw_wxtiles::coding::Coder;
use rw_wxtiles::cube::{TILE, face_of, texel_of, vec_of};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = PathBuf::from(arg(&args, "--root").expect("--root DIR"));
    match args.get(1).map(String::as_str) {
        Some("pack") => {
            let grids: Vec<String> = arg(&args, "--grids").unwrap_or_else(|| "g".into()).split(',').map(String::from).collect();
            let run = arg(&args, "--run-json").map(|p| serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()).unwrap_or(serde_json::json!({}));
            let readers = arg(&args, "--inside").map(|p| {
                let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).expect("--inside FILE")).expect("--inside FILE is JSON");
                rw_wxtiles::pack::Readers::from_json(&v).expect("--inside FILE: {\"views\": [{\"name\", \"inside\": [w, e, s, n]}, ...]}, two views or more")
            });
            let t0 = Instant::now();
            let (m, s) = rw_wxtiles::pack::pack_all_read(&root, &grids, run, readers.as_ref()).expect("pack");
            println!(
                "PACKED\tplanes={}\thours={}\tbytes={}\t{} ms\tplane_hours={}\tpacked={}\tlinked={}\tcopied={}\tthreads={}",
                m["planes"].as_object().map_or(0, |o| o.len()),
                m["hours"].as_array().map_or(0, |a| a.len()),
                m["bytes"],
                t0.elapsed().as_millis(),
                s.plane_hours,
                s.packed,
                s.linked,
                s.copied,
                rayon::current_num_threads()
            );
        }
        Some("probe") => {
            let plane = arg(&args, "--plane").unwrap();
            let hour: u32 = arg(&args, "--hour").unwrap().parse().unwrap();
            let lat: f64 = arg(&args, "--lat").unwrap().parse().unwrap();
            let lon: f64 = arg(&args, "--lon").unwrap().parse().unwrap();
            let style: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("style").join(format!("{plane}.json"))).unwrap()).unwrap();
            let coding = &style["coding"];
            let coder = match coding["type"].as_str() {
                Some("band") => Coder::band_masked(&serde_json::from_value::<Vec<f64>>(style["edges"].clone()).unwrap(), style["maskBelow"].as_f64()),
                Some("linear") => Coder::Linear { lo: coding["lo"].as_f64().unwrap(), hi: coding["hi"].as_f64().unwrap() },
                _ => Coder::Wind,
            };
            let file = std::fs::read(root.join("planes").join(&plane).join(format!("{hour:03}.wpk"))).unwrap();
            let hl = u32::from_le_bytes(file[4..8].try_into().unwrap()) as usize;
            let header: serde_json::Value = serde_json::from_slice(&file[8..8 + hl]).unwrap();
            let p = vec_of(lat, lon);
            let f = face_of(p);
            for t in header["tiles"].as_array().unwrap() {
                let t: Vec<u64> = t.as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
                let level = t[0] as u8;
                if t[1] as usize != f {
                    continue;
                }
                let (gx, gy) = texel_of(f, p, level);
                if gx / TILE != t[2] as usize || gy / TILE != t[3] as usize {
                    continue;
                }
                let blob = &file[8 + hl + t[4] as usize..8 + hl + t[4] as usize + t[5] as usize];
                let delta = if coding["type"] == "wind" { Delta::Bytes } else { Delta::Word };
                let codes = decode_tile(blob, delta);
                let code = codes[(gy % TILE) * TILE + gx % TILE];
                match Coder::decode_wind(code).filter(|_| coding["type"] == "wind") {
                    Some((u, v)) => println!("L{level}\tcode {code}\tu {u:.2} v {v:.2} kt\tspeed {:.2}", u.hypot(v)),
                    None => println!("L{level}\tcode {code}\tvalue {}", coder.decode(code)),
                }
            }
        }
        Some("parity") => {
            // rw_wxtiles parity --root DIR --plane P --hour H --png FILL.png --level L [--read nearest|bilinear]
            //   [--offset 0|0.5] [--diff OUT.png]: the shader's colour at every pixel of the renderer's fill-only PNG.
            let plane = arg(&args, "--plane").unwrap();
            let hour: u32 = arg(&args, "--hour").unwrap().parse().unwrap();
            let png = PathBuf::from(arg(&args, "--png").unwrap());
            let geo_path = png.with_extension("georef.json");
            let georef: rustwx_render::PanelGeoReference = serde_json::from_slice(&std::fs::read(&geo_path).expect("the PNG's georeference")).expect("a georeference");
            let style: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("style").join(format!("{plane}.json"))).unwrap()).unwrap();
            let mut wpk = rw_wxtiles::parity::Wpk::open(&root.join("planes").join(&plane).join(format!("{hour:03}.wpk")), Delta::Word).expect("the plane-hour");
            let level: u8 = arg(&args, "--level").map(|l| l.parse().unwrap()).unwrap_or_else(|| *wpk.levels().last().unwrap());
            let o = rw_wxtiles::parity::Options {
                level,
                bilinear: arg(&args, "--read").as_deref() != Some("nearest"),
                offset: arg(&args, "--offset").map(|v| v.parse().unwrap()).unwrap_or(0.0),
            };
            let diff = arg(&args, "--diff").map(PathBuf::from);
            let mut r = if args.iter().any(|a| a == "--scan") {
                {
                    let reg: Vec<f64> = arg(&args, "--region").unwrap_or_else(|| "0,1,0,1".into()).split(',').map(|x| x.parse().unwrap()).collect();
                    rw_wxtiles::parity::scan(&png, &georef, &mut wpk, &style, o.level, o.bilinear, [reg[0], reg[1], reg[2], reg[3]])
                }
            } else {
                rw_wxtiles::parity::compare(&png, &georef, &mut wpk, &style, &o, diff.as_deref())
            };
            r["plane"] = serde_json::json!(plane);
            r["hour"] = serde_json::json!(hour);
            println!("{r}");
        }
        Some("levels") => {
            // rw_wxtiles levels --root RUN_FOLDER [--forecast-hours N] [--caption-json FILE] [--run-id ID]
            //   [--run-name NAME]: the native levels' styles, level labels and index, and the manifest's pointer to it.
            let caption = arg(&args, "--caption-json")
                .map(|p| serde_json::from_slice(&std::fs::read(p).expect("the caption file")).expect("caption JSON"))
                .unwrap_or(serde_json::json!({}));
            let opts = rw_wxtiles::levels::IndexOptions {
                forecast_hours: arg(&args, "--forecast-hours").map(|h| h.parse().expect("--forecast-hours N")),
                caption,
                run_id: arg(&args, "--run-id"),
                run_name: arg(&args, "--run-name"),
            };
            let t0 = Instant::now();
            let index = rw_wxtiles::levels::write_index(&root, &opts).expect("the levels index");
            println!(
                "LEVELS_INDEX\tfields={}\thours={}\tcomplete={}\tstyleWord={}\tbytes={}\t{} ms",
                index["fields"].as_array().map_or(0, |a| a.len()),
                index["hoursWhole"].as_array().map_or(0, |a| a.len()),
                index["complete"],
                index["styleWord"].as_str().unwrap_or(""),
                index["bytes"],
                t0.elapsed().as_millis()
            );
        }
        Some("levels-sheet") => {
            // rw_wxtiles levels-sheet --root RUN --mesh GRID.nc --fields a,b --levels 1,22 --hours 0 --out SHEET.png
            //   [--width 720] [--region lon0,lon1,lat0,lat1] [--dilate 1.6]: a contact sheet from the level planes.
            let list = |n: &str| arg(&args, n).unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(String::from).collect::<Vec<String>>();
            let region: Vec<f64> = arg(&args, "--region").unwrap_or_else(|| "-180,180,-90,90".into()).split(',').map(|x| x.parse().unwrap()).collect();
            let spec = rw_wxtiles::levels::SheetSpec {
                fields: list("--fields"),
                levels: list("--levels").iter().map(|x| x.parse().unwrap()).collect(),
                hours: list("--hours").iter().map(|x| x.parse().unwrap()).collect(),
                panel_width: arg(&args, "--width").map(|x| x.parse().unwrap()).unwrap_or(720),
                region: [region[0], region[1], region[2], region[3]],
                dilate: arg(&args, "--dilate").map(|x| x.parse().unwrap()).unwrap_or(1.0),
            };
            let mesh = PathBuf::from(arg(&args, "--mesh").expect("--mesh GRID.nc"));
            let out = PathBuf::from(arg(&args, "--out").expect("--out SHEET.png"));
            match rw_wxtiles::levels::contact_sheet(&root, &mesh, &spec, &out) {
                Ok(doc) => println!("{doc}"),
                Err(e) => eprintln!("levels-sheet: {e}"),
            }
        }
        Some("probe-level") => {
            // rw_wxtiles probe-level --root RUN_FOLDER --field F --level L --hour H --position P
            let field = arg(&args, "--field").unwrap();
            let level: usize = arg(&args, "--level").unwrap().parse().unwrap();
            let hour: u32 = arg(&args, "--hour").unwrap().parse().unwrap();
            let position: usize = arg(&args, "--position").unwrap().parse().unwrap();
            match rw_wxtiles::levels::probe(&root, &field, level, hour, position) {
                Ok((code, value, header)) => println!("code {code}\tvalue {value}\tcoding {}", header["coding"]),
                Err(e) => eprintln!("probe-level: {e}"),
            }
        }
        _ => eprintln!("usage: rw_wxtiles pack --root DIR --grids a,b,c [--run-json F] | probe --root DIR --plane P --hour H --lat Y --lon X | parity --root DIR --plane P --hour H --png F --level L [--read nearest|bilinear] [--offset X] [--diff D]"),
    }
}
