//! rw_href_maps: draw records of HREF-shaped GRIB2 files through the
//! production render path (rw-wrfbatch panels, the operational colour
//! ladders), one PNG per record, in the render-folder layout
//! <out>/<domain>/<product>/<valid-day>/.
//!
//!   rw_href_maps --file F.grib2 --out DIR --valid YYYY-MM-DDTHH:00Z --lead H
//!                --rec "N|scale|slug|title" [--rec ...] [--domain conus]
//!                [--source-label TEXT] [--width N] [--height N] [--grid 227|212]
//!
//! scale: prob (percent records, drawn on the probability ladder),
//! refl (dBZ, the composite-reflectivity ladder), recipe:<slug> (any
//! production plot recipe's fill ladder, values as stored).

#[path = "../grid.rs"]
mod grid;

use std::path::PathBuf;

use rustwx_render::{LegendControls, LegendMode, LevelDensity, RenderDensity};
use rw_wrfbatch::panel::{PanelRequest, canvas_size, layout_path, render_panel};
use rw_wrfbatch::scales;

fn main() {
    if let Err(e) = run() {
        eprintln!("rw_href_maps: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut file = None;
    let mut out = None;
    let mut valid = String::new();
    let mut lead = String::new();
    let mut recs: Vec<String> = Vec::new();
    let mut domain = "conus".to_string();
    let mut source = "WOOF".to_string();
    let (mut width, mut height) = (None, None);
    let mut grid_name = "227".to_string();
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().ok_or(format!("{k} needs a value"));
        match k.as_str() {
            "--file" => file = Some(PathBuf::from(v()?)),
            "--out" => out = Some(PathBuf::from(v()?)),
            "--valid" => valid = v()?,
            "--lead" => lead = v()?,
            "--rec" => recs.push(v()?),
            "--domain" => domain = v()?,
            "--source-label" => source = v()?,
            "--width" => width = Some(v()?.parse().map_err(|e| format!("--width: {e}"))?),
            "--height" => height = Some(v()?.parse().map_err(|e| format!("--height: {e}"))?),
            "--grid" => grid_name = v()?,
            other => return Err(format!("unknown option {other}")),
        }
    }
    if width.is_none() && height.is_none() {
        // The canvas is planned from the product grid, at the pixel budget of the 1400 x 1000 it had.
        rustwx_render::set_layout_mode(rustwx_render::LayoutMode::Auto {
            class: rustwx_render::SizeClass::Standard,
            scale: 1.3,
        });
    }
    let (width, height) = canvas_size(width, height, (1400, 1000));
    let file = file.ok_or("--file is required")?;
    let out = out.ok_or("--out is required")?;
    let bytes = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let g = grib_core::grib2::Grib2File::from_bytes(&bytes).map_err(|e| format!("{}: {e}", file.display()))?;
    let lam = grid::by_name(&grid_name).ok_or(format!("--grid {grid_name}: product grids are 227 and 212"))?;
    let (lat, lon) = lam.latlon();
    let lat: Vec<f32> = lat.iter().map(|x| *x as f32).collect();
    let lon: Vec<f32> = lon.iter().map(|x| if *x > 180.0 { (*x - 360.0) as f32 } else { *x as f32 }).collect();
    let proj = rustwx_core::GridProjection::LambertConformal {
        standard_parallel_1_deg: lam.latin1,
        standard_parallel_2_deg: lam.latin2,
        central_meridian_deg: lam.lov - 360.0,
    };
    let valid_day = valid.get(..10).unwrap_or("undated").to_string();
    let stamp: String = valid.chars().filter(|c| c.is_ascii_digit()).take(10).collect();
    for spec in &recs {
        let f: Vec<&str> = spec.splitn(4, '|').collect();
        if f.len() != 4 {
            return Err(format!("--rec {spec}: want N|scale|slug|title"));
        }
        let n: usize = f[0].parse().map_err(|e| format!("--rec {spec}: {e}"))?;
        let msg = g.messages.get(n - 1).ok_or(format!("{}: no record {n}", file.display()))?;
        if msg.grid.nx as usize != lam.nx || msg.grid.ny as usize != lam.ny {
            return Err(format!("record {n} is not on grid {grid_name}"));
        }
        let v = grib_core::grib2::unpack_message(msg).map_err(|e| e.to_string())?;
        let (scale, units, factor) = match f[1] {
            "prob" => (scales::smooth_probability_scale(), "probability".to_string(), 0.01f32),
            "refl" => (scales::reflectivity_scale(), "dBZ".to_string(), 1.0),
            r if r.starts_with("recipe:") => {
                // recipe:<slug>[@factor], e.g. recipe:total_qpf@0.03937 (mm to the ladder's inches)
                let (slug, fac) = match r[7..].split_once('@') {
                    Some((a, b)) => (a, b.parse::<f32>().map_err(|e| format!("{r}: {e}"))?),
                    None => (&r[7..], 1.0),
                };
                let recipe = rustwx_models::plot_recipe(slug).ok_or(format!("no plot recipe {slug}"))?;
                let sel = recipe.filled.selector.ok_or(format!("recipe {slug} has no filled selector"))?;
                (rustwx_products::plot_design::operational_fill_scale_for_recipe(recipe, sel), if fac != 1.0 { "in".to_string() } else { String::new() }, fac)
            }
            other => return Err(format!("unknown scale {other}")),
        };
        let values: Vec<f32> = v.iter().map(|x| if x.is_finite() { *x as f32 * factor } else { f32::NAN }).collect();
        let slug = f[2].to_string();
        let stem = format!("{slug}_valid_{}_{}z_lead_{lead}", stamp.get(..8).unwrap_or(""), stamp.get(8..10).unwrap_or(""));
        let out_path = layout_path(&out, &domain, &slug, &valid_day, &stem);
        let path = render_panel(PanelRequest {
            lat_deg: &lat,
            lon_deg: &lon,
            projection: Some(&proj),
            ny: lam.ny,
            nx: lam.nx,
            values,
            product_slug: slug.clone(),
            title: f[3].to_string(),
            display_units: units,
            scale,
            cbar_tick_step: None,
            legend: if f[1] == "prob" { scales::FLAT_STEPS } else {
                LegendControls { density: LevelDensity::default(), mode: LegendMode::Stepped }
            },
            render_density: RenderDensity::default(),
            subtitle_left: format!("valid {valid} | +{lead} h"),
            subtitle_center: None,
            subtitle_right: format!("source: {source}"),
            width,
            height,
            contours: Vec::new(),
            colorbar: true,
            overlays: None,
            annotations: None,
            out_path,
        })?;
        println!("RENDERED {n} {}", path.display());
    }
    Ok(())
}
