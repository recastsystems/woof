//! Exercise land-use fractions through the RRFS static job on a 42-cell mesh.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::json;
use sha2::{Digest, Sha256};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn raster(
    path: &Path,
    spacing: usize,
    planes: usize,
    categories: Option<usize>,
    scale: f64,
    pixel: impl Fn(usize, usize) -> u16,
) -> PathBuf {
    let (nx, ny) = (360 / spacing, 180 / spacing);
    // Split the globe into four tiles to exercise lookup across tile boundaries.
    let (tx, ty) = (nx / 2, ny / 2);
    let kind = if categories.is_some() {
        "categorical"
    } else {
        "continuous"
    };
    let mut index = format!(
        "type={kind}\nprojection=regular_ll\ndx={spacing}\ndy={spacing}\n\
         known_x=1\nknown_y=1\nknown_lat={}\nknown_lon={}\n\
         tile_x={tx}\ntile_y={ty}\ntile_z={planes}\ntile_bdr=0\n\
         wordsize=2\nsigned=no\nendian=big\nscale_factor={scale}\n",
        -90.0 + spacing as f64 / 2.0,
        -180.0 + spacing as f64 / 2.0,
    );
    if let Some(maximum) = categories {
        index.push_str(&format!(
            "category_min=1\ncategory_max={maximum}\niswater=17\nisice=15\nisoilwater=14\n"
        ));
    }

    fs::create_dir(path).unwrap();
    fs::write(path.join("index"), index).unwrap();
    for y in [0, ty] {
        for x in [0, tx] {
            let mut data = Vec::with_capacity(tx * ty * planes * 2);
            for _ in 0..planes {
                for j in y..y + ty {
                    for i in x..x + tx {
                        data.extend_from_slice(&pixel(i, j).to_be_bytes());
                    }
                }
            }
            let filename = format!("{:05}-{:05}.{:05}-{:05}", x + 1, x + tx, y + 1, y + ty);
            fs::write(path.join(filename), data).unwrap();
        }
    }
    path.to_path_buf()
}

fn land_category(x: usize, y: usize) -> u16 {
    2 + ((x + 3 * y) % 11) as u16
}

fn static_job(root: &Path, grid: &Path, geog: &serde_json::Value, spacing: usize) -> PathBuf {
    sampled_static_job(root, grid, geog, spacing, 1, false)
}

fn sampled_static_job(
    root: &Path,
    grid: &Path,
    geog: &serde_json::Value,
    spacing: usize,
    factor: usize,
    native_subpixels: bool,
) -> PathBuf {
    let tag = format!("{spacing}-{factor}-{native_subpixels}");
    let landuse = raster(
        &root.join(format!("landuse-{tag}")),
        spacing,
        1,
        Some(20),
        1.0,
        land_category,
    );
    let output = root.join(format!("static-{tag}.nc"));
    let mut geog = geog.clone();
    geog["landuse"] = json!(landuse);
    let job = json!({
        "stage": "static",
        "config": {
            "nvegopt": 2,
            "gwd_topo_shift": 21600,
            "gwd_cell_scaling": 1.0,
            "grid_path": grid,
            "out_path": output,
            "geog": geog,
            "stages": {
                "vegetation_ncep": false,
                "albedo_ncep": false,
                "snow_ncep": false,
                "noahmp": true,
                "gwd": false,
                "landuse_label": "MODIFIED_IGBP_MODIS_NOAH_15s",
                "native_init": true,
            },
            "supersample": 3,
            "supersample_landuse": 1,
            "supersample_30s": factor,
            "native_subpixels": native_subpixels,
            "tile_workers": 1,
            "provenance": "RRFS static land-use regression",
            "valid_time": "2012-03-02_14:00:00",
            "clobber": false,
            "coordinates": "binary32_earth_centred",
        },
    });
    let mut receipt = Vec::new();
    rw_mpas::rrfs_init::job::run(serde_json::to_vec(&job).unwrap().as_slice(), &mut receipt)
        .unwrap();
    output
}

/// The 42-cell mesh and a geography of constant fields on it.
fn mesh_and_geography(root_path: &Path) -> (PathBuf, serde_json::Value) {
    let grid = root_path.join("grid.nc");
    let mesh = Command::new(env!("CARGO_BIN_EXE_rw_mpas_mesh"))
        .arg("--out")
        .arg(&grid)
        .args([
            "--cells",
            "42",
            "--background-km",
            "3600",
            "--fit-spacing",
            "yes",
            "--tolerance",
            "0.02",
        ])
        .output()
        .unwrap();
    assert!(
        mesh.status.success(),
        "{}",
        String::from_utf8_lossy(&mesh.stderr)
    );

    let constant_raster = |name: &str, value, planes, categories, scale| {
        raster(
            &root_path.join(name),
            10,
            planes,
            categories,
            scale,
            |_, _| value,
        )
    };
    let soil_temperature = root_path.join("soil_temperature");
    fs::create_dir(&soil_temperature).unwrap();
    let temperature = 29000u16.to_be_bytes().repeat(186 * 186);
    for name in ["00001-00180.00001-00180", "00181-00360.00001-00180"] {
        fs::write(soil_temperature.join(name), &temperature).unwrap();
    }
    let geog = json!({
        "soilcat": constant_raster("soilcat", 6, 1, Some(16), 1.0),
        "terrain": constant_raster("terrain", 200, 1, None, 1.0),
        "lai": constant_raster("lai", 20, 12, None, 0.01),
        "greenfrac": constant_raster("greenfrac", 20, 12, None, 0.01),
        "albedo": constant_raster("albedo", 20, 12, None, 0.01),
        "snow_albedo": constant_raster("snow_albedo", 20, 1, None, 0.01),
        "soilcomp": constant_raster("soilcomp", 20, 8, None, 1.0),
        "soilcl1": constant_raster("soilcl1", 6, 1, Some(16), 1.0),
        "soilcl2": constant_raster("soilcl2", 6, 1, Some(16), 1.0),
        "soilcl3": constant_raster("soilcl3", 6, 1, Some(16), 1.0),
        "soilcl4": constant_raster("soilcl4", 6, 1, Some(16), 1.0),
        "soil_temperature": soil_temperature,
    });
    (grid, geog)
}

#[test]
fn fine_cells_use_the_nearest_landuse_pixel() {
    let root = Scratch(std::env::temp_dir().join(format!(
        "rw-mpas-rrfs-static-landuse-{}",
        std::process::id()
    )));
    let root_path = &root.0;
    fs::create_dir(root_path).unwrap();
    let (grid, geog) = mesh_and_geography(root_path);

    let dense = static_job(root_path, &grid, &geog, 10);
    println!(
        "dense static SHA-256 {:x}",
        Sha256::digest(fs::read(&dense).unwrap())
    );
    let dense = netcrust::File::open(&dense).unwrap();
    let fractions = dense.read_array::<f32>("landusef").unwrap();
    assert_eq!(fractions.shape(), &[42, 20]);
    assert!(fractions.iter().all(|value| value.is_finite()));
    assert!(
        fractions
            .as_slice()
            .unwrap()
            .chunks_exact(20)
            .any(|row| { row.iter().filter(|&&fraction| fraction > 0.0).count() > 1 })
    );

    // Terrain rising 100 m per pixel northward, sampled finer than its pixels:
    // it stays where its pixels are. Native sub-pixels move it a quarter of a
    // pixel north at factor 2, so every cell reads 25 m low; a sub-kilometre
    // hrrrv5 region had its 30-second terrain 232 m out of place that way.
    let mut slope = geog.clone();
    slope["terrain"] = json!(raster(&root_path.join("slope"), 10, 1, None, 1.0, |_, y| {
        100 * (y as u16 + 1)
    }));
    let terrain = |factor: usize, native: bool| {
        let file = sampled_static_job(root_path, &grid, &slope, 10, factor, native);
        netcrust::File::open(&file).unwrap().read_f64("ter").unwrap()
    };
    let area_mean = terrain(8, false);
    let shift = |ter: Vec<f64>| {
        ter.iter().zip(&area_mean).map(|(a, b)| a - b).sum::<f64>() / ter.len() as f64
    };
    let (native, centred) = (shift(terrain(2, true)), shift(terrain(2, false)));
    assert!((native + 25.0).abs() < 5.0, "native sub-pixels: {native}");
    assert!(centred.abs() < 5.0, "centred sub-pixels: {centred}");

    let sparse = static_job(root_path, &grid, &geog, 45);
    let sparse = netcrust::File::open(&sparse).unwrap();
    let fractions = sparse.read_array::<f32>("landusef").unwrap();
    assert_eq!(fractions.shape(), &[42, 20]);
    // Cells with zero source votes in this mesh/raster fixture.
    let empty = [7, 11, 13, 17, 21, 23, 27, 29, 31, 33, 35, 37, 38, 40];
    let categories = sparse.read_array::<i32>("ivgtyp").unwrap();
    let rows = fractions.as_slice().unwrap().chunks_exact(20);
    let mut digest = Sha256::new();
    for (i, row) in rows.clone().enumerate() {
        if !empty.contains(&i) {
            for &fraction in row {
                digest.update(fraction.to_bits().to_be_bytes());
            }
            digest.update(categories[i].to_be_bytes());
        }
    }
    println!("populated sparse land-use SHA-256 {:x}", digest.finalize());
    let nonfinite: Vec<_> = rows
        .clone()
        .enumerate()
        .filter_map(|(i, row)| row.iter().any(|value| !value.is_finite()).then_some(i))
        .collect();
    assert!(
        nonfinite.is_empty(),
        "cells with non-finite land-use fractions: {nonfinite:?}"
    );

    let latitudes = sparse.read_array::<f32>("latCell").unwrap();
    let longitudes = sparse.read_array::<f32>("lonCell").unwrap();
    let mut sampled = Vec::new();
    for i in empty {
        // Raster centers lie halfway into each 45-degree bin.
        let lon = (f64::from(longitudes[i]).to_degrees() + 180.0).rem_euclid(360.0);
        let lat = f64::from(latitudes[i]).to_degrees() + 90.0;
        let x = (lon / 45.0).floor() as usize;
        let y = ((lat / 45.0).floor() as usize).min(3);
        let category = usize::from(land_category(x, y));
        let mut expected = [0.0; 20];
        expected[category - 1] = 1.0;
        assert_eq!(
            &fractions.as_slice().unwrap()[i * 20..(i + 1) * 20],
            &expected
        );
        assert_eq!(categories[i], category as i32, "cell {i}");
        sampled.push(category);
    }
    println!("nearest categories at the 14 empty cells: {sampled:?}");
}

/// The MODIS albedo pixel is 0.05 degree and is cut in three, so its samples
/// lie 1.85 km apart. Of the land cells under 1.6 km on six 1.25 km regions
/// 47 to 53 per cent caught none. They kept the fill: albedo 8 in every month
/// and snow albedo 0, in east-west stripes. A cell no sample reaches takes the
/// nearest value.
#[test]
fn fine_cells_take_the_nearest_albedo() {
    let root = Scratch(std::env::temp_dir().join(format!(
        "rw-mpas-rrfs-static-albedo-{}",
        std::process::id()
    )));
    let root_path = &root.0;
    fs::create_dir(root_path).unwrap();
    let (grid, mut geog) = mesh_and_geography(root_path);
    // Pixels of 90 degrees cut in three: 30-degree samples under cells of 32.
    let value = |x: usize, y: usize| 1500 + 100 * (x + 4 * y) as u16;
    geog["albedo"] = json!(raster(&root_path.join("coarse-albedo"), 90, 12, None, 0.01, value));
    geog["snow_albedo"] =
        json!(raster(&root_path.join("coarse-snow-albedo"), 90, 1, None, 0.01, value));
    let read = |native: bool| {
        let path = sampled_static_job(root_path, &grid, &geog, 10, 1, native);
        let file = netcrust::File::open(&path).unwrap();
        ["albedo12m", "snoalb", "latCell", "lonCell"].map(|name| {
            file.read_array::<f32>(name).unwrap().iter().copied().collect::<Vec<f32>>()
        })
    };
    // Native's form fills the cells no sample reaches.
    let [filled, bare, latitudes, longitudes] = read(true);
    let empty = (0..42).filter(|&c| filled[c * 12..][..12].iter().all(|&a| a == 8.0));
    assert!(empty.clone().count() > 0, "the raster no longer leaves a cell without a sample");
    assert!(empty.clone().all(|c| bare[c] == 0.0));

    let [albedo, snow, ..] = read(false);
    assert!(albedo.iter().all(|&a| (14.99..=22.01).contains(&a)), "{albedo:?}");
    assert!(snow.iter().all(|&a| (0.1499..=0.2201).contains(&a)), "{snow:?}");

    // The centred samples lie elsewhere: give each to its nearest cell, and see which cells are left.
    let point = |lat: f64, lon: f64| [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
    let cells: Vec<_> = (0..42).map(|c| point(latitudes[c].into(), longitudes[c].into())).collect();
    let mut sampled = [false; 42];
    for j in 0..6 {
        for i in 0..12 {
            let sample = point(
                f64::from(30 * j - 75).to_radians(),
                f64::from(30 * i - 165).to_radians(),
            );
            let near = |c: usize| cells[c].iter().zip(&sample).map(|(a, b)| a * b).sum::<f64>();
            sampled[(0..42).max_by(|&a, &b| near(a).total_cmp(&near(b))).unwrap()] = true;
        }
    }
    let left: Vec<_> = (0..42).filter(|&c| !sampled[c]).collect();
    assert!(!left.is_empty());
    for c in left {
        // The pixel under the centre; on a border of two pixels either is right.
        let fits = [(-1e-4, -1e-4), (1e-4, -1e-4), (-1e-4, 1e-4), (1e-4, 1e-4)].iter().any(|(dx, dy)| {
            let x = (f64::from(longitudes[c]).to_degrees() + 180.0).rem_euclid(360.0) / 90.0 + dx;
            let y = (f64::from(latitudes[c]).to_degrees() + 90.0) / 90.0 + dy;
            let want = f32::from(value(x.rem_euclid(4.0) as usize, y.clamp(0.0, 1.9) as usize)) * 0.01;
            albedo[c * 12..][..12].iter().all(|&a| (a - want).abs() < 1e-3)
                && (snow[c] - want * 0.01).abs() < 1e-5
        });
        assert!(fits, "cell {c}: {}, {}", albedo[c * 12], snow[c]);
    }
}

/// A cell narrower than the samples lie apart held 0/0 for its height and its soil fractions, and a soil mixture of 0.
/// It takes the pixel under its centre, by the rule both builders share.
#[test]
fn fine_cells_take_the_height_and_soil_under_their_centre() {
    let root = Scratch(std::env::temp_dir().join(format!(
        "rw-mpas-rrfs-static-terrain-{}",
        std::process::id()
    )));
    let root_path = &root.0;
    fs::create_dir(root_path).unwrap();
    let (grid, mut geog) = mesh_and_geography(root_path);
    // Eight samples for 42 cells.
    let height = |x: usize, y: usize| 100 + 100 * (x + 4 * y) as u16;
    geog["terrain"] = json!(raster(&root_path.join("coarse-terrain"), 90, 1, None, 1.0, height));
    let soil = |x: usize, y: usize| 1 + (x + 4 * y) as u16;
    geog["soilcat"] = json!(raster(&root_path.join("coarse-soil"), 90, 1, Some(16), 1.0, soil));
    geog["soilcomp"] = json!(raster(&root_path.join("coarse-mixture"), 90, 8, None, 1.0, soil));
    let fields = |native: bool| {
        let path = sampled_static_job(root_path, &grid, &geog, 10, 1, native);
        let file = netcrust::File::open(&path).unwrap();
        ["ter", "soilf", "soilcomp"].map(|name| {
            file.read_array::<f32>(name).unwrap().iter().copied().collect::<Vec<f32>>()
        })
    };
    let [native, native_soil, native_mixture] = fields(true);
    assert!(native.iter().filter(|h| h.is_nan()).count() >= 34, "native keeps 0/0: {native:?}");
    assert!(native_soil.iter().filter(|f| f.is_nan()).count() >= 34 * 16);
    let [filled, soil, mixture] = fields(false);
    for (c, votes) in soil.chunks_exact(16).enumerate() {
        assert_eq!(votes.iter().sum::<f32>(), 1.0, "cell {c}: {votes:?}");
        assert!(mixture[c * 8..][..8].iter().all(|v| (1.0..=8.0).contains(v)), "cell {c}");
        if !native[c].is_nan() {
            assert_eq!(votes, &native_soil[c * 16..][..16]);
            assert_eq!(mixture[c * 8..][..8], native_mixture[c * 8..][..8]);
        }
    }
    assert!(filled.iter().all(|h| (100.0..=800.0).contains(h)), "{filled:?}");
    // Factor 1 lays the samples alike in both forms, so every cell that has one keeps its word.
    assert!(native.iter().zip(&filled).all(|(a, b)| a.is_nan() || a.to_bits() == b.to_bits()));
}
