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
    let landuse = raster(
        &root.join(format!("landuse-{spacing}")),
        spacing,
        1,
        Some(20),
        1.0,
        land_category,
    );
    let output = root.join(format!("static-{spacing}.nc"));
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
            "supersample_30s": 1,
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

#[test]
fn fine_cells_use_the_nearest_landuse_pixel() {
    let root = Scratch(std::env::temp_dir().join(format!(
        "rw-mpas-rrfs-static-landuse-{}",
        std::process::id()
    )));
    let root_path = &root.0;
    fs::create_dir(root_path).unwrap();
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
