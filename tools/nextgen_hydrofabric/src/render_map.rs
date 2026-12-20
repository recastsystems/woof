//! Output-boundary map binding from the sealed, collapsed routing raster.
use crate::{
    bundle::digest,
    weights::{Grid, Projection, RowOrder},
    Result,
};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::{fs, path::Path, time::Instant};

/// The catchments of the sealed network on the grid: the node each drains to and
/// the cells it overlaps (CSR), with the share of each cell it covers.
struct Catchments {
    downstream: Vec<i32>,
    node: Vec<i32>,
    offsets: Vec<u64>,
    cells: Vec<u32>,
    covered: Vec<f64>,
}

/// Cells of the map that lie on a lake, where a channel cell is not a river.
///
/// A network derived from terrain crosses a lake on straight flow paths over
/// its level surface, and the reaches that do so start on land as often as on
/// the lake, so no reach is a lake reach from end to end. The forecast's own
/// land mask says where the water is; the network says which water is a lake:
/// one that a channel begins on, its whole catchment being that water. The mask
/// calls a cell land while less than half of it is water, so such a catchment
/// may reach into a land cell, but not over more than half of it. A river wide
/// enough to be water on the grid has its banks draining to every channel that
/// begins beside it or on it, and stays drawn.
/// Breakage it prevents: diagonal channel lines across Lakes Michigan and Erie
/// on the 3 km Ohio streamflow map (2025-12-10T15Z).
fn lake_cells(net: &Catchments, water: &[bool], nx: usize) -> (Vec<bool>, usize) {
    let ny = water.len() / nx;
    let mut body = vec![0u32; water.len()]; // 0 land, else 1-based body of water
    let mut bodies = 0u32;
    let mut stack = Vec::new();
    for seed in 0..water.len() {
        if !water[seed] || body[seed] != 0 {
            continue;
        }
        bodies += 1;
        body[seed] = bodies;
        stack.push(seed);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % nx, i / nx);
            for v in y.saturating_sub(1)..(y + 2).min(ny) {
                for u in x.saturating_sub(1)..(x + 2).min(nx) {
                    let j = v * nx + u;
                    if water[j] && body[j] == 0 {
                        body[j] = bodies;
                        stack.push(j);
                    }
                }
            }
        }
    }
    let mut begins = vec![true; net.downstream.len()];
    for &d in &net.downstream {
        if d >= 0 {
            begins[d as usize] = false;
        }
    }
    let mut lake = vec![false; bodies as usize + 1];
    for (c, &node) in net.node.iter().enumerate() {
        if !begins[node as usize] {
            continue;
        }
        let own = net.offsets[c] as usize..net.offsets[c + 1] as usize;
        let mut on = std::collections::BTreeMap::new(); // body -> area, in cells
        let (mut total, mut most_of_a_land_cell) = (0f64, 0f64);
        for (&i, &covered) in net.cells[own.clone()].iter().zip(&net.covered[own]) {
            total += covered;
            match body[i as usize] {
                0 => most_of_a_land_cell = most_of_a_land_cell.max(covered),
                b => *on.entry(b).or_insert(0f64) += covered,
            }
        }
        if most_of_a_land_cell <= 0.5 {
            if let Some((&b, _)) = on.iter().find(|(_, &area)| area > 0.5 * total) {
                lake[b as usize] = true;
            }
        }
    }
    let lakes = lake.iter().filter(|&&l| l).count();
    (body.iter().map(|&b| lake[b as usize]).collect(), lakes)
}

/// One sealed array of the prepared network, checked against its SHA-256.
fn sealed(m: &Value, root: &Path, name: &str, dtype: &str) -> Result<Vec<u8>> {
    let field = &m["files"][name];
    if field["dtype"] != dtype {
        return Err(format!("map needs {name} as {dtype}").into());
    }
    let path = root.join(field["path"].as_str().ok_or_else(|| format!("{name} path"))?);
    if digest(&path)? != field["sha256"].as_str().ok_or_else(|| format!("{name} seal"))? {
        return Err(format!("map {name} SHA-256 differs").into());
    }
    Ok(fs::read(&path)?)
}

fn catchments(m: &Value, root: &Path, nodes: i64, grid: &Grid) -> Result<Catchments> {
    let cells = grid.nx as usize * grid.ny as usize;
    let cell_m2 = grid.dx * grid.dy;
    let i4 = |b: Vec<u8>| b.chunks_exact(4).map(|w| i32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>();
    let net = Catchments {
        downstream: i4(sealed(m, root, "downstream", "<i4")?),
        node: i4(sealed(m, root, "catchment_to_node", "<i4")?),
        offsets: sealed(m, root, "weights_offsets", "<u8")?
            .chunks_exact(8)
            .map(|w| u64::from_le_bytes(w.try_into().unwrap()))
            .collect(),
        cells: sealed(m, root, "weights_indices", "<u4")?
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect(),
        covered: sealed(m, root, "overlap_m2", "<f8")?
            .chunks_exact(8)
            .map(|w| f64::from_le_bytes(w.try_into().unwrap()) / cell_m2)
            .collect(),
    };
    if net.downstream.len() as i64 != nodes
        || net.downstream.iter().any(|&d| i64::from(d) >= nodes)
        || net.node.iter().any(|&n| n < 0 || i64::from(n) >= nodes)
        || net.offsets.len() != net.node.len() + 1
        || net.offsets.windows(2).any(|w| w[0] > w[1])
        || net.offsets.last() != Some(&(net.cells.len() as u64))
        || net.covered.len() != net.cells.len()
        || net.cells.iter().any(|&i| i as usize >= cells)
    {
        return Err("map catchment overlap differs from the routing grid or roster".into());
    }
    Ok(net)
}

/// `water`: the forecast's water cells on this grid, one byte per cell (1 water,
/// 0 land), south row first. Without it every channel cell is drawn.
pub fn prepare(manifest: &Path, output: &Path, water: Option<&Path>) -> Result<Value> {
    let started = Instant::now();
    let m: Value = serde_json::from_slice(&fs::read(manifest)?)?;
    let grid: Grid = serde_json::from_value(m["grid"].clone())?;
    let cells = (grid.nx as usize)
        .checked_mul(grid.ny as usize)
        .ok_or("map grid overflow")?;
    if grid.nx < 2 || grid.ny < 2 {
        return Err("map needs a two-dimensional grid".into());
    }
    let field = &m["files"]["channel_node"];
    if field["dtype"] != "<i4" || field["shape"] != json!([grid.ny, grid.nx]) {
        return Err("map needs the exact routing-grid channel raster".into());
    }
    let channel_path = manifest
        .parent()
        .ok_or("manifest parent")?
        .join(field["path"].as_str().ok_or("channel path")?);
    if digest(&channel_path)? != field["sha256"].as_str().ok_or("channel seal")? {
        return Err("map channel raster SHA-256 differs".into());
    }
    let mut bytes = fs::read(&channel_path)?;
    if bytes.len() != cells * 4 {
        return Err("map channel raster extent differs".into());
    }
    let nodes = m["files"]["node_ids"]["shape"][0]
        .as_u64()
        .ok_or("node roster size")? as i64;
    if bytes.par_chunks_exact(4).any(|b| {
        let i = i32::from_le_bytes(b.try_into().unwrap()) as i64;
        i < -1 || i >= nodes
    }) {
        return Err("map channel raster exceeds routing roster".into());
    }
    let open_water = match water {
        None => json!({"lakes": 0, "channel_cells_not_drawn": 0, "basis": "no forecast land mask given; every channel cell is drawn"}),
        Some(path) => {
            let mask = fs::read(path)?;
            if mask.len() != cells {
                return Err("map water mask extent differs from the routing grid".into());
            }
            let nx = grid.nx as usize;
            let mut rows = mask.chunks_exact(nx).collect::<Vec<_>>();
            if matches!(grid.row_order, RowOrder::NorthToSouth) {
                rows.reverse();
            }
            let wet = rows.concat().iter().map(|&b| b != 0).collect::<Vec<_>>();
            let net = catchments(&m, manifest.parent().ok_or("manifest parent")?, nodes, &grid)?;
            let (lake, lakes) = lake_cells(&net, &wet, nx);
            let mut blank = 0usize;
            for (cell, _) in bytes.chunks_exact_mut(4).zip(&lake).filter(|(_, &l)| l) {
                if cell != (-1i32).to_le_bytes() {
                    blank += 1;
                    cell.copy_from_slice(&(-1i32).to_le_bytes());
                }
            }
            json!({"lakes": lakes, "channel_cells_not_drawn": blank,
                "basis": "forecast water cells of every body of water that a channel begins on, its whole catchment being that water; rivers end at its shore"})
        }
    };
    // Each task owns a PROJ context; no context crosses worker threads.
    let coordinates = (0..cells)
        .into_par_iter()
        .chunks(4096)
        .map(|indices| -> Result<Vec<[f32; 2]>> {
            let p = Projection::new(&grid.crs, "EPSG:4326")?;
            indices
                .into_iter()
                .map(|i| {
                    let row = i / grid.nx as usize;
                    let south_row = match grid.row_order {
                        RowOrder::SouthToNorth => row,
                        RowOrder::NorthToSouth => grid.ny as usize - 1 - row,
                    };
                    let xy = [
                        grid.x0 + (i % grid.nx as usize) as f64 * grid.dx + grid.dx * 0.5,
                        grid.y0 + south_row as f64 * grid.dy + grid.dy * 0.5,
                    ];
                    let ll = p.transform(xy)?;
                    Ok([ll[1] as f32, ll[0] as f32])
                })
                .collect()
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    fs::create_dir(output)?;
    fs::write(output.join("channel_node.i32le"), bytes)?;
    for (axis, name) in [(0, "latitude.f32le"), (1, "longitude.f32le")] {
        fs::write(
            output.join(name),
            coordinates
                .iter()
                .flat_map(|ll| ll[axis].to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
    }
    let buffer = |name: &str, dtype: &str| json!({"path":output.join(name),"dtype":dtype});
    Ok(json!({"terrain":{"nx":grid.nx,"ny":grid.ny,
        "latitude":buffer("latitude.f32le","<f4"),"longitude":buffer("longitude.f32le","<f4"),
        "channel_node":buffer("channel_node.i32le","<i4")},
        "source_manifest":manifest,"channel_node_sha256":field["sha256"],"open_water":open_water,
        "scope":"rasterized prepared network, exact collapsed routing node order; no HAND or inundation inferred",
        "seconds":started.elapsed().as_secs_f64(),"parallelism":format!("{} Rayon workers, independent PROJ contexts",rayon::current_num_threads())}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sealed_channel_map_preserves_routing_indices_and_north_row_coordinates() {
        let root = std::env::temp_dir().join(format!("hydro-render-map-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let channel = [1i32, -1, 0, 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        fs::write(root.join("channel.bin"), &channel).unwrap();
        let m = json!({"grid":{"nx":2,"ny":2,"x0":0.,"y0":0.,"dx":1000.,"dy":1000.,"crs":"EPSG:3857","row_order":"north_to_south"},
            "files":{"node_ids":{"shape":[2]},"channel_node":{"path":"channel.bin","dtype":"<i4","shape":[2,2],"sha256":digest(&root.join("channel.bin")).unwrap()}}});
        let manifest = root.join("manifest.json");
        fs::write(&manifest, serde_json::to_vec(&m).unwrap()).unwrap();
        let receipt = prepare(&manifest, &root.join("map"), None).unwrap();
        assert_eq!(
            fs::read(root.join("map/channel_node.i32le")).unwrap(),
            channel
        );
        let values = |name| {
            fs::read(root.join(name))
                .unwrap()
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let lat = values("map/latitude.f32le");
        let lon = values("map/longitude.f32le");
        assert!(lat[0] > lat[2] && lon[1] > lon[0]);
        assert!((lon[0] - 0.0044915764).abs() < 1e-8);
        assert_eq!(receipt["terrain"]["nx"], 2);
        fs::write(root.join("channel.bin"), [0u8; 16]).unwrap();
        assert!(prepare(&manifest, &root.join("bad"), None)
            .unwrap_err()
            .to_string()
            .contains("SHA-256"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_lake_is_not_crossed_by_channels_and_rivers_stay_drawn() {
        // South row first. Water: a 4 x 3 lake (x 2..6, y 1..4) and, apart from
        // it, a river that is water on the grid for two cells (x 8, y 1..3).
        //   reach 0: land (y 2, x 0..2) into the lake, on across it to x 3
        //   reach 1: begins on the lake (y 1, x 2..4); only the lake drains to it,
        //            and 0.3 of a shore cell the land mask calls land
        //   reach 2: carries both across the lake to the shore and on over land
        //   reach 3: a brook whose one drawn cell is on the river (y 1), as is most
        //            of its catchment, but its bank drains to it
        //   reach 4: the river, down x 8
        let (nx, ny) = (10usize, 5usize);
        let at = |cells: &[(usize, usize)]| cells.iter().map(|&(x, y)| y * nx + x).collect::<Vec<_>>();
        let reaches = [
            at(&[(0, 2), (1, 2), (2, 2), (3, 2)]),
            at(&[(2, 1), (3, 1)]),
            at(&[(4, 2), (5, 2), (6, 2), (7, 2)]),
            at(&[(8, 1)]),
            at(&[(8, 0), (8, 2), (8, 3), (8, 4)]),
        ];
        let mut cells = vec![-1i32; nx * ny];
        for (node, own) in reaches.iter().enumerate() {
            for &i in own {
                cells[i] = node as i32
            }
        }
        let mut overlap = reaches.clone().map(|own| own.into_iter().map(|i| (i, 1.0)).collect::<Vec<_>>());
        overlap[1].push((2, 0.3));
        overlap[3].push((nx + 9, 0.8));
        let mut water = vec![0u8; nx * ny];
        for i in (1..4).flat_map(|y| (2..6).map(move |x| y * nx + x)).chain([nx + 8, 2 * nx + 8]) {
            water[i] = 1
        }
        let mut want = cells.clone();
        for i in at(&[(2, 2), (3, 2), (2, 1), (3, 1), (4, 2), (5, 2)]) {
            want[i] = -1
        }
        let bytes = |v: &[i32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        for order in ["south_to_north", "north_to_south"] {
            let root = std::env::temp_dir().join(format!("hydro-lake-map-{order}-{}", std::process::id()));
            fs::create_dir(&root).unwrap();
            let row = |i: usize| if order == "south_to_north" { i } else { (ny - 1 - i / nx) * nx + i % nx };
            let laid = |v: &[i32]| bytes(&(0..v.len()).map(|i| v[row(i)]).collect::<Vec<_>>());
            let (sealed, drawn) = (laid(&cells), laid(&want));
            let offsets = overlap.iter().scan(0u64, |n, own| { *n += own.len() as u64; Some(*n) });
            for (name, data) in [
                ("channel_node", sealed.clone()),
                ("downstream", bytes(&[2, 2, -1, 4, -1])),
                ("catchment_to_node", bytes(&[0, 1, 2, 3, 4])),
                ("weights_offsets", std::iter::once(0).chain(offsets).flat_map(u64::to_le_bytes).collect()),
                ("weights_indices", overlap.iter().flatten().flat_map(|&(i, _)| (row(i) as u32).to_le_bytes()).collect()),
                ("overlap_m2", overlap.iter().flatten().flat_map(|&(_, share)| (share * 1e6f64).to_le_bytes()).collect()),
            ] {
                fs::write(root.join(name), data).unwrap();
            }
            let file = |name: &str, dtype: &str| json!({"path":name,"dtype":dtype,"shape":[ny,nx],"sha256":digest(&root.join(name)).unwrap()});
            let m = json!({"grid":{"nx":nx,"ny":ny,"x0":0.,"y0":0.,"dx":1000.,"dy":1000.,"crs":"EPSG:3857","row_order":order},
                "files":{"node_ids":{"shape":[5]},"channel_node":file("channel_node","<i4"),"downstream":file("downstream","<i4"),
                "catchment_to_node":file("catchment_to_node","<i4"),"weights_offsets":file("weights_offsets","<u8"),
                "weights_indices":file("weights_indices","<u4"),"overlap_m2":file("overlap_m2","<f8")}});
            let manifest = root.join("manifest.json");
            fs::write(&manifest, serde_json::to_vec(&m).unwrap()).unwrap();
            let mask = root.join("water.u8");
            fs::write(&mask, &water).unwrap();
            let receipt = prepare(&manifest, &root.join("map"), Some(mask.as_path())).unwrap();
            assert_eq!(fs::read(root.join("map/channel_node.i32le")).unwrap(), drawn, "{order}");
            assert_eq!(receipt["open_water"]["lakes"], 1);
            assert_eq!(receipt["open_water"]["channel_cells_not_drawn"], 6);
            // The routing raster itself is not edited.
            assert_eq!(fs::read(root.join("channel_node")).unwrap(), sealed);
            // All land: the map is the sealed raster, byte for byte.
            fs::write(&mask, vec![0u8; nx * ny]).unwrap();
            prepare(&manifest, &root.join("land"), Some(mask.as_path())).unwrap();
            assert_eq!(fs::read(root.join("land/channel_node.i32le")).unwrap(), sealed);
            fs::write(&mask, [0u8; 3]).unwrap();
            assert!(prepare(&manifest, &root.join("bad"), Some(mask.as_path())).unwrap_err().to_string().contains("extent"));
            fs::remove_dir_all(root).unwrap();
        }
    }
}
