#!/usr/bin/env bash
# Private engine source copy only. Never patches the supplied engine checkout.
set -euo pipefail
engine=$(cd "${1:?read-only engine source}" && pwd)
out=$(mkdir -p "${2:?private build output}" && cd "$2" && pwd)
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# Copy the same vendored dependency graph as build_s2s_renderer.sh, then
# build the extended renderer and its ensemble sibling together once.
python3 - "$engine" "$out/source" <<'PY'
from pathlib import Path
import shutil, sys
engine, dest = map(Path, sys.argv[1:])
# Cargo resolves the workspace's WRF surface members even for an MPAS target.
for name in ('rustwx', 'grib1_bridge', 'region_global_dealias', 'rw_wps'):
    source = engine / 'tools' / name
    def ignore(directory, names):
        ignored = shutil.ignore_patterns('.git', '.env', '.env.*')(directory, names)
        if Path(directory) == source:
            ignored.add('target')
        return ignored
    shutil.copytree(source, dest / 'tools' / name, dirs_exist_ok=True,
                    symlinks=True, ignore=ignore)
shutil.copy2(engine / 'pyproject.toml', dest / 'pyproject.toml')
# woof 2.9.4's rustwx crates embed files from outside tools/ (include_str!/include_bytes!, e.g.
# static-fields reads woof/authorities/sfire-input-fields.v1.json, rw-wrfbatch reads
# woof/data/hubwind_products.json); without them the workspace does not compile. Copy exactly the
# embedded files, resolved from each source file, that lie in the engine tree outside the copied tools.
import re
embed = re.compile(r'include_(?:str|bytes)!\(\s*"([^"]+)"\s*\)')
for rs in sorted((engine / 'tools').rglob('*.rs')):
    if 'target' in rs.relative_to(engine).parts:
        continue
    for relative in embed.findall(rs.read_text(errors='replace')):
        target = (rs.parent / relative).resolve()
        try:
            inside = target.relative_to(engine.resolve())
        except ValueError:
            continue
        if inside.parts[0] != 'tools' and target.is_file():
            (dest / inside).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, dest / inside)
PY
# Renderer capability patches apply in number order (0002 energy scales, then
# 0003 wind/tercile, which is cut against the energy ABI line), each only when
# the engine source lacks it. Without 0002 the S2S energy route refuses the
# installed renderer ("renderer lacks s2s-energy-scales", woof.hex.s2s_energy).
products="$out/source/tools/rustwx/crates/rw-wrfbatch/src/ensemble_products.rs"
if ! grep -q s2s-energy-scales "$products"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0002-s2s-energy-scales.patch")
fi
if ! grep -q s2s-wind-terciles "$products"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0003-rw-wrfbatch-s2s-wind-terciles.patch")
fi
# Southern-hemisphere wind barbs (render-anywhere item 13, 22 Nov 2026): every barb south of the equator had its
# feathers on the northern-hemisphere side. Applied only when the engine source lacks it.
if ! grep -q draw_wind_barb_sided "$out/source/tools/rustwx/crates/rustwx-render/src/draw.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0005-rw-wrfbatch-southern-hemisphere-barbs.patch")
fi
# Whole-globe maps drawn about a caller-named central meridian (render-anywhere item 24, 22 Nov 2026): a fine region
# on the date line was split across the globe's two edges.
if ! grep -q GLOBE_CENTRAL_MERIDIAN_ENV "$out/source/tools/rustwx/crates/rustwx-products/src/direct/projection.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0006-rw-wrfbatch-globe-central-meridian.patch")
fi
# Render anywhere, round 2 (22 Nov 2026): fixed physical ladders wide enough for the planet (precipitable water and
# 2 m dewpoint resolved in the Arctic, terrain to 9,000 m), units by place (metric outside the United States;
# RUSTWX_UNITS, RUSTWX_UNITS_PLACE), a smooth below-ground mask on pressure levels and isotherms, no isobars over
# ground above 1,500 m (RUSTWX_MSLP_TERRAIN_MASK_M), dashed isotherms on a narrow-range 2 m temperature map, place
# names anywhere (Natural Earth 10 m populated places; RUSTWX_PLACE_NAMES), rivers when the basemap holds them,
# streamlines dropped under barbs on every canvas, and southern barbs in soundings and meteograms (rw_hex_points).
if ! grep -q UNITS_PLACE_ENV "$out/source/tools/rustwx/crates/rustwx-products/src/plot_design.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0007-renderer-render-anywhere-round2.patch")
fi
# Render anywhere, round 3 (22 Nov 2026; engine patch 0008, see build_s2s_renderer.sh). THE BREAKAGE THIS PREVENTS
# (render-anywhere item 51, round 4): this recipe, which builds the pinned renderer, stopped at 0007, so a pin rebuilt
# from it would have lacked every round-3 fix (metric soundings, summit charts, cyclonic helicity, SST and sea ice).
if ! grep -q compute_var_cyclonic "$out/source/tools/rustwx/crates/rw-wrfbatch/src/wrf_process.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0008-renderer-render-anywhere-round3.patch")
fi
# Render anywhere, round 4 (22 Nov 2026; engine patch 0009, see build_s2s_renderer.sh): the CF door colours a recipe
# row on the ladder of its own units and keeps a scale's mask_below. THE BREAKAGE THIS PREVENTS: the two round-4
# branches each extended one recipe, so a pin rebuilt from this one would have lacked 0009 (the CF door would draw a
# degrees C row on the US ladder again, item 62).
if ! grep -q unit_system_of_fill_units "$out/source/tools/rustwx/crates/rustwx-products/src/direct.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0009-renderer-render-anywhere-round4-cf-units.patch")
fi
# Render anywhere, round 4 (22 Nov 2026): the sea ice and the sea-surface temperature masked over land as one smooth
# polygon with their nearest water value under it (no square holes, no false ice edge on every coast), the pack in
# its own navy colours and the title in per cent, the view's name and spacing in every `var:` map title, windowed
# maps (the wind swath) drawn with the hourly maps' overlays (a cyclone's track), a narrow frame and its colour bar
# centred on the canvas, the simulated IR read from the converter's cell field when the frame carries it (IR_TB),
# a 600 hPa temperature / height / winds recipe (in the engine itself since woof 3.0.14, so this patch no longer
# carries it), southern helicity maps
# saying they are cyclonic positive, and the click-sounding window (sharppyrs) leaving out storm motion and
# helicity over ground above 3,000 m with no CAPE.
if ! grep -q mask_land_on_water_only_plane "$out/source/tools/rustwx/crates/rustwx-products/src/direct/rendering.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0010-renderer-render-anywhere-round4.patch")
fi
# Render anywhere, round 5 (22 Nov 2026): the click-sounding window (sharppyrs, rw_soundings) reckons storm motion
# and helicity on the left mover south of the equator, cyclonic positive, as the products door does (item 69); the
# meteogram's precipitation bars inside their own interval and the frame (item 68); no H or L over a narrow
# sea-level pressure extremum held up by ground above 300 m (island mountains at night), nor on a field that spans
# less than one contour interval across the view; a south polar map's
# receipt extent in metres on the map (item 49 b, with the map kit's and the site's readers); and the CF door
# reading a grid that crosses 180 as one contiguous axis, and a grid whose first columns are uneven (items 67, 48).
if ! grep -q "fn order_row" "$out/source/tools/rustwx/crates/rw-wrfbatch/src/cf_grid.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0011-renderer-render-anywhere-round5.patch")
fi
# The release renderer takes the same store and tile patches as build_s2s_renderer.sh (0012-0015). THE BREAKAGE THIS
# PREVENTS: they were in that recipe only, so the wheel's renderer (this recipe, through build_engine_bridges.sh)
# would have shipped without the kept store's bare frames and repairs, and without the tile writer.
# The store is the record (23 Nov 2026; engine patch 0012): any product of a kept store drawn as a bare
# equirectangular frame (rw_wrfbatch --bare-frame W,E,S,N, with --bare-inside and --bare-under to lay a mesh's tiers
# finest over coarsest), and a kept store fed one hour at a time (RUSTWX_INCREMENTAL_RUN; the snowfall windows, which
# are integrated over consecutive frames at import, left out by name). THE BREAKAGE THIS PREVENTS: a globe's frames
# came from a one-off Python regrid of the raw files drawn on a stand-in box, and a hex run's store could grow only
# while every converted frame of the run stayed on disk, so none was kept.
if ! grep -q "pub mod bare_frame" "$out/source/tools/rustwx/crates/rustwx-render/src/lib.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0012-renderer-store-is-the-record.patch")
fi
# The store is the record, repair (24 Nov 2026; engine patch 0013): a geographic map's inverse raster drawn in the
# family the map is drawn in (a 9.3 km tier's 603 maps came out one flat colour), the model's own diag fields standing
# in for the planes a diag-only frame cannot compute (sea-level pressure, precipitable water, 1 km reflectivity, the
# chart levels, 2 m dewpoint and humidity), a derived refusal naming the plane it lacks, and a composed canvas listed
# as having no bare frame. Applied only when the engine source lacks it.
if ! grep -q "fn presentation_inverse_raster" "$out/source/tools/rustwx/crates/rustwx-products/src/direct/projection.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0013-renderer-store-repair.patch")
fi
# The store is the record, repair 2 (24 Nov 2026; engine patch 0014): a diag-only frame reduced to sea level by the
# history route's own reduction (NCEP Shuell from the T2/TH2M surface pressure and the lowest level's temperature and
# dewpoint; the model's own mslp read 2 to 3 hPa low over high ground) and its chart humidity taken over water from
# the level's temperature and dewpoint (the model's relhum, over ice in cold air, read up to 165 %); the heavy
# family's raw planes listed as heavy, so nothing of it is drawn by default; and woof 3.0.6's smoothing of sea-level
# pressure over high ground (rustwx-calc mslp_smoothing.rs, byte for byte). Applied only when the source lacks it.
if ! grep -q "fn rh_over_water_from_dewpoint" "$out/source/tools/rustwx/crates/rw-wrfbatch/src/wrf_process.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0014-renderer-store-repair2.patch")
fi
# Data tiles drawn cell for cell (24 Nov 2026; engine patch 0015): the renderer's tile writer (rw-wxtiles:
# RW_OUTPUTS=tiles beside or instead of each PNG, from the same finished request and colour bands; `rw_wxtiles pack`
# joins a run's views), with RW_TILES_CELLS reading a hex store's mesh cells so that every texel a cell covers holds
# that cell's value (woof.hex.store_tiles, `woof hex tiles`). THE BREAKAGE THIS PREVENTS (18Z live cycle): the
# globe's tiles of a 2.25 km mesh were read bilinearly from 1.86 km grids, so every cell showed about five values.
# Written against 0012-0014; applied only when the source lacks it.
if ! grep -qs "RW_TILES_CELLS" "$out/source/tools/rustwx/crates/rw-wxtiles/src/sink.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0015-renderer-data-tiles-cells.patch")
fi
# Each cell takes the texel at its own centre (25 Nov 2026; engine patch 0016, the engine's globe cells change
# 774dad61cd): a texel that holds exactly one cell's centre is read at that cell's point, so a globe that reads a
# cell at its centre (the cell centres beside the manifest, run.cells) reads the cell's own value at every level a
# view writes. THE BREAKAGE THIS PREVENTS (18Z mesh, F022): read at each cell's centre, 3 % of the cells of the
# transition tiers showed a neighbour's value. Written against 0015; applied only when the source lacks it.
if ! grep -qs "texels_cell_centre" "$out/source/tools/rustwx/crates/rw-wxtiles/src/texmap.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0016-renderer-data-tiles-centre-texel.patch")
fi
# The globe line (27 Nov 2026; engine patch 0017: the engine's globe work since 0016's source, 774dad61cd, to
# feat/globe-demo-rows 5eada88f78 merged with feat/globe-sections-integrated 06fc2e6682, ported onto 0002-0016):
# the store's keep profiles and --keep-planes, the packer's reader rule (`pack --inside`) and whole-Earth highs and
# lows, contour planes read between grid points, the six named-only chart rows, one style a plane for a run's tiles,
# the native model levels (`rw_wxtiles levels`), the column companion (rw_mpas_columns) and the hex path walker
# (rw_hexpath). THE BREAKAGE THIS PREVENTS (hex 0.7.0 candidate): the wheel's renderer and packer predated all of
# it, so an installed hex packed every globe without the seam fix, kept every plane the old way and had no chart
# rows, levels, cross sections or soundings columns. Written against 0016; applied only when the source lacks it.
if ! grep -qs "pub fn pack_all_read" "$out/source/tools/rustwx/crates/rw-wxtiles/src/pack.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0017-renderer-globe-line.patch")
fi
# The sounding code's defect fixes (28 Nov 2026; engine patches 0018-0022, each written against the one before and
# applied only when the source lacks it). THE BREAKAGE THEY PREVENT: the renderer family was the v2.9.12 parcel code,
# so a hex user's soundings, CIN maps and composites kept the defects the engine has since fixed:
# 0018 (engine fix/2913-cin-dominant-layer): CAPE, CIN, LFC and EL are the dominant buoyant layer's, CIN is the negative
#   area from the parcel's start to that LFC and missing without an LFC (a shallow cloud on a lake shore printed CIN
#   -1,467 J/kg: SHARPpy's sum of the stable air above its top), on the soundings, the CIN planes and maps, the
#   effective inflow layer and the composites; every sounding carries the legend line naming it.
# 0019 (engine fix/308-el-dominant-and-cin-note): the EL maps and planes are the same dominant layer's (they gave the
#   top of a thin layer aloft), and an all-missing CIN, LFC or EL map says no parcel reaches its LFC.
# 0020 (engine globe-one): a saturated parcel has its LCL and LFC heights; a layer whose EL is not above its LFC, or
#   with no positive area, is no buoyant layer.
# 0021 (engine globe-one): the skew-T shades CIN only from the start to the LFC and CAPE only from the LFC to the EL;
#   a parcel with no LFC is not shaded (every stable layer to 100 hPa was drawn as CIN under a table reading "--").
# 0022 (engine globe-one): a sounding taken against the left mover keeps the true right mover in the Bunkers right row
#   of the board and the tables; the left row names itself as the storm motion (the left mover was printed twice).
if ! grep -qs "pub fn composite_cin" "$out/source/tools/rustwx/vendor/sharprs/src/params/cape.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0018-renderer-cin-dominant-layer.patch")
fi
if ! grep -qs "fn cape_cin_lfc_el_core" "$out/source/tools/rustwx/vendor/crates-io/wrf-core/src/met/thermo.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0019-renderer-el-dominant-layer-and-empty-notes.patch")
fi
if ! grep -qs "fn test_layer_with_el_under_lfc_is_not_a_layer" "$out/source/tools/rustwx/vendor/sharprs/src/params/cape.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0020-renderer-parcel-layer-guards.patch")
fi
if ! grep -qs "fn buoyancy_fill_plan" "$out/source/tools/rustwx/vendor/sharppyrs/src/skewt.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0021-renderer-skewt-fill-to-lfc-and-el.patch")
fi
if ! grep -qs "pub fn motion_row" "$out/source/tools/rustwx/crates/rw-soundings/src/analysis.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0022-renderer-left-mover-keeps-right-mover.patch")
fi
# 0023 (engine globe values, 2809328890; written against 0022, applied only when the source lacks it): the mixed-layer
# parcel takes the pressure-weighted means of its lowest 100 hPa. THE BREAKAGE IT PREVENTS: SHARPpy's "exact" mean
# averaged the level values, so on a model column with many thin levels near the ground the lowest air counted many
# times over: mixed-layer CAPE read about 1.16 times a mass-weighted parcel on 127 levels, on the soundings' ML row.
if ! grep -qs "fn layer_mean" "$out/source/tools/rustwx/vendor/sharprs/src/params/cape.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0023-renderer-mixed-layer-mass-weighted.patch")
fi
# 0024 (hex 0.7.0, written against 0023, applied only when the source lacks it): the maps' mixed-layer parcel (wrf-core
# get_mixed_layer_parcel: the CAPE, CIN, LCL, LFC and EL maps, the composites and the points renderer) takes the same
# pressure-weighted means of potential temperature and mixing ratio as the soundings' routine (0023). THE BREAKAGE IT
# PREVENTS: the maps kept SHARPpy's 1-2-1 mean of level values and the mixing ratio of the mean dewpoint, so the ML
# CAPE of one point differed between its map and its sounding.
if ! grep -qs "mod tests_mixed_layer_parcel" "$out/source/tools/rustwx/vendor/crates-io/wrf-core/src/met/thermo.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0024-renderer-mixed-layer-mass-weighted-maps.patch")
fi
# 0025 (hex 0.7.0, written against 0024, applied only when the source lacks it): one parcel. wrf-core's
# cape_cin_lfc_el_core (every CAPE, CIN, LCL, LFC and EL map and the composites) lifts the click soundings' parcel
# (sharprs parcelx, operation for operation, on the column's own levels), rw_hex_points takes its CAPE and CIN from
# it, and rw_soundings lifts a lone member's column on its own levels. THE BREAKAGE IT PREVENTS: three lifting
# routines (the maps' 10 hPa pressure steps, the points' MetPy moist adiabat, the soundings' SHARPpy trace on a
# 25 hPa ladder), so one column read three CAPEs; the point sounding's mixed-layer CAPE was a median 84 J/kg from
# the click sounding's of the same column.
if ! grep -qs "mod sharppy" "$out/source/tools/rustwx/vendor/crates-io/wrf-core/src/met/thermo.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0025-renderer-one-parcel.patch")
fi
# 0026 (hex 0.7.4, applied only when the source lacks it): a mesh cell is outlined only when its smaller side has
# room for the outline. THE BREAKAGE IT PREVENTS (woof hex 0.7.3): on a whole-globe map of a 60 km global mesh the
# map stretches each cell east-west by 1/cos(latitude), so poleward of about 35 degrees every cell was outlined and
# the outline covered its colour; the mesh: maps showed only dark mesh lines outside a band about the equator.
if ! grep -qs "fn ring_smaller_side" "$out/source/tools/rustwx/crates/rustwx-render/src/mesh_cells.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0026-renderer-mesh-outline-room.patch")
fi
python3 - "$root" "$out/source" <<'PY'
from pathlib import Path
import shutil, sys
root, dest = map(Path, sys.argv[1:])
crate = dest / 'tools/rustwx/crates/rw-wrfbatch/src'
shutil.copy2(root / 'tools/s2s_renderer/s2s_diagnostics.rs', crate / 's2s_diagnostics.rs')
library = crate / 'lib.rs'
if 'pub mod s2s_diagnostics;' not in library.read_text():
    library.write_text(library.read_text() + '\npub mod s2s_diagnostics;\n')
main = crate / 'main.rs'
source = main.read_text()
hook = '''    if let Some(result) = rw_wrfbatch::s2s_diagnostics::try_cli(&std::env::args().skip(1).collect::<Vec<_>>()) {
        return match result { Ok(()) => ExitCode::SUCCESS, Err(message) => { eprintln!("FAILED\\t{message}"); ExitCode::FAILURE } };
    }
'''
if 'rw_wrfbatch::s2s_diagnostics::try_cli' not in source:
    marker = 'fn main() -> ExitCode {\n'
    if source.count(marker) != 1:
        raise SystemExit('S2S renderer source main hook differs from the checked contract')
    main.write_text(source.replace(marker, marker + hook))
PY
(cd "$out/source/tools/rustwx"
cargo build --config "profile.release.package.rw-wrfbatch.codegen-units=${CARGO_BUILD_JOBS:-14}" --locked --release -p rw-wrfbatch --bin rw_wrfbatch --bin rw_ensbatch --bin rw_hex_points -j "${CARGO_BUILD_JOBS:-14}")
# The soundings and meteograms are drawn by rw_hex_points from the same source (render-anywhere item 40).
cp "${CARGO_TARGET_DIR:-$out/source/tools/rustwx/target}/release/rw_hex_points" "$out/rw_hex_points"
# The site's click-sounding window (rw_soundings) from the same patched source (item 51 step 4; see
# build_s2s_renderer.sh). Its own cargo call, so the pinned renderer's bytes do not move.
(cd "$out/source/tools/rustwx"
cargo build --locked --release -p rw-soundings --bin rw_soundings -j "${CARGO_BUILD_JOBS:-14}")
cp "${CARGO_TARGET_DIR:-$out/source/tools/rustwx/target}/release/rw_soundings" "$out/rw_soundings"
# The tile packer (rw_wxtiles) from the same patched source, in its own cargo call so the renderer's bytes do not move.
(cd "$out/source/tools/rustwx"
cargo build --locked --release -p rw-wxtiles --bin rw_wxtiles -j "${CARGO_BUILD_JOBS:-14}")
cp "${CARGO_TARGET_DIR:-$out/source/tools/rustwx/target}/release/rw_wxtiles" "$out/rw_wxtiles"
# The level planes' column companion (cross sections and native soundings, woof.hex.store_columns) and the hex path
# walker (the cells a section crosses), from the same patched source so their styles are the packer's, in their own
# cargo call so the renderer's and the packer's bytes do not move.
(cd "$out/source/tools/rustwx"
cargo build --locked --release -p rw-columns -p rw-hexpath --bin rw_mpas_columns --bin rw_hexpath -j "${CARGO_BUILD_JOBS:-14}")
cp "${CARGO_TARGET_DIR:-$out/source/tools/rustwx/target}/release/rw_mpas_columns" "$out/rw_mpas_columns"
cp "${CARGO_TARGET_DIR:-$out/source/tools/rustwx/target}/release/rw_hexpath" "$out/rw_hexpath"
for binary in rw_wrfbatch rw_ensbatch; do
  cp "${CARGO_TARGET_DIR:-$out/source/tools/rustwx/target}/release/$binary" "$out/$binary"
  "$out/$binary" --ensemble-products-abi > "$out/$binary.abi"
  grep -q s2s-window "$out/$binary.abi"
  grep -q global-ensemble-projection "$out/$binary.abi"
  grep -q s2s-wind-terciles "$out/$binary.abi"
  grep -q s2s-energy-scales "$out/$binary.abi"
done
cmp "$out/rw_wrfbatch.abi" "$out/rw_ensbatch.abi"
# THE BREAKAGE THIS PREVENTS: the default S2S run (ocean prognostic) renders its ocean maps through the
# bundled renderer's CF route; a renderer built from an engine source without the physical-scale CF grid
# (woof 2.9.3 line, aaec6b4b) made every default `woof hex s2s` run refuse at the ocean maps
# (woof.hex.ocean_products.physical_renderer). Refuse such a source here, at build time.
"$out/rw_wrfbatch" --cf unused --help 2>&1 | grep -q "CF physical-scale-v1" || {
  echo "rw_wrfbatch from $engine lacks CF physical-scale-v1; build from an engine source that carries it" >&2; exit 1; }
"$out/rw_wrfbatch" --s2s-diagnostics-abi > "$out/s2s-renderer.abi"
grep -q latitude-time "$out/s2s-renderer.abi"
# Build the small native reducer in its own workspace to keep engine table
# changes out of a lane that only appends diagnostics.
# Its target lives in the build output: build_engine_bridges.sh mounts this tree read-only.
cargo build --locked --release --manifest-path "$root/tools/rustwx/Cargo.toml" -p rw-s2s -j "${CARGO_BUILD_JOBS:-14}" \
  --target-dir "${CARGO_TARGET_DIR:-$out/reducer-target}"
cp "${CARGO_TARGET_DIR:-$out/reducer-target}/release/rw_s2s" "$out/rw_s2s"
python3 - "$root" "$out" <<'PY'
import hashlib, json, pathlib, sys
root, out = map(pathlib.Path, sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
value = {'schema': 'gpuwm-hex.s2s-diagnostics-build/v1',
         'renderer_source_sha256': sha(root / 'tools/s2s_renderer/s2s_diagnostics.rs'),
         'engine_version_declaration_sha256': sha(out / 'source/pyproject.toml'),
         'engine_renderer_main_sha256': sha(out / 'source/tools/rustwx/crates/rw-wrfbatch/src/main.rs'),
         'engine_renderer_library_sha256': sha(out / 'source/tools/rustwx/crates/rw-wrfbatch/src/lib.rs'),
         'reducer_lock_sha256': sha(root / 'tools/rustwx/Cargo.lock'),
         'reducer_sources': {str(p.relative_to(root)):sha(p) for p in sorted(
             (root/'tools/rustwx/crates/rw-s2s').rglob('*.rs'))},
         'rw_wrfbatch_sha256': sha(out / 'rw_wrfbatch'), 'rw_s2s_sha256': sha(out / 'rw_s2s'),
         'ensemble_products_source_sha256': sha(out / 'source/tools/rustwx/crates/rw-wrfbatch/src/ensemble_products.rs'),
         'abi': (out / 's2s-renderer.abi').read_text().strip()}
(out / 's2s-build-receipt.json').write_text(json.dumps(value, indent=2) + '\n')
record = {'schema':'gpuwm-hex.s2s-renderer-build/v1',
          'sha256':sha(out/'rw_wrfbatch'), 'bytes':(out/'rw_wrfbatch').stat().st_size,
          'recipe_sha256':sha(root/'tools/build_s2s_diagnostics.sh'),
          'patches':{p.name:sha(p) for p in sorted((root/'docs/s2s/engine-patches').glob('*.patch'))},
          'abi':(out/'rw_wrfbatch.abi').read_text().strip(),
          'ensemble_renderer':{'filename':'rw_ensbatch', 'sha256':sha(out/'rw_ensbatch'),
              'bytes':(out/'rw_ensbatch').stat().st_size,
              'abi':(out/'rw_ensbatch.abi').read_text().strip()},
          'diagnostics':value,
          # Built from the same patched source (render-anywhere item 51): setup.py ships rw_hex_points beside
          # rw_wrfbatch by this hash, and the site's worker takes rw_soundings by its own.
          'points_renderer':{'filename':'rw_hex_points', 'sha256':sha(out/'rw_hex_points'),
              'bytes':(out/'rw_hex_points').stat().st_size},
          'click_soundings':{'filename':'rw_soundings', 'sha256':sha(out/'rw_soundings'),
              'bytes':(out/'rw_soundings').stat().st_size},
          # The data-tile packer (woof.hex.store_tiles): setup.py ships it beside rw_wrfbatch by this hash.
          'tile_packer':{'filename':'rw_wxtiles', 'sha256':sha(out/'rw_wxtiles'),
              'bytes':(out/'rw_wxtiles').stat().st_size},
          # The column companion and the path walker (woof.hex.store_columns, `woof hex levels --columns`):
          # setup.py ships both beside rw_wrfbatch by these hashes.
          'section_columns':{'filename':'rw_mpas_columns', 'sha256':sha(out/'rw_mpas_columns'),
              'bytes':(out/'rw_mpas_columns').stat().st_size},
          'hex_path':{'filename':'rw_hexpath', 'sha256':sha(out/'rw_hexpath'),
              'bytes':(out/'rw_hexpath').stat().st_size}}
(out/'provenance.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
PY
