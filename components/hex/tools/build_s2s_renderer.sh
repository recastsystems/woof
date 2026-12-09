#!/usr/bin/env bash
# Build the S2S renderer in a private copy. ENGINE_SOURCE remains read-only.
set -euo pipefail
engine=$(cd "${1:?engine source}" && pwd)
out=$(mkdir -p "${2:?build output}" && cd "$2" && pwd)
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python3 - "$engine" "$out" <<'PY'
import pathlib, shutil, sys
engine, out = map(pathlib.Path, sys.argv[1:])
# Cargo resolves the workspace's WRF surface members even for an MPAS target.
for name in ('rustwx', 'grib1_bridge', 'region_global_dealias', 'rw_wps'):
    source = engine / 'tools' / name
    def ignore(directory, names):
        ignored = shutil.ignore_patterns('.git', '.env', '.env.*')(directory, names)
        # cc/src/target is checked-in Rust source, not Cargo output.
        if pathlib.Path(directory) == source:
            ignored.add('target')
        return ignored
    shutil.copytree(source, out / 'source/tools' / name,
                    dirs_exist_ok=True, symlinks=True,
                    ignore=ignore)
# Current bridge build scripts read the engine's project version declaration.
shutil.copy2(engine / 'pyproject.toml', out / 'source/pyproject.toml')
# woof 2.9.4's rustwx crates embed files from outside tools/ (include_str!/include_bytes!: rustwx-models reads
# woof/authorities/rw-wps-archive-layouts.v1.json, rw-wrfbatch woof/data/hubwind_products.json). Without them
# the workspace does not compile (render-anywhere verify, 22 Nov 2026: this recipe stopped at rustwx-models).
# Copy exactly the embedded files that lie in the engine tree outside the copied tools, as
# build_s2s_diagnostics.sh does.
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
            (out / 'source' / inside).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, out / 'source' / inside)
PY
patch -d "$out/source" -p1 --forward < "$root/docs/s2s/engine-patches/0002-s2s-energy-scales.patch"
# Both historical renderer patches are integrated in current engine sources.
# Reapplying them aborts under set -e before Cargo even runs. Build the supplied
# integrated source with the wind/tercile and energy scale patches; the executable capability checks below still reject stale
# sources that lack the S2S scales or matching global raster transform.
# Apply only the added wind/tercile capability, in this private source copy.
if ! grep -q s2s-wind-terciles "$out/source/tools/rustwx/crates/rw-wrfbatch/src/ensemble_products.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0003-rw-wrfbatch-s2s-wind-terciles.patch")
fi
# The composite map draws the model's own REFC (an MPAS run's refl10cm_max) when a frame has no REFL_10CM volume.
if ! grep -q "native REFC" "$out/source/tools/rustwx/crates/rw-wrfbatch/src/wrf_process.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0004-rw-wrfbatch-native-refc-composite.patch")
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
# Render anywhere, round 3 (22 Nov 2026): soundings and meteograms in the place's units, a summit's chart slid up to
# its ground with surface pressure and no storm read-outs over high ground with no CAPE, a most-unstable CAPE never
# under the surface one, helicity maps (SRH, EHI, fixed STP) cyclonic in either hemisphere and the sounding's helicity
# the map's own number, a warm metric 2 m temperature ladder with distinct hues, sea-surface temperature and sea-ice
# concentration maps, the snow level in metres outside the US, Mercator for a latitude-longitude grid about the
# equator, and the click-sounding window (sharppyrs) slid up to its ground.
if ! grep -q compute_var_cyclonic "$out/source/tools/rustwx/crates/rw-wrfbatch/src/wrf_process.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0008-renderer-render-anywhere-round3.patch")
fi
# Render anywhere, round 4 (22 Nov 2026): the CF door draws a production recipe's row on the ladder of the units its
# values are in (degrees C and mm take the metric ladders, so the map kit's metric maps wear the engine's colours,
# render-anywhere item 62), and a CF scale's mask_below is kept (dry cells blank, not the first band).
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
# Each cell takes the texel at its own centre (25 Nov 2026; engine patch 0016, the engine's globe products change
# 774dad61cd): a texel that holds exactly one cell's centre is read at that cell's point, so a globe that reads a
# cell at its centre (the cell centres beside the manifest, run.cells) reads the cell's own value at every level a
# view writes. THE BREAKAGE THIS PREVENTS (18Z mesh, F022): read at each cell's centre, 3 % of the cells of the
# transition tiers showed a neighbour's value. Written against 0015; applied only when the source lacks it.
if ! grep -qs "texels_cell_centre" "$out/source/tools/rustwx/crates/rw-wxtiles/src/texmap.rs"; then
  (cd "$out/source" && patch -p1 < "$root/docs/s2s/engine-patches/0016-renderer-data-tiles-centre-texel.patch")
fi
# Cargo discovers .cargo/config.toml from cwd, not --manifest-path. This
# workspace's config points every external dependency at its vendored source.
(cd "$out/source/tools/rustwx"
cargo build --manifest-path "$out/source/tools/rustwx/Cargo.toml" \
  --target-dir "${CARGO_TARGET_DIR:-$out/target}" --release --locked \
  -j "${CARGO_BUILD_JOBS:-$(nproc)}" -p rw-wrfbatch --bin rw_wrfbatch --bin rw_ensbatch --bin rw_hex_points)
# The soundings and meteograms are drawn by rw_hex_points from the same source (render-anywhere item 40).
cp "${CARGO_TARGET_DIR:-$out/target}/release/rw_hex_points" "$out/rw_hex_points"
# The site's click-sounding window (rw_soundings) from the same patched source: it carries 0008's units, 0010's summit
# rule and 0011's southern storm motion. THE BREAKAGE THIS PREVENTS (item 51 step 4): no recipe built it, so the
# site's copy could only be rebuilt by hand. Its own cargo call, so the renderer's bytes do not move.
(cd "$out/source/tools/rustwx"
cargo build --manifest-path "$out/source/tools/rustwx/Cargo.toml" \
  --target-dir "${CARGO_TARGET_DIR:-$out/target}" --release --locked \
  -j "${CARGO_BUILD_JOBS:-$(nproc)}" -p rw-soundings --bin rw_soundings)
cp "${CARGO_TARGET_DIR:-$out/target}/release/rw_soundings" "$out/rw_soundings"
# The tile packer (rw_wxtiles) from the same patched source, in its own cargo call so the renderer's bytes do not move.
(cd "$out/source/tools/rustwx"
cargo build --manifest-path "$out/source/tools/rustwx/Cargo.toml" \
  --target-dir "${CARGO_TARGET_DIR:-$out/target}" --release --locked \
  -j "${CARGO_BUILD_JOBS:-$(nproc)}" -p rw-wxtiles --bin rw_wxtiles)
cp "${CARGO_TARGET_DIR:-$out/target}/release/rw_wxtiles" "$out/rw_wxtiles"
# woof.rustwx resolves aggregate products through rw_ensbatch. Keep both
# siblings together so a corrected rw_wrfbatch cannot resolve a stale artifact
# elsewhere in the installation instead of the source just built here.
for binary in rw_wrfbatch rw_ensbatch; do
  cp "${CARGO_TARGET_DIR:-$out/target}/release/$binary" "$out/$binary"
  "$out/$binary" --ensemble-products-abi > "$out/$binary.abi"
  grep -q s2s-window "$out/$binary.abi"
  grep -q global-ensemble-projection "$out/$binary.abi"
  grep -q s2s-wind-terciles "$out/$binary.abi"
  grep -q s2s-energy-scales "$out/$binary.abi"
done
cmp "$out/rw_wrfbatch.abi" "$out/rw_ensbatch.abi"
python3 - "$root" "$engine" "$out" <<'PY'
import hashlib, json, pathlib, sys
root, engine, out = map(pathlib.Path, sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
record = {'schema': 'gpuwm-hex.s2s-renderer-build/v1', 'engine_source': str(engine),
          'sha256': sha(out / 'rw_wrfbatch'), 'bytes': (out / 'rw_wrfbatch').stat().st_size,
          'recipe_sha256': sha(root / 'tools/build_s2s_renderer.sh'),
          'patches': {p.name: sha(p) for p in sorted((root / 'docs/s2s/engine-patches').glob('*.patch'))},
          'source_copy': 'private copy; integrated historical fixes plus wind/tercile capability patch',
          'engine_version_declaration_sha256': sha(out / 'source/pyproject.toml'),
          'ensemble_source_sha256': sha(out / 'source/tools/rustwx/crates/rw-wrfbatch/src/ensemble_products.rs'),
          'abi': (out / 'rw_wrfbatch.abi').read_text().strip(),
          'ensemble_renderer': {'filename': 'rw_ensbatch',
              'sha256': sha(out / 'rw_ensbatch'),
              'bytes': (out / 'rw_ensbatch').stat().st_size,
              'abi': (out / 'rw_ensbatch.abi').read_text().strip()}}
(out / 'provenance.json').write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
PY
