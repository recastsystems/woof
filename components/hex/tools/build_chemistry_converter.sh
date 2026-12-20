#!/usr/bin/env bash
# All mutation is in the supplied lane build directory; engine source is read-only.
set -euo pipefail
engine=$(cd "${1:?engine source}" && pwd)
out=$(mkdir -p "${2:?lane build output}" && cd "$2" && pwd)
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python3 - "$engine" "$out" <<'COPY'
import pathlib, shutil, sys
engine, out = map(pathlib.Path, sys.argv[1:])
# Cargo resolves the workspace's WRF surface members even for an MPAS target.
for name in ('rustwx', 'grib1_bridge', 'region_global_dealias', 'rw_wps'):
    source = engine / 'tools' / name
    def ignore(directory, names):
        ignored = shutil.ignore_patterns('.git', '.env', '.env.*')(directory, names)
        if pathlib.Path(directory) == source:
            ignored.add('target')
        return ignored
    shutil.copytree(source, out / 'source/tools' / name, dirs_exist_ok=True,
                    symlinks=True, ignore=ignore)
# Rust compiles every cfg(test) module before applying its test-name filter, and woof 2.9.4's crates embed
# files from outside tools/ (include_str!/include_bytes!: the RUC and Thompson oracle fixtures, the
# woof/authorities contracts static-fields reads). Copy exactly the embedded files, resolved from each
# source file, that lie in the engine tree outside the copied tools.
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
shutil.copy2(engine / 'pyproject.toml', out / 'source/pyproject.toml')
COPY
(cd "$out/source" && patch --batch -p1 < "$root/engine-patches/chemistry-products.patch")
# HGT from the run's init when a history omits `ter` (MPAS-A's own output stream, the MPAS-physics route).
# Written against engine 2.9.7 (the 2.9.6 form stopped applying when the init merge gained its field-set filter,
# F-MPAS-PRODUCTS); skipped once the engine carries it (woof fix/mpas-hgt-from-init).
if ! grep -q "pub const INIT_FALLBACK_FIELDS" "$out/source/tools/rustwx/crates/rw-mpas/src/history.rs"; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/history-invariants.patch")
fi
# Fields an own-centres history lacks come from its diag stream file (MPAS-A writes refl10cm_max -> REFC only
# there; case study 2025-05-19 H2). Skipped once the engine carries it (woof fix/mpas-diag-stream).
if ! grep -q "pub struct DiagCompanion" "$out/source/tools/rustwx/crates/rw-mpas/src/history.rs"; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/diag-stream.patch")
fi
# HAILCAST in the product path (woof fix/hex-hailcast-render abc6b8ee49): the diagnostics stream's HAILCAST_DIAM_MAX
# (mm) and hex's HAIL_MAXK1 / HAIL_MAX2D (m) mapped in every field set, TEMPO's mm words read as m, peaks kept.
# THE BREAKAGE: 0.6.2 writes the hail fields by default below 4 km, and this bundled converter is the one
# `woof hex render` runs (woof.hex.engines.resolve takes the wheel's own before woof's), so without it a hail
# product named at the door was refused ("not stored: hail_max_hailcast_surface") whatever woof was installed.
# Skipped once the engine carries it.
if ! grep -q '"HAILCAST_DIAM_MAX"' "$out/source/tools/rustwx/crates/rw-mpas/src/fieldmap.rs"; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/rw-mpas-hailcast-field.patch")
fi
# Render anywhere, round 3 (22 Nov 2026): updraft helicity cyclonic in either hemisphere (the minima folded in south
# of the equator), the sea-surface temperature in every field set over water only, and the snowfall fields under
# hrrrv5's own names (SNOWFALLAC in every set, SNOWNC from `acsnow`). Written against the hailcast patch's
# alternate_carriers; skipped once the engine carries it.
if ! grep -q "pub fn sea_surface_over_water" "$out/source/tools/rustwx/crates/rw-mpas/src/history.rs"; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/rw-mpas-render-anywhere-round3.patch")
fi
# Render anywhere, round 4 (22 Nov 2026): the linear remap takes a point from the corners that are present (a field
# written over water only is missing on land), the sea ice written over water only as the sea-surface temperature
# is (no false ice edge along every coast inside the Arctic pack, item 59), and the simulated IR brightness
# temperature computed on the mesh cells (IR_TB, item 19: cloud edges were drawn in cell-sized steps). Written
# against the round-3 patch; skipped once the engine carries it.
if ! grep -q "fn linear_over_present_corners" "$out/source/tools/rustwx/crates/rw-mpas/src/remap.rs"; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/rw-mpas-render-anywhere-round4.patch")
fi
# Render anywhere, round 5 (22 Nov 2026): the simulated infrared (IR_TB) remapped linearly and then averaged over the
# local cell spacing, so a cloud edge on coarse cells is one smooth edge a cell wide instead of the mesh lattice in
# stair steps (item 19); cells under twice the render grid's spacing are left exactly as the linear remap writes
# them. Written against the round-4 patch; skipped once the engine carries it.
if ! grep -q "pub fn smooth_to_cell_scale" "$out/source/tools/rustwx/crates/rw-mpas/src/remap.rs"; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/rw-mpas-render-anywhere-round5.patch")
fi
# The record field set (23 Nov 2026): `--field-set record` writes every row `full` writes plus every other plane the
# history and its diag stream carry, as itself (MPAS_<NAME>; vertex fields as the mean of each cell's corners, soil and
# the model's own isobaric fields one plane a level), and names in the receipt each plane it cannot write. THE
# BREAKAGE THIS PREVENTS (store-is-the-record ground): 28 of a 2.25 km run's 201 surface fields reached the render
# frame, so a kept store could never draw the model's own CAPE, helicity, pressure-level output or hourly maxima.
# Written against the round-5 patch; skipped once the engine carries it.
if ! grep -q "RECORD_FIELD_SET" "$out/source/tools/rustwx/crates/rw-mpas/src/fieldmap.rs"; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/rw-mpas-record-field-set.patch")
fi
# The record field set, repair (24 Nov 2026): a diag file named as the diag stream, its isobaric vorticities placed on
# the cells from the mesh's corners, the updraft-helicity minima kept as themselves, and every model-level 3-D field
# named as not kept, those the frame carries too. Written against the record patch; skipped once the engine has it.
if ! grep -q "model_level_carried" "$out/source/tools/rustwx/crates/rw-mpas/src/history.rs"; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/rw-mpas-record-repair.patch")
fi
# The cells remap (24 Nov 2026): `--remap cells` takes every field at its cell's own value (nearest), but for the
# model-level winds (linear, so the vorticity taken from them is smooth) and the simulated infrared (kept smooth over
# coarse cells, item 19); a kept store holds the mesh's cells as they are (woof.hex.store_record). THE BREAKAGE THIS
# PREVENTS (18Z live cycle): the store was kept with the interpolating product remap, so no map or data tile made
# from it could show the 2.25 km cells again. Written against the record repair; skipped once the engine has it.
if ! grep -q "CELL_LINEAR_FIELDS" "$out/source/tools/rustwx/crates/rw-mpas/src/fieldmap.rs"; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/rw-mpas-remap-cells.patch")
fi
# The globe line, the converter's half (27 Nov 2026; engine 774dad61cd to feat/globe-demo-rows 5eada88f78 merged with
# feat/globe-sections-integrated 06fc2e6682, rw-mpas only): `--views` converts every view of a store plan from one
# read of each history, `--remap cells` without conservative weights (the cell scale the smoothed infrared reads is
# still built), the store's start-up (rw_mpas_keepplan), the native model levels (rw_mpas_levels) and the keep's
# proofs. THE BREAKAGE THIS PREVENTS (hex 0.7.0 candidate): the wheel's converter predated it, so an installed hex
# kept every store one converter call a view and had no level planes. Written against the cells remap; skipped once
# the engine carries it.
if [ ! -f "$out/source/tools/rustwx/crates/rw-mpas/src/bin/rw_mpas_levels.rs" ]; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/rw-mpas-globe-line.patch")
fi
# The level planes' winds on the MPAS-physics route (28 Nov 2026): that route's history carries the cell-centre winds
# under MPAS-A's names (uReconstructZonal, uReconstructMeridional), which the level table now reads where the frame has
# no u_zonal / v_meridional, naming the carrier in the hour's marker. THE BREAKAGE THIS PREVENTS (hex 0.7.0 candidate,
# the 60 km run of the default route): its level planes held no u, v, wind speed or wind, so `--columns` refused "the
# level planes offer no u". Written against the globe line; skipped once the engine carries it.
if ! grep -q "pub const CARRIERS" "$out/source/tools/rustwx/crates/rw-mpas/src/keep/levels.rs"; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/rw-mpas-levels-mpas-winds.patch")
fi
# The RUC snowfall depth in mm (8 Dec 2026): the RRFS-MPAS RUC land model writes `snowfallac` in metres of snow (its
# Registry says "mm"), WRF's SNOWFALLAC and the renderer's snowfall_window are mm, so the converter reads the row's own
# carrier times 1000 (fieldmap::carrier_factor). THE BREAKAGE THIS PREVENTS (hex 0.7.6 release walk, a 3 km hrrrv5 run
# over Montana): every snowfall_window map said "No snowfall accumulated in this window" where 52 mm of snow had
# fallen, drawn as 0.05 mm. Written against the level winds patch; skipped once the engine carries it.
if ! grep -q "pub fn carrier_factor" "$out/source/tools/rustwx/crates/rw-mpas/src/fieldmap.rs"; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/rw-mpas-snowfallac-units.patch")
fi
# The map export's remap (hex 0.7.7): each level of a 3-D field is gathered from one contiguous plane, and the product
# remap's weights are kept beside the mesh (.rw-mpas-plans/<key>.plan; RW_MPAS_PLAN_CACHE=off keeps none) and read back
# by the next conversion of the same mesh and window only when its arrays fit and digest to the stored remap digest.
# Every frame is the same bytes. THE COST THIS REMOVES (a 96 -> 3 km zoom globe, 163,522 cells, 9 Dec 2026): each hour's
# six views rebuilt the same weights and gathered levels strided, 130 converter CPU s an hour (95 after, 8 cores).
# Written against the snowfall patch; skipped once the engine carries it.
if ! grep -q "fn build_cached" "$out/source/tools/rustwx/crates/rw-mpas/src/remap.rs"; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/rw-mpas-map-export-remap.patch")
fi
cd "$out/source/tools/rustwx"
cargo build --release --locked -p rw-mpas --bin rw_mpas_convert
cargo test --release --locked -p rw-mpas --lib chemistry_product_tests
cargo test --release --locked -p rw-mpas --lib snowfall_depth_unit_tests
cp "${CARGO_TARGET_DIR:-target}/release/rw_mpas_convert" "$out/rw_mpas_convert"
# The store's start-up (rw_mpas_keepplan: the view plan, the drawing, mesh-cells.bin and cells.wcc in one Rust call),
# which woof.hex.store_record looks for beside the converter. THE BREAKAGE THIS PREVENTS (globe-keep merge, 27 Nov 2026):
# the recipe built only the converter, so an installed hex planned each store in Python, 33 to 121 s on the variable
# mesh against 0.1 s. Built where the engine carries it (the globe-keep fold and later); an older engine has none.
if [ -f "$out/source/tools/rustwx/crates/rw-mpas/src/bin/rw_mpas_keepplan.rs" ]; then
  cargo build --release --locked -p rw-mpas --bin rw_mpas_keepplan
  cp "${CARGO_TARGET_DIR:-target}/release/rw_mpas_keepplan" "$out/rw_mpas_keepplan"
fi
# The native model levels (`woof hex levels`, `globe --levels`; woof.hex.store_levels), beside the converter where
# hex looks. THE BREAKAGE THIS PREVENTS (hex 0.7.0 candidate): no bridge carried it, so the levels doors refused on
# every install that did not name one by hand.
if [ -f "$out/source/tools/rustwx/crates/rw-mpas/src/bin/rw_mpas_levels.rs" ]; then
  cargo build --release --locked -p rw-mpas --bin rw_mpas_levels
  cp "${CARGO_TARGET_DIR:-target}/release/rw_mpas_levels" "$out/rw_mpas_levels"
fi
python3 - "$root" "$engine" "$out" <<'RECEIPT'
import hashlib, json, pathlib, sys
root, engine, out = map(pathlib.Path, sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
keepplan = out / 'rw_mpas_keepplan'
levels = out / 'rw_mpas_levels'
record = {'schema': 'gpuwm-hex.chemistry-converter-build/v1',
          'engine_source': str(engine),
          'sha256': sha(out / 'rw_mpas_convert'),
          'bytes': (out / 'rw_mpas_convert').stat().st_size,
          'keepplan_sha256': sha(keepplan) if keepplan.is_file() else None,
          'keepplan_bytes': keepplan.stat().st_size if keepplan.is_file() else None,
          'levels_sha256': sha(levels) if levels.is_file() else None,
          'levels_bytes': levels.stat().st_size if levels.is_file() else None,
          'globe_line_patch_sha256': sha(root / 'engine-patches/rw-mpas-globe-line.patch'),
          'levels_mpas_winds_patch_sha256': sha(root / 'engine-patches/rw-mpas-levels-mpas-winds.patch'),
          'patch_sha256': sha(root / 'engine-patches/chemistry-products.patch'),
          'invariants_patch_sha256': sha(root / 'engine-patches/history-invariants.patch'),
          'diag_stream_patch_sha256': sha(root / 'engine-patches/diag-stream.patch'),
          'hailcast_patch_sha256': sha(root / 'engine-patches/rw-mpas-hailcast-field.patch'),
          'render_anywhere_round3_patch_sha256': sha(root / 'engine-patches/rw-mpas-render-anywhere-round3.patch'),
          'render_anywhere_round4_patch_sha256': sha(root / 'engine-patches/rw-mpas-render-anywhere-round4.patch'),
          'render_anywhere_round5_patch_sha256': sha(root / 'engine-patches/rw-mpas-render-anywhere-round5.patch'),
          'record_field_set_patch_sha256': sha(root / 'engine-patches/rw-mpas-record-field-set.patch'),
          'record_repair_patch_sha256': sha(root / 'engine-patches/rw-mpas-record-repair.patch'),
          'remap_cells_patch_sha256': sha(root / 'engine-patches/rw-mpas-remap-cells.patch'),
          'snowfallac_units_patch_sha256': sha(root / 'engine-patches/rw-mpas-snowfallac-units.patch'),
          'map_export_remap_patch_sha256': sha(root / 'engine-patches/rw-mpas-map-export-remap.patch'),
          'recipe_sha256': sha(root / 'tools/build_chemistry_converter.sh'),
          'engine_version_declaration_sha256': sha(out / 'source/pyproject.toml')}
(out / 'provenance.json').write_text(json.dumps(record, indent=2) + '\n')
RECEIPT
