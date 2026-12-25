#!/usr/bin/env bash
# The map programs of the wheel from one source: rw_wrfbatch and rw_ensbatch (maps, S2S diagnostics), rw_hex_points
# (point soundings and meteograms), rw_soundings (the click sounding), rw_wxtiles (data tiles), rw_mpas_columns and
# rw_hexpath (cross sections), and the S2S reducer rw_s2s from this tree's own small workspace.
# The source is a private copy of woof's rustwx workspace with engine-patches/renderer.patch, whose first lines name the
# woof commit it is cut against and what it adds. The engine checkout is only read.
set -euo pipefail
engine=$(cd "${1:?read-only engine source}" && pwd)
out=$(mkdir -p "${2:?private build output}" && cd "$2" && pwd)
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python3 "$root/tools/engine_copy.py" "$engine" "$out/source" "$root/engine-patches/renderer.patch"
# The patch declares the module and its hook; the module's source is this tree's.
cp "$root/tools/s2s_renderer/s2s_diagnostics.rs" "$out/source/tools/rustwx/crates/rw-wrfbatch/src/s2s_diagnostics.rs"
jobs=${CARGO_BUILD_JOBS:-14}
release=${CARGO_TARGET_DIR:-$out/source/tools/rustwx/target}/release
python3 "$root/tools/engine_lists.py" "$out/source"
cd "$out/source/tools/rustwx"
# Each program group in a cargo call of its own, so a crate added to one moves no byte of another.
cargo build --config "profile.release.package.rw-wrfbatch.codegen-units=16" --locked --release -j "$jobs" \
  -p rw-wrfbatch --bin rw_wrfbatch --bin rw_ensbatch --bin rw_hex_points
cargo build --locked --release -j "$jobs" -p rw-soundings --bin rw_soundings
cargo build --locked --release -j "$jobs" -p rw-wxtiles --bin rw_wxtiles
cargo build --locked --release -j "$jobs" -p rw-columns -p rw-hexpath --bin rw_mpas_columns --bin rw_hexpath
for program in rw_wrfbatch rw_ensbatch rw_hex_points rw_soundings rw_wxtiles rw_mpas_columns rw_hexpath; do
  cp "$release/$program" "$out/$program"
done
for program in rw_wrfbatch rw_ensbatch; do
  "$out/$program" --ensemble-products-abi > "$out/$program.abi"
  for word in s2s-window global-ensemble-projection s2s-wind-terciles s2s-energy-scales; do
    grep -q "$word" "$out/$program.abi" || { echo "$program from $engine lacks $word" >&2; exit 1; }
  done
done
cmp "$out/rw_wrfbatch.abi" "$out/rw_ensbatch.abi"
# THE BREAKAGE THIS PREVENTS: the default S2S run (ocean prognostic) renders its ocean maps through the
# bundled renderer's CF route; a renderer built from an engine source without the physical-scale CF grid
# (woof 2.9.3 line, aaec6b4b) made every default `woof hex s2s` run refuse at the ocean maps
# (woof.hex.ocean_products.physical_renderer). Refuse such a source here, at build time.
"$out/rw_wrfbatch" --cf unused --help 2>&1 | grep -q "CF physical-scale-v1" || {
  echo "rw_wrfbatch from $engine lacks CF physical-scale-v1; build from an engine source that carries it" >&2; exit 1; }
# The map work, asked of the program just built. THE BREAKAGE THIS PREVENTS (19 Dec 2026): a renderer built from an
# older engine went into the wheel with nothing said: hex 0.7.12 drew no height line on an 850 hPa map of a 3 km
# region, and had no wind arrows.
# renderer-words
{ "$out/rw_wrfbatch" --maps-abi 2>/dev/null || true; } | tr '\t' '\n' > "$out/rw_wrfbatch.maps"
for word in height-lines label-decimal contours-end-at-frame barbs-by-cells-shown mesh-difference-range quivers \
    curved-quivers arrows-with-room cloud-sheet-layers; do
  grep -qxF -- "$word" "$out/rw_wrfbatch.maps" || {
    echo "rw_wrfbatch from $engine lacks $word; build from a woof that has it" >&2; exit 1; }
done
# end renderer-words
"$out/rw_wrfbatch" --s2s-diagnostics-abi > "$out/s2s-renderer.abi"
grep -q latitude-time "$out/s2s-renderer.abi"
# Build the small native reducer in its own workspace to keep engine table
# changes out of a lane that only appends diagnostics.
# Its target lives in the build output: build_engine_bridges.sh mounts this tree read-only.
# From its own folder: inside woof's source cargo takes woof's vendored crates, whose versions (chrono 0.4.45 for the
# 0.4.44 of this lock) stopped the recipe after every other program was built.
(cd "$root/tools/rustwx" && cargo build --locked --release -p rw-s2s -j "$jobs" \
  --target-dir "${CARGO_TARGET_DIR:-$out/reducer-target}")
cp "${CARGO_TARGET_DIR:-$out/reducer-target}/release/rw_s2s" "$out/rw_s2s"
python3 - "$root" "$out" <<'PY'
import hashlib, json, pathlib, sys
root, out = map(pathlib.Path, sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
program = lambda name: {'filename': name, 'sha256': sha(out / name), 'bytes': (out / name).stat().st_size}
crate = out / 'source/tools/rustwx/crates/rw-wrfbatch/src'
value = {'schema': 'gpuwm-hex.s2s-diagnostics-build/v1',
         'renderer_source_sha256': sha(root / 'tools/s2s_renderer/s2s_diagnostics.rs'),
         'engine_version_declaration_sha256': sha(out / 'source/pyproject.toml'),
         'engine_renderer_main_sha256': sha(crate / 'main.rs'),
         'engine_renderer_library_sha256': sha(crate / 'lib.rs'),
         'reducer_lock_sha256': sha(root / 'tools/rustwx/Cargo.lock'),
         'reducer_sources': {str(p.relative_to(root)): sha(p) for p in sorted(
             (root / 'tools/rustwx/crates/rw-s2s').rglob('*.rs'))},
         'rw_wrfbatch_sha256': sha(out / 'rw_wrfbatch'), 'rw_s2s_sha256': sha(out / 'rw_s2s'),
         'ensemble_products_source_sha256': sha(crate / 'ensemble_products.rs'),
         'abi': (out / 's2s-renderer.abi').read_text().strip()}
(out / 's2s-build-receipt.json').write_text(json.dumps(value, indent=2) + '\n')
record = {'schema': 'gpuwm-hex.s2s-renderer-build/v1',
          'sha256': sha(out / 'rw_wrfbatch'), 'bytes': (out / 'rw_wrfbatch').stat().st_size,
          'recipe_sha256': sha(root / 'tools/build_s2s_diagnostics.sh'),
          'patches': {'renderer.patch': sha(root / 'engine-patches/renderer.patch')},
          'abi': (out / 'rw_wrfbatch.abi').read_text().strip(),
          'maps': (out / 'rw_wrfbatch.maps').read_text().split(),
          'ensemble_renderer': {**program('rw_ensbatch'), 'abi': (out / 'rw_ensbatch.abi').read_text().strip()},
          'diagnostics': value,
          # setup.py ships each of these beside rw_wrfbatch by its hash here.
          'points_renderer': program('rw_hex_points'), 'click_soundings': program('rw_soundings'),
          'tile_packer': program('rw_wxtiles'), 'section_columns': program('rw_mpas_columns'),
          'hex_path': program('rw_hexpath')}
(out / 'provenance.json').write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
PY
