#!/usr/bin/env bash
# Build the bundled static builder, rw_mpas_static, with its all-cores passes:
#
#   tools/build_static_bridge.sh GPUWM_SOURCE OUT_DIR
#
# Run inside the pinned image by tools/build_engine_bridges.sh's job, after the rw-mpas bridges, with the same cargo
# words (CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8, --features system-netcdf, the static netCDF on LIBRARY_PATH). GPUWM_SOURCE
# is the woof tree the bridges are built from (engine-bridges.json bridges.rw_mpas_static.gpuwm_source_rev); it is only
# read. OUT_DIR receives source/ (the patched copy), rw_mpas_static and provenance.json.
#
# THE COST THIS REMOVES (hex 0.7.8; a zoom globe at a new point, 284,354 cells, 96 -> 3 km): the static is built on the
# box's CPU before the first step, 50.9-54.3 s on a 16-core box and 28.8 s on 24 cores. engine-patches/
# rw-mpas-static-allcores.patch takes the geography passes and the sub-grid orography bands to every core and reads
# the archive mapped from the page cache; every static it writes is byte-identical to the 0.7.7 builder's (see the
# patch header). Skipped once the engine carries it (its walk_runs).
set -euo pipefail
engine=$(cd "${1:?engine source}" && pwd)
out=$(mkdir -p "${2:?build output}" && cd "$2" && pwd)
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
rm -rf "$out/source"
# The copy tools/build_chemistry_converter.sh makes: the four workspace trees, and the files the crates embed from
# outside tools/ (include_str!/include_bytes!: the woof/authorities contracts, the RUC and Thompson oracle fixtures
# the lib tests below compile).
python3 - "$engine" "$out" <<'COPY'
import pathlib, re, shutil, sys
engine, out = map(pathlib.Path, sys.argv[1:])
for name in ('rustwx', 'grib1_bridge', 'region_global_dealias', 'rw_wps'):
    source = engine / 'tools' / name
    def ignore(directory, names):
        ignored = shutil.ignore_patterns('.git', '.env', '.env.*')(directory, names)
        if pathlib.Path(directory) == source:
            ignored.add('target')
        return ignored
    shutil.copytree(source, out / 'source/tools' / name, dirs_exist_ok=True, symlinks=True, ignore=ignore)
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
COPY
if ! grep -q "fn walk_runs" "$out/source/tools/rustwx/crates/rw-mpas/src/static_builder.rs"; then
  (cd "$out/source" && patch --batch -p1 < "$root/engine-patches/rw-mpas-static-allcores.patch")
fi
cd "$out/source/tools/rustwx"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build -j "${CARGO_BUILD_JOBS:-16}" --release --locked --offline -p rw-mpas --features system-netcdf --bin rw_mpas_static
# The gates of the patch: the run-walk passes write the reference passes' bytes; the row decode, the mapped tile and
# the row-read band equal the per-plane reader; the fused orography reduction equals reduce_box bit for bit.
cargo test -j "${CARGO_BUILD_JOBS:-16}" --release --locked --offline -p rw-mpas --lib -- \
  the_run_walk_passes_write_the_reference_passes_bytes decode_words_equals_the_per_word_decode_it_replaced \
  one_read_and_a_row_decode_give_read_plane_words a_band_read_by_rows_equals_the_band_read_by_planes \
  fast_reduction_equals_reduce_box a_row_stretch_sums_as_its_pixels_one_by_one a_parallel_build_is_byte_identical_to_a_serial_one
cp "${CARGO_TARGET_DIR:-target}/release/rw_mpas_static" "$out/rw_mpas_static"
python3 - "$root" "$engine" "$out" <<'RECEIPT'
import hashlib, json, pathlib, sys
root, engine, out = map(pathlib.Path, sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
src = out / 'source/tools/rustwx/crates/rw-mpas/src'
record = {'schema': 'gpuwm-hex.static-bridge-build/v1',
          'engine_source': str(engine),
          'sha256': sha(out / 'rw_mpas_static'),
          'bytes': (out / 'rw_mpas_static').stat().st_size,
          'patch': 'engine-patches/rw-mpas-static-allcores.patch',
          'patch_sha256': sha(root / 'engine-patches/rw-mpas-static-allcores.patch'),
          'recipe_sha256': sha(root / 'tools/build_static_bridge.sh'),
          'sources': {name: sha(src / name) for name in
                      ('static_builder.rs', 'static_geog.rs', 'native_gwd.rs', 'bin/rw_mpas_static/main.rs',
                       'bin/rw_mpas_static/door.rs')},
          'cargo_lock_sha256': sha(out / 'source/tools/rustwx/Cargo.lock')}
(out / 'provenance.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2))
RECEIPT
