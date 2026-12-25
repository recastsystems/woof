#!/usr/bin/env bash
# rw_mpas_convert, rw_mpas_keepplan and rw_mpas_levels: woof's MPAS history converter with this tree's additions
# (engine-patches/converter.patch; its first lines name the woof commit it is cut against and what it adds).
# The engine source is only read; everything is written under the build output.
set -euo pipefail
engine=$(cd "${1:?engine source}" && pwd)
out=$(mkdir -p "${2:?build output}" && cd "$2" && pwd)
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python3 "$root/tools/engine_copy.py" "$engine" "$out/source" "$root/engine-patches/converter.patch"
python3 "$root/tools/engine_lists.py" "$out/source"
cd "$out/source/tools/rustwx"
cargo build --release --locked -p rw-mpas --bin rw_mpas_convert --bin rw_mpas_keepplan --bin rw_mpas_levels
# The crate's own tests: field sets, units, names, remaps, level planes.
cargo test --release --locked -p rw-mpas --lib
for program in rw_mpas_convert rw_mpas_keepplan rw_mpas_levels; do
  cp "${CARGO_TARGET_DIR:-target}/release/$program" "$out/$program"
done
python3 - "$root" "$engine" "$out" <<'RECEIPT'
import hashlib, json, pathlib, sys
root, engine, out = map(pathlib.Path, sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
size = lambda p: p.stat().st_size
record = {'schema': 'gpuwm-hex.chemistry-converter-build/v1',
          'engine_source': str(engine),
          'sha256': sha(out / 'rw_mpas_convert'), 'bytes': size(out / 'rw_mpas_convert'),
          'keepplan_sha256': sha(out / 'rw_mpas_keepplan'), 'keepplan_bytes': size(out / 'rw_mpas_keepplan'),
          'levels_sha256': sha(out / 'rw_mpas_levels'), 'levels_bytes': size(out / 'rw_mpas_levels'),
          'patch_sha256': sha(root / 'engine-patches/converter.patch'),
          'recipe_sha256': sha(root / 'tools/build_chemistry_converter.sh'),
          'engine_version_declaration_sha256': sha(out / 'source/pyproject.toml')}
(out / 'provenance.json').write_text(json.dumps(record, indent=2) + '\n')
RECEIPT
