#!/usr/bin/env bash
# The globe store writer (`woof hex globe-store`; woof.hex.globe_store): rw_mpas_store (crate rw-mpas-store, the
# derived set included), rw_store_mesh and rw_store_preview (crate rw-store-mesh, feature tools), built from a read-only woof engine
# source at its own gpuwm_source_rev (engine-bridges.json source_prebuilts.files.rw_mpas_store), in OUT_DIR. The
# engine's own crates are the store's one writer; rw_mpas_store is built in a private copy of the source, in which the
# one change below is made, and the source given is never written. Self-contained: every crate is linked in, and the programs need no shared library but the C
# library's own (the wheel's manylinux tag guarantees that one).
#
#   build_store_writer.sh ENGINE_SOURCE OUT_DIR
#
# THE BREAKAGE THIS PREVENTS (hex 0.7.0): no wheel carried the store writer, so a hex run's globe store (the one the
# new globe page reads) could be written only by hand from an engine checkout.
#
# The one change: the built-in theme tables (rustwx-render/themes/*.json) lose their `text` block in the copy. The
# store writer reaches the theme table only for the isobar levels of its MSLP overlay (rw-store-overlays ->
# rustwx-products plot_design -> rustwx-render active_theme, $RUSTWX_THEME); it draws no title, source line or model
# name, so no store byte reads that block. THE BREAKAGE IT PREVENTS: the tables' title text is site wording, and with
# it compiled in the wheel's whole-wheel leak scan stopped the 0.7.0 cut (daily rehearsal 20261129). Every theme
# name still resolves, so `RUSTWX_THEME=<built-in>` gives the same contours and the same store bytes as before.
set -euo pipefail
engine=$(cd "${1:?engine source}" && pwd)
out=$(mkdir -p "${2:?build output}" && cd "$2" && pwd)
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -f "$engine/tools/rustwx/crates/rw-mpas-store/Cargo.toml" ] && [ -f "$engine/tools/rustwx/crates/rw-store-mesh/Cargo.toml" ] \
  || { echo "build_store_writer: $engine carries no rw-mpas-store or rw-store-mesh crate" >&2; exit 2; }
source="$out/source"
rm -rf "$source"
python3 - "$engine" "$source" <<'COPY'
# The same private copy as build_s2s_diagnostics.sh: the tools the rustwx workspace resolves, and the files its crates
# embed from outside tools/. Then the one change (above), in the copy only.
from pathlib import Path
import json, re, shutil, sys
engine, dest = map(Path, sys.argv[1:])
for name in ('rustwx', 'grib1_bridge', 'region_global_dealias', 'rw_wps'):
    source = engine / 'tools' / name
    if not source.is_dir():
        continue
    def ignore(directory, names):
        ignored = shutil.ignore_patterns('.git', '.env', '.env.*')(directory, names)
        if Path(directory) == source:
            ignored.add('target')
        return ignored
    shutil.copytree(source, dest / 'tools' / name, dirs_exist_ok=True, symlinks=True, ignore=ignore)
if (engine / 'pyproject.toml').is_file():
    shutil.copy2(engine / 'pyproject.toml', dest / 'pyproject.toml')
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
themes = dest / 'tools/rustwx/crates/rustwx-render/themes'
dropped = []
for table in sorted(themes.glob('*.json')):
    data = json.loads(table.read_text(encoding='utf-8'))
    if isinstance(data, dict) and 'text' in data:
        del data['text']
        table.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        dropped.append(table.name)
print('build_store_writer: theme text blocks left out of the store build: ' + (', '.join(dropped) or 'none'))
COPY
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$out/target}"
# The same build twice, each program from the source it reads: rw_store_mesh and rw_store_preview link no theme
# table, so they are built in the engine source as given (their bytes, which carry the source's build paths, stay
# those of a build from that source); rw_mpas_store is built in the copy. The one command line keeps the crates'
# features the same in both. rw_store_preview (the store's low-detail level, `globe-store --previews`) is built from a
# source that has it.
bins="--bin rw_store_mesh"
[ -f "$engine/tools/rustwx/crates/rw-store-mesh/src/bin/rw_store_preview.rs" ] && bins="$bins --bin rw_store_preview"
build() { (cd "$1/tools/rustwx" && cargo build --release --locked -j "${CARGO_BUILD_JOBS:-8}" \
  -p rw-mpas-store --bin rw_mpas_store -p rw-store-mesh $bins --features rw-store-mesh/tools); }
build "$engine"
install -m 0755 "$CARGO_TARGET_DIR/release/rw_store_mesh" "$out/rw_store_mesh"
programs="rw_mpas_store rw_store_mesh"
rm -f "$out/rw_store_preview"
if [[ $bins == *rw_store_preview* ]]; then
  install -m 0755 "$CARGO_TARGET_DIR/release/rw_store_preview" "$out/rw_store_preview"
  programs="$programs rw_store_preview"
fi
build "$source"
install -m 0755 "$CARGO_TARGET_DIR/release/rw_mpas_store" "$out/rw_mpas_store"
for b in $programs; do
  # Only the C library's own shared objects: a program that needs any other library is not carry-able.
  extra=$(ldd "$out/$b" | awk '{print $1}' | grep -v -E '^(linux-vdso\.so\.1|libc\.so\.6|libm\.so\.6|libdl\.so\.2|libpthread\.so\.0|librt\.so\.1|libgcc_s\.so\.1|/lib64/ld-linux-x86-64\.so\.2)$' || true)
  [ -z "$extra" ] || { echo "build_store_writer: $b needs $extra" >&2; exit 1; }
done
python3 - "$root" "$engine" "$out" <<'RECEIPT'
import hashlib, json, pathlib, subprocess, sys
root, engine, out = map(pathlib.Path, sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
store, mesh = out / "rw_mpas_store", out / "rw_store_mesh"
record = {"schema": "gpuwm-hex.store-writer-build/v1",
          "sha256": sha(store), "bytes": store.stat().st_size,
          "store_mesh_sha256": sha(mesh), "store_mesh_bytes": mesh.stat().st_size,
          **({"store_preview_sha256": sha(out / "rw_store_preview"),
              "store_preview_bytes": (out / "rw_store_preview").stat().st_size}
             if (out / "rw_store_preview").is_file() else {}),
          "recipe_sha256": sha(root / "tools/build_store_writer.sh"),
          "cargo_lock_sha256": sha(engine / "tools/rustwx/Cargo.lock"),
          "rustc": subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip()}
(out / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record))
RECEIPT
