#!/bin/bash
# HX11 physics referees: the strict native MPAS-A v8.4.2 physics library and the scheme oracles hex's device tests
# compare against. Test-only builds; nothing here is shipped or linked into woof hex.
#
# usage: build_physics.sh OUT
#   MPAS_REF     MPAS-Model v8.4.2 (f34984b2) with MMM-physics a4baf7f3, UGWP c1c893ed and the MPAS-Data tables in
#                physics_wrf/files. physics_noahmp may be (and from sources.sh is) absent: the library always
#                carries hex's Apache-2.0 Noah-MP interface stub, never Noah-MP v5.0 (UCAR terms).
#   HEX_TREE     the hex source tree (tree/ of the release under test); its checkout-only referee tools are used
#   HX11_PYTHON  a python with that release's woof hex installed (default: python3)
#   JOBS         parallel make jobs (default 4)
#   HX11_X1_2562_INIT  optional: the published native x1.2562 2023-03-31 12Z init.nc, for the diagnostics
#                real columns
#   HX11_PARTS   optional: build only these parts (space-separated names, as in parts.tsv)
# Writes OUT/env.sh (relocatable: paths are relative to its own folder) and OUT/receipt.json.
set -u
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
: "${MPAS_REF:?MPAS_REF must name the pinned MPAS-Model v8.4.2 tree}" "${HEX_TREE:?HEX_TREE must name the hex tree}"
MPAS_REF=$(cd "$MPAS_REF" && pwd) HEX_TREE=$(cd "$HEX_TREE" && pwd)
PY=${HX11_PYTHON:-python3} JOBS=${JOBS:-4}
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=$OUT/logs; mkdir -p "$LOG"
STRICT="-O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -ffree-line-length-none -fPIC"
PHYS=$MPAS_REF/src/core_atmosphere/physics
: > "$OUT/parts.tsv"
part() {  # part NAME CMD...: run one referee build, record ok/failed and seconds
  local name=$1; shift; local t0=$(date +%s)
  if [ -n "${HX11_PARTS:-}" ] && ! echo " $HX11_PARTS " | grep -q " $name "; then return 0; fi
  if ( "$@" ) > "$LOG/$name.log" 2>&1; then st=ok; else st=failed; fi
  printf '%s\t%s\t%s\n' "$name" "$st" "$(( $(date +%s) - t0 ))" >> "$OUT/parts.tsv"
  echo "$name $st"
}

# 1. The native physics library, from the release's own referee builder (the one behind
#    `woof hex physics-resources build --build-native-library`), called directly: physics/native_library.py says why.
#    It fetches and builds the pinned MPICH 4.3.2 and PnetCDF 1.14.1 and compiles every licence stub.
lib_build() {
  cd "$OUT" && mkdir -p tmp && TMPDIR=$OUT/tmp PYTHONPATH=$HEX_TREE/src "$PY" "$HERE/physics/native_library.py" \
    "$OUT/resources" "$MPAS_REF" "$JOBS"
}
lib_reuse() {  # HX11_REUSE_LIBRARY=OTHER_OUT: hard-link another build's resources (the builder is release-independent
  rm -rf "$OUT/resources" && cp -al "$HX11_REUSE_LIBRARY/resources" "$OUT/resources"   # when its sources match)
}
if [ -n "${HX11_REUSE_LIBRARY:-}" ]; then part native-library lib_reuse; else part native-library lib_build; fi

# 2. The convective diagnostics reference (the whole pinned mpas_convective_diagnostics.F with framework stubs).
conv_build() {
  cd "$HEX_TREE/tests" && PYTHONPATH=$HEX_TREE/src:$HEX_TREE/tests "$PY" mpas_convective_reference.py "$OUT/convective" \
    --source "$MPAS_REF/src/core_atmosphere/diagnostics/mpas_convective_diagnostics.F" &&
  make -C "$OUT/convective" -j "$JOBS"
}
part convective conv_build

# 3. The diagnostics referee (libdiagnostics.so, libinitial_carriers.so) and, given the init, its real columns.
diag_build() {
  "$PY" "$HEX_TREE/tools/native_physics_reference/diagnostics_reference/build.py" --source "$MPAS_REF" \
    --out "$OUT/diagnostics" ${HX11_X1_2562_INIT:+--init "$HX11_X1_2562_INIT" --columns "$OUT/diagnostics/columns"}
}
part diagnostics diag_build

# 3b. The driver's own arithmetic: selector control, tendency coupling, alarm clock, radiation accumulation, transport
#     preparation, edge projection and number carriers, each a slice of the pinned source behind a C binding.
numeric_build() { rm -rf "$OUT/numeric" && MPAS_REF=$MPAS_REF JOBS=$JOBS "$PY" "$HERE/physics/numeric_v842.py" "$OUT/numeric"; }
part numeric numeric_build

# 4. The surface update modules (P25): pristine surface routines with pointer-pool stubs.
surf_build() {
  cd "$HEX_TREE/tests" && MPAS_REF=$MPAS_REF PYTHONPATH=$HEX_TREE/src:$HEX_TREE/tests "$PY" surface_native_v842.py \
    "$OUT/surface" --receipt "$OUT/surface/build-receipt.json" &&
  make -C "$OUT/surface" -j "$JOBS"
}
part surface surf_build

# 5. YSU GWDO: pinned bl_gwdo.F90 (MMM) and module_bl_gwdo.F (MPAS) behind the test's own C binding.
ysu_build() {
  local B=$OUT/ysu_gwdo; mkdir -p "$B" && cd "$B" || return 1
  cp "$PHYS/physics_mmm/bl_gwdo.F90" bl_gwdo.F90 && cp "$PHYS/physics_wrf/module_bl_gwdo.F" module_bl_gwdo.F90
  gfortran $STRICT -fconvert=big-endian -ffree-form -c "$HEX_TREE/tests/ysu_gwdo_v842/kinds.F90" -o kinds.o &&
  gfortran $STRICT -fconvert=big-endian -ffree-form -c bl_gwdo.F90 -o bl_gwdo.o &&
  gfortran $STRICT -fconvert=big-endian -ffree-form -c module_bl_gwdo.F90 -o module_bl_gwdo.o &&
  gfortran $STRICT -fconvert=big-endian -ffree-form -c "$HEX_TREE/tests/ysu_gwdo_v842/oracle.F90" -o oracle.o &&
  gfortran $STRICT -shared kinds.o bl_gwdo.o module_bl_gwdo.o oracle.o -o libysu_gwdo_oracle.so
}
part ysu-gwdo ysu_build

# 6. UGWP non-stationary GWD (NGW): the test wrapper over the pinned UGWP sources.
ugwp_build() {
  local B=$OUT/ugwp_ngw/native; mkdir -p "$B" && cd "$B" || return 1
  cp "$HEX_TREE"/tests/ugwp_ngw_native/{stubs.F90,wrapper.F90,wrapper_modes.F90,writeback.F90,Makefile} . &&
  cp "$PHYS"/physics_noaa/UGWP/{cires_ugwpv1_initialize.F,cires_tauamf_data.F,cires_ugwpv1_module.F,cires_ugwpv1_triggers.F,cires_ugwpv1_solv2.F,bl_ugwpv1_ngw.F} . &&
  make FFLAGS="-O3 -fPIC -ffree-form -ffree-line-length-none -cpp -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations"
}
part ugwp-ngw ugwp_build

# 7. Kain-Fritsch: the pinned module_cu_kfeta.F behind the test ABI (libnative.so) and the release's own CUDA source
#    compiled on the host (libtranslated.so). The second half comes from the installed release, so build per release.
kf_build() {
  local B=$OUT/kain_fritsch; rm -rf "$B"
  PYTHONPATH=$HEX_TREE/tests/kain_fritsch_oracle "$PY" "$HERE/physics/kf_build.py" "$MPAS_REF" "$B" &&
  make -C "$B" -j "$JOBS" libnative.so libtranslated.so
}
part kain-fritsch kf_build

# 8. New Tiedtke: the whole pinned driver over the test's synthetic cases; ./replay writes the native words (csv).
nt_build() {
  local B=$OUT/ntiedtke; mkdir -p "$B/src" && cd "$B" || return 1
  cp "$MPAS_REF/src/framework/mpas_kind_types.F" "$PHYS/ccpp_kind_types.F" "$PHYS/physics_mmm/cu_ntiedtke.F90" \
     "$PHYS/physics_wrf/cu_ntiedtke_pre.F" "$PHYS/physics_wrf/cu_ntiedtke_post.F" "$PHYS/physics_wrf/module_cu_ntiedtke.F" src/ &&
  make -f "$HERE/physics/ntiedtke.mk" SRC="$B/src" TEST="$HEX_TREE/tests/ntiedtke_native" replay && ./replay
}
part ntiedtke nt_build

# 9. Opt-in (HX11_PARTS must name it): the library with the f1 tap transport and probe_cloudiness_capture, plus the
#    published x1.2562 mesh and its 2-way partition, for test_mpas_native_backend's driver-seam cases. The probe links
#    the library by absolute rpath, so build this part on the host that runs the tests, into its own OUT.
tap_build() {
  [ -n "${HX11_PARTS:-}" ] || return 0
  cd "$OUT" && mkdir -p tmp mesh && TMPDIR=$OUT/tmp PYTHONPATH=$HEX_TREE/src "$PY" "$HERE/physics/tap_library.py" \
    "$OUT" "$MPAS_REF" "$JOBS" || return 1
  cd "$OUT/mesh" && { [ -s x1.2562.grid.nc ] || { curl -fsSLO https://www2.mmm.ucar.edu/projects/mpas/atmosphere_meshes/x1.2562.tar.gz && tar xzf x1.2562.tar.gz; }; } &&
  echo "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["grid_sha256_file"])' \
      "$HEX_TREE/tools/native_dry_reference/REFERENCE-PINS.json")  x1.2562.grid.nc" | sha256sum -c - &&
  test -s x1.2562.graph.info.part.2
}
case " ${HX11_PARTS:-} " in *" tap "*) part tap tap_build ;; esac

[ -z "${HX11_X1_2562_INIT:-}" ] || { mkdir -p "$OUT/start" && cp -f "$HX11_X1_2562_INIT" "$OUT/start/x1.2562.init.nc"; }

# env.sh: every path relative to the env.sh's own folder, so the folder can be copied whole to another host.
rel() { [ -e "$OUT/$1" ] && echo "export $2=\"\$H/$1\""; }
LIB=$(cd "$OUT" && { find resources/native/library -name libmpasphys_native.so 2>/dev/null; find resources -name libmpasphys_native.so 2>/dev/null; } | head -n 1)  # the relocated copy first
{
  echo '# HX11 physics referees; source me. Paths are relative to this file.'
  echo 'H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)'
  [ -n "$LIB" ] && { echo "export MPAS_NATIVE_LIBRARY=\"\$H/$LIB\""; echo "export P25_NATIVE_PHYSICS_LIBRARY=\"\$H/$LIB\"";
                     echo "export MPAS_CONVECTIVE_NATIVE_LIBRARY=\"\$H/$LIB\""; }
  rel convective MPAS_CONVECTIVE_REFERENCE
  rel diagnostics MPAS_DIAGNOSTICS_REFERENCE
  rel numeric MPAS_PHYSICS_REFERENCE_DIR
  rel start/x1.2562.init.nc WOOF_HEX_CKPT_INIT
  rel diagnostics/columns MPAS_PHYSICS_REAL_COLUMNS
  rel surface P25_NATIVE_DIR
  echo 'export P25_RECEIPTS="${TMPDIR:-/tmp}/hx11-p25-receipts"'
  rel ysu_gwdo/libysu_gwdo_oracle.so YSU_GWDO_ORACLE
  rel ugwp_ngw MPAS_UGWP_ORACLE_WORK
  rel kain_fritsch MPAS_KF_ORACLE
  rel ntiedtke MPAS_NTIEDTKE_ORACLE
  echo 'export MPAS_NTIEDTKE_RECEIPT="${TMPDIR:-/tmp}/hx11-ntiedtke-receipt.json"'
  rel mpas-source MPAS_REF
  if [ -x "$OUT/tap/probe_cloudiness_capture" ]; then   # the tap variant (part 9) names the library the seam tests load
    rel tap/libmpasphys_native.so MPAS_NATIVE_TAP_LIBRARY
    rel mesh/x1.2562.grid.nc MPAS_NATIVE_MESH
    rel mesh/x1.2562.grid.nc WOOF_HEX_CKPT_GRID
    rel mesh/x1.2562.graph.info MPAS_NATIVE_GRAPH
  fi
} > "$OUT/env.sh"

# The pinned source the tests recheck by hash travels with the referees (physics_noahmp is never copied).
mkdir -p "$OUT/mpas-source" && (cd "$MPAS_REF" && tar --exclude=.git --exclude=src/core_atmosphere/physics/physics_noahmp -cf - src) | tar -xf - -C "$OUT/mpas-source"

"$PY" "$HERE/physics_receipt.py" "$OUT" "$MPAS_REF" "$HEX_TREE" > "$OUT/receipt.json"
cat "$OUT/parts.tsv"
# A part that did not build is this script's failure: the caller logs the family by name and keeps no READY mark.
! grep -P "\tfailed\t" "$OUT/parts.tsv"
