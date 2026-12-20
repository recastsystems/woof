#!/bin/bash
# HX11 transport fixture: a native MPAS-A v8.4.2 atmosphere_model (GNU strict, single precision, SMIOL), built with
# hex's Apache-2.0 Noah-MP interface stub standing in for physics_noahmp (Noah-MP v5.0 is never on disk), then one
# x1.2562 step that writes ruAvg/wwAvg, extracted into the fixture WOOF_HEX_NATIVE_TRANSPORT_FIXTURE names.
#
# usage: build_transport.sh OUT
#   MPAS_REF    MPAS-Model v8.4.2 as sources.sh fetches it (physics_noahmp absent)
#   HEX_TREE    the hex source tree (its licence stub and native_dry_reference tools are used)
#   HX11_MPI    an MPICH prefix (bin/mpif90, bin/mpicc) and HX11_PNETCDF a PnetCDF prefix built with it; the
#               native library build (build_physics.sh) leaves both under resources/native/
#   HX11_X1_2562_INIT  the x1.2562 init.nc the fixture starts from (with qv)
#   JOBS        make -j (default 4)
set -euo pipefail
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
: "${MPAS_REF:?}" "${HEX_TREE:?}" "${HX11_MPI:?}" "${HX11_PNETCDF:?}"
JOBS=${JOBS:-4}; HERE=$(cd "$(dirname "$0")" && pwd)
D=$OUT/MPAS-Model
STUB=$HEX_TREE/tools/native_physics_reference/backend/licence_stub_noahmp.F90
if [ ! -x "$D/atmosphere_model" ]; then
  rm -rf "$D"; mkdir -p "$D"
  (cd "$MPAS_REF" && tar --exclude=.git --exclude=src/core_atmosphere/physics/physics_noahmp -cf - .) | tar -xf - -C "$D"
  N=$D/src/core_atmosphere/physics/physics_noahmp
  [ ! -e "$N" ] || { echo "physics_noahmp is present in the copy; refusing" >&2; exit 2; }
  mkdir -p "$N/utility" "$N/src" "$N/drivers/mpas" "$N/parameters"
  cp "$STUB" "$N/drivers/mpas/licence_stub_noahmp.F90"
  printf 'all:\n\t@true\nsrc_lib utility_lib clean:\n\t@true\n' > "$N/src/Makefile"
  cp "$N/src/Makefile" "$N/utility/Makefile"
  cat > "$N/drivers/mpas/Makefile" <<'MK'
# HX11: hex's Apache-2.0 interface stub in place of Noah-MP v5.0; every stub routine stops the run by name.
all: licence_stub_noahmp.o
licence_stub_noahmp.o: licence_stub_noahmp.F90
	$(FC) $(CPPFLAGS) $(COREDEF) $(FFLAGS) -c licence_stub_noahmp.F90 $(CPPINCLUDES) $(FCINCLUDES) -I../../../../../framework -I../../..
driver_lib: licence_stub_noahmp.o
	ar -ru ../../../libphys.a licence_stub_noahmp.o
clean:
	rm -f *.o *.mod
MK
  python3 "$HEX_TREE/tools/native_dry_reference/edit_makefile_flags.py" "$D/Makefile" gfortran \
      "-O3 " "-O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations "
  (cd "$D" && PATH=$HX11_MPI/bin:$PATH make -j"$JOBS" gfortran CORE=atmosphere PRECISION=single \
      PNETCDF="$HX11_PNETCDF" > "$OUT/build.log" 2>&1) || { tail -30 "$OUT/build.log" >&2; exit 1; }
fi
if [ ! -s "$OUT/atmosphere_model.sha256" ]; then
  bash "$HEX_TREE/tools/native_dry_reference/check_single_threaded.sh" "$OUT/build.log" "$D/atmosphere_model"
  sha256sum "$D/atmosphere_model" > "$OUT/atmosphere_model.sha256"
fi
echo "BUILD-OK $(cut -c1-16 "$OUT/atmosphere_model.sha256")"

# One native step on the real x1.2562 2023-03-31 12Z init (qv nonzero), through the tree's own run script:
# physics suite none, RK2, dt 20 s, 4 acoustic substeps, 3 splits, monotonic scalar transport, writing ruAvg/wwAvg.
: "${HX11_X1_2562_INIT:?HX11_X1_2562_INIT must name the x1.2562 init.nc}"
PY=${HX11_PYTHON:-python3}
C=$OUT/case; rm -rf "$C"; mkdir -p "$C/native/hx11-atmosphere"
ln -s "$D/atmosphere_model" "$C/native/hx11-atmosphere/atmosphere_model"
for s in "$D"/stream_list.atmosphere.*; do ln -s "$s" "$C/native/hx11-atmosphere/"; done
( export PATH=$HX11_MPI/bin:$PATH LD_LIBRARY_PATH=$HX11_MPI/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  MESH=x1.2562 START=2023-03-31_12:00:00 INIT_FILE=$HX11_X1_2562_INIT DT=20.0 DUR=0_00:00:20 OUT=0_00:00:20 \
  EXTRA_STREAM_VARS="ruAvg wwAvg" PYTHON=$PY \
  bash "$HEX_TREE/tools/native_dry_reference/run_native_jw.sh" "$C" run hx11 step 2 4 ) > "$OUT/run.log" 2>&1 \
  || { tail -20 "$OUT/run.log" >&2; exit 1; }
RUN=$C/jw/hx11/step
F=$OUT/fixture; rm -rf "$F"; mkdir -p "$F"
rustc -O --edition 2021 "$HEX_TREE/tools/netcdf_fixture.rs" -o "$OUT/netcdf_fixture" -l netcdf
T0=$(ls "$RUN"/tracer.*.nc | sort | head -1); T1=$(ls "$RUN"/tracer.*.nc | sort | tail -1)
[ "$T0" != "$T1" ] || { echo "the native run wrote one tracer file; need the start and the step" >&2; exit 1; }
"$OUT/netcdf_fixture" extract "$T0" "$F/t0" rho_zz qv
"$OUT/netcdf_fixture" extract "$T1" "$F/t1" rho_zz qv ruAvg wwAvg
cp "$HX11_X1_2562_INIT" "$F/x1.2562.init.nc"
"$PY" - "$F" "$OUT/atmosphere_model.sha256" <<'PYEOF'
import hashlib, json, pathlib, sys
f = pathlib.Path(sys.argv[1])
hashes = {str(p.relative_to(f)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(f.rglob("*")) if p.is_file()}
json.dump({"input_file": "x1.2562.init.nc", "hashes": hashes,
           "native": {"model_sha256": pathlib.Path(sys.argv[2]).read_text().split()[0],
                      "recipe": "MPAS-A v8.4.2 gnu-strict single SMIOL, Noah-MP licence stub; physics none",
                      "run": "x1.2562 2023-03-31_12 one step: dt 20, RK2, 4 substeps, 3 splits, monotonic"}},
          open(f / "fixture.json", "w"), indent=1)
PYEOF
echo "export WOOF_HEX_NATIVE_TRANSPORT_FIXTURE=\"\$(cd \"\$(dirname \"\${BASH_SOURCE[0]}\")\" && pwd)/fixture\"" > "$OUT/env.sh"
echo "FIXTURE-OK $F"
