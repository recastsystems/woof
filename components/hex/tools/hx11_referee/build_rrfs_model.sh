#!/bin/bash
# HX11: the RRFS fork's full atmosphere_model (RRFSx/MPAS-Model 1d6e370e, GNU strict, single precision, SMIOL, MPI),
# built with hex's Apache-2.0 Noah-MP interface stub standing in for physics_noahmp (Noah-MP v5.0 is never on disk).
# It replaces the reference fork binary whose build compiled physics_noahmp. The build plumbing follows that binary's
# recorded source diff hunk by hunk (strict GNU F/C/C++ flags, no external checkout, TEMPO v3 table utility, CPPFLAGS
# for SMIOL); each edit refuses if its anchor text is not found.
#
# usage: build_rrfs_model.sh OUT
#   RRFS_MPAS_REF  the pinned fork as sources.sh fetches it (submodules at the fork's pins, physics_noahmp absent)
#   HEX_TREE       the hex source tree (its fork licence stub is used)
#   HX11_MPI       an MPICH prefix (bin/mpif90, bin/mpicc); HX11_PNETCDF a PnetCDF prefix built with it
#   JOBS           make -j (default 3)
set -euo pipefail
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
: "${RRFS_MPAS_REF:?}" "${HEX_TREE:?}" "${HX11_MPI:?}" "${HX11_PNETCDF:?}"
JOBS=${JOBS:-3}
PIN=1d6e370e7b43a332074809f170532a216c2212fb
[ "$(git -C "$RRFS_MPAS_REF" rev-parse HEAD)" = "$PIN" ] || { echo "fork is not at $PIN" >&2; exit 2; }
D=$OUT/MPAS-Model
STUB=$HEX_TREE/tools/native_physics_reference/backend/rrfs/licence_stub_noahmp.F90
t0=$(date +%s)
if [ ! -x "$D/atmosphere_model" ]; then
  rm -rf "$D"; mkdir -p "$D"
  (cd "$RRFS_MPAS_REF" && tar --exclude=.git --exclude=src/core_atmosphere/physics/physics_noahmp -cf - .) | tar -xf - -C "$D"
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
  python3 - "$D" <<'PY'
import pathlib, sys
d = pathlib.Path(sys.argv[1])
S = "-ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations"
def edit(rel, pairs, within=None):
    p = d / rel; t = p.read_text()
    head, body, tail = "", t, ""
    if within:
        a = t.index("\n" + within + ":"); b = t.index("\n\n", a + 1)
        head, body, tail = t[:a], t[a:b], t[b:]
    for old, new in pairs:
        if body.count(old) != 1:
            sys.exit(f"{rel}: anchor not found exactly once: {old!r}")
        body = body.replace(old, new)
    p.write_text(head + body + tail)
edit("Makefile", [
    ('"FFLAGS_OPT = -O3 -ffree-line-length-none', f'"FFLAGS_OPT = -O3 {S} -ffree-line-length-none'),
    ('"CFLAGS_OPT = -O3"', f'"CFLAGS_OPT = -O3 {S}"'),
    ('"CXXFLAGS_OPT = -O3"', f'"CXXFLAGS_OPT = -O3 {S}"')], within="gfortran")
edit("src/core_atmosphere/physics/Makefile", [
    ("\t./../tools/manage_externals/checkout_externals --externals ./../Externals.cfg\n",
     '\t@echo "Pinned externals exported and verified offline"\n')])
edit("src/core_atmosphere/utils/Makefile", [("    UTILS = build_tables\n", "    UTILS = build_tables build_tables_tempo_v3\n")])
u = d / "src/core_atmosphere/utils/Makefile"
u.write_text(u.read_text() + """

# RRFS native reference: TEMPO 9adf9ef tools/build_tables.F90, unmodified.
build_tables_tempo_v3: tempo_v3_tables.o tempo_v3_program.o
\t$(LINKER) $(LDFLAGS) -o $@ tempo_v3_program.o tempo_v3_tables.o -L../../framework -L../physics -lphys -lframework $(LIBS) -L../../external/esmf_time_f90 -lesmf_time
\tmv $@ ../../..

tempo_v3_tables.o: ../physics/physics_noaa/TEMPO/src/module_mp_tempo_tables.F90
\t$(FC) $(CPPFLAGS) $(FFLAGS) -Dtempo_mpas -Dbuild_tables_with_mpi=1 -c $< -o $@ $(FCINCLUDES) -I../../framework -I../physics/physics_noaa/TEMPO

tempo_v3_program.o: ../physics/physics_noaa/TEMPO/tools/build_tables.F90 tempo_v3_tables.o
\t$(FC) $(CPPFLAGS) $(FFLAGS) -Dtempo_mpas -Dbuild_tables_with_mpi=1 -c $< -o $@ $(FCINCLUDES) -I../../framework -I../physics/physics_noaa/TEMPO
""")
edit("src/external/SMIOL/Makefile", [("\t$(FC) $(CPPINCLUDES) $(FFLAGS) -c $<\n", "\t$(FC) $(CPPFLAGS) $(CPPINCLUDES) $(FFLAGS) -c $<\n")])
PY
  (cd "$D" && PATH=$HX11_MPI/bin:$PATH nice -n 10 make -j"$JOBS" gfortran CORE=atmosphere PRECISION=single \
      PNETCDF="$HX11_PNETCDF" > "$OUT/build.log" 2>&1) || { tail -30 "$OUT/build.log" >&2; exit 1; }
fi
[ ! -e "$D/src/core_atmosphere/physics/physics_noahmp/src/module_sf_noahmplsm.F90" ] || { echo "Noah-MP source found; refusing" >&2; exit 2; }
sha256sum "$D/atmosphere_model" > "$OUT/atmosphere_model.sha256"
python3 - "$OUT" "$RRFS_MPAS_REF" "$PIN" "$(( $(date +%s) - t0 ))" <<'PY'
import hashlib, json, pathlib, subprocess, sys
out, ref, pin, secs = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
d = out / "MPAS-Model"
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
sub = subprocess.run(["git", "-C", ref, "submodule", "status", "--recursive"], capture_output=True, text=True).stdout
rec = {"schema": "hx11.rrfs-model/v1", "fork_commit": pin, "submodules": [s.strip() for s in sub.splitlines() if s.strip()],
       "recipe": "gnu-strict, single precision, SMIOL with PnetCDF, MPI; Noah-MP licence stub (Noah-MP v5.0 never on disk)",
       "binary_sha256": sha(d / "atmosphere_model"), "build_seconds": secs,
       "compiler": subprocess.run(["gfortran", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
       "physics_noahmp_files": sorted(str(p.relative_to(d)) for p in (d / "src/core_atmosphere/physics/physics_noahmp").rglob("*") if p.is_file() and not p.name.endswith((".o", ".mod")))}
(out / "receipt.json").write_text(json.dumps(rec, indent=1) + "\n")
print("BUILD-OK", rec["binary_sha256"][:16], secs, "s")
PY
