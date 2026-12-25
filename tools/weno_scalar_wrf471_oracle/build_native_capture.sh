#!/usr/bin/env bash
# Link a native WRF 4.7.1 whose advect_scalar_weno and advect_scalar_wenopd also store their calls, against an
# existing build that is only read.  usage: build_native_capture.sh WRF_BUILD_ROOT OUT_DIR
set -euo pipefail
[[ $# -eq 2 ]] || { echo 'usage: build_native_capture.sh WRF_BUILD_ROOT OUT_DIR' >&2; exit 2; }
R=$(realpath "$1"); O=$(realpath -m "$2"); here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); mkdir -p "$O"; cd "$O"
FC=$(sed -n 's/^DM_FC *= *//p' "$R/configure.wrf")
FLAGS=(-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize -w -ffree-form -ffree-line-length-none
       -fconvert=big-endian -frecord-marker=4 -fallow-argument-mismatch -fallow-invalid-boz)
DEFS=(-DEM_CORE=1 -DNMM_CORE=0 -DNMM_MAX_DIM=2600 -DDA_CORE=0 -DWRFPLUS=0 -DIWORDSIZE=4 -DDWORDSIZE=8 -DRWORDSIZE=4
      -DLWORDSIZE=4 -DNONSTANDARD_SYSTEM_SUBR -DWRF_USE_CLM -DDM_PARALLEL -DNETCDF -DLANDREAD_STUB=1
      -DUSE_ALLOCATABLES -Dwrfmodel -DLIMIT_ARGS -DCONFIG_BUF_LEN=65536 -DMAX_DOMAINS_F=21 -DMAX_HISTORY=25 -DNMM_NEST=0)
grep -q '^FCOPTIM *= *-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize' "$R/configure.wrf" \
  || { echo 'the build uses other optimisation flags' >&2; exit 3; }
object() {  # NAME SOURCE
  sed -e "s/^\!.*'.*//" -e "s/^ *\!.*'.*//" "$2" > "$1.G"
  /lib/cpp -P -nostdinc -I"$R/inc" "${DEFS[@]}" -I. -traditional-cpp "$1.G" > "$1.bb"
  "$R/tools/standard.exe" "$1.bb" | /lib/cpp -P -nostdinc -traditional-cpp > "$1.f90"
  "$FC" -o "$1.o" -c "${FLAGS[@]}" -J"$O/mod" -I"$R/inc" -I"$R/frame" -I"$R/share" -I"$R/phys" -I"$R/dyn_em" \
    -I"$R/external/esmf_time_f90" "$1.f90"
}
mkdir -p mod
python3 "$here/capture_native.py" "$R/dyn_em/module_advect_em.F" captured.F
object pristine "$R/dyn_em/module_advect_em.F"; object captured captured.F
E=$R/external
for which in pristine captured; do
  "$FC" -o "wrf-$which.exe" "${FLAGS[@]}" "$R/main/wrf.o" "$R/main/module_wrf_top.o" "$which.o" "$R/main/libwrflib.a" \
    "$E/fftpack/fftpack5/libfftpack.a" "$E/io_grib1/libio_grib1.a" "$E/io_grib_share/libio_grib_share.a" \
    "$E/io_int/libwrfio_int.a" -L"$E/esmf_time_f90" -lesmf_time "$E/RSL_LITE/librsl_lite.a" \
    "$R/frame/module_internal_header_util.o" "$R/frame/pack_utils.o" -L"$E/io_netcdf" -lwrfio_nf \
    -L/usr/lib/x86_64-linux-gnu -lnetcdff -lnetcdf -lm
done
rm -f ./*.G ./*.bb
sha256sum wrf-*.exe > programs.sha256
echo built wrf-pristine.exe and wrf-captured.exe
