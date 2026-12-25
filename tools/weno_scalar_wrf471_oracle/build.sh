#!/usr/bin/env bash
# Build WRF v4.7.1's own advect_scalar_weno and advect_scalar_wenopd, without edits,
# as a small program; beside it the compiler controls and the copy that stores its fluxes.
# usage: build.sh WRF_SOURCE_ROOT BUILD_DIR
set -euo pipefail
[[ $# -eq 2 ]] || { echo 'usage: build.sh WRF_SOURCE_ROOT BUILD_DIR' >&2; exit 2; }
src=$(realpath "$1"); out=$(realpath -m "$2")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
shared=$(cd "$here/../advect_wrf471_oracle" && pwd)
( cd "$src" && sha256sum -c "$shared/SOURCES.sha256" )
defs=(-Dwrfmodel -DEM_CORE=1 -DNMM_CORE=0 -DRWORDSIZE=4 -DIWORDSIZE=4 -DDWORDSIZE=8 -DLWORDSIZE=4)
base=(-cpp -ffree-form -ffree-line-length-none -fallow-argument-mismatch)
ref=(-O0 -ffp-contract=off -fcheck=all -fbacktrace -g)
# strict is what the native strict WRF of docs/dynamics-options.md is built with
strict=(-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize)
build() {  # NAME ADVECT_SOURCE FLAGS...
  local dir="$out/$1" advect="$2"; shift 2
  mkdir -p "$dir"
  ( cd "$dir"
    for f in "$shared/stub_wrf.F90" "$src/share/module_model_constants.F" "$src/frame/module_wrf_error.F" "$advect" "$here/run_weno.F90"; do
      nice -n 10 gfortran -c "${base[@]}" "$@" "${defs[@]}" "$f" -o "$(basename "${f%.F*}").o"
    done
    nice -n 10 gfortran -o run_weno ./*.o
    if nm -u "$(basename "${advect%.F*}").o" | grep -q '_ZGV'; then echo 'vector libm in the reference' >&2; exit 4; fi )
}
mkdir -p "$out"
python3 "$here/tap_fluxes.py" "$src/dyn_em/module_advect_em.F" "$out/module_advect_em_taps.F"
build reference "$src/dyn_em/module_advect_em.F" "${ref[@]}"
build strict "$src/dyn_em/module_advect_em.F" "${strict[@]}"
build snan "$src/dyn_em/module_advect_em.F" "${ref[@]}" -finit-real=snan -finit-integer=-999999 -finit-derived
build taps "$out/module_advect_em_taps.F" "${ref[@]}" -DWENO_TAPS
for routine in advect_scalar_weno advect_scalar_wenopd; do
  nm --defined-only "$out/reference/module_advect_em.o" | grep -q "__module_advect_em_MOD_${routine}$"
done
{ gfortran --version | head -1; ldd --version | head -1; printf 'reference: %s\n' "${base[*]} ${ref[*]} ${defs[*]}"; printf 'strict: %s\n' "${strict[*]}"; } > "$out/compiler.txt"
( cd "$out" && sha256sum */run_weno > programs.sha256 )
echo 'built reference, strict, snan and taps'
