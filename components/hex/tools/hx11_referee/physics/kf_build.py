"""Prepare a standalone oracle build; the caller runs make with -j4.

Usage: kf_build.py MPAS_SOURCE BUILD_DIRECTORY (with tests/kain_fritsch_oracle on PYTHONPATH)
HX11 copy of the dev-tree builder the shipped tree lacks; unchanged otherwise.
The pristine module is copied, never edited. Only test ABI/driver slices are new.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys
from woof.hex.mpasphys import kain_fritsch_v842 as kf
from helpers import HELPER_SOURCE
from optional import native_optional_source, optional_source

# HX11: the oracle folder (tests/kain_fritsch_oracle) is the one on PYTHONPATH that holds helpers.py.
ORACLE = Path(sys.modules["helpers"].__file__).resolve().parent


def native_batch_source(wrapper):
    """Whole CPS call with native i/k/j extents and Rust's one-byte flags."""
    start = wrapper.index("! MPAS-A v8.4.2 module_cu_kfeta.F:19-361.")
    stop = wrapper.index("! MPAS-A v8.4.2 module_cu_kfeta.F:2765-2851.")
    source = wrapper[start:stop]
    source = source.replace("kf_native_column(nz,", "kf_native_batch(nz,nc,")
    source = source.replace("value :: nz", "value :: nz,nc")
    source = source.replace("fields(1,", "fields(nc,").replace("state(1,", "state(nc,")
    source = source.replace("surface(1,1,7)", "surface(nc,1,7)")
    source = source.replace("integer(c_int),intent(inout) :: active", "integer(c_int8_t),intent(inout) :: active(nc)")
    source = source.replace("cu_act_flag(1,1)", "cu_act_flag(nc,1)", 1)
    source = source.replace("cu_act_flag=active/=0", "cu_act_flag(:,1)=active/=0")
    for extent in ("ide", "ime", "ite"):
        source = source.replace(f"{extent}=1,", f"{extent}=nc,")
    source = source.replace("if(cu_act_flag(1,1)) active=1", "where(cu_act_flag(:,1)) active=1")
    return source


def prepare(source_root, build_dir):
    source = Path(source_root) / "src/core_atmosphere/physics/physics_wrf/module_cu_kfeta.F"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != kf.SOURCE_SHA256:
        raise ValueError(f"KF oracle requires the pinned MPAS source: {digest}")
    target = Path(build_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target / source.name)
    wrapper = ORACLE.joinpath("wrapper.f90").read_text()
    (target / "wrapper.f90").write_text(wrapper + native_optional_source(wrapper) + native_batch_source(wrapper))
    shutil.copyfile(ORACLE.joinpath("dump_io.rs"), target / "dump_io.rs")
    (target / "host.cpp").write_text('''#include <cmath>
#define KF_HOST_TEST 1
#define KFDEV
#define __fadd_rn(a,b) (float(a)+float(b))
#define __fsub_rn(a,b) (float(a)-float(b))
#define __fmul_rn(a,b) (float(a)*float(b))
#define __fdiv_rn(a,b) (float(a)/float(b))
#define __fsqrt_rn(a) sqrtf(a)
#define gfk_exp_fma(a) expf(a)
#define gfk_log(a) logf(a)
#define gfk_pow(a,b) powf(a,b)
''' + kf.CUDA_SOURCE + HELPER_SOURCE + optional_source(), encoding="utf-8")
    (target / "Makefile").write_text('''FC = gfortran
FFLAGS = -O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -fconvert=big-endian -fPIC -cpp -Dmpas -ffree-form -ffree-line-length-none --coverage
CXXFLAGS = -O3 -std=c++17 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -fPIC
all: libnative.so libtranslated.so kf_dump_io
kf_dump_io: dump_io.rs
\trustc --edition=2021 -O $< -o $@
module_cu_kfeta.o: module_cu_kfeta.F
\t$(FC) $(FFLAGS) -c $< -o $@
wrapper.o: wrapper.f90 module_cu_kfeta.o
\t$(FC) $(FFLAGS) -c $< -o $@
libnative.so: module_cu_kfeta.o wrapper.o
\t$(FC) -shared --coverage $^ -o $@
libtranslated.so: host.cpp
\t$(CXX) $(CXXFLAGS) -shared $< -o $@
''', encoding="utf-8")
    (target / "source-pins.json").write_text(json.dumps({
        "source_path": str(source), "source_sha256": digest,
        "cuda_source_sha256": hashlib.sha256(kf.CUDA_SOURCE.encode()).hexdigest(),
        "precision": "single; no FFLAGS_PROMOTION", "native_module_modified": False,
        "host_math": "system glibc expf/logf/powf/sqrtf", "proof": "standalone only",
    }, indent=2) + "\n")


if __name__ == "__main__":
    prepare(*sys.argv[1:])
