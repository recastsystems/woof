"""Exercise the emitted Thompson sedimentation arithmetic, including the fast warp."""
import shutil
import subprocess

import pytest

from woof.hex.mpasphys import thompson_aero_v842 as aero, thompson_v842 as classic
from woof.hex.mpasphys.driver_v842 import resolve_namelist
from test_mpasphys_correct_mode_v842 import deck


@pytest.mark.parametrize("scheme", ("mp_thompson", "mp_thompson_aerosols"))
def test_correct_mode_books_cloud_and_uses_dry_density(scheme):
    text = deck("none", mode="correct", config_microp_scheme=scheme)
    run = resolve_namelist(text, backends={"microphysics": "hex-cuda"})
    assert {"WB1", "WB3", "WB8"} <= run.corrections
    assert not run.gaps


@pytest.mark.parametrize("module", (classic, aero))
@pytest.mark.parametrize("mode,workspace", (("strict", False), ("strict", True), ("fast", True)))
def test_cloud_only_bottom_flux(tmp_path, module, mode, workspace):
    # Execute the actual emitted loop for a single bottom cloud layer. The
    # layer above, and all lanes other than lane zero, have zero flux.
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    args = dict(device_math_source="// math", numerics=mode, workspace=workspace, max_levels=55)
    exact = module.cuda_source(**args)
    scheme = "mp_thompson" if module is classic else "mp_thompson_aerosols"
    plan = resolve_namelist(deck("none", mode="correct", config_microp_scheme=scheme),
                            backends={"microphysics": "hex-cuda"})
    corrected = module.cuda_source(**args, corrections=("WB1",)) if "WB1" in plan.corrections else exact
    warp = mode == "fast" and workspace
    if warp:
        start = corrected.index("void tc_sed_cloud_warp(")
        end = classic._body_end(corrected, corrected.index("{", start))
        helper = corrected[start:end]
        call = next(line.split(")) ", 1)[1] for line in corrected.splitlines()
                    if "tc_sed_cloud_warp(vtck" in line)
    else:
        helper = ""
        call = corrected.split("// MPAS module_mp_thompson.F:3443\n", 1)[1].split(
            "// MPAS module_mp_thompson.F:3460", 1)[0]
    harness = """
#include <algorithm>
#include <cstdio>
#define tc_mul(a,b) ((a)*(b))
#define tc_mul_rn(a,b) ((a)*(b))
#define tc_div(a,b) ((a)/(b))
#define tc_add(a,b) ((a)+(b))
#define tc_sub(a,b) ((a)-(b))
#define tc_max(a,b) std::max((a),(b))
#define tc_any(...) true
#define TC_SED_PER_LANE 2
template<typename T> using TcCol=T*;
float tc_sed_above(float*,int,int){return 0.f;}
""" + helper + """
int main() {
 int k, kts=1, kte=2, ksed1[5]={0,0,0,0,1}, tcs_lane=0;
 float settled=0.f, *cloudncv=&settled; float dt=8.f, pptrain=0.25f, r1=1.e-12f;
 float vtck[2]={0.125f}, rc[2]={0.0009765625f}, vtnck[2]={}, nc[2]={};
 float qcten[2]={}, ncten[2]={}, sed_c[2], sed_n[2], odzq, orho;
 float dzq[2]={32.f,32.f}, rho[2]={0.5f,0.5f};
 float tcs_odzq[2]={1.f/32}, tcs_orho[2]={2.f};
""" + call + """
 printf("%.12g %.12g %.12g", -qcten[0]*dt*rho[0]*dzq[0], settled, pptrain);
}
"""
    binary = tmp_path / "flux"
    subprocess.run([compiler, "-x", "c++", "-", "-o", str(binary)], input=harness,
                   text=True, check=True)
    loss, ground, rain = map(float, subprocess.check_output([binary]).split())
    assert loss == 2**-10
    assert ground == loss
    assert rain == 0.25
