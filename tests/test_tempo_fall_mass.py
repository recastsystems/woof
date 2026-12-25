"""The ground gets the water that TEMPO's fall takes out of the column (processor only).

Breakage this prevents: a call melts, freezes and condenses before anything falls, the air's density moves with it, and
TEMPO worked the fall with the new density on layers of the old depth.  The model keeps rho * dz of the state it handed
in, so the ground got more or less water than the model's layers lost: 0.13 mm of 2.6 mm in one storm column and one
300 s call, 0.01 mm of 0.5 mm in one 18 s call.  The closed limiter (``tempo_rain_snow_limiter``, the default outside
strict numerics) now works the fall at the density the call started with (``fall_on_host_mass``).
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from woof.core import tempo_runtime as trt

CHECK = Path(__file__).resolve().parents[1] / "tools" / "tempo_ref" / "fall_mass_check.cpp"
CXX = shutil.which("g++") or shutil.which("clang++")
VERSIONS = ("v3.2.5", "v3.0.3")


@pytest.fixture(scope="module")
def fall(tmp_path_factory):
    if CXX is None:
        pytest.skip("needs a C++ compiler (g++ or clang++)")
    built = {}

    def run(version, *args):
        if version not in built:
            out = tmp_path_factory.mktemp("fall") / "check"
            kernels = trt.kernel_dir(version).resolve()
            subprocess.run([CXX, "-std=c++17", "-O1", "-w", f"-DHAIL={int(version == 'v3.2.5')}",
                            f'-DHDR_COMMON="{kernels / "tempo_common.cuh"}"',
                            f'-DHDR_COLUMN="{kernels / "tempo_column.cuh"}"', str(CHECK), "-o", str(out)],
                           check=True, capture_output=True, text=True, timeout=300)
            built[version] = out
        text = subprocess.run([str(built[version]), *map(str, args)], check=True, capture_output=True, text=True,
                              timeout=300).stdout
        return {k: float(v) for k, v in (line.split() for line in text.splitlines())}

    return run


@pytest.mark.parametrize("scheme", ("explicit", "semi"))
@pytest.mark.parametrize("version", VERSIONS)
def test_the_ground_gets_what_the_layers_lose(fall, version, scheme):
    r = fall(version, 2000, 3, scheme, 1)
    assert r["precipitation"] > 1.0, r
    assert r["worst"] < 1e-7, r                 # mm in a column and call: the floors of the content (1e-12 kg/m3)
    assert r["short"] > -1e-10, r               # kg/kg: no layer gives more than it holds
    assert r["content_step"] < 1e-14 and r["floors"] == 0, r        # a layer's content is its mixing ratio's
    left_out = fall(version, 2000, 3, scheme, 1, "left_out")        # the same columns on the density after the processes
    assert left_out["mean"] > 0.01 and left_out["worst"] > 0.1 and left_out["short"] < -1e-6, left_out


def _functions(text):
    """(name, body) of every function in a composed kernel text."""
    for m in re.finditer(r"\b(\w+)\s*\(", text):
        i, deep = m.end(), 1
        while deep and i < len(text):
            deep += (text[i] == "(") - (text[i] == ")")
            i += 1
        body = re.match(r"\s*\{", text[i:i + 80])
        if not body or m[1] in ("if", "for", "while", "switch"):
            continue
        j = k = i + body.end()
        deep = 1
        while deep and k < len(text):
            deep += (text[k] == "{") - (text[k] == "}")
            k += 1
        yield m[1], text[j:k]


def _falling_columns(text):
    """Of every function that sets a density and then lets water fall: its name and the text between the two."""
    for name, body in _functions(re.sub(r"//[^\n]*", "", text)):
        first = re.search(r"\b(?:gfs_)?(?:semilag\w*|sedimentation)\s*\(P, C", body)
        density = [] if not first else list(re.finditer(r"\brho(?:\[k\]|_k) = [^;]*;", body[:first.start()]))
        if density:
            yield name, density, body[density[-1].start():first.start()]


@pytest.mark.parametrize("version,form,columns", [
    ("v3.2.5", "ordinary", 1), ("v3.0.3", "ordinary", 1), ("v3.2.5", "mixed", 1), ("v3.0.3", "mixed", 1),
    ("v3.2.5", "regional_dry", 1), ("v3.2.5", "arwen_plus", 2), ("v3.2.5", "gfs_fast", 1), ("v3.2.5", "adjoint", 2)])
def test_every_form_of_the_column_falls_on_the_host_mass(version, form, columns):
    """Each form of the column, written out or made from the same headers, takes the density of the state handed in
    after its last own density and before anything falls."""
    pytest.importorskip("cupy")
    directory = trt.kernel_dir(version)
    if form == "ordinary":
        text = trt.composed_source(kernel_dir=directory)
    elif form == "gfs_fast":
        from woof.core.tempo_gfs_fast import gfs_fast_source
        text = gfs_fast_source(directory)
    elif form == "adjoint":
        from woof.ad.tempo_gfs.generate import generate
        text = generate(check=False)[0]
    else:
        from importlib import import_module
        module = {"mixed": "tempo_mixed", "regional_dry": "tempo_regional_dry", "arwen_plus": "arwen_plus_tempo"}[form]
        text = import_module(f"woof.core.{module}").kernel_source(directory)
    found = list(_falling_columns(text))
    assert len(found) == columns, [name for name, *_ in found]
    for name, density, after in found:
        if form == "gfs_fast":      # written out in the level loop: rho_k, and the array the fall reads
            assert [d[0] for d in density[-2:]] == ["rho_k = rho_host;", "rho[k] = rho_k;"], (name, density[-2:])
        else:
            assert "fall_on_host_mass(P, C, nz, W, t1d, qv1d, qc1d, qi1d, qs1d, qg1d);" in after, name


def test_the_binary32_adjoint_hands_its_fall_the_same_density():
    pytest.importorskip("cupy")
    from woof.ad.gfs_v17.analytical import tempo325_ad_fast as twin
    text = twin.generate_fast_f32_source(check=False)[0]
    stage = text[text.index("#define DEFINE_STAGE_A_CELL"):]
    stage = stage[:stage.index("\n}\n")]
    call = stage.index("NS::fall_on_host_mass(P, C, nz, W, t1d, qv1d, qc1d, qi1d, qs1d, qg1d);")
    assert stage.rindex("W.rho[1] = ") < call < stage.index("ya_out[YA_RHO]")
