"""A fresh install of every GPU extra starts from shipped kernel images.

The breakage this prevents (3.0.8 usability round, 28 Nov 2026): every run of
a fresh ``recast-woof[gpu-cu13,regional-torch]`` printed "the prebuilt kernel pack was built
with ... nvidia-cuda-nvrtc==13.2.51; this install has ... 13.2.86" and
compiled its kernels at first use; the PyTorch check's first backward took
137 s against 0.7 s native.  PyTorch pins its own NVRTC (torch 2.15.0 pins
cuda-toolkit 13.2.2, so NVRTC 13.2.86; torch 2.10.0+cu128 pins NVRTC
12.8.93), so an extra with PyTorch never resolves the compiler the general
packs were built with, and a pin on woof's side would make the pair
unresolvable or break the pytorch.org route.  The images are carried for the
compiler each extra resolves instead.

The identities below were measured from fresh resolves (Linux x86_64, PyPI,
28 Nov 2026) with ``woof.kernel_aot.compiler_identity()``.  A new CuPy,
NVRTC or PyTorch release that a fresh resolve picks up adds a row here and
its images (tools/build_firstrun_pack.py) in the same change.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

_CUDA13 = {"cache_key": "87417f5ddafec4c853dab1863f8bb308dafc152c", "cupy": "14.2.0",
           "cupy_package": "cupy-cuda13x==14.2.0", "debug": "0", "use_pch": False, "use_ptx": False}
_CUDA12 = dict(_CUDA13, cupy_package="cupy-cuda12x==14.2.0")

#: extras -> the compiler identity a fresh resolve of them measured.
FRESH_RESOLVES = {
    ("gpu-cu13",): dict(_CUDA13, nvrtc=[13, 4], nvrtc_package="nvidia-cuda-nvrtc==13.4.92",
                        nvrtc_library_sha256="d8f82e7019fe990bcd9efe4c5c444c036ddf2d5df95090d3965ae62be2009a2c"),
    ("gpu-cu13", "regional-torch"): dict(_CUDA13, nvrtc=[13, 2], nvrtc_package="nvidia-cuda-nvrtc==13.2.86",
                                nvrtc_library_sha256="3d646504d4595919a17884c4beaa9949a8ff12085387d8b4de2baa504d7fc023"),
    ("gpu-cu12",): dict(_CUDA12, nvrtc=[12, 9], nvrtc_package="nvidia-cuda-nvrtc-cu12==12.9.86",
                        nvrtc_library_sha256="7c67c6b51ea0e0279634cebd676ff7efda1674806444520c84430ad5c35fe625"),
    ("gpu-cu12", "regional-torch-cu12"): dict(_CUDA12, nvrtc=[12, 8], nvrtc_package="nvidia-cuda-nvrtc-cu12==12.8.93",
                                     nvrtc_library_sha256="43731e24cd89e3749826304f304e8aa11fbecf1188715271b1f5018d6212b5e6"),
}


def test_every_measured_extra_is_a_gpu_extra_of_this_package():
    extras = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    declared = extras["project"]["optional-dependencies"]
    for combination in FRESH_RESOLVES:
        assert all(name in declared for name in combination), combination
    # Every CUDA extra a user can name, alone or with its PyTorch extra, has a measured row.
    assert {("gpu-cu13",), ("gpu-cu12",), ("gpu-cu13", "regional-torch"), ("gpu-cu12", "regional-torch-cu12")} <= set(FRESH_RESOLVES)


def test_the_torch_extra_resolves_the_nvjitlink_of_the_nvrtc_pytorch_pins():
    """Batched ensemble mixing assembles its PTX with nvJitLink and refuses one whose minor differs from NVRTC's
    (woof.ensemble.batch_mixing: "no installed nvJitLink matches NVRTC").  torch 2.15.0 pins NVRTC 13.2.86 and lets
    nvJitLink float, so recast-woof[gpu-cu13,regional-torch] took nvJitLink 13.4.92 (3.0.8); the extra must hold it to 13.2."""
    from packaging.requirements import Requirement
    declared = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    extra = declared["project"]["optional-dependencies"]["regional-torch"]
    caps = [Requirement(text).specifier for text in extra if Requirement(text).name == "nvidia-nvjitlink"]
    nvrtc = FRESH_RESOLVES[("gpu-cu13", "regional-torch")]["nvrtc_package"].split("==")[1]
    assert caps and all(spec.contains(nvrtc) for spec in caps)
    assert not any(spec.contains("13.4.92") for spec in caps)


def test_every_fresh_resolve_has_its_whole_first_run_pack_pinned_as_a_release_asset():
    """The wheels hold a trimmed first-run pack per compiler (PyPI's file limit); the whole one is fetched on first
    use under its pin (woof.kernel_images, tests/test_kernel_images.py)."""
    from woof.kernel_images import load_pins
    from woof.kernel_pack import digest
    pins = load_pins()
    assert pins["release"]
    for combination, identity in FRESH_RESOLVES.items():
        assert digest(identity) in pins["bundles"], combination


def test_the_builder_compiles_a_subnormal_unit_as_the_run_does(monkeypatch):
    """The regional adjoint's diff6 and Smagorinsky units keep subnormals (woof.cuda_subnormals): at run time CuPy's
    appended -ftz=true is replaced, for the unit and for the empty program CuPy's key preprocesses.  The pack builder
    did neither, NVRTC 12 refused "--ftz (-ftz) defined more than once", and no pack could hold those units."""
    pytest.importorskip("cupy")
    from woof import cuda_subnormals, kernel_aot_build, kernel_compile_worker
    from woof.certify import compile_platform
    seen = {}

    def named(row, options, target):
        seen["policy_while_naming"] = cuda_subnormals._ACTIVE.get()
        return "kern.cu"

    def compiled(arguments, target, identity):
        seen["options"] = list(arguments["options"])
        return (b"\x7fELF-image", None), {"seconds": 0.0}

    monkeypatch.setattr(kernel_aot_build, "cached_program_filename", named)
    monkeypatch.setattr(kernel_aot_build, "compiler_identity", lambda: {})
    monkeypatch.setattr(kernel_compile_worker, "compile_request", compiled)
    monkeypatch.setattr(compile_platform, "nvrtc_banner", lambda: "banner")
    monkeypatch.setattr(cuda_subnormals, "install", lambda compiler=None: None)
    source = cuda_subnormals.MARKER + "extern \"C\" __global__ void k() {}\n"
    row = {"module_key": "cupy.cache.k", "source": source, "options": ["--fmad=false", "--ftz=false"],
           "compile_request": {"backend": "nvrtc"}}
    kernel_aot_build.compile_entry(row, "sm_120")
    assert seen["policy_while_naming"] is True
    assert [option for option in seen["options"] if "ftz" in option] == ["--ftz=false"]


@pytest.mark.parametrize("combination", sorted(FRESH_RESOLVES), ids=lambda c: ",".join(c))
def test_a_fresh_resolve_starts_from_shipped_images(combination, monkeypatch):
    from woof import kernel_aot as aot
    monkeypatch.delenv("WOOF_AOT", raising=False)
    monkeypatch.delenv("WOOF_AOT_PACK", raising=False)
    identity = FRESH_RESOLVES[combination]
    held = aot.Pack(identity=identity)
    assert held.reason is None, (
        f"woof[{','.join(combination)}] resolves {identity['nvrtc_package']} and no shipped pack holds images "
        f"for it ({held.reason}): build them with tools/build_firstrun_pack.py in that environment")
    assert {row["arch"] for row in held.rows} == set(aot.ARCHITECTURES)
    assert aot.unit_pack_path("firstrun", identity).is_file()


@pytest.mark.parametrize("combination", sorted(FRESH_RESOLVES), ids=lambda c: ",".join(c))
def test_the_wheel_share_alone_serves_a_cold_default_door(combination, monkeypatch):
    """Every request a cold default door makes is held by the packs the wheels ship for its compiler, on every
    shipped architecture, with no whole first-run pack fetched.

    The breakage this prevents (3.0.8): the wheel's share of the first-run pack was ranked by compile seconds per
    byte alone, the default ``woof run --wrfinput`` start's Noah soil initialisation image fell out of it, and every
    fresh install (the whole pack is a release asset, fetched on first use; not yet published, or offline) compiled it
    at its first default run: 47 to 70 s against 13.6 s on the real 3 km case.  tools/firstrun_doors.json lists the
    doors' requests per compiler, from fresh recordings (tools/build_firstrun_pack.py --first ... --door-manifest);
    a kernel change re-records them with the first-run packs.
    """
    import json
    from woof import kernel_aot as aot
    from woof.kernel_pack import digest
    monkeypatch.delenv("WOOF_AOT", raising=False)
    monkeypatch.delenv("WOOF_AOT_PACK", raising=False)
    identity = FRESH_RESOLVES[combination]
    manifest = json.loads((Path(__file__).resolve().parents[1] / "tools" / "firstrun_doors.json").read_text())
    doors = manifest["compilers"][digest(identity)]
    assert doors["compiler"] == identity and doors["requests"] and doors["doors"]
    held = {(row["module_key"], tuple(row["options"]), row["arch"],
             json.dumps(row.get("compile_request"), sort_keys=True)) for row in aot.Pack(identity=identity).rows}
    missing = sorted({f"{request['module_key']} {arch}" for request in doors["requests"] for arch in aot.ARCHITECTURES
                      if (request["module_key"], tuple(request["options"]), arch,
                          json.dumps(request["compile_request"], sort_keys=True)) not in held})
    assert not missing, (f"woof[{','.join(combination)}]: a cold default door compiles {len(missing)} image(s) "
                         "without the whole first-run pack; rebuild the wheel share with tools/build_firstrun_pack.py "
                         "--first:\n" + "\n".join(missing[:20]))


def test_the_door_manifest_is_the_kernel_source_of_this_tree(monkeypatch):
    """Every door request the manifest names a kernel unit for is the request that unit's source makes today.

    The breakage this prevents (3.0.8): HAILCAST's column arrays moved into a workspace (``hail.cu`` and both
    generated headers changed) after the door manifest and the wheel shares were cut.  HAILCAST is on by default at
    4 km and finer, so every fresh install's default ``woof run --wrfinput`` start and ``woof go`` compiled hail at
    first use, while the share test above still passed: the manifest listed the old request, which the old images
    held.  A kernel edit in a door unit re-records the doors and rebuilds the packs in the same change.
    """
    import json
    from woof.core.kernels import module_source
    from woof.kernel_aot import source_hash
    for name in ("GPUWM_WRF_EXACT", "GPUWM_NUMERICS", "GPUWM_WRF_GLIBC"):
        monkeypatch.delenv(name, raising=False)
    manifest = json.loads((Path(__file__).resolve().parents[1] / "tools" / "firstrun_doors.json").read_text())
    units, stale = {}, []
    for compiler, doors in sorted(manifest["compilers"].items()):
        for request in doors["requests"]:
            unit = request.get("unit")
            if unit is None:
                continue
            units.setdefault(compiler, set()).add(unit)
            if request["module_key"].rsplit(".", 1)[1] != source_hash(module_source(unit)):
                stale.append(f"{compiler[:16]} {unit}: {request['module_key']}")
    # The default 3 km doors run HAILCAST on every compiler; the manifest must name it to guard it.
    assert set(units) == set(manifest["compilers"]) and all("hail" in held for held in units.values()), units
    assert not stale, ("the door manifest lists requests this tree's kernel source no longer makes; re-record the "
                       "default doors and rebuild the packs (tools/build_firstrun_pack.py --first ... "
                       "--door-manifest):\n" + "\n".join(stale[:20]))
