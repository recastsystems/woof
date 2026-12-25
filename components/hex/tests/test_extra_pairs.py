"""Every extra of this package installs beside every extra of woof it is meant to meet; one exact pin, alone.

THE BREAKAGE (21 Dec 2026, item 454 of the wave-2 hunt): [ad] pinned cupy-cuda13x 14.2.0 and cuda-toolkit 13.4.3,
which the recorded example plans replay byte for byte; cuda-toolkit 13.4.3 fits no CUDA 13 PyTorch (2.15.0 pins NVRTC
13.2.86), so `pip install "recast-woof[ad]" "recast-woof[torch]"` was refused: the derivative commands and WOOF-ArWen's PyTorch front
could not share an environment.  The pins are now [ad-example]'s.  The release resolves every pair for real
(tools/check_extra_pairs.py); these tests hold the declarations that make that pass.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import tomllib

from packaging.requirements import Requirement
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "pyproject.toml").is_file():
    pytest.skip("(WOOF) the extras are recast-woof's own (tests/test_torch_extra_resolves.py)", allow_module_level=True)
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
EXTRAS = PROJECT["optional-dependencies"]
NAME = PROJECT["name"]
#: what PyTorch 2.15.0 for CUDA 13 pins of the toolkit: cuda-toolkit 13.2.2, whose parts are 13.2.86 (PyPI's
#: metadata of torch 2.15.0 and cuda-toolkit 13.2.2, read 21 Dec 2026)
TORCH_CUDA13 = {"cuda-toolkit": "13.2.2", "nvidia-cuda-nvrtc": "13.2.86", "nvidia-cuda-cupti": "13.2.86",
                "nvidia-cuda-crt": "13.2.86"}


def _expanded(extra, seen=()):
    """The requirements an extra brings, following this package's own `<name>[...]` references."""
    out = []
    for text in EXTRAS[extra]:
        req = Requirement(text)
        if req.name == NAME:
            for inner in sorted(req.extras):
                if inner not in seen:
                    out += _expanded(inner, (*seen, extra))
        else:
            out.append(req)
    return out


def _exact(req):
    return [s for s in req.specifier if s.operator in ("==", "===") and "*" not in s.version]


def test_only_the_example_extra_pins_one_version_of_cupy_or_the_cuda_toolkit():
    pinned = {extra: [str(r) for r in _expanded(extra) if _exact(r) and (r.name.startswith(("cupy", "cuda-", "nvidia-")))]
              for extra in EXTRAS}
    assert pinned.pop("ad-example") == ["cupy-cuda13x==14.2.0", "cuda-toolkit==13.4.3"]
    pinned.pop("rocm")                                  # the AMD wheel: no CUDA package, no PyTorch pair
    assert {extra: pins for extra, pins in pinned.items() if pins} == {}


def test_no_other_extra_brings_the_example_pins():
    for extra, items in EXTRAS.items():
        if extra != "ad-example":
            assert not any("[ad-example]" in item for item in items), extra


def test_the_derivative_extra_admits_the_toolkit_cuda_13_pytorch_pins():
    for req in _expanded("ad"):
        if req.name in TORCH_CUDA13:
            assert req.specifier.contains(TORCH_CUDA13[req.name], prereleases=True), (str(req), TORCH_CUDA13[req.name])
    names = {r.name for r in _expanded("ad")}
    assert {"cupy-cuda13x", "nvidia-cuda-cupti", "nvidia-cuda-crt"} <= names


#: what PyTorch pins of NCCL: 2.10.0, the newest on CUDA 12, and 2.15.0 for CUDA 13 (PyPI's metadata, read 21 Dec 2026)
TORCH_NCCL = {"nvidia-nccl-cu12": "2.27.5", "nvidia-nccl-cu13": "2.30.7"}


@pytest.mark.parametrize("major", [12, 13])
def test_each_gpu_extra_brings_the_nccl_of_its_cuda_major_on_linux(major):
    """THE BREAKAGE (0.7.14, item 463 of the wave-2 hunt): no GPU extra carried NCCL, so ``--samehost-transport auto``
    found none on a plain install and every run split over several cards staged its halos through host memory."""
    brought = {req.name: req for req in _expanded(f"gpu-cu{major}")}
    nccl = brought.get(f"nvidia-nccl-cu{major}")
    assert nccl is not None, f"gpu-cu{major} brings no nvidia-nccl-cu{major}"
    assert nccl.marker is not None and nccl.marker.evaluate({"sys_platform": "linux"}), str(nccl)
    assert not nccl.marker.evaluate({"sys_platform": "win32"}), "NCCL has no Windows wheel: the extra would not install"
    other = 13 if major == 12 else 12
    assert f"nvidia-nccl-cu{other}" not in brought
    assert "nvidia-nccl-cu12" in {req.name for req in _expanded("gpu")}


def test_every_nccl_floor_admits_the_nccl_a_cuda_13_pytorch_pins():
    for extra in EXTRAS:
        for req in _expanded(extra):
            if req.name in TORCH_NCCL:
                assert req.specifier.contains(TORCH_NCCL[req.name]), (extra, str(req), TORCH_NCCL[req.name])


def test_the_release_tool_offers_pip_every_manylinux_tag_up_to_2_28():
    """NVIDIA tags wheels 2_17, 2_18 and 2_27, CuPy 2_28; pip takes exactly the platform tags named.  Without 2_18 the
    tool refused `woof hex[gpu-cu13]` + `recast-woof[torch]`: torch 2.15.0's NCCL 2.30.7 is a manylinux_2_18 wheel."""
    spec = importlib.util.spec_from_file_location("check_extra_pairs", ROOT / "tools" / "check_extra_pairs.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert {f"manylinux_2_{minor}_x86_64" for minor in range(17, 29)} <= set(tool.PLATFORM_TAGS)


def test_every_example_plan_names_the_example_extra():
    table = json.loads((ROOT / "../../woof/hex/data/ad-doors.v1.json").read_text(encoding="utf-8"))
    plans = {row.get("example_plan") for row in table["rows"].values()} - {None}
    assert plans and set(table["example_plan_install"]) == plans
    for plan, text in table["example_plan_install"].items():
        assert f'"{NAME}[ad-example]"' in text, plan


def test_the_release_tool_resolves_every_cuda_13_extra_against_every_gpuwm_extra():
    spec = importlib.util.spec_from_file_location("check_extra_pairs", ROOT / "tools" / "check_extra_pairs.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    pairs = tool.pairs(EXTRAS)
    assert ("ad", "torch") in pairs and ("training", "gpu-cu13") in pairs
    assert not any(ours == "ad-example" and theirs == "torch" for ours, theirs in pairs)
    assert {ours for ours, _ in pairs} == {e for e in EXTRAS if e not in tool.NOT_PAIRED}
    assert re.search(r"pip.*--dry-run", (ROOT / "tools" / "check_extra_pairs.py").read_text(encoding="utf-8"))


def test_the_release_tool_puts_the_extra_after_the_name():
    spec = importlib.util.spec_from_file_location("check_extra_pairs", ROOT / "tools" / "check_extra_pairs.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert tool._spec("woof==3.0.20", "torch") == "recast-woof[torch]==3.0.20"
    assert tool._spec("dist/gpuwm_hex-0.7.16-cp314-cp314-manylinux_2_28_x86_64.whl", "ad").endswith(".whl[ad]")
