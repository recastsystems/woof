"""What `pip install recast-woof` meets on a computer the wheel is not for, and what its extras bring.

THE BREAKAGES THESE HOLD OFF (0.7.13): the manual named Windows, pip took the source package there and stopped on "The
system cannot find the file specified"; an option that runs a network needed Python 3.14 and a CUDA 13 driver, because
the PyTorch extra brought the derivative tools; the AMD page's install line named 0.7.6; an install with PyTorch in it
found no prebuilt kernels for the compiler PyTorch brings.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import shutil
import sys
import tomllib

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "pyproject.toml").is_file():
    pytest.skip("(WOOF) gpuwm-hex's own setup.py and extras", allow_module_level=True)
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


@pytest.fixture(scope="module")
def refusal():
    module = ast.parse((ROOT / "setup.py").read_text(encoding="utf-8"))
    node = next(item for item in module.body if isinstance(item, ast.FunctionDef) and item.name == "build_refusal")
    scope = {"Path": Path, "sys": sys, "os": os, "shutil": shutil}
    exec(compile(ast.Module([node], []), "setup.py", "exec"), scope)
    # Said before setup() runs: pip asks setup.py first and the dependencies after it.
    text = (ROOT / "setup.py").read_text(encoding="utf-8")
    assert text.index("raise SystemExit(\"woof hex: \" + _refusal)") < text.index("setup(cmdclass=")
    return scope["build_refusal"]


def test_pip_on_windows_is_told_to_use_wsl2(refusal, tmp_path):
    (tmp_path / "PKG-INFO").write_text("Name: woof hex\n")
    said = refusal(tmp_path, host="win32", environ={}, which=lambda name: None)
    assert "no Windows wheel of this release fits" in said and "WSL2" in said and "wsl --install" in said
    assert 'pip install "recast-woof[gpu]"' in said
    assert refusal(tmp_path, host="win32", environ={"WOOF_HEX_BUILD_ON_WINDOWS": "1"}, which=lambda name: name) is None


def test_a_source_build_without_rust_is_told_what_is_missing(refusal, tmp_path):
    (tmp_path / "PKG-INFO").write_text("Name: woof hex\n")
    assert "cargo" in refusal(tmp_path, host="linux", environ={}, which=lambda name: None)
    assert refusal(tmp_path, host="linux", environ={}, which=lambda name: "/usr/bin/cargo") is None


def test_a_source_checkout_is_left_alone(refusal, tmp_path):
    assert refusal(tmp_path, host="win32", environ={}, which=lambda name: None) is None


def test_the_manual_says_wsl2_is_the_tested_windows_route():
    # A sentence true whether or not PyPI lists a Windows wheel for the release (its upload is a separate yes).
    page = (ROOT / "docs/manual/01-what-this-is.md").read_text(encoding="utf-8")
    assert "Linux or Windows" not in page and "WSL2 is the tested route" in page
    assert "When PyPI lists a win_amd64 wheel for this release" in page
    assert "wsl --install" in (ROOT / "docs/manual/02-quickstart.md").read_text(encoding="utf-8")


def test_the_torch_extra_is_pytorch_alone():
    extras = PROJECT["optional-dependencies"]
    assert [re.split(r"[<>=]", item)[0] for item in extras["torch"]] == ["torch"]
    training = " ".join(extras["training"])
    assert "recast-woof[torch]" in training and "cupti" in training and "crt" in training
    # [ad-example]'s exact cuda-toolkit pin excludes every CUDA 13 PyTorch: the two never meet in one extra
    assert "woof hex[ad-example]" not in training
    page = (ROOT / "docs/manual/11-new-in-0.6.2.md").read_text(encoding="utf-8")
    assert 'pip install "recast-woof[gpu,torch]"' in page and 'pip install "recast-woof[torch]"' not in page


def test_every_install_line_of_the_pages_names_this_release():
    named = []
    for page in (ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))):
        text = page.read_text(encoding="utf-8")
        named += [(page.relative_to(ROOT).as_posix(), version)
                  for version in re.findall(r"woof hex(?:\[[^\]]*\])?==(\d+(?:\.\d+)+)", text)]
    assert any(page == "docs/amd-backend.md" for page, _ in named)
    assert [entry for entry in named if entry[1] != PROJECT["version"]] == []


def test_pytorchs_compiler_takes_the_pack_of_its_cuda_major():
    """pip on 21 December 2026: [gpu,torch] brings PyTorch 2.10.0 with NVRTC 12.8.93, [gpu-cu13,torch] 2.15.0 with 13.2.86."""
    from woof.hex import assets
    pins = assets.load_pins()
    for major, version, package in ((12, [12, 8], "nvidia-cuda-nvrtc-cu12==12.8.93"), (13, [13, 2], "nvidia-cuda-nvrtc==13.2.86")):
        row = next(row for row in pins["assets"].values() if row["select"] == {"nvrtc_major": major})
        identity = {**row["compiler"], "nvrtc": version, "nvrtc_package": package, "nvrtc_library_sha256": "0" * 64}
        name, found, reason = assets.compatible_pack(identity, pins)
        assert name and found["select"]["nvrtc_major"] == major, reason
