# SPDX-License-Identifier: Apache-2.0
"""Unit tests covering every new hrrrv5 derivative rule, spec, pin, and build recipe.

Runs purely on CPU without CuPy (safe under the CI battery's CuPy-blocked environment).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from woof.hex.ad.record import coverage

TREE = Path(__file__).resolve().parents[1]
PHYS = TREE / "ad/phys"


def _phys(relative: str) -> str:
    """A file of the derivative sources' ad/phys, read where the tree carries ad/.

    (WOOF) WOOF folds hex's package, tests and tools but not its ad/ folder (the derivative kernel sets' sources, which
    hex's own sdist leaves out too; the built sets ship as pinned assets), so the spec and recipe halves below skip
    there by that name; the rule halves before them run in every layout.  A tree that carries ad/ reads every file."""
    if not PHYS.is_dir():
        pytest.skip("this tree carries no ad/ folder (hex's derivative sources; its sdist and WOOF leave it out)")
    return (PHYS / relative).read_text(encoding="utf-8")


def test_add_pair_inplace_rule_and_coverage(monkeypatch):
    monkeypatch.delenv(coverage.HRRRV5_RULES_ENV, raising=False)
    assert coverage.why_covered("add_pair_inplace_f32") is None
    monkeypatch.setenv(coverage.HRRRV5_RULES_ENV, "1")
    assert coverage.why_covered("add_pair_inplace_f32") == "rule"
    assert "add_pair_inplace_f32" in coverage.RUNNER_RULE_KERNELS


@pytest.mark.parametrize(
    "kind",
    (
        "hex_hail_mask",
        "hex_hail_duration",
        "hex_hail_gather",
        "hex_hail_psd_fold",
        "hailcast_columns_wrf39",
        "hail_psd",
    ),
)
def test_hailcast_diagnostic_rules_and_wrf461_refusal(kind, monkeypatch):
    monkeypatch.delenv(coverage.HRRRV5_RULES_ENV, raising=False)
    assert coverage.why_covered(kind) is None
    monkeypatch.setenv(coverage.HRRRV5_RULES_ENV, "1")
    assert coverage.why_covered(kind) == "rule"
    # WRF 4.6.1 hailcast_columns must remain uncovered / refused by name
    assert coverage.why_covered("hailcast_columns") is None


def test_ozone_time_pair_rule_and_spec(monkeypatch):
    monkeypatch.delenv(coverage.HRRRV5_RULES_ENV, raising=False)
    assert coverage.why_covered("ozone_time_pair") is None
    monkeypatch.setenv(coverage.HRRRV5_RULES_ENV, "1")
    assert coverage.why_covered("ozone_time_pair") == "rule"
    assert coverage.RUNNER_RULE_KERNELS["ozone_time_pair"] == b"win_ozone_time_pair_tl"
    spec = json.loads(_phys("g3/specs/ozone_time_pair.json"))
    assert spec["kernel"] == "ozone_time_pair"
    assert spec["launch_abi"]["schema"] == "ad.entry/v1"
    assert [a["name"] for a in spec["args"]] == ["n", "nc", "julian", "monthly", "out"]


@pytest.mark.parametrize(
    ("kernel", "expected_args", "marker"),
    (
        (
            "mynn_pre_rp1",
            ["count", "f_qc", "f_qi", "f_qs", "qv", "qc", "qi", "qs", "sqv", "sqc", "sqi", "sqs"],
            b"win_mynn_pre_rp1_tl",
        ),
        (
            "mynn_post_rp1",
            ["count", "f_qc", "f_qi", "f_qs", "delt", "qv", "qc", "qi", "qs", "dqv", "dqc", "dqi", "dqs"],
            b"win_mynn_post_rp1_tl",
        ),
    ),
)
def test_mynn_rp1_rules_and_specs(kernel, expected_args, marker, monkeypatch):
    monkeypatch.delenv(coverage.HRRRV5_RULES_ENV, raising=False)
    assert coverage.why_covered(kernel) is None
    monkeypatch.setenv(coverage.HRRRV5_RULES_ENV, "1")
    assert coverage.why_covered(kernel) == "rule"
    assert coverage.RUNNER_RULE_KERNELS[kernel] == marker
    spec = json.loads(_phys(f"held/mynn_rp1/{kernel}.json"))
    assert spec["kernel"] == kernel
    assert spec["launch_abi"]["schema"] == "ad.entry/v1"
    assert [a["name"] for a in spec["args"]] == expected_args
    cu = _phys("held/mynn_rp1/mynn_rp1.ad.cu")
    assert f"{kernel}__tl64" in cu and f"{kernel}__ad64" in cu


@pytest.mark.parametrize(
    ("kernel", "expected_arg_count"),
    (
        ("gf_mpas_columns", 21),
        ("gf_mpas_add_radiation", 4),
        ("gf_mpas_pack_surface", 11),
        ("gf_mpas_pack_inputs", 70),
        ("gf_mpas_scatter_outputs", 74),
    ),
)
def test_grell_freitas_specs_match_forward_abi_and_pins(kernel, expected_arg_count):
    gf_py = TREE / "../../woof/hex/mpasphys/gf_mpas_v842.py"
    m_pin = re.search(r'SOURCE_SHA256\s*=\s*"([0-9a-f]{64})"', gf_py.read_text(encoding="utf-8"))
    assert m_pin is not None
    true_pin = m_pin.group(1)

    spec = json.loads(_phys(f"grell_freitas/kset/specs/{kernel}.json"))
    assert spec["kernel"] == kernel
    assert spec["launch_abi"]["schema"] == "ad.entry/v1"
    assert spec["upstream_pin_sha256"] == true_pin
    assert "BSD-3-Clause" not in spec["license_notice"]
    assert "WRF public-domain" in spec["license_notice"]
    assert len(spec["args"]) == expected_arg_count
    # Ensure zero unexpanded C macro garbage in argument names
    for a in spec["args"]:
        assert "(" not in a["name"] and ")" not in a["name"]
    # Leading launch_abi bindings must match the exact forward arguments in order
    for entry_name in ("tl", "ad"):
        eb = spec["launch_abi"]["entries"][entry_name]["args"]
        lead = [b["arg"] for b in eb[:expected_arg_count]]
        assert lead == [a["name"] for a in spec["args"]]


def test_sf_mynnsfc_v610_pin_and_p4_build_recipe():
    entries = json.loads(_phys("p4/P4-ENTRIES.json"))
    v610_pin = entries["build"]["sources"]["mynnsfc_v610"]["captured_source_sha256"]
    assert v610_pin == "34a987d412fd8f5d25bf034f195ba206845e43f3cb4176cbb1aa5a33bf45cc28"
    build_sh = _phys("p4/build.sh")
    assert v610_pin in build_sh
    assert "MYNNSFC_V610_SRC" in build_sh


def test_bl_mynnedmf_v611_pin_header_and_build_recipe():
    v611_pin = "32544ea956c34f8faa5a246481b38b93cf381af08392e8a16539f83f53a72a2d"
    # Verify actual in-tree v6.1.1 source hash matches pin without importing CuPy
    from woof.hex.cuda_fp32 import CUDA_FTZ_HELPERS
    from woof.hex.mynn_glibc_math import mynn_glibc_source
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as m
    src = CUDA_FTZ_HELPERS + mynn_glibc_source() + m.ARRAY_SUPPORT + m.MODULE_CUDA
    assert hashlib.sha256(src.encode("utf-8")).hexdigest() == v611_pin
    gen_src = _phys("mynn/gen_whole.py")
    assert v611_pin in gen_src
    assert "MYNN-EDMF v6.1.1" in gen_src
    build_v611 = _phys("mynn/build_v611.sh")
    assert v611_pin in build_v611
    assert "--freeze none --l2-quot exact --frame inline1" in build_v611
