"""The regional adjoint names the card architectures its kernels were proven on, and refuses the others.

Breakage this prevents: the same derivative kernel source has been right on one
card architecture and wrong on another (a restrict-qualified in-out view read
stale words on an RTX 4090, sm_89, and right ones on sm_120).  A derivative
kernel changed after its card gates ran, or a card those gates never ran on,
would ship a gradient no check backs.  PROVEN.json records the architectures
and every kernel file's sha256 as it was proven; this fails when a file moved
since, and the doors refuse an unlisted architecture by name.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_every_regional_kernel_file_is_as_it_was_proven():
    proc = subprocess.run([sys.executable, str(ROOT / "tools" / "ad" / "regional" / "record_proven.py"), "--check"],
                          capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_every_family_the_session_loads_is_proven_on_both_architectures_under_both_majors():
    """Every family attach() loads has an entry; the regenerated derivative kernels (surface layer, YSU, Noah,
    Thompson) and every other family are proven on sm_89 and sm_120 under CUDA 12 and 13."""
    from woof.ad.regional import proven, session
    rec = json.loads(proven.RECORD.read_text(encoding="utf-8"))["families"]
    for fam in session.FAMILIES:
        if fam in proven.SEPARATELY_PROVEN:      # proven on its own, on the architectures its record names
            assert "headers/ad_dual_rev.cuh" in rec[fam]["files"], fam
            continue
        assert rec[fam]["proven_on"], fam
        assert "headers/ad_dual_rev.cuh" in rec[fam]["files"], fam
    for fam in session.FAMILIES:
        if fam in proven.SEPARATELY_PROVEN:
            continue
        assert set(rec[fam]["proven_on"]) == {"sm_89", "sm_90", "sm_120"}, fam
        assert set(rec[fam]["proven_with"]["sm_90"]) == {13}, fam
        assert all(set(rec[fam]["proven_with"][a]) == {12, 13} for a in ("sm_89", "sm_120")), fam
    files = rec["pbl_sfclay_noah"]["files"]
    for stem in ("sfclay", "ysu_480", "noah_column"):
        for mode in ("tl", "ad"):
            assert f"regional/families/pbl_sfclay_noah/generated/{stem}_{mode}.cu" in files
    assert "regional/families/thompson_mp/generated/thompson_ad_generated.cu" in rec["thompson_mp"]["files"]


def test_an_unproven_architecture_is_refused_by_name_unless_allowed(monkeypatch):
    from woof.ad import kernels
    from woof.ad.regional import proven
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_86")
    with pytest.raises(kernels.UnprovenArchitecture, match=re.escape(
            "the regional adjoint's pbl_sfclay_noah derivative kernels (woof.ad.regional): proven on sm_89, "
            "sm_90, sm_120; this card is sm_86")):
        proven.require(["pbl_sfclay_noah"])
    assert proven.require(["pbl_sfclay_noah"], allow_unproven_arch=True) == "sm_86"
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_89")
    monkeypatch.setattr(proven, "nvrtc_major", lambda: 13)
    assert proven.require(["pbl_sfclay_noah"]) == "sm_89"


def test_a_family_missing_from_the_record_is_proven_on_nothing(monkeypatch):
    from woof.ad import kernels
    from woof.ad.regional import proven
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_120")
    assert proven.proven_on("no_such_family") == ()
    with pytest.raises(kernels.UnprovenArchitecture, match="no_such_family .*proven on no card architecture"):
        proven.require(["no_such_family"])


def test_attach_refuses_before_it_attaches(monkeypatch):
    from woof.ad import kernels
    from woof.ad.regional import session
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_75")
    monkeypatch.setitem(session._SESSION, "recorder", None)
    with pytest.raises(kernels.UnprovenArchitecture, match="this card is sm_75"):
        session.attach()
    assert session.attached() is None


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_the_doors_print_the_refusal_and_take_the_escape(monkeypatch, capsys, door):
    from woof.ad import kernels
    from woof.ad.cli import register_cli
    from woof.ad.regional import session
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_75")
    monkeypatch.setitem(session._SESSION, "recorder", None)
    p = argparse.ArgumentParser()
    register_cli(p.add_subparsers())
    argv = ["adjoint-test", "storm32"] if door == "adjoint-test" else ["sensitivity", "storm32", "--steps", "1",
                                                                         "--measure", "thp"]
    args = p.parse_args(argv)
    assert args.func(args) == 2
    out = capsys.readouterr().out
    assert "REFUSED" in out and "this card is sm_75" in out and "--allow-unproven-arch" in out, out
    assert p.parse_args(argv + ["--allow-unproven-arch"]).allow_unproven_arch


def test_a_cuda_major_the_family_was_not_proven_under_is_refused_by_name(monkeypatch):
    """Breakage this prevents: rrtmgp_sw_2stream_pair's adjoint compiled by NVRTC 12.9 for sm_120 gave a G2
    relative difference near 1 where NVRTC 13.4 on the same card gave 1e-14; an architecture alone does
    not key that proof."""
    from woof.ad import kernels
    from woof.ad.regional import proven
    rec = {"families": {"fam_x": {"proven_on": ["sm_89", "sm_120"], "proven_with": {"sm_89": [13], "sm_120": [12, 13]}},
                        "fam_y": {"proven_on": ["sm_89", "sm_120"]}}}
    monkeypatch.setattr(proven, "_record", lambda: rec)
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_89")
    monkeypatch.setattr(proven, "nvrtc_major", lambda: 12)
    with pytest.raises(kernels.UnprovenArchitecture, match="fam_x .*proven on sm_89 under CUDA 13; this install "
                                                           "compiles them with CUDA 12"):
        proven.require(["fam_x"])
    assert proven.require(["fam_x"], allow_unproven_arch=True) == "sm_89"
    assert proven.require(["fam_y"]) == "sm_89"          # no proven_with: the architecture is the key
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_120")
    assert proven.require(["fam_x"]) == "sm_120"
    monkeypatch.setattr(proven, "nvrtc_major", lambda: 13)
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_89")
    assert proven.require(["fam_x"]) == "sm_89"


def test_kernel_g2_holds_within_the_measured_rounding_floor_and_no_further():
    """Breakage this prevents: the 1e-12 relative rule alone refused rrtmgp_gas_optics on an RTX 4090 for rounding
    (1.26e-12, 0.17 eps * S, S = sum |terms|, a sum cancelling by about 1.7e3); the bar is 4 eps * S, about seven
    times the largest floor measured on either card. It still catches a wrong adjoint: the CUDA-12
    sw_2stream_pair miscompile (about 7e12 eps * S) and any row past 4 eps * S fail."""
    import numpy as np
    from woof.ad.regional.gates import G2_ROUNDINGS, kernel_dot_test
    assert G2_ROUNDINGS == 4
    eps = float(np.finfo(np.float64).eps)
    tl, s = -83974523.01751053, 2887269656517.3706
    ok = kernel_dot_test(tl, -83974523.01761632, s)
    assert ok["holds"] and ok["held_by"] == "rounding" and ok["relative"] > 1e-12, ok
    assert abs(ok["roundings_of_abs_terms"] - 0.165) < 1e-3
    assert not kernel_dot_test(tl, tl - 5.0 * eps * s, s)["holds"]
    plain = kernel_dot_test(1.0, 1.0 + 1e-14, 2.0)
    assert plain["holds"] and plain["held_by"] == "relative"
    assert not kernel_dot_test(12169756.895366596, 50213523.57289856, 1.6e10)["holds"]
    assert not kernel_dot_test(0.0, 1e-30, 1.0)["holds"]   # both sides must be non-zero, as the relative rule asks
