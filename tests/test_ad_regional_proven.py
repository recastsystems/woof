"""The regional adjoint names the card architectures its kernels were proven on, and warns on the others.

Breakage this prevents: the same derivative kernel source has been right on one
card architecture and wrong on another (a restrict-qualified in-out view read
stale words on an RTX 4090, sm_89, and right ones on sm_120).  A derivative
kernel changed after its card gates ran, or a card those gates never ran on,
would ship a gradient no check backs.  PROVEN.json records the architectures
and every kernel file's sha256 as it was proven; this fails when a file moved
since, and the doors name an unlisted architecture.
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
    Thompson) and every other family are proven on sm_89 and sm_120 under CUDA 12 and 13.  sm_90 is listed, under
    CUDA 13, only by families whose files are as they were on its card run (1 Dec 2026): a family changed since
    was proven again on sm_89 and sm_120 only, and its record must not keep sm_90."""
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
        assert set(rec[fam]["proven_on"]) - {"sm_90"} == {"sm_89", "sm_120"}, fam
        if "sm_90" in rec[fam]["proven_on"]:
            assert set(rec[fam]["proven_with"]["sm_90"]) == {13}, fam
            assert any("sm_90" in c and "1 Dec 2026" in c for c in rec[fam]["checks"]), fam
        assert all(set(rec[fam]["proven_with"][a]) == {12, 13} for a in ("sm_89", "sm_120")), fam
    for fam in session.FAMILIES:             # the single-precision build (--ad-grad-prec f32) has gates of its own
        assert proven.single_proven_on(fam) and rec[fam]["single"]["checks"], fam
    files = rec["pbl_sfclay_noah"]["files"]
    for stem in ("sfclay", "ysu_480", "noah_column"):
        for mode in ("tl", "ad"):
            assert f"regional/families/pbl_sfclay_noah/generated/{stem}_{mode}.cu" in files
    assert "regional/families/thompson_mp/generated/thompson_ad_generated.cu" in rec["thompson_mp"]["files"]


def test_the_single_precision_record_is_beside_the_double_one_and_is_dropped_with_it(tmp_path, monkeypatch, capsys):
    """Breakage this prevents: a single-precision build listed as measured on a card whose gates ran on other kernel
    files.  ``record_proven.py --single`` writes only onto a double record of the files as they are now, and
    recording the double gates again drops the single entry."""
    import importlib.util
    from woof.ad import kernels
    from woof.ad.regional import proven
    spec = importlib.util.spec_from_file_location("record_proven", ROOT / "tools/ad/regional/record_proven.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    record = tmp_path / "PROVEN.json"
    record.write_text(json.dumps({"families": {"diff_lbc": {"proven_on": ["sm_89"], "files": {}}}}), encoding="utf-8")
    monkeypatch.setattr(proven, "RECORD", record)
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="record its double gates first"):
        tool.main(["--single", "--arch", "sm_120", "--family", "diff_lbc"])
    assert tool.main(["--arch", "sm_89,sm_120", "--family", "diff_lbc"]) == 0
    assert proven.single_proven_on("diff_lbc") == ()
    assert tool.main(["--single", "--arch", "sm_120", "--family", "diff_lbc", "--checks", "gates"]) == 0
    assert proven.single_proven_on("diff_lbc") == ("sm_120",) and proven.proven_on("diff_lbc") == ("sm_89", "sm_120")
    monkeypatch.setattr(kernels, "_UNMEASURED_NOTED", set())
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_120")
    capsys.readouterr()
    proven.require_single(["diff_lbc"])
    assert capsys.readouterr().err == ""
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_89")
    proven.require_single(["diff_lbc"])
    assert "diff_lbc derivative kernels in single precision" in capsys.readouterr().err
    assert tool.main(["--arch", "sm_89,sm_120", "--family", "diff_lbc"]) == 0
    assert proven.single_proven_on("diff_lbc") == ()


def test_an_unmeasured_architecture_runs_with_one_line(monkeypatch, capsys):
    from woof.ad import kernels
    from woof.ad.regional import proven
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_86")
    kernels._UNMEASURED_NOTED.clear()
    assert proven.require(["pbl_sfclay_noah"]) == "sm_86"
    err = capsys.readouterr().err
    assert ("the regional adjoint's pbl_sfclay_noah derivative kernels (woof.ad.regional): card "
            "architecture sm_86 is not among the measured ones (sm_89, sm_120)") in err
    assert proven.require(["pbl_sfclay_noah"], allow_unproven_arch=True) == "sm_86"
    assert capsys.readouterr().err == ""          # once per family and architecture
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_89")
    monkeypatch.setattr(proven, "nvrtc_major", lambda: 13)
    assert proven.require(["pbl_sfclay_noah"]) == "sm_89"
    assert capsys.readouterr().err == ""


#: Modules outside the family folders that family handlers import and that are not derivative rules: the
#: recorder's own machinery, the suite's refusal type and the options switchboard, shared by every family.
SHARED_MACHINERY = {"recorder", "suite", "options"}


def test_a_module_outside_its_family_that_its_rules_are_built_from_is_in_its_record():
    """Breakage this prevents: woof/ad/regional/smag_branches.py compiles the kernel whose binary32 decisions
    diff_lbc's Smagorinsky tangent and reverse follow, but it sits outside families/diff_lbc, so the record did not
    hash it; a change to it would have shipped as proven on every architecture with no card run behind it.
    Every woof.ad.regional module a family's handlers import is either in that family's record or named here as
    shared machinery."""
    from woof.ad.regional import proven
    rec = json.loads(proven.RECORD.read_text(encoding="utf-8"))["families"]
    for fam in proven.family_names():
        src = "\n".join(p.read_text(encoding="utf-8") for p in (proven.FAMILIES_DIR / fam).rglob("*.py"))
        for mod in sorted(set(re.findall(r"from woof\.ad\.regional\.([a-z_]+) import", src))):
            if mod == "families" or mod in SHARED_MACHINERY:
                continue
            rel = f"regional/{mod}.py"
            assert rel in proven.kernel_files(fam), (fam, rel)
            assert rel in rec[fam]["files"], (fam, rel)
    assert "regional/smag_branches.py" in proven.kernel_files("diff_lbc")


def test_a_family_missing_from_the_record_is_measured_on_nothing(monkeypatch, capsys):
    from woof.ad import kernels
    from woof.ad.regional import proven
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_120")
    kernels._UNMEASURED_NOTED.clear()
    assert proven.proven_on("no_such_family") == ()
    assert proven.require(["no_such_family"]) == "sm_120"
    assert "no_such_family" in capsys.readouterr().err


def test_attach_does_not_refuse_an_unmeasured_architecture(monkeypatch, capsys):
    from woof.ad import kernels
    from woof.ad.regional import session
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_75")
    monkeypatch.setattr(kernels, "_UNMEASURED_NOTED", set())
    monkeypatch.setitem(session._SESSION, "recorder", None)
    # Exercise the real family and architecture checks. Stop at the next
    # precondition so the CPU test never needs to install device handlers.
    monkeypatch.setattr(session, "_loaders_untouched", lambda: False)
    with pytest.raises(RuntimeError, match="must run before the first model step"):
        session.attach()
    notes = capsys.readouterr().err
    assert "card architecture sm_75 is not among the measured ones" in notes
    assert "regional adjoint's les derivative kernels" not in notes


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_the_doors_still_accept_the_old_flag(monkeypatch, door):
    from woof.ad import kernels
    from woof.ad.cli import register_cli
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_75")
    p = argparse.ArgumentParser()
    register_cli(p.add_subparsers())
    argv = ["adjoint-test", "storm32"] if door == "adjoint-test" else ["sensitivity", "storm32", "--steps", "1",
                                                                         "--measure", "thp"]
    assert p.parse_args(argv + ["--allow-unproven-arch"]).allow_unproven_arch
    assert kernels.require_proven("x", ("sm_89",)) == "sm_75"


def test_a_cuda_major_the_family_was_not_measured_under_runs_with_one_line(monkeypatch, capsys):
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
    kernels._UNMEASURED_NOTED.clear()
    assert proven.require(["fam_x"]) == "sm_89"
    err = capsys.readouterr().err
    assert "fam_x" in err and "sm_89 under CUDA 12's NVRTC is not among the measured ones (sm_89 under CUDA 13)" in err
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
