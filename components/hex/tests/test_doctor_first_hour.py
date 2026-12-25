"""The health check on a new machine: ready or not ready first, one command next, and a failure where no forecast runs.

THE BREAKAGE (0.7.13): ``woof hex doctor`` said "Every required check passed" and exited 0 with no CuPy, no card or no
geography, stopped in a traceback without woof, did not look at three packages it declares, and printed forty lines.
"""
from pathlib import Path
import copy
import sys
import tomllib

import pytest

from woof.hex import assets, cards, doctor
from woof.hex.doctor import INFO, MISSING, VERIFIED, WARN, Finding

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _a_machine_with_a_card(monkeypatch):
    for name in ("WOOF_HEX_NO_LOCAL_GPU", "GPUWM_NO_LOCAL_GPU", "WOOF_BACKEND", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)


def test_no_gpu_library_fails_and_names_the_extra(monkeypatch):
    monkeypatch.setattr(doctor, "_installed_cupy_wheels", lambda: [])
    monkeypatch.setattr(doctor, "_import_probe", lambda module: (False, "ModuleNotFoundError: No module named 'cupy'"))
    monkeypatch.setattr(doctor, "_driver_cuda_major", lambda: 13)
    findings = doctor.check_gpu_runtime()
    assert doctor.blocking_gaps(findings) == findings
    assert doctor.verdict(findings) == ["woof hex doctor: NOT READY: 1 problem stops a forecast on this machine",
                                        '  next: pip install "recast-woof[gpu-cu13]"']
    monkeypatch.setenv("WOOF_HEX_NO_LOCAL_GPU", "1")
    findings = doctor.check_gpu_runtime()
    assert findings and not doctor.blocking_gaps(findings)
    assert doctor.verdict(findings)[0].startswith("woof hex doctor: READY to prepare")


@pytest.mark.skipif(not (ROOT / "pyproject.toml").is_file(), reason="(WOOF) declared in recast-woof's own pyproject")
def test_every_declared_package_is_checked():
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    names = {line.partition(">")[0].strip() for line in declared} - {"woof"}
    assert names == {distribution for _, distribution, _ in doctor._REQUIRED_MODULES}


def test_a_package_outside_its_range_fails_with_the_range(monkeypatch):
    from packaging.requirements import Requirement
    monkeypatch.setattr(doctor, "_import_probe", lambda module: (True, "imported"))
    monkeypatch.setattr(doctor, "_declared", lambda extra="": {"numpy": Requirement("numpy>=2.0")} if not extra else
                        {"cupy-cuda13x": Requirement("cupy-cuda13x[ctk]>=14.0")})
    monkeypatch.setattr(doctor, "_distribution_version", {"numpy": "1.26.4", "cupy-cuda13x": "13.6.0"}.get)
    monkeypatch.setattr(doctor, "_installed_cupy_wheels", lambda: ["cupy-cuda13x"])
    [numpy] = doctor.blocking_gaps(doctor.check_python_dependencies())
    assert numpy.commands() == ['pip install "numpy>=2.0"'] and "1.26.4" in numpy.detail
    [cupy] = doctor.blocking_gaps(doctor.check_gpu_packages())
    assert cupy.commands() == ['pip install "cupy-cuda13x>=14.0"'] and "13.6.0" in cupy.detail


@pytest.mark.skipif(not (ROOT / "pyproject.toml").is_file(), reason="(WOOF) the engine and the hex model are one package")
def test_the_report_survives_a_missing_gpuwm(monkeypatch):
    for name in [name for name in sys.modules if name.partition(".")[0] == "woof"]:
        monkeypatch.delitem(sys.modules, name)

    class NoGpuwm:
        def find_spec(self, name, path=None, target=None):
            if name.partition(".")[0] == "woof":
                raise ModuleNotFoundError("No module named 'woof'", name="woof")
            return None

    monkeypatch.setattr(sys, "meta_path", [NoGpuwm(), *sys.meta_path])
    monkeypatch.setattr(doctor, "_distribution_version", lambda name: None)
    monkeypatch.setattr(doctor, "_import_probe", lambda module: (False, "not here"))
    monkeypatch.setattr(doctor, "_card_probe", lambda: {"error": "not here"})
    monkeypatch.setattr(doctor, "_compiler_identity_probe", lambda: {"error": "not here"})
    findings = doctor.collect()
    assert "woof (the physics seam)" in [finding.subject for finding in doctor.blocking_gaps(findings)]
    assert doctor.render(findings, explain=False).startswith("woof hex doctor: NOT READY")


def test_one_check_that_stops_is_one_line(monkeypatch):
    def check_engines():
        raise RuntimeError("no such thing")
    [finding] = doctor._ran(check_engines)
    assert finding.status == WARN and finding.subject == "engines" and "no such thing" in finding.detail


def test_geography_never_fetched_is_the_one_step_left():
    step = Finding("WPS_GEOG", INFO, "not fetched yet", remedy="woof fetch-geog --datasets mesh", next_step=True)
    assert doctor.verdict([step]) == [
        "woof hex doctor: ONE STEP LEFT before the first forecast: the land and terrain data",
        "  next: woof fetch-geog --datasets mesh"]
    assert not doctor.blocking_gaps([step])
    first, after = doctor.verdict([])
    assert first.endswith("READY: this machine can run a forecast") and "woof hex global --row global-120km" in after


def test_every_command_of_a_fix_is_printed():
    gap = Finding("cupy", MISSING, "wrong major", required=True, remedy="  # remove it first\n  pip uninstall -y a\n"
                                                                       "  pip install b")
    other = Finding("cupy too", MISSING, "wrong major", remedy="  pip uninstall -y c\n  pip install d")
    report = doctor.render([gap, other], explain=False)
    assert "  next: pip uninstall -y a && pip install b\n" in report
    assert "-> pip uninstall -y c && pip install d" in report
    either = Finding("engine", MISSING, "", remedy="  woof fetch-bridges\n  # or, to build it yourself:\n  cargo build")
    assert either.commands() == ["woof fetch-bridges"]


def test_programs_with_one_fix_are_one_line():
    gaps = [Finding(f"rw_{name} (a program)", MISSING, name, required=True, brief="not in this install",
                    remedy="  woof fetch-bridges") for name in ("a", "b", "c")]
    report = doctor.render(gaps, explain=False)
    assert "NOT READY: 3 problems stop" in report and "MISSING rw_a, rw_b, rw_c: not in this install\n" in report


def test_the_short_report_fits_one_screen_and_cuts_nothing():
    long = "a" * 200
    findings = [Finding(f"check {index}", VERIFIED, "fine") for index in range(40)]
    findings += [Finding("free disk", VERIFIED, "x", brief=long), Finding("odd", WARN, long)]
    report = doctor.render(findings, explain=False).splitlines()
    assert len(report) == 6 and "OK      40 other checks" in report
    assert sum(long in line for line in report) == 2


def test_the_cards_and_what_will_download_are_named(monkeypatch, tmp_path):
    monkeypatch.setattr(cards, "installed_cards",
                        lambda: (cards.Card("A small card", "sm_86", 6 * 2**30, 5 * 2**30),
                                 cards.Card("A card", "sm_120", 32 * 2**30, 31 * 2**30)))
    monkeypatch.setattr(cards, "driver_version", lambda: "580.95.05")
    small, large = doctor.check_cards()
    assert small.status == INFO and "6 GiB (5.0 free), sm_86, driver 580.95.05" in small.brief
    assert "the 240 km globe, needs 7.4 GiB" in small.brief and large.status == VERIFIED
    waiting = [Finding("a", INFO, "", evidence={"to_download": 235_504_763, "what": "GPU kernels"}),
               Finding("b", INFO, "", evidence={"to_download": 10**9, "what": "land", "unpacked_bytes": 10**18})]
    downloads, disk = doctor.check_first_downloads(waiting)
    assert downloads.brief.startswith("GPU kernels 236 MB, land 1,000 MB")
    assert disk.status == MISSING and doctor.blocking_gaps([disk]) and "GPUWM_WPS_GEOG" in disk.commands()[0]


def test_an_older_card_is_told_about_its_own_file(monkeypatch):
    pins = copy.deepcopy(assets.load_pins())
    pins["assets"] = {name: row for name, row in pins["assets"].items() if "-sm_86" not in name}    # a tree that pins no file for it
    main = pins["assets"]["kernel-pack-cuda13.4.json"]
    identity = main["compiler"]
    own = {**{k: v for k, v in main.items() if k != "parts"}, "bytes": 52_000_000, "select": {"nvrtc_major": 13, "architecture": "sm_86"}}
    monkeypatch.setattr(doctor, "_compiler_identity_probe", lambda: {"identity": identity})
    monkeypatch.setattr(cards, "installed_architectures", lambda: ("sm_86",))
    monkeypatch.setattr(assets, "resolve_pack", lambda identity, card=None: (None, "not staged"))
    monkeypatch.setattr(assets, "load_pins", lambda: pins)
    [finding] = doctor.check_kernel_pack()
    assert finding.status == WARN and "sm_86" in finding.subject and "first run compiles" in finding.brief
    pins["assets"]["kernel-pack-cuda13.4-sm_86.json"] = own
    [finding] = doctor.check_kernel_pack()
    assert finding.status == INFO and finding.brief == "52 MB, fetched once by the first run"
    assert finding.commands() == ["woof hex fetch-assets --only kernel-pack-cuda13.4-sm_86.json"]


def test_fetch_assets_takes_only_what_this_machine_uses(monkeypatch):
    from woof.hex.cuda_backend import aot
    pins = assets.load_pins()
    monkeypatch.setattr(aot, "compiler_identity", lambda: pins["assets"]["kernel-pack-cuda12.json"]["compiler"])
    monkeypatch.setattr(cards, "installed_architectures", lambda: ("sm_89", "sm_120"))
    assert assets.used_here(pins) == ["kernel-pack-cuda12.json"]


@pytest.mark.parametrize("gib, km", [(10, 240), (12, 240), (16, 120), (24, 120)])
def test_the_first_example_is_a_globe_the_card_can_hold(monkeypatch, gib, km):
    """THE BREAKAGE: READY on a 10 or 12 GB card named the 120 km globe, which asks 13,112 MiB and is refused there."""

    from woof.hex import cards
    monkeypatch.setattr(cards, "installed_cards", lambda: (cards.Card("a card", "sm_89", gib * 2**30, gib * 2**30),))
    assert f"--row global-{km}km " in doctor._first_forecast()
    assert "first example" not in doctor.check_cards()[0].detail


def test_ready_prints_the_readme_first_forecast(monkeypatch):
    """THE BREAKAGE (0.7.15 before its release): READY printed a forecast of the newest cycle into ``quickstart``, and
    the README's line after it was refused there."""

    import re
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    block = next(b for b in re.findall(r"```sh\n(.*?)```", readme, re.S) if b.startswith("woof hex global"))
    line = " ".join(block.replace("\\\n", " ").split())
    assert line == doctor.FIRST_FORECAST
    assert "On a 10 or 12 GB card, `--row global-240km` in its place" in readme
    for gib, km in ((16, 120), (10, 240)):
        monkeypatch.setattr(cards, "installed_cards", lambda: (cards.Card("a card", "sm_89", gib * 2**30, gib * 2**30),))
        assert doctor._first_forecast() == line.replace("global-120km", f"global-{km}km")

