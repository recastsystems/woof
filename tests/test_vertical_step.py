"""Thin layers for the time step: what ``woof domain`` writes, what ``woof
check`` says and what a stopped run says (woof/vertical_step.py)."""

import re
import tomllib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof import vertical_step as vs
from woof.cli import main as cli_main
from woof.core.grid import resample_eta_levels
from woof.domain_wizard import _ETA_LEVELS
from woof.experiment import load_experiment

STORM = ["--point=37.0904,-84.1118", "--source", "hrrr", "--cycle", "2025-05-17T02",
         "--hours", "1", "--root-dx", "3", "--vram-gib", "24"]


def _ladder(nz, p_top=5000.0):
    return {"eta_levels": tuple(float(v) for v in resample_eta_levels(_ETA_LEVELS, nz)),
            "p_top": p_top, "hybrid_opt": 2, "etac": 0.2, "base_temp": 290.0}


def _read(nz, **grid):
    return vs.reading(_ladder(nz), _ladder(nz), **grid)


def _emit(tmp_path, *extra, argv=STORM):
    out = tmp_path / "case.toml"
    assert cli_main(["domain", *argv, *extra, "--out", str(out), "--data-dir", str(tmp_path / "data")]) == 0
    return out


def test_the_stopped_case_reads_thin_and_its_49_level_twin_does_not():
    thin = _read(118, dx_m=3000.0, dt_s=15.0)
    assert thin.thin and 2.0 < thin.courant < 2.5 and 200 < thin.layer_m < 280
    assert not _read(49, dx_m=3000.0, dt_s=15.0).thin


@pytest.mark.parametrize("dx_m, dt_s", [(12000.0, 60.0), (3000.0, 15.0), (1000.0, 5.0), (200.0, 1.0)])
def test_the_default_ladder_holds_the_default_step_at_every_spacing(dx_m, dt_s):
    assert not _read(49, dx_m=dx_m, dt_s=dt_s).thin


def test_the_rule_reads_the_layers_and_the_step_not_the_level_count():
    assert _read(118, dx_m=3000.0, dt_s=15.0).thin
    assert not _read(118, dx_m=3000.0, dt_s=6.0).thin
    # A nest is judged at its own spacing and step.
    assert not _read(118, dx_m=200.0, dt_s=1.0).thin
    assert _read(118, dx_m=1000.0, dt_s=10.0).thin


def test_every_source_top_holds_the_default_ladder():
    from woof.domain_wizard import emitted_model_top_pa
    from woof.source_adapters import wizard_planable_source_ids

    for source in wizard_planable_source_ids():
        column = _ladder(49, p_top=emitted_model_top_pa(source))
        assert not vs.reading(column, column, dx_m=3000.0, dt_s=15.0).thin, source


def test_the_adaptive_clock_is_judged_at_its_shortest_step():
    column = {**_ladder(80), "use_adaptive_time_step": True}
    found = vs.reading(column, column, dx_m=3000.0, dt_s=15.0)
    assert found.dt_s == 9.0 and not found.thin and _read(80, dx_m=3000.0, dt_s=15.0).thin
    floored = {**column, "min_time_step": 12}
    assert vs.reading(floored, floored, dx_m=3000.0, dt_s=15.0).dt_s == 12.0


def test_domain_writes_the_option_for_thin_layers_and_the_file_loads(tmp_path, capsys):
    out = _emit(tmp_path, "--nz", "118", "--chain", "3,5", "--clock", "fixed")
    text = out.read_text(encoding="utf-8")
    shared = tomllib.loads(text)["shared"]
    assert {k: shared[k] for k in vs.IMPLICIT_SETTINGS} == vs.IMPLICIT_SETTINGS
    assert "# THIN LAYERS:" in text
    assert "advisory: the layers are thin for a 15 s step" in capsys.readouterr().out
    exp = load_experiment(out)
    assert [d.run.zadvect_implicit for d in exp.domains] == [1, 1, 1]
    assert vs.thin_layer_advisories(exp) == []


def test_the_default_file_is_unchanged(tmp_path, monkeypatch):
    # The fixed clock: under the adaptive one the storm-scale step writes the same option for its own reason.
    for k, extra in enumerate((["--clock", "fixed"], ["--chain", "3,5", "--clock", "fixed"])):
        (tmp_path / str(k)).mkdir()
        out = _emit(tmp_path / str(k), *extra)
        ruled = out.read_bytes()
        assert b"zadvect_implicit" not in ruled and b"THIN LAYERS" not in ruled
        with monkeypatch.context() as m:
            m.setattr(vs, "with_implicit_advection", lambda shared, **_: None)
            assert _emit(tmp_path / str(k), *extra).read_bytes() == ruled


def _older_file(tmp_path):
    """The same file as a release without the rule wrote it."""
    out = _emit(tmp_path, "--nz", "118", "--chain", "3,5", "--clock", "fixed")
    text = out.read_text(encoding="utf-8")
    for key in vs.IMPLICIT_SETTINGS:
        text, n = re.subn(rf"^{key} = .*\n", "", text, flags=re.M)
        assert n == 1
    out.write_text(text, encoding="utf-8")
    return out


def test_check_names_the_problem_and_the_lines_to_add(tmp_path):
    from woof.core.preflight import check_advisories

    lines = [line for line in check_advisories(load_experiment(_older_file(tmp_path)))
             if "thin for a" in line]
    assert len(lines) == 1
    assert lines[0].startswith("d01")
    assert "add zadvect_implicit = 1 and w_crit_cfl = 2.0 under [shared]" in lines[0]


@pytest.mark.parametrize("json_", (False, True))
def test_check_says_it_on_a_computer_without_a_card(tmp_path, capsys, monkeypatch, json_):
    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")
    out = _older_file(tmp_path)
    capsys.readouterr()
    cli_main(["check", str(out), *(["--json"] if json_ else [])])
    said = capsys.readouterr().out
    assert "add zadvect_implicit = 1 and w_crit_cfl = 2.0 under [shared]" in said


def test_a_stopped_run_says_what_to_change(tmp_path):
    exp = load_experiment(_older_file(tmp_path))
    run = exp.domains[0].run
    said = vs.stop_advice(run, exp.vertical)
    assert "thin for a 15 s step" in said
    assert "add zadvect_implicit = 1 and w_crit_cfl = 2.0 under [shared]" in said
    assert vs.stop_advice(replace(run, zadvect_implicit=1), exp.vertical) == ""
    assert vs.stop_advice(run, None) == "" and vs.stop_advice(None, None) == ""
    # The stop sites hand over the model state: full levels on the card, the top as a scalar.
    state = SimpleNamespace(znw=np.asarray(exp.vertical.eta_levels, dtype=np.float32),
                            p_top=np.float32(exp.vertical.p_top))
    assert vs.stop_advice(run, state) == said


def test_open_boundaries_are_told_to_shorten_the_step():
    run = SimpleNamespace(**_ladder(118), dx=3000.0, dt=15.0, zadvect_implicit=0, open_x=True, open_y=False)
    said = vs.stop_advice(run, run)
    assert "time_step" in said and "add zadvect_implicit" not in said


def test_every_stop_message_carries_the_advice():
    root = Path(vs.__file__).parent
    for name in ("core/model.py", "core/streaming.py", "runtime.py",
                 "ensemble/batch_forecast.py", "ensemble/native_forecast.py"):
        assert "stop_advice(" in (root / name).read_text(encoding="utf-8"), name
