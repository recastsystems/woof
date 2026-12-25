"""``woof domain`` picks a clock its own loader accepts for every cumulus scheme."""

import json

import pytest

from woof import cli
from woof.experiment import load_experiment
from woof.physics_catalog import catalog


def _schemes():
    return [scheme["id"] for family in catalog()["families"]
            if "cumulus" in (family.get("id"), family.get("family"))
            for scheme in family.get("schemes", family.get("options", []))]


def _write(tmp_path, scheme, clock):
    out = tmp_path / "area.toml"
    cli.main([
        "domain", "--point=38.5,-98", "--point-extent-km", "900", "--root-dx", "12",
        "--vram-gib", "24", "--source", "gfs", "--cycle", "2026-10-08T18", "--hours", "6",
        "--clock", clock, "--physics-choices", json.dumps({"cumulus": scheme}),
        "--out", str(out)])
    return out


@pytest.mark.parametrize("scheme", _schemes())
def test_the_automatic_clock_runs_every_cumulus_scheme_the_check_passes(tmp_path, scheme):
    """GFS SAS, the old GFS SAS and Betts-Miller-Janjic were refused for a clock the wizard chose."""

    out = _write(tmp_path, scheme, "auto")
    run = load_experiment(out).root.run
    # GFS's SAS needs equal steps however often it is called.  The old GFS SAS
    # and BMJ need them only when they hold rates between calls; since 3.0.20
    # the 12 km default (the RAP suite) calls its cumulus every step
    # (cudt_minutes = 0), so a mix of either runs on the adaptive clock, as WRF
    # runs them (share/module_check_a_mundo.F:2141-2160).
    held = (scheme in ("old-gfs-sas", "betts-miller-janjic")
            and run.cudt_minutes != 0.0)
    fixed = scheme == "gfs-sas" or held
    assert run.use_adaptive_time_step is not fixed
    assert ("# CLOCK: fixed. cu_physics = " in out.read_text()) is fixed


def test_an_adaptive_clock_asked_for_by_name_is_refused_for_sas(tmp_path, capsys):
    with pytest.raises((SystemExit, ValueError)) as stopped:
        code = _write(tmp_path, "gfs-sas", "adaptive")
        raise SystemExit(code)
    said = capsys.readouterr().err + str(stopped.value)
    assert "--clock adaptive cannot run this physics" in said and "--clock auto" in said
