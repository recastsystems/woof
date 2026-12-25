"""The 127-level, 45 km-top declaration carries a wind sponge to the forecast, on either radiation route.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 candidate, 28 Nov 2026): the 20 km L127 globe's spec (``tests/data/l127-v1.json``,
vertical-spec/v1) has no runtime block, so its forecast ran with no CAM top diffusion, no Rayleigh damping of u and the
w-damping from the door default of 22 km instead of the spec's own 35 km.  On the 120 km L127 ``tempo_edmf`` case
(GFS 2026-11-25 12Z, engine with the RRTMGP closed-top fix) the global-mean wind speed at 1.5 hPa ran fast against the
GFS analysis by +6 h.  The v2 runtime block could not carry a sponge there: it pins rrtmg_lw/rrtmg_sw and the
climatology ozone, which the RTE+RRTMGP route does not run.  vertical-spec/v3 carries the sponge alone, and the
packaged ``l127-v2`` declaration (``--vertical-spec l127-v2``) is the same grid with it.  Every other declaration keeps
its digest and its forecast arguments.
"""
import json
from pathlib import Path

import pytest

from woof.hex import forecast_door, global_door
from woof.hex.cli import build_parser
from woof.hex.vertical_spec import (PACKAGED_SPECS, SPONGE_SCHEMA, VerticalSpec, VerticalSpecError,
                                   resolve_spec_path, unsponged_high_lid_note)

V1 = Path(__file__).with_name("data") / "l127-v1.json"
V2 = PACKAGED_SPECS / "l127-v2.json"
SPONGE_ARGV = ["--cam-coefficient", "0.2", "--cam-damping-levels", "8", "--damping-start-m", "35000.0",
               "--dynamics", "config_xnutr=0.2", "--dynamics", "config_number_rayleigh_damp_u_levels=6",
               "--dynamics", "config_rayleigh_damp_u_timescale_days=5.0", "--rayleigh-u"]

#: Every declaration hex shipped at 4511c7519 (and the 20 km run's own), with the canonical digest and the forecast
#: arguments that tree's code gave it.  They must not move: an old receipt names the digest, and the arguments are
#: what its run was.
UNCHANGED = {
    "src/hexcore/data/countries/s2s80-v1.json": (
        "0c534f1cdd08b291fc0c7c64915ad1f343ddd82c600e0954adab9aebd64ba1c8",
        ["--cam-coefficient", "0.2", "--cam-damping-levels", "8", "--damping-start-m", "40000.0",
         "--dynamics", "config_xnutr=0.2", "--dynamics", "config_number_rayleigh_damp_u_levels=6",
         "--dynamics", "config_rayleigh_damp_u_timescale_days=5.0", "--radiation-seconds", "1800",
         "--physics", "config_radt_lw_scheme=rrtmg_lw", "--physics", "config_radt_sw_scheme=rrtmg_sw",
         "--rayleigh-u"]),
    "src/hexcore/data/countries/l59-v1.json": (
        "623a88d18ede9eaac264ce0058a325ec963116af349c80a9bd70046373953e02", []),
    "src/hexcore/data/countries/tc55-v1.json": (
        "4c29da6c94c2728b87502f98119112a492f7bb89f4960e839e031d3b42808e36", []),
    "src/hexcore/data/profiles/rrfs-l60-v1.json": (
        "08b1409642f43e465235d96fc6a89578ee38e4e8660bf7fedcf08dd0a3fc8593", []),
    "tests/data/l127-v1.json": (
        "3defdea2778320a3aafe1f621151fe66e6190363163c42aef685890d62ba50bb", []),
}
TREE = Path(__file__).resolve().parents[1]


def _declarations():
    data = Path(global_door.DATA)
    for path in sorted([*data.glob("countries/*.json"), *data.glob("profiles/*.json")]):
        if str(json.loads(path.read_text()).get("schema", "")).startswith("gpuwm-hex.vertical-spec/"):
            yield path


def _relative(path):
    path = Path(path).resolve()
    data = Path(global_door.DATA).resolve()
    return ("src/hexcore/data/" + path.relative_to(data).as_posix()) if data in path.parents else \
        path.relative_to(TREE).as_posix()


def test_every_other_declaration_keeps_its_digest_and_its_forecast_arguments():
    seen = {_relative(path) for path in _declarations()} | {"tests/data/l127-v1.json"}
    # gfs-v17-l127 is the gfs_v17 suite's opt-in grid, packaged with its own sponge; its grid and sponge are
    # tested in test_gfs_v17_l127.py.
    assert seen - set(UNCHANGED) == {"src/hexcore/data/countries/l127-v2.json",
                                     "src/hexcore/data/countries/l127-v3.json",
                                     "src/hexcore/data/countries/gfs-v17-l127.json"}, (
        "a new packaged declaration needs its digest and arguments recorded here")
    for name, (digest, argv) in UNCHANGED.items():
        spec = VerticalSpec.from_file(TREE / name if name.startswith("tests/") else
                                      Path(global_door.DATA) / name.removeprefix("src/hexcore/data/"))
        assert spec.sha256() == digest, name
        assert spec.forecast_arguments() == argv, name
        assert "sponge" not in spec.to_mapping(), name


def test_v2_is_the_v1_grid_with_the_sponge():
    old, new = json.loads(V1.read_text()), json.loads(V2.read_text())
    assert new.pop("schema") == SPONGE_SCHEMA and old.pop("schema") == "gpuwm-hex.vertical-spec/v1"
    sponge = new.pop("sponge")
    assert new == old
    assert sponge == {"cam_coefficient": 0.2, "cam_damping_levels": 8, "rayleigh_u": True,
                      "rayleigh_u_levels": 6, "rayleigh_u_timescale_days": 5.0}
    spec = VerticalSpec.from_file(V2)
    assert spec.n_vert_levels == 127 and spec.ztop_m == 45000 and spec.rayleigh_damping_start_m == 35000
    assert spec.forecast_arguments() == SPONGE_ARGV
    assert spec.sha256() != VerticalSpec.from_file(V1).sha256()


def test_the_sponge_reaches_the_production_config_with_the_drag_kept():
    from woof.hex.drivers.run_cuda_v841_forecast import build_forecast_config, parse_dynamics_overrides
    args = build_parser().parse_args(["forecast", *VerticalSpec.from_file(V2).forecast_arguments()])
    config = build_forecast_config(dt_seconds=150, cam_coefficient=args.cam_coefficient,
        cam_damping_levels=args.cam_damping_levels, rayleigh_u=args.rayleigh_u,
        damping_start_m=args.damping_start_m, dynamics_overrides=parse_dynamics_overrides(args.dynamics))
    config.validate()
    assert config.config_mpas_cam_coef == .2 and config.config_number_cam_damping_levels == 8
    assert config.config_rayleigh_damp_u and config.config_number_rayleigh_damp_u_levels == 6
    assert config.config_rayleigh_damp_u_timescale_days == 5
    assert config.config_zd == 35000 and config.config_xnutr == .2
    assert config.config_gwdo_scheme == "bl_ysu_gwdo"


def _plan(tmp_path, *extra):
    return global_door.plan(build_parser().parse_args([
        "global", "--row", "global-120km", "--cycle", "2026-11-25T12", "--hours", "12",
        "--history-every-minutes", "60", "--work-dir", str(tmp_path / "run"), "--cache-dir", str(tmp_path / "cache"),
        "--forecast-arg=--physics-suite=tempo_edmf", "--stage", "plan", *extra]))


def test_the_global_door_takes_the_packaged_name_and_runs_the_sponge_on_rrtmgp(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    value = _plan(tmp_path, "--vertical-spec", "l127-v2")
    assert value["paths"]["vertical_spec"] == str(V2.resolve())
    assert value["vertical"]["sha256"] == VerticalSpec.from_file(V2).sha256()
    argv = value["commands"]["forecast"]
    parsed = build_parser().parse_args(argv)
    assert parsed.physics_suite == "tempo_edmf"
    assert parsed.cam_coefficient == .2 and parsed.cam_damping_levels == 8
    assert parsed.rayleigh_u and parsed.damping_start_m == 35000
    assert not any("config_radt" in item for item in parsed.physics or [])
    assert "no wind sponge" not in capsys.readouterr().err


def test_the_old_declaration_still_plans_as_it_did_and_says_what_it_lacks(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    value = _plan(tmp_path, "--vertical-spec", str(V1))
    assert value["vertical"]["sha256"] == UNCHANGED["tests/data/l127-v1.json"][0]
    assert value["vertical"]["mesh_name"].endswith("-v3defdea27783")
    parsed = build_parser().parse_args(value["commands"]["forecast"])
    forecast_door.fill_flag_defaults(parsed)     # what the run fills in for the flags the plan leaves out
    assert parsed.cam_coefficient == 0.0 and not parsed.rayleigh_u and parsed.damping_start_m == 22000
    err = capsys.readouterr().err
    assert "no wind sponge" in err and "l127-v3" in err


def test_the_default_row_plans_with_no_sponge_and_no_note(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    value = _plan(tmp_path)
    assert value["vertical"]["sha256"] == UNCHANGED["src/hexcore/data/countries/tc55-v1.json"][0]
    assert value["vertical"]["mesh_name"] == "hex-x1.40962-native"
    parsed = build_parser().parse_args(value["commands"]["forecast"])
    forecast_door.fill_flag_defaults(parsed)     # what the run fills in for the flags the plan leaves out
    assert parsed.cam_coefficient == 0.0 and not parsed.rayleigh_u and parsed.damping_start_m == 22000
    assert "no wind sponge" not in capsys.readouterr().err


def test_the_regional_door_runs_the_controls_a_grid_declares(tmp_path):
    """0.7.13 refused them: the regional forecast did not pass a grid's upper damping."""
    from woof.hex import regional_door
    base = ["regional", "--point", "45.75,-75.75", "--cycle", "2026-10-07T18", "--hours", "6", "--source", "gfs",
            "--work-dir", str(tmp_path / "run")]
    for spec in (V2, Path(global_door.DATA) / "countries/s2s80-v1.json"):
        value = regional_door.plan(build_parser().parse_args([*base, "--vertical-spec", str(spec)]))
        declared = VerticalSpec.from_file(spec).forecast_arguments()
        carried = regional_door.vertical_forecast_argv(value)
        assert declared and carried and set(carried) <= set(declared)
        assert not any("rayleigh_damp_eddy" in word for word in carried)     # it relaxes toward the zonal mean
    value = regional_door.plan(build_parser().parse_args([*base, "--vertical-spec", str(V1)]))
    assert value["paths"]["vertical_spec"] == str(V1.resolve())


def test_the_note_names_only_a_high_lid_with_no_sponge():
    assert unsponged_high_lid_note(VerticalSpec.from_file(V1))
    for path in _declarations():
        assert not unsponged_high_lid_note(VerticalSpec.from_file(path)), path


def test_a_path_wins_over_a_packaged_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_spec_path("l127-v2") == V2.resolve()
    assert resolve_spec_path("l127-v2.json") == V2.resolve()
    (tmp_path / "l127-v2").write_text(V1.read_text())
    assert resolve_spec_path("l127-v2") == (tmp_path / "l127-v2").resolve()
    assert resolve_spec_path("no-such-spec") == (tmp_path / "no-such-spec").resolve()


@pytest.mark.parametrize("change", [
    {"schema": "gpuwm-hex.vertical-spec/v1"},
    {"schema": "gpuwm-hex.vertical-spec/v2"},
    {"sponge": None},
    {"rayleigh_xnutr": 0.0},
    {"sponge": {"cam_coefficient": 0.2, "cam_damping_levels": 8, "rayleigh_u": True, "rayleigh_u_levels": 6}},
    {"sponge": {"cam_coefficient": 1.5, "cam_damping_levels": 8, "rayleigh_u": True, "rayleigh_u_levels": 6,
                "rayleigh_u_timescale_days": 5.0}},
    {"sponge": {"cam_coefficient": 0.2, "cam_damping_levels": 128, "rayleigh_u": True, "rayleigh_u_levels": 6,
                "rayleigh_u_timescale_days": 5.0}},
    {"sponge": {"cam_coefficient": 0.2, "cam_damping_levels": 8, "rayleigh_u": 1, "rayleigh_u_levels": 6,
                "rayleigh_u_timescale_days": 5.0}},
])
def test_a_malformed_sponge_cannot_enter_a_plan(change):
    raw = json.loads(V2.read_text())
    raw.update(change)
    with pytest.raises(VerticalSpecError):
        VerticalSpec.from_mapping(raw)
