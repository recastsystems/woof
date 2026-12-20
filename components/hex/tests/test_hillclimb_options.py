"""The hill-climb option catalogue, recipe format and tendency multipliers (host-only).

THE BREAKAGE THESE HOLD SHUT: a catalogue written by hand drifts from the engine, so an agent is told an option
exists that the engine refuses, or never learns of one it gained; two recipes that mean the same run hash apart; a
multiplier word that is unset changes a plain forecast.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pytest

from woof.hex import tendency_multipliers as TM
from woof.hex.hillclimb import options as O
from woof.hex.hillclimb import recipe as R

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def live():
    pytest.importorskip("woof")
    return O.generate(ROOT / "docs")


def _other_engines_rows(live, packaged):
    """The rows read in woof's own modules, when the installed woof is not the one the catalogue was made with.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.12 release gate, 19 Dec 2026): gpuwm 3.0.17 reads one word
    (WOOF_GFS_V17_NOAHMP_OPTIONS) that 3.0.16 does not, so a catalogue made beside 3.0.16 failed these tests on a
    clean install, and every later woof release would fail them again.  hexcore's own rows are always compared."""
    if live["engine"]["woof"] == packaged["engine"]["woof"]:
        return set()
    return {key for doc in (live, packaged) for key, row in doc["options"].items()
            if str(row["source"].get("read_in", "")).startswith("woof/")
            or row["source"].get("table") == "woof.namelist_contract"}


def test_packaged_catalogue_has_every_option_the_engine_has(live):
    packaged = O.load()
    other = _other_engines_rows(live, packaged)
    gained = sorted(set(live["options"]) - set(packaged["options"]) - other)
    lost = sorted(set(packaged["options"]) - set(live["options"]) - other)
    assert not gained, (f"the engine has {len(gained)} options the packaged catalogue lacks ({gained[:12]}); run "
                        "PYTHONPATH=src python tools/build_hillclimb_options.py")
    assert not lost, (f"the packaged catalogue names {len(lost)} options the engine no longer has ({lost[:12]}); "
                      "run PYTHONPATH=src python tools/build_hillclimb_options.py")


def test_packaged_catalogue_equals_a_fresh_generation(live):
    packaged = O.load()

    def same(key):
        a, b = live["options"][key], packaged["options"].get(key) or {}
        if a["in_track"] == "no":   # other doors size some defaults to the host (thread counts): not the bench's
            a, b = ({k: v for k, v in row.items() if k != "default"} for row in (a, b))
        return a == b

    other = _other_engines_rows(live, packaged)
    differ = sorted(k for k in live["options"] if k not in other and not same(k))
    assert not differ, f"{len(differ)} rows changed ({differ[:8]}); regenerate with tools/build_hillclimb_options.py"
    schema = json.loads((ROOT / "../../woof/hex/data/hillclimb/recipe.schema.v1.json").read_text(encoding="utf-8"))
    assert schema == O.recipe_json_schema(packaged)


def test_the_packaged_catalogue_names_the_release_it_ships_in():
    """THE BREAKAGE THIS PREVENTS (woof hex 0.7.13, 20 Dec 2026): the generator wrote the version of the woof hex
    installed beside the checkout, so the catalogue of 0.7.13 said it came from 0.7.11."""
    version = re.search(r'^version = "([^"]+)"', (ROOT.parents[1] / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1]
    assert O.load()["engine"]["woof hex"] == version, "run PYTHONPATH=src python tools/build_hillclimb_options.py"


#: A home folder in any form a machine writes one: POSIX homes and root's, macOS, Windows.
HOME_PATH = re.compile(r"(?:^|[^\w.])(?:/home/|/Users/|/root(?:/|$)|[A-Za-z]:[\\/]+Users[\\/])")


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)


def test_no_default_names_a_machine_path():
    """THE BREAKAGE THIS PREVENTS (woof hex 0.7.12 release gate, 18 Dec 2026): ten argparse defaults computed from
    the package's location (the country and chemistry tables, the x1.2562 mesh pair, the oracle fixtures) were
    written as the generating checkout's absolute paths, so the shipped catalogue named one machine's home folder
    and the release's export and artifact scans refused it.  No default is an absolute path or names a home folder."""
    named = {option_id: text for option_id, row in O.load()["options"].items() for text in _strings(row.get("default"))
             if Path(text).is_absolute() or HOME_PATH.search(text)}
    assert not named, (f"{len(named)} defaults name a machine path ({sorted(named.items())[:6]}); the generator writes "
                       "them from their root (options._portable): run PYTHONPATH=src python "
                       "tools/build_hillclimb_options.py")


def test_a_path_default_is_written_from_its_root():
    package = Path(O.__file__).parents[1]
    assert O._portable(str(package / "data" / "countries.v1.json")) == "<hexcore>/data/countries.v1.json"
    assert O._portable(str(package.parents[1] / "data" / "meshes" / "x1.2562" / "x1.2562.grid.nc")) == \
        "<checkout>/data/meshes/x1.2562/x1.2562.grid.nc"
    assert O._portable([str(package.parents[1] / "oracle" / "x1.2562")]) == ["<checkout>/oracle/x1.2562"]
    home = Path.home()
    if len(home.parts) > 1 and package.parents[1] not in (home / "cache-x").parents:
        assert O._portable(str(home / "cache-x" / "y.nc")) == "~/cache-x/y.nc"
    for kept in (None, 7, 0.5, True, "relative/path", "<hexcore>/data/x.json", "fast"):
        assert O._portable(kept) == kept


def test_every_row_carries_what_an_agent_needs():
    for option_id, row in O.catalogue().items():
        for key in ("kind", "default", "description", "source", "in_track", "allowed", "class", "cost",
                    "conflicts", "gradient", "why", "customer"):
            assert key in row, (option_id, key)
        assert row["class"] in O.CLASSES, option_id
        assert row["cost"]["basis"] in ("measured", "estimated"), option_id
        if row["allowed"]:
            assert row["in_track"] in ("yes", "generic"), option_id
        if row["customer"]:
            assert row["allowed"] and "CUDA" not in option_id, option_id


def test_the_bench_forbids_nudging_future_data_and_the_suite_switch():
    rows = O.catalogue()
    for option_id in ("forecast.iau_analysis", "forecast.da_analysis", "forecast.analysis", "forecast.restart_from",
                      "forecast.physics_suite", "forecast.lbc_dir", "global.source", "global.vertical_spec"):
        assert not rows[option_id]["allowed"], option_id
    for option_id in ("forecast.dt", "mult.theta", "dyn.config_smdiv", "env.WOOF_GFS_V17_LAND_HEAT"):
        assert rows[option_id]["allowed"], option_id


def test_multipliers_are_the_derivative_doors_parameters_and_carry_a_gradient():
    from woof.hex.ad.gfs_v17_door import PARAMS

    assert TM.FIELDS == PARAMS
    rows = O.catalogue()
    for field in PARAMS:
        assert rows[f"mult.{field}"]["gradient"]["available"]
        assert rows[f"mult.{field}"]["default"] == 1.0


def test_same_recipe_same_hash_and_defaults_dropped():
    a = R.load({"schema": R.SCHEMA_ID, "bench": R.BENCH, "options": {"mult.theta": 1, "forecast.dt": 300}})
    b = R.load({"options": {"forecast.dt": 300.0, "mult.theta": 1.0}, "note": "a note is not hashed",
                "start": {"source": "gfs", "cycling": "cold"}})
    assert a.recipe_id == b.recipe_id == R.load(json.dumps(a.to_json())).recipe_id
    assert a.options == {"forecast.dt": 300}
    assert a.start is None and a.track == "model"
    c = R.load({"options": {"mult.theta": 0.98}})
    assert c.recipe_id != a.recipe_id
    assert c.canonical() == ('{"base":"default","bench":"hex-gfs_v17-60km","options":{"mult.theta":0.98},'
                             '"schema":"gpuwm-hex-hillclimb-recipe/1","start":null}')


def test_recipe_refusals_are_named():
    bad = R.load({"options": {"forecast.iau_analysis": "x.nc", "mult.theta": 3.0, "nope": 1, "forecast.dt": 7},
                  "start": {"source": "era5"}}, strict=False)
    text = " | ".join(bad.problems)
    for needle in ("forecast.iau_analysis", "mult.theta", "nope", "forecast.dt", "era5"):
        assert needle in text, needle
    with pytest.raises(R.RecipeError):
        R.load({"options": {"forecast.radiation_seconds": 900, "forecast.dt": 360}})


def test_apply_turns_a_recipe_into_argv_and_environment():
    recipe = R.load({"options": {"forecast.dt": 300, "forecast.radiation_seconds": 1800, "mult.qv": 0.97,
                                 "mult.theta": 1.01, "dyn.config_smdiv": 0.15, "env.WOOF_GFS_V17_LAND_HEAT": 0,
                                 "forecast.monotonic": False}})
    run = recipe.apply()
    assert "--dt=300" in run["forecast_args"] and "--radiation-seconds=1800" in run["forecast_args"]
    assert "--dynamics=config_smdiv=0.15" in run["forecast_args"]
    assert "--no-monotonic" in run["forecast_args"]
    assert run["env"][O.TENDENCY_ENV] == "qv=0.97,theta=1.01"
    assert run["env"]["WOOF_GFS_V17_LAND_HEAT"] == "0"
    assert TM.parse(run["env"][O.TENDENCY_ENV]) == {"qv": 0.97, "theta": 1.01}


def test_tendency_multipliers_unset_change_nothing_and_set_scale_new_arrays():
    assert TM.parse(None) is None and TM.parse("") is None and TM.parse("theta=1,qv=1.0") is None
    du, dv, dth = (np.full((3, 4), x, np.float32) for x in (1.0, 2.0, 3.0))
    scalars = {"qv": np.full((3, 4), 4.0, np.float32), "tke_edmf": np.full((3, 4), 5.0, np.float32)}
    out = TM.scale_rates(du=du, dv=dv, dtheta=dth, dscalars=scalars, multipliers={"theta": 0.5, "sgs_tke": 2.0})
    du2, dv2, dth2, sc2, applied = out
    assert du2 is du and dv2 is dv and sc2["qv"] is scalars["qv"]
    assert dth2 is not dth and float(dth2[0, 0]) == 1.5 and float(dth[0, 0]) == 3.0 and dth2.dtype == np.float32
    assert float(sc2["tke_edmf"][0, 0]) == 10.0 and applied == {"theta": "dtheta", "sgs_tke": "tke_edmf"}
    with pytest.raises(TM.TendencyMultiplierError):
        TM.scale_rates(du=du, dv=dv, dtheta=dth, dscalars=scalars, multipliers={"o3mr": 1.1})
    for bad in ("theta", "theta=0", "theta=-1", "theta=nan", "heat=1.1", "theta=1.1,theta=1.2"):
        with pytest.raises(TM.TendencyMultiplierError):
            TM.parse(bad)


def test_suite_backend_reads_the_word_only_through_the_hook(monkeypatch):
    from woof.hex import cuda_suite_physics_v841 as S

    monkeypatch.delenv(TM.ENV, raising=False)
    assert S._multiplied_rates(object()) is None   # unset: the raw rates are not even read


def test_tools_manifest_and_mcp_round_trip():
    from woof.hex.hillclimb import tools as T

    names = [t["name"] for t in T.manifest()["tools"]]
    for name in ("describe_options", "validate_recipe", "run", "score", "gradient", "verify", "propose", "status"):
        assert name in names
    lines = [json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
             json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
             json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
             json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                         "params": {"name": "validate_recipe", "arguments": {"recipe": {"options": {"mult.qv": 0.9}}}}}),
             json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                         "params": {"name": "validate_recipe",
                                    "arguments": {"recipe": {"options": {"forecast.iau_analysis": "a.nc"}}}}})]
    out = io.StringIO()
    T.serve(io.StringIO("\n".join(lines) + "\n"), out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3, 4]
    assert replies[0]["result"]["serverInfo"]["name"] == "gpuwm-hex-hillclimb"
    assert replies[2]["result"]["structuredContent"]["valid"] is True
    assert replies[3]["result"]["structuredContent"]["valid"] is False
