"""MYNN of WRF 4.8.0: the cloud in a plume has its own temperature, and the sea keeps its aerosol (woof.correct_mode MY7, MY8).

THE BREAKAGE THIS PREVENTS (3.0.20): the scheme gave the cloud water of a plume and of a downdraft the heat Lv/(cp exner) where
T = exner * theta asks for Lv/cp, so a plume of 14 g/kg at 700 hPa kept 3.92 g/kg of cloud where 4.18 belong and lost 0.6 K of
its buoyancy; and it cut the water-friendly aerosol over the sea to 6e8 per kg whatever the wind brought.
NCAR/MYNN-EDMF took both out on 19 and 20 Nov 2026 (552f748, b7d8490)."""
import hashlib
import inspect
import json

import pytest

from test_thompson_real_column_host_parity import _run_tool


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return _run_tool(tmp_path_factory.mktemp("mynn480"), "../mynn_wrf480_port/plume_and_sea_check.py")


@pytest.mark.parametrize("level", ["850 hPa", "700 hPa", "500 hPa"])
@pytest.mark.parametrize("way", ["up", "down"])
def test_a_plumes_cloud_is_what_its_temperature_leaves(result, level, way):
    plain, wrf = result["plain"]["plume"][level], result["wrf"]["plume"][level]
    assert plain[way] == pytest.approx(plain["right"], abs=0.003), plain
    assert wrf[way] < 0.97 * wrf["right"] and wrf["thv"] < plain["thv"] - 0.09, wrf          # the fault, in WRF's words


def test_the_sea_leaves_the_aerosol_as_the_land_does(result):
    assert result["plain"]["sea"]["sea"] == pytest.approx(result["plain"]["sea"]["land"], rel=0.02), result["plain"]
    assert result["wrf"]["sea"]["sea"] == pytest.approx(0.6, abs=0.01) and result["wrf"]["sea"]["land"] > 2.9, result["wrf"]


def test_only_the_five_statements_move_and_a_strict_run_keeps_wrfs(monkeypatch):
    from woof.core import mynn480_gpu as M
    text = M.source(49)
    digest = hashlib.sha256(text.encode()).hexdigest()
    strict = {json.loads(p.read_text())["source_sha256"] for p in (M.DATA / "images").glob("sm_*-nz49-strict-*.json")}
    assert strict == {digest}, "the shipped strict images hold another text than the route's"
    old, new = text.splitlines(), M.repaired(text).splitlines()
    assert len(old) == len(new) and sum(a != b for a, b in zip(old, new)) == 5
    with pytest.raises(RuntimeError, match="0 of 't = exn"):
        M.repaired(M.repaired(text))
    assert "if not is_strict(): text=repaired(text)" in inspect.getsource(M.image)
