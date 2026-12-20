# SPDX-License-Identifier: Apache-2.0
"""The hill-climb start track (woof.hex.hillclimb.bench_starts) on small synthetic files: no card, no network.

What each test can catch: a start key that changes with key order or an empty edit list (two recipes with the same
start building it twice); a warm start that carries the wrong field or keeps the wrong one; a frame from another time
or another mesh order transplanted; a warm chain that reads a forecast frame or a template valid after the scored
start (the bench's no-future rule), or that cycles from the wrong origin (warm-recentred's partial cycling).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex.hillclimb import bench_starts as bs
from woof.hex.hillclimb.bench_common import BenchError

UTC = dt.timezone.utc
NC, NE, NZ = 5, 7, 3
ATMOS = ("theta", "rho", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc")


def _stamp(var, text):
    var[0, :] = np.array(list(text.ljust(64)[:64]), dtype="S1")


def _write(path: Path, when: dt.datetime, theta: float, *, history: bool, order=None) -> Path:
    """A tiny init (history=False) or cuda-history frame (history=True) with the names each stream uses."""
    path.parent.mkdir(parents=True, exist_ok=True)
    order = np.arange(1, NC + 1) if order is None else np.asarray(order)
    with netCDF4.Dataset(str(path), "w") as d:
        d.createDimension("Time", None)
        d.createDimension("StrLen", 64)
        for n, v in (("nCells", NC), ("nEdges", NE), ("nVertLevels", NZ), ("nVertLevelsP1", NZ + 1)):
            d.createDimension(n, v)
        _stamp(d.createVariable("xtime", "S1", ("Time", "StrLen")), when.strftime("%Y-%m-%d_%H:%M:%S"))
        d.createVariable("indexToCellID", "i4", ("nCells",))[:] = order
        d.createVariable("indexToEdgeID", "i4", ("nEdges",))[:] = np.arange(1, NE + 1)
        ft = "f8" if history else "f4"
        d.createVariable("latCell", ft, ("nCells",))[:] = np.linspace(-1, 1, NC)[order - 1]
        d.createVariable("lonCell", ft, ("nCells",))[:] = np.linspace(0, 3, NC)[order - 1]
        d.createVariable("latEdge", ft, ("nEdges",))[:] = np.linspace(-1, 1, NE)
        d.createVariable("lonEdge", ft, ("nEdges",))[:] = np.linspace(0, 3, NE)
        for name in ATMOS:
            if history and name == "nc":
                continue           # the gfs_v17 history stream publishes no droplet number
            d.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[:] = theta if name == "theta" else 1e-3
        d.createVariable("normal_u" if history else "u", "f4", ("Time", "nEdges", "nVertLevels"))[:] = theta / 10
        d.createVariable("w", "f4", ("Time", "nCells", "nVertLevelsP1"))[:] = 0.0
        for name in ("surface_pressure", "q2", "u10", "v10"):
            d.createVariable(name, "f4", ("Time", "nCells"))[:] = 1.0
        d.createVariable("t2" if history else "t2m", "f4", ("Time", "nCells"))[:] = theta - 10
        if not history:
            d.createVariable("tslb", "f4", ("Time", "nCells", "nVertLevels"))[:] = 280.0
    if not history:
        (path.parent / "init-source-receipt.json").write_text(json.dumps({"source": "test"}))
    return path


def _read(path: Path, name: str) -> np.ndarray:
    with netCDF4.Dataset(str(path)) as d:
        return np.asarray(d.variables[name][:])


T0 = dt.datetime(2025, 2, 10, 0, tzinfo=UTC)


def test_start_key_is_canonical():
    assert bs.start_key(None) == "default"
    assert bs.start_key({"source": "gfs", "cycling": "cold"}) == "default"
    a = bs.start_key({"source": "ifs", "cycling": "warm-recentred", "recentre_every_h": 24})
    b = bs.start_key({"recentre_every_h": 24, "cycling": "warm-recentred", "source": "ifs", "edits": []})
    assert a == b and a.startswith("s-")
    assert a != bs.start_key({"source": "ifs", "cycling": "warm-recentred", "recentre_every_h": 12})


@pytest.mark.parametrize("start", [
    {"cycling": "warm-recentred"},
    {"cycling": "cold", "recentre_every_h": 12},
    {"cycling": "cold+correction"},
    {"cycling": "cold+correction", "correction": {"engine": "nudge-it"}},
    {"cycling": "lukewarm"},
    {"surprise": 1},
])
def test_normalise_refuses(start):
    with pytest.raises(BenchError):
        bs.normalise_start(start)


def test_check_no_future_refuses_later_inputs():
    t0 = dt.datetime(2025, 2, 15, 0, tzinfo=UTC)
    ok = {"a": {"what": "analysis", "valid": "2025-02-15T00:00:00Z"},
          "b": [{"what": "frame", "valid": "2025-02-14T12:00:00Z"}],
          "c": {"what": "obs", "obs_window": ["2025-02-14T22:30:00Z", "2025-02-14T23:59:59Z"]}}
    assert bs.check_no_future(ok, t0) == 3
    with pytest.raises(BenchError, match="after the start"):
        bs.check_no_future({"x": {"deep": {"what": "frame", "valid": "2025-02-15T12:00:00Z"}}}, t0)
    with pytest.raises(BenchError, match="before t0"):
        bs.check_no_future({"what": "obs", "obs_window": ["2025-02-14T22:30:00Z", "2025-02-15T00:00:00Z"]}, t0)


def test_compose_warm_carries_the_atmosphere_and_keeps_the_rest(tmp_path):
    template = _write(tmp_path / "cold" / "init.nc", T0, 280.0, history=False)
    frame = _write(tmp_path / "fc" / "frame.nc", T0, 290.0, history=True)
    r = bs.compose_warm(template, frame, T0, tmp_path / "warm")
    out = Path(r["init"])
    assert np.all(_read(out, "theta") == 290.0)
    assert np.all(_read(out, "u") == np.float32(29.0))          # normal_u -> u
    assert np.all(_read(out, "t2m") == 280.0)                   # t2 -> t2m
    assert np.all(_read(out, "nc") == np.float32(1e-3))         # not published: the template's
    assert np.all(_read(out, "tslb") == 280.0)                  # land: the template's
    assert np.all(_read(template, "theta") == 280.0)            # the template is untouched
    assert (tmp_path / "warm" / "init-source-receipt.json").is_file()
    assert {c["field"] for c in r["carried"]} >= {"u", "w", "theta", "rho", "qv", "qc", "qi", "qs", "qg"}
    assert bs.check_no_future(r, T0) >= 2


def test_compose_warm_takes_longitudes_on_the_circle(tmp_path):
    """The history stream writes longitude in [-pi, pi], the init in [0, 2 pi]: the same points."""
    template = _write(tmp_path / "cold" / "init.nc", T0, 280.0, history=False)
    frame = _write(tmp_path / "fc" / "frame.nc", T0, 290.0, history=True)
    with netCDF4.Dataset(str(template), "a") as d:
        d.variables["lonCell"][:] = np.mod(np.linspace(-3.0, 3.0, NC), 2 * np.pi)
    with netCDF4.Dataset(str(frame), "a") as d:
        d.variables["lonCell"][:] = np.linspace(-3.0, 3.0, NC)
    assert np.all(_read(Path(bs.compose_warm(template, frame, T0, tmp_path / "warm")["init"]), "theta") == 290.0)
    with netCDF4.Dataset(str(frame), "a") as d:
        d.variables["lonCell"][:] = np.linspace(-3.0, 3.0, NC) + 0.01     # another point
    with pytest.raises(BenchError, match="lonCell"):
        bs.compose_warm(template, frame, T0, tmp_path / "warm2")


def test_ensure_decoded_remakes_a_removed_intermediate_and_checks_it(tmp_path):
    import hashlib, os, stat, sys
    init = tmp_path / "init" / "init.nc"
    init.parent.mkdir()
    init.write_bytes(b"init")
    met = init.parent / "MET:2025-02-15_00"
    writer = tmp_path / "met_intermediate"
    writer.write_text(f"#!{sys.executable}\nimport sys\na = sys.argv\nopen(a[a.index('--out') + 1], 'wb').write(b'MET')\n")
    writer.chmod(writer.stat().st_mode | stat.S_IXUSR)
    sha = lambda b: hashlib.sha256(b).hexdigest()
    rec = {"decode": {"argv": [str(writer), "--out", str(met), "product"], "met": str(met), "met_sha256": sha(b"MET"),
                      "writer_sha256": sha(writer.read_bytes())}}
    (init.parent / "init-source-receipt.json").write_text(json.dumps(rec))
    assert bs.ensure_decoded(init)["sha256"] == sha(b"MET") and met.read_bytes() == b"MET"
    assert bs.ensure_decoded(init) is None                       # present: nothing to do
    met.unlink()
    rec["decode"]["met_sha256"] = sha(b"other")
    (init.parent / "init-source-receipt.json").write_text(json.dumps(rec))
    with pytest.raises(BenchError, match="recorded"):
        bs.ensure_decoded(init)
    assert not met.exists()


def test_compose_warm_refuses_a_frame_from_another_time(tmp_path):
    template = _write(tmp_path / "cold" / "init.nc", T0, 280.0, history=False)
    frame = _write(tmp_path / "fc" / "frame.nc", T0 + dt.timedelta(hours=12), 290.0, history=True)
    with pytest.raises(BenchError, match="valid at"):
        bs.compose_warm(template, frame, T0, tmp_path / "warm")
    assert not (tmp_path / "warm" / "init.nc").exists()


def test_compose_warm_refuses_another_cell_order(tmp_path):
    template = _write(tmp_path / "cold" / "init.nc", T0, 280.0, history=False)
    frame = _write(tmp_path / "fc" / "frame.nc", T0, 290.0, history=True, order=[2, 1, 3, 4, 5])
    with pytest.raises(BenchError, match="indexToCellID"):
        bs.compose_warm(template, frame, T0, tmp_path / "warm")


class _Chain:
    """Stand-ins for the global door (cold starts whose theta is 1000 + the cycle's hour count) and the forecast
    (+1 to theta per 12 h), recording every forecast's start time."""

    def __init__(self, root: Path, lie_hours: int = 0):
        self.root, self.lie_hours, self.starts, self.cold_built = root, lie_hours, [], []

    def cold(self, when, source, root, log=print):
        hours = int((when - T0).total_seconds() // 3600)
        path = self.root / "cold" / when.strftime("%Y%m%d%H") / "init.nc"
        if not path.exists():
            _write(path, when, 1000.0 + hours, history=False)
            self.cold_built.append(when)
        argv = ["forecast", "--init", str(path), "--start-time", when.strftime("%Y-%m-%d_%H:%M:%S"),
                "--hours", "120", "--out", "o", "--scratch", "s"]
        return {"init": str(path), "init_sha256": "x", "forecast_argv": argv,
                "receipt": {"what": "cold start", "valid": bs._iso(when), "door": ["global"]}}

    def run(self, argv, env, cdir, name, est_s):
        start = dt.datetime.strptime(argv[argv.index("--start-time") + 1], "%Y-%m-%d_%H:%M:%S").replace(tzinfo=UTC)
        assert argv[argv.index("--hours") + 1] == "12"
        self.starts.append(start)
        theta = float(_read(Path(argv[argv.index("--init") + 1]), "theta").flat[0])
        valid = start + dt.timedelta(hours=12)
        out = Path(argv[argv.index("--out") + 1])
        _write(out / f"cuda-history.{valid.strftime('%Y-%m-%d_%H.%M.%S')}.nc",
               valid + dt.timedelta(hours=self.lie_hours), theta + 1.0, history=True)
        return {"returncode": 0, "seconds": 0.1, "log": str(cdir / "forecast.log")}


CYCLES = [(T0 + dt.timedelta(hours=12 * k)).strftime("%Y-%m-%dT%H") for k in range(6)]


@pytest.mark.parametrize("start, scored, theta, n_forecasts", [
    # warm-cycled: cold at the block's first cycle, then Hex all the way: 1000 + 3 forecasts
    ({"cycling": "warm-cycled"}, 3, 1000.0 + 3, 3),
    # every 12 h: one 12 h forecast from the centre's previous analysis (cycle 2, 24 h)
    ({"cycling": "warm-recentred", "recentre_every_h": 12}, 3, 1000.0 + 24 + 1, 1),
    # every 24 h, scored at an even cycle: two forecasts from the centre's analysis 24 h earlier (cycle 2)
    ({"cycling": "warm-recentred", "recentre_every_h": 24}, 4, 1000.0 + 24 + 2, 2),
])
def test_block_chain_reads_nothing_after_the_scored_start(tmp_path, monkeypatch, start, scored, theta, n_forecasts):
    chain = _Chain(tmp_path)
    monkeypatch.setattr(bs, "cold_start", chain.cold)
    t_scored = T0 + dt.timedelta(hours=12 * scored)
    made = bs.prepare_block(CYCLES, {"source": "gfs", **start}, tmp_path / "root", chain.run,
                            scored=[CYCLES[scored]], log=lambda *a: None)
    st = made["starts"][CYCLES[scored]]
    assert np.all(_read(st["init"], "theta") == theta)
    assert len(chain.starts) == n_forecasts
    assert max(chain.starts) <= t_scored - dt.timedelta(hours=12)
    assert max(chain.cold_built) <= t_scored
    assert bs.check_no_future(st["receipt"], t_scored) >= 3
    # built once: a second call runs no forecast
    bs.prepare_block(CYCLES, {"source": "gfs", **start}, tmp_path / "root", chain.run, scored=[CYCLES[scored]],
                     log=lambda *a: None)
    assert len(chain.starts) == n_forecasts


def test_block_chain_refuses_a_frame_valid_later_than_its_cycle(tmp_path, monkeypatch):
    chain = _Chain(tmp_path, lie_hours=12)          # a "12 h" forecast whose frame is valid 24 h on
    monkeypatch.setattr(bs, "cold_start", chain.cold)
    with pytest.raises(BenchError, match="valid at"):
        bs.prepare_block(CYCLES, {"source": "gfs", "cycling": "warm-cycled"}, tmp_path / "root", chain.run,
                         scored=[CYCLES[2]], log=lambda *a: None)


def test_warm_modes_refuse_a_case_outside_a_block():
    with pytest.raises(BenchError, match="block"):
        bs._block_for({"id": "c-2025030312", "cycle": "2025-03-03T12"}, {"blocks": [{"id": "b", "cases": []}]})
