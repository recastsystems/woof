# SPDX-License-Identifier: Apache-2.0
"""``woof.hex.hillclimb.bench_correction``: the start track's pre-start fit (experimental, off by default).

No card, no network and no WOOF-RDA: the observation-time refusal on synthetic bundles, the correction's settings,
the commands it builds, and ``correct_start`` around a stand-in for the card.  THE BREAKAGE THESE PREVENT: an
observation valid at or after the start time reaching the start the bench scores (the no-future rule), a recipe key
the engine never reads passing silently, and a driver command that runs on the wrong card or in a time mode the
no-future check does not cover.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from woof.hex import card_queue
from woof.hex.hillclimb import bench_correction as bc

T0 = datetime(2025, 2, 15, 0, tzinfo=timezone.utc)


def _write_obs(folder: Path, t0: datetime, offsets_s: dict[str, list[float]] | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for family in bc.FAMILIES:
        offsets = (offsets_s or {}).get(family, [-5400.0, -1800.0, -1.0, -0.5])
        epoch = t0.timestamp() + np.asarray(offsets, dtype=np.float64)
        np.savez_compressed(folder / f"{family}.npz", epoch=epoch, lat=np.zeros(epoch.size),
                            split_withheld=np.arange(epoch.size) % 4 == 3,
                            station=np.array([f"s{i}" for i in range(epoch.size)]))
    return folder


# --------------------------------------------------------------------------------------------- the no-future rule

def test_observations_all_before_t0_are_accepted(tmp_path):
    stats = bc.check_obs_before_t0(_write_obs(tmp_path / "obs", T0), T0, 90)
    assert set(stats) == set(bc.FAMILIES)
    raob = stats["global_raob"]
    assert (raob["n_total"], raob["n_train"], raob["n_withheld"]) == (4, 3, 1)
    assert raob["epoch_min_utc"] == "2025-02-14T22:30:00Z"
    assert raob["epoch_max_utc"] == "2025-02-14T23:59:59Z"


def test_an_observation_at_t0_is_refused_by_family_and_time(tmp_path):
    obs = _write_obs(tmp_path / "obs", T0, {"global_sfc": [-600.0, 0.0]})
    with pytest.raises(bc.ObsTimeRefusal,
                       match=r"global_sfc: 1 observation\(s\) at or after t0 2025-02-15T00:00:00Z, "
                             r"the latest at 2025-02-15T00:00:00Z"):
        bc.check_obs_before_t0(obs, T0, 90)


def test_an_observation_after_t0_is_refused(tmp_path):
    obs = _write_obs(tmp_path / "obs", T0, {"global_raob": [-60.0, 1800.0]})
    with pytest.raises(bc.ObsTimeRefusal, match=r"global_raob: .* the latest at 2025-02-15T00:30:00Z"):
        bc.check_obs_before_t0(obs, T0, 90)


def test_an_observation_before_the_window_is_refused(tmp_path):
    obs = _write_obs(tmp_path / "obs", T0, {"global_aircraft": [-5401.0, -60.0]})
    with pytest.raises(bc.ObsTimeRefusal, match=r"global_aircraft: 1 observation\(s\) before the window's start "
                                                r"2025-02-14T22:30:00Z, the earliest at 2025-02-14T22:29:59Z"):
        bc.check_obs_before_t0(obs, T0, 90)
    assert bc.check_obs_before_t0(obs, T0, 90.5)["global_aircraft"]["n_total"] == 2


def test_an_observation_without_a_time_or_a_missing_family_is_refused(tmp_path):
    obs = _write_obs(tmp_path / "nan", T0, {"global_satwnd": [-60.0, float("nan")]})
    with pytest.raises(bc.ObsTimeRefusal, match="global_satwnd: 1 observation"):
        bc.check_obs_before_t0(obs, T0, 90)
    obs = _write_obs(tmp_path / "gone", T0)
    (obs / "global_gpsro.npz").unlink()
    with pytest.raises(bc.ObsTimeRefusal, match="global_gpsro: .* is missing"):
        bc.check_obs_before_t0(obs, T0, 90)


def test_the_ingester_is_asked_for_the_window_before_t0_only():
    argv = bc.ingest_argv("py", Path("obs_ingest.py"), Path("raw"), Path("out"), T0, 90)
    assert argv[argv.index("--start-utc") + 1] == "2025-02-14T22:30:00Z"
    assert argv[argv.index("--end-utc") + 1] == "2025-02-14T23:59:59Z"
    assert bc.obs_window(T0.replace(tzinfo=None), 45) == (T0 - timedelta(minutes=45), T0 - timedelta(seconds=1))


def test_the_prepbufr_cycles_hold_the_window():
    assert bc.prepbufr_cycles(T0, 90) == [T0]
    assert bc.prepbufr_cycles(T0 + timedelta(hours=3), 90) == [T0]
    assert bc.prepbufr_cycles(T0 + timedelta(hours=4), 90) == [T0, T0 + timedelta(hours=6)]
    assert bc.prepbufr_cycles(T0 + timedelta(hours=12), 90) == [T0 + timedelta(hours=12)]


# ----------------------------------------------------------------------------------------------- the settings

def test_the_correction_needs_the_one_engine():
    assert bc.validate_correction({"engine": bc.ENGINE}) == bc.DEFAULTS
    with pytest.raises(bc.CorrectionRefused, match="names no engine"):
        bc.validate_correction({"max_iters": 3})
    with pytest.raises(bc.CorrectionRefused, match="engine 'nudge' is not known"):
        bc.validate_correction({"engine": "nudge"})
    with pytest.raises(bc.CorrectionRefused, match="must be an object"):
        bc.validate_correction([bc.ENGINE])


def test_unknown_keys_are_refused_by_name():
    with pytest.raises(bc.CorrectionRefused, match=r"key\(s\) true_obs_time, window_end_h are not known"):
        bc.validate_correction({"engine": bc.ENGINE, "window_end_h": 1, "true_obs_time": True})


def test_overrides_are_typed_and_bounded():
    got = bc.validate_correction({"engine": bc.ENGINE, "max_iters": 4, "window_minutes": 60, "fd_check": False})
    assert (got["max_iters"], got["window_minutes"], got["fd_check"], got["n_steps"]) == \
        (4, 60, False, bc.DEFAULTS["n_steps"])
    for key, value, words in (("window_minutes", 91, "<= 90"), ("window_minutes", 0, "> 0"),
                              ("ranks", 1, ">= 2"), ("hbm_cache_frac", 1.5, "<= 1"),
                              ("max_iters", True, "int"), ("n_steps", 2.0, "int"),
                              ("fd_check", 1, "bool"), ("max_vram_gib", float("nan"), "> 0"),
                              ("tempo_ad_mode", "fast", "one of auto, full, damped, passthrough")):
        with pytest.raises(bc.CorrectionRefused, match=f"{key} must be [^,]*{re.escape(words)}"):
            bc.validate_correction({"engine": bc.ENGINE, key: value})


# ----------------------------------------------------------------------------------------------- the commands

def _driver(settings=None, out=Path("run")):
    return bc.driver_argv("py", settings or bc.DEFAULTS, grid_nc=Path("static.nc"), init_nc=Path("init.nc"),
                          obs_dir=Path("obs"), out_dir=out, t0=T0)


def test_the_driver_command_is_the_default_slot_mode_at_t0():
    argv = _driver()
    assert argv[:3] == ["py", "-m", bc.DRIVER_MODULE]
    pairs = dict(zip(argv[3::2], argv[4::2]))
    assert pairs["--start-time-iso"] == "2025-02-15T00:00:00Z"
    assert pairs["--out-name"] == "init.nc"
    assert (pairs["--grid-nc"], pairs["--init-nc"], pairs["--obs-dir"], pairs["--out-dir"]) == \
        ("static.nc", "init.nc", "obs", "run")
    assert pairs["--n-steps"] == str(bc.DEFAULTS["n_steps"])
    assert pairs["--max-iters"] == str(bc.DEFAULTS["max_iters"])
    assert pairs["--max-vram-gib"] == f"{bc.DEFAULTS['max_vram_gib']:g}"
    assert pairs["--dt-s"] == f"{bc.DEFAULTS['dt_s']:g}"
    for word in ("--true-obs-time", "--fgat-window-minutes", "--window-minutes", "--gpus"):
        assert word not in argv
    assert pairs["--obs-steps"] == ",".join(str(i) for i in range(bc.DEFAULTS["n_steps"] + 1))
    two = _driver(bc.validate_correction({"engine": bc.ENGINE, "n_steps": 2}))
    assert two[two.index("--obs-steps") + 1] == "0,1,2"
    one = _driver(bc.validate_correction({"engine": bc.ENGINE, "n_steps": 1}))
    assert one[one.index("--obs-steps") + 1] == "0,1"   # never [0, 0, 1]: slot 0 counted twice
    assert "--no-fd-check" not in argv
    assert pairs["--tempo-ad-mode"] == bc.DEFAULTS["tempo_ad_mode"]
    assert ("--freeze-pbl-diff-coeff-ad" in argv) is bc.DEFAULTS["freeze_pbl_ad"]
    assert "--no-fd-check" in _driver(bc.validate_correction({"engine": bc.ENGINE, "fd_check": False}))


@pytest.mark.skipif(shutil.which("sh") is None, reason="the card wrapper is a POSIX shell line")
@pytest.mark.parametrize("prefix,key", [("", "CARD_QUEUE_CARDS"), ("SITE_POOL_", "SITE_POOL_CARDS"),
                                        ("SITE_POOL_", "CARD_QUEUE_CARDS")])
@pytest.mark.parametrize("cards,ranks,gpus", [("3", 2, "3,3"), ("1,2", 3, "1,1,1"), (None, 2, "0,0")])
def test_the_card_wrapper_puts_every_rank_on_the_leased_card(tmp_path, monkeypatch, prefix, key, cards, ranks, gpus):
    # The card queue's granted index under its standard name, or under the site's prefix when the site names one.
    monkeypatch.setenv(card_queue.PREFIX_ENV, prefix)
    log, stamp = tmp_path / "driver.log", tmp_path / "started"
    driver = [sys.executable, "-c", "import sys; print(' '.join(sys.argv[1:]))", "--init-nc", "x"]
    argv = bc.card_argv(driver, ranks, log, stamp)
    env = {"PATH": "/usr/bin:/bin"}
    if cards is not None:
        env[key] = cards
    assert subprocess.run(argv, env=env).returncode == 0
    assert log.read_text().split() == ["--init-nc", "x", "--gpus", gpus]
    assert float(stamp.read_text()) > 0


# ----------------------------------------------------------------------------------------------- correct_start

def _init(folder: Path, when: str = "2025-02-15_00:00:00", species=("qv",) + ("qc", "qr", "qi", "qs", "qg",
                                                                                "nc", "ni", "nr")) -> Path:
    netCDF4 = pytest.importorskip("netCDF4")
    folder.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(str(folder / "init.nc"), "w") as ds:
        for name, size in (("Time", None), ("StrLen", 64), ("nCells", 4), ("nEdges", 6), ("nVertLevels", 3)):
            ds.createDimension(name, size)
        xtime = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        xtime[0, :] = np.array(list(when.ljust(64)), dtype="S1")
        fields = [("theta", "nCells"), ("rho", "nCells"), ("u", "nEdges")] + [(name, "nCells") for name in species]
        for name, dims in fields:
            var = ds.createVariable(name, "f4", ("Time", dims, "nVertLevels"))
            var[0] = np.full((len(ds.dimensions[dims]), 3), 300.0 if name == "theta" else 1.0, dtype=np.float32)
    static = folder.parent / "static.nc"
    static.write_bytes(b"static")
    (folder / "init-source-receipt.json").write_text(json.dumps({"init_argv": ["init", "--static", str(static)]}))
    (folder / "init.nc.provenance.json").write_text("{}")
    (folder / "init.nc.soil-remap.json").write_text("{}")
    (folder / "init.nc.two-metre.npz").write_bytes(b"the 2 m record")
    return folder


def _stand_ins(monkeypatch, tmp_path, offsets=None):
    obs = _write_obs(tmp_path / "obs-cache" / "prestart", T0, offsets)
    (obs / bc.OBS_RECEIPT).write_text(json.dumps({"sources": [], "ingester": {"wall_s": 1.0}}))
    monkeypatch.setattr(bc, "locate_woof_rda", lambda python=None, woof_rda_path=None: {
        "version": "1.2.7", "package_dir": "/nowhere/woof_rda", "python": "py", "pythonpath_first": None,
        "driver_module": bc.DRIVER_MODULE})
    monkeypatch.setattr(bc, "card_memory_mib", lambda: [32607])
    monkeypatch.setattr(bc, "prepare_obs", lambda t0, cache, window, **kw: obs)


def _card(by_slot=None, when=None, calls=None):
    """A stand-in for the card: the driver's analysis is the start with theta raised 0.5 K."""
    netCDF4 = pytest.importorskip("netCDF4")

    def run(argv, env):
        if calls is not None:
            calls.append(argv)
        assert argv[0] == "sh" and bc.TOKEN_ENV in env
        driver = argv[argv.index("-m") - 1:]
        pairs = dict(zip(driver[3::2], driver[4::2]))
        out = Path(pairs["--out-dir"])
        shutil.copy2(pairs["--init-nc"], out / pairs["--out-name"])
        with netCDF4.Dataset(str(out / pairs["--out-name"]), "r+") as ds:
            ds.variables["theta"][0] = ds.variables["theta"][0] + 0.5
            if when:
                ds.variables["xtime"][0, :] = np.array(list(when.ljust(64)), dtype="S1")
        receipt = {"n_steps": 2, "fgat_n_steps": 0, "true_obs_time": False,
                   "obs_partition": {"true_obs_time": False, "by_slot": by_slot or {"0": 9, "1": 0, "2": 0},
                                     "total_assimilated_scalars": 9},
                   "da_convergence": {"J_init": 10.0, "J_final": 8.0, "Jo_final": 7.5, "Jb_final": 0.5,
                                      "iters_completed": 3, "history": [{"J": 10.0, "Jo": 10.0, "Jb": 0.0}]},
                   "analysis_write": {"increments": {"dT_max_abs_K": 0.5}}}
        (out / bc.DRIVER_RECEIPT).write_text(json.dumps(receipt))
        return 0

    return run


def _keys(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _keys(value)
    elif isinstance(node, list):
        for value in node:
            yield from _keys(value)


def test_correct_start_writes_the_analysis_its_sidecars_and_receipt(tmp_path, monkeypatch):
    init = _init(tmp_path / "start" / "init")
    _stand_ins(monkeypatch, tmp_path)
    out = tmp_path / "corrected"
    receipt = bc.correct_start(init, T0, out, {"engine": bc.ENGINE, "max_iters": 3}, run_card=_card())
    assert (out / "init.nc").is_file()
    for name in bc.SIDECARS:
        assert (out / name).read_bytes() == (init / name).read_bytes()
    assert receipt["obs_window"] == ["2025-02-14T22:30:00Z", "2025-02-14T23:59:59Z"]
    assert receipt["seconds"] >= 0
    assert receipt["sha256_in"] != receipt["sha256_out"]
    assert receipt["driver"]["J_first"] == 10.0 and receipt["driver"]["J_final"] == 8.0
    assert receipt["driver"]["iterations"] == 3
    assert receipt["settings"]["max_iters"] == 3
    assert "valid" not in set(_keys(receipt))
    assert json.loads((out / bc.RECEIPT_NAME).read_text())["sha256_out"] == receipt["sha256_out"]
    assert not (out / "woof-rda-run").exists()


def test_a_start_without_the_fit_species_is_fitted_from_a_filled_copy_and_keeps_its_own_variables(tmp_path,
                                                                                                  monkeypatch):
    netCDF4 = pytest.importorskip("netCDF4")
    init = _init(tmp_path / "start" / "init", species=("qv", "qc", "qr"))
    _stand_ins(monkeypatch, tmp_path)
    seen = {}
    card = _card()

    def run(argv, env):
        fit = Path(argv[argv.index("--init-nc") + 1])
        with netCDF4.Dataset(str(fit)) as ds:
            seen["fit"] = (fit.name, {name: float(ds.variables[name][:].max()) for name in ("qi", "qs", "nr")})
        return card(argv, env)

    out = tmp_path / "corrected"
    receipt = bc.correct_start(init, T0, out, {"engine": bc.ENGINE}, run_card=run)
    assert seen["fit"] == ("start-for-fit.nc", {"qi": 0.0, "qs": 0.0, "nr": 0.0})
    assert receipt["species_zero_for_fit"] == ["qi", "qs", "qg", "nc", "ni", "nr"]
    assert receipt["fields_written_back"] == ["theta"]
    with netCDF4.Dataset(str(out / "init.nc")) as ds, netCDF4.Dataset(str(init / "init.nc")) as before:
        assert set(ds.variables) == set(before.variables)
        assert float(ds.variables["theta"][:].max()) == 300.5
        assert float(ds.variables["qv"][:].max()) == float(before.variables["qv"][:].max())


def test_an_observation_at_t0_stops_the_correction_before_the_card(tmp_path, monkeypatch):
    init = _init(tmp_path / "start" / "init")
    _stand_ins(monkeypatch, tmp_path, {"global_raob": [-60.0, 0.0]})
    calls: list = []
    with pytest.raises(bc.ObsTimeRefusal, match="global_raob"):
        bc.correct_start(init, T0, tmp_path / "corrected", {"engine": bc.ENGINE}, run_card=_card(calls=calls))
    assert calls == []
    assert not (tmp_path / "corrected" / "init.nc").exists()


def test_observations_the_driver_put_after_t0_discard_its_analysis(tmp_path, monkeypatch):
    init = _init(tmp_path / "start" / "init")
    _stand_ins(monkeypatch, tmp_path)
    out = tmp_path / "corrected"
    with pytest.raises(bc.ObsTimeRefusal, match="slots after t0"):
        bc.correct_start(init, T0, out, {"engine": bc.ENGINE}, run_card=_card(by_slot={"0": 5, "1": 4}))
    assert not (out / "init.nc").exists()
    assert "slots after t0" in json.loads((out / bc.FAILED_RECEIPT_NAME).read_text())["refused"]


def test_a_start_or_an_analysis_not_at_t0_is_refused(tmp_path, monkeypatch):
    _stand_ins(monkeypatch, tmp_path)
    calls: list = []
    early = _init(tmp_path / "early" / "init", when="2025-02-14_18:00:00")
    with pytest.raises(bc.CorrectionRefused, match="is at 2025-02-14_18:00:00, not t0 2025-02-15_00:00:00"):
        bc.correct_start(early, T0, tmp_path / "out-early", {"engine": bc.ENGINE}, run_card=_card(calls=calls))
    assert calls == []
    init = _init(tmp_path / "start" / "init")
    with pytest.raises(bc.CorrectionRefused, match="the analysis .* is at 2025-02-15_06:00:00"):
        bc.correct_start(init, T0, tmp_path / "out-late", {"engine": bc.ENGINE},
                         run_card=_card(when="2025-02-15_06:00:00"))
    assert not (tmp_path / "out-late" / "init.nc").exists()


def test_a_card_too_small_or_no_woof_rda_is_refused_by_name(tmp_path, monkeypatch):
    init = _init(tmp_path / "start" / "init")
    _stand_ins(monkeypatch, tmp_path)
    monkeypatch.setattr(bc, "card_memory_mib", lambda: [16303])
    with pytest.raises(bc.CorrectionRefused, match="the card cannot hold the run: it needs 28000 MiB"):
        bc.correct_start(init, T0, tmp_path / "out", {"engine": bc.ENGINE}, run_card=_card())
    monkeypatch.undo()
    stand_in = tmp_path / "checkout" / "woof_rda"
    stand_in.mkdir(parents=True)
    (stand_in / "__init__.py").write_text("raise ImportError('a stand-in that cannot be imported')\n")
    with pytest.raises(bc.CorrectionRefused, match="woof_rda is not importable .* a stand-in that cannot be"):
        bc.locate_woof_rda(sys.executable, stand_in.parent)
