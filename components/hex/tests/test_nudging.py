"""``--nudge`` (woof.hex.nudging): a region held to its driving model above the boundary layer.

THE BREAKAGE THIS PREVENTS (0.7.13): hex had no nudging, so a region of several days ran free inside its boundaries."""
import argparse
import json
import math
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import nudging

RADIUS = 6371229.0


def patch(spacing_m=12_000.0, half=1_500_000.0):
    """Points of a square patch round 40N 95W, their east and north vectors, and x, y in metres."""
    line = np.arange(-half, half, spacing_m)
    x, y = (v.ravel() for v in np.meshgrid(line, line))
    lat0, lon0 = np.radians(40.0), np.radians(-95.0)
    lat = lat0 + y / RADIUS
    lon = lon0 + x / (RADIUS * np.cos(lat))
    unit = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)
    east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], axis=1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=1)
    return unit, east, north, x, y


def test_the_filter_keeps_long_waves_and_drops_storms():
    unit, _, _, x, y = patch()
    large = nudging.LargeScales(unit, np.ones(len(x)), wavelength_m=1_000_000.0, radius_m=RADIUS)
    middle = (abs(x) < 700_000) & (abs(y) < 700_000)
    waves = np.stack([np.ones(len(x)), *(np.sin(2 * math.pi * x / (km * 1000.0)) for km in (4000, 1000, 100))])
    out = large.on_host(waves)
    np.testing.assert_allclose(out[0], 1.0, atol=1e-12)
    response = [float((out[i, middle] @ waves[i, middle]) / (waves[i, middle] @ waves[i, middle])) for i in (1, 2, 3)]
    assert response[0] == pytest.approx(math.exp(-math.log(2) / 16), abs=0.02)
    assert response[1] == pytest.approx(0.5, abs=0.04)
    assert abs(response[2]) < 0.01


def test_a_uniform_wind_passes_through_the_edge_filter():
    unit, east, north, x, _ = patch(24_000.0)
    turn = np.random.default_rng(3).uniform(0, 2 * np.pi, len(x))
    normals = np.cos(turn)[:, None] * east + np.sin(turn)[:, None] * north
    large = nudging.LargeScales(unit, np.ones(len(x)), wavelength_m=1_500_000.0, radius_m=RADIUS, normals=normals)
    axis = np.array([0.3, -0.2, 0.93]) * 2.0e-6             # a solid turning of the air: the smoothest wind on a sphere
    wind = np.cross(axis, unit * RADIUS)
    values = np.einsum("ij,ij->i", wind, normals)[None]
    out = large.on_host(values)
    assert np.abs(wind).max() > 5.0
    assert np.sqrt(np.mean((out - values) ** 2)) < 0.03 * np.sqrt(np.mean(values ** 2))


def test_two_ranks_give_the_result_of_one():
    """Each average is the whole mesh's, so the split leaves no seam; a halo point is counted by its owner alone."""
    unit, east, north, x, _ = patch(40_000.0)
    turn = np.random.default_rng(3).uniform(0, 2 * np.pi, len(x))
    normals = np.cos(turn)[:, None] * east + np.sin(turn)[:, None] * north
    values = np.random.default_rng(4).normal(size=(2, len(x))) + np.sin(x / 5.0e5)
    owned = [x < 100_000.0, x >= 100_000.0]
    parts = [np.flatnonzero(x < 200_000.0), np.flatnonzero(x >= 0.0)]
    gate, given, results = threading.Barrier(2, timeout=60), {}, {}

    def run(rank):
        def add(value):
            given[rank] = np.asarray(value, np.float64)
            gate.wait()
            total = given[0] + given[1]
            gate.wait()
            return total
        mine = parts[rank]
        large = nudging.LargeScales(unit[mine], owned[rank][mine].astype(float), wavelength_m=1_000_000.0, radius_m=RADIUS,
                                    normals=normals[mine], reduce=add)
        results[rank] = large.on_host(values[:, mine])

    threads = [threading.Thread(target=run, args=(rank,)) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    whole = nudging.LargeScales(unit, np.ones(len(x)), wavelength_m=1_000_000.0, radius_m=RADIUS, normals=normals)
    whole = whole.on_host(values)
    for rank, mine in enumerate(parts):
        np.testing.assert_allclose(results[rank], whole[:, mine], atol=1e-10)


def options(argv):
    parser = argparse.ArgumentParser()
    nudging.add_options(parser)
    return parser.parse_args(argv)


@pytest.fixture
def boundary(tmp_path):
    (tmp_path / "lbc.2026-07-28_12.00.00.nc").write_bytes(b"")
    return tmp_path


def test_the_option_is_off_and_changes_nothing_by_default(boundary):
    env = {}
    assert nudging.bind(options([]), lbc_dir=boundary, environ=env) is None and env == {}
    assert nudging.from_environment({}) is None


def test_a_region_is_held_to_its_own_boundary_files(boundary):
    env = {}
    config = nudging.bind(options(["--nudge", "spectral"]), lbc_dir=boundary, environ=env)
    assert config.directory == str(boundary) and (config.scale_km, config.tau_s, config.moisture) == (1000.0, 5000.0, False)
    assert nudging.from_environment(env) == config and json.loads(env[nudging.ENV])["mode"] == "spectral"
    short = nudging.bind(options(["--nudge", "grid", "--nudge-seconds", "1600"]), lbc_dir=boundary,
                         environ={})
    assert short.refresh_s == 200.0


@pytest.mark.parametrize("argv,refusal,words", [
    (["--nudge-scale-km", "500"], None, "without --nudge"),
    (["--nudge", "spectral"], "one time step", "--nudge spectral: one time step"),
    (["--nudge", "grid", "--nudge-seconds", "-5"], None, "positive"),
])
def test_what_cannot_run_is_said(boundary, argv, refusal, words):
    with pytest.raises(nudging.NudgeRefusal, match=words):
        nudging.bind(options(argv), lbc_dir=boundary, refusal=refusal, environ={})


def test_a_globe_without_files_is_told_what_to_name():
    with pytest.raises(nudging.NudgeRefusal, match="--nudge-dir"):
        nudging.bind(options(["--nudge", "grid"]), lbc_dir=None, environ={})


def test_the_forecast_and_the_region_take_the_option():
    from woof.hex import cli
    from woof.hex.option_spellings import leaf, own_words

    parser = cli.build_parser()
    argv = ["regional", "--point", "41.6,-93.6", "--cycle", "2026-07-28T12", "--work-dir", "run", "--nudge", "spectral",
            "--nudge-scale-km", "800"]
    args = parser.parse_args(own_words(leaf(parser, argv), argv))
    joined = " ".join(args.forecast_arg)
    assert "--nudge" in joined and "spectral" in joined and "800" in joined


class Kernels:
    """The five element kernels with numpy, by the names the module gives them."""

    ndarray = np.ndarray
    float32, int32 = np.float32, np.int32

    def __getattr__(self, name):
        return getattr(np, name)

    asnumpy = staticmethod(np.asarray)

    @staticmethod
    def ElementwiseKernel(_in, _out, _body, name):
        def mix(before, after, w, y):
            y[...] = before + w * (after - before)

        def theta(theta_m, qv, r, y):
            y -= theta_m / (1 + r * qv)

        def less(x, y):
            y -= x

        def force_theta(rho, qv, r, weight, d, y):
            y += rho * weight * (1 + r * qv) * d

        def force(rho, weight, d, y):
            y += rho * weight * d

        def vapour(rho, theta_m, qv, r, weight, d, q, y):
            q += rho * weight * d
            y += rho * weight * d * r * theta_m / (1 + r * qv)

        return {"hex_nudge_mix": mix, "hex_nudge_theta": theta, "hex_nudge_less": less,
                "hex_nudge_force_theta": force_theta, "hex_nudge_force": force, "hex_nudge_force_vapour": vapour}[name]


def test_the_state_goes_to_the_target_between_two_files(monkeypatch, tmp_path):
    """Whole-difference nudging of four cells and three edges: half way between two files the target is their mean, the
    lowest level and the boundary zone are left alone, and after the last file nothing is added."""
    levels, cells, edges = 3, 4, 3
    config = nudging.NudgeConfig("grid", str(tmp_path), tau_s=1000.0, from_m=500.0, ramp_m=500.0, refresh_s=60.0, moisture=True)
    zgrid = np.repeat(np.array([0.0, 100.0, 2000.0, 4000.0])[:, None], cells, axis=1)
    mesh = SimpleNamespace(n_cells=cells, n_edges=edges, attrs={}, arrays={
        "cellsOnEdge": np.array([[0, 1], [1, 2], [2, 3]]), "bdyMaskCell": np.array([0, 0, 0, 7])})
    times = [datetime(2026, 7, 28, 12), datetime(2026, 7, 28, 13)]
    files = [SimpleNamespace(n_cells=cells, n_edges=edges, fields={
        "lbc_theta": np.full((cells, levels), t, np.float32), "lbc_u": np.full((edges, levels), u, np.float32),
        "lbc_qv": np.full((cells, levels), q, np.float32)}) for t, u, q in ((300.0, 0.0, 0.01), (304.0, 20.0, 0.01))]
    from woof.hex import lbc
    for when in times:
        (tmp_path / f"lbc.{when:%Y-%m-%d_%H.%M.%S}.nc").write_bytes(b"")
    monkeypatch.setattr(lbc, "read_lbc_valid_time",
                        lambda path: datetime.strptime(Path(path).name[4:-3], "%Y-%m-%d_%H.%M.%S"))
    monkeypatch.setattr(lbc, "read_lbc_file_shared", lambda path: files[1 if ".13." in "." + Path(path).name[15:] or
                                                                        "_13" in Path(path).name else 0])
    tool = nudging.Nudging(config, mesh=mesh, vertical=SimpleNamespace(zgrid=zgrid), start=times[0], names=("qv", "qc"),
                           cp=Kernels())
    qv = np.full((2, levels, cells), 0.01, np.float32)
    theta_m = np.full((levels, cells), 300.0 * (1 + nudging.RVORD * 0.01), np.float32)
    held = SimpleNamespace(rho_theta=np.zeros((levels, cells), np.float32), rho_u=np.zeros((levels, edges), np.float32),
                           scalars=np.zeros((2, levels, cells), np.float32))
    given = dict(density=np.ones((levels, cells), np.float32), theta_m=theta_m, scalars=qv,
                 rho_edge=np.ones((levels, edges), np.float32), normal_velocity=np.full((levels, edges), 4.0, np.float32))
    tool.apply(held, time_seconds=1800.0, **given)
    assert held.rho_theta[2, :3] == pytest.approx(2.0 * (1 + nudging.RVORD * 0.01) / 1000.0, rel=1e-3)
    assert held.rho_u[2, :2] == pytest.approx(6.0 / 1000.0, rel=1e-4)
    assert not held.rho_theta[0].any() and not held.rho_theta[:, 3].any() and not held.rho_u[:, 2].any()
    assert np.abs(held.scalars).max() < 1e-9
    before = held.rho_theta.copy()
    tool.apply(held, time_seconds=3600.0, **given)
    assert (held.rho_theta == before).all() and tool.record["ended"] == "2026-07-28 13:00:00"
    assert (tool.record["steps"], tool.record["refreshes"]) == (1, 1)


def test_the_card_text_compiles():
    """The compiler alone; it needs no card."""
    nvrtc = pytest.importorskip("cupy_backends.cuda.libs.nvrtc")
    program = nvrtc.createProgram(nudging._SOURCE, "nudge.cu", [], [])
    try:
        nvrtc.compileProgram(program, ["-arch=compute_80"])
        assert len(nvrtc.getPTX(program)) > 1000
    finally:
        nvrtc.destroyProgram(program)


@pytest.mark.gpu
def test_the_card_filter_is_the_host_filter():
    import cupy as cp

    unit, east, north, x, y = patch(24_000.0)
    turn = np.random.default_rng(3).uniform(0, 2 * np.pi, len(x))
    normals = np.cos(turn)[:, None] * east + np.sin(turn)[:, None] * north
    values = np.random.default_rng(4).normal(size=(5, len(x))).astype(np.float32)
    values += np.sin(2 * math.pi * x / 3.0e6).astype(np.float32)
    for vectors in (None, normals):
        large = nudging.LargeScales(unit, np.ones(len(x)), wavelength_m=1_000_000.0, radius_m=RADIUS, normals=vectors, cp=cp)
        device = cp.asarray(values)
        large(device)
        np.testing.assert_allclose(cp.asnumpy(device), large.on_host(values), atol=2e-5)


@pytest.mark.gpu
def test_the_card_kernels_are_the_formula(monkeypatch, tmp_path):
    import cupy as cp

    kernels = {name: cp.ElementwiseKernel(*text) for name, text in nudging.KERNELS.items()}
    plain = {name: Kernels.ElementwiseKernel(*text) for name, text in nudging.KERNELS.items()}
    draw = np.random.default_rng(5)
    for name, (reads, writes, _, _) in nudging.KERNELS.items():
        given = [draw.uniform(0.5, 2.0, (3, 4)).astype(np.float32) for _ in range(reads.count(",") + 1)]
        host = [draw.uniform(0.5, 2.0, (3, 4)).astype(np.float32) for _ in range(writes.count(",") + 1)]
        card = [cp.asarray(value) for value in host]
        kernels[name](*[cp.asarray(value) for value in given], *card)
        plain[name](*given, *host)
        for one, other in zip(card, host):
            np.testing.assert_allclose(cp.asnumpy(one), other, rtol=1e-5, err_msg=name)


def _global_plan(tmp_path, monkeypatch, *extra):
    from woof.hex import global_door
    from woof.hex.cli import build_parser

    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    return global_door.plan(build_parser().parse_args(
        ["global", "--row", "global-120km", "--cycle", "2026-10-11T12", "--hours", "30", "--work-dir", str(tmp_path / "run"),
         "--cache-dir", str(tmp_path / "cache"), "--stage", "plan", *extra]))


def test_a_globe_plans_the_files_it_is_held_to(tmp_path, monkeypatch):
    """A globe has no boundary files: --nudge makes the source's hours on its mesh, and the forecast reads that folder."""
    assert "nudge" not in _global_plan(tmp_path, monkeypatch)
    value = _global_plan(tmp_path, monkeypatch, "--forecast-arg=--nudge=spectral")
    folder = str((tmp_path / "run" / "nudge").absolute())
    assert value["nudge"] == {"dir": folder, "source": "gfs", "cycle": "2026-10-11T12", "lead_hours": 0, "every_hours": 6,
                              "hours": 30}
    forecast = value["commands"]["forecast"]
    assert forecast[forecast.index("--nudge-dir") + 1] == folder
    own = _global_plan(tmp_path, monkeypatch, "--forecast-arg=--nudge=grid", f"--forecast-arg=--nudge-dir={tmp_path}")
    assert "nudge" not in own and "--nudge-dir" not in own["commands"]["forecast"]
    from woof.hex.global_door import GlobalDoorError
    with pytest.raises(GlobalDoorError, match="an ensemble's members"):
        _global_plan(tmp_path, monkeypatch, "--forecast-arg=--nudge=spectral", "--members", "0-3", "--source", "gefs")


def test_a_run_past_its_source_is_held_until_the_source_ends(tmp_path, monkeypatch):
    value = _global_plan(tmp_path, monkeypatch, "--forecast-arg=--nudge=spectral", "--lead-hours", "372")
    assert value["nudge"]["lead_hours"] + value["nudge"]["hours"] == 384 < 372 + 30


def test_the_globe_files_are_made_once(tmp_path, monkeypatch):
    from woof.hex import nudge_targets, regional_door

    value = _global_plan(tmp_path, monkeypatch, "--forecast-arg=--nudge=spectral", "--hours", "12")
    init = Path(value["paths"]["init"])
    init.parent.mkdir(parents=True)
    init.write_bytes(b"start")
    calls = []

    def decode(args, region, status):
        calls.append(("decode", region["lead_hours"], region["hours"], region["boundary_interval_hours"]))
        (Path(region["paths"]["met"]) / "MET:2026-10-11_12").write_bytes(b"x")

    def lbc(argv, status):
        calls.append(("lbc", argv[argv.index("--start-time") + 1], argv[argv.index("--stop-time") + 1]))
        for hour in ("11_12", "11_18", "12_00"):
            (Path(argv[argv.index("--out-dir") + 1]) / f"lbc.2026-10-{hour}.00.00.nc").write_bytes(b"y")
        return 0

    monkeypatch.setattr(regional_door, "_stage_intermediate_from_table", decode)
    monkeypatch.setattr(regional_door, "_cli", lbc)
    status = SimpleNamespace(note=lambda line: None)
    assert nudge_targets.make(value, status) == {"dir": value["nudge"]["dir"], "files": 3, "every_hours": 6}
    assert calls == [("decode", 0, 12, 6), ("lbc", "2026-10-11_12:00:00", "2026-10-12_00:00:00")]
    assert not (Path(value["nudge"]["dir"]) / "met").exists()
    assert nudge_targets.make(value, status)["reused"] and len(calls) == 2
    init.write_bytes(b"another start")
    nudge_targets.make(value, status)
    assert len(calls) == 4
