# SPDX-License-Identifier: Apache-2.0
"""``woof hex hillclimb edit``: the edit set's schema and checks, the balanced edits on a small sphere, the balance
series' named cell sets, and the door's helpers.  CPU only."""
from __future__ import annotations

import json
import math
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from woof.hex import zoom_roster
from woof.hex.hillclimb import edit as door
from woof.hex.hillclimb import edit_apply, edit_geometry, edit_spec

LEVELS = 12


# ------------------------------------------------------------------------------------------------ a small sphere
def sphere(n=1200):
    """A Voronoi mesh of n points on the unit sphere (Fibonacci points), with MPAS's fields an edit reads."""
    from scipy.spatial import SphericalVoronoi
    i = np.arange(n) + 0.5
    lat = np.arcsin(1 - 2 * i / n)
    lon = (math.pi * (1 + 5 ** 0.5) * i) % (2 * math.pi) - math.pi
    xyz = edit_geometry.unit_vectors(lat, lon)
    sv = SphericalVoronoi(xyz)
    sv.sort_vertices_of_regions()
    pairs = {}
    for c, region in enumerate(sv.regions):
        for a, b in zip(region, region[1:] + region[:1]):
            pairs.setdefault(tuple(sorted((a, b))), []).append(c)
    edges = [(v, cells) for v, cells in pairs.items() if len(cells) == 2]
    coe = np.array([cells for _, cells in edges])
    ends = np.array([v for v, _ in edges])
    dv_unit = np.arccos(np.clip(np.sum(sv.vertices[ends[:, 0]] * sv.vertices[ends[:, 1]], axis=1), -1, 1))
    mid = xyz[coe[:, 0]] + xyz[coe[:, 1]]
    mid /= np.linalg.norm(mid, axis=1, keepdims=True)
    d = xyz[coe[:, 1]] - xyz[coe[:, 0]]
    normals = d - np.sum(d * mid, axis=1, keepdims=True) * mid
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    max_edges = max(len(r) for r in sv.regions)
    coc = np.zeros((n, max_edges), np.int64)
    eoc = np.zeros((n, max_edges), np.int64)
    count = np.zeros(n, np.int64)
    for e, (c0, c1) in enumerate(coe):
        for c, other in ((c0, c1), (c1, c0)):
            coc[c, count[c]] = other + 1
            eoc[c, count[c]] = e + 1
            count[c] += 1
    # Reconstruction coefficients by least squares over each cell's edge normals (the tangent-plane fit).
    recon = np.zeros((n, max_edges, 3))
    for c in range(n):
        es = eoc[c, :count[c]] - 1
        nn = normals[es]
        east, north = edit_geometry.east_north(xyz[c][None])
        basis = np.stack([east[0], north[0]])
        a = nn @ basis.T
        coeffs = np.linalg.pinv(a)            # (2, m)
        recon[c, :count[c]] = (coeffs.T @ basis)
    radius = 6371229.0
    dc = np.arccos(np.clip(np.sum(xyz[coe[:, 0]] * xyz[coe[:, 1]], axis=1), -1, 1)) * radius
    area = np.full(n, 4 * math.pi * radius ** 2 / n)
    return dict(n=n, xyz=xyz, lat=lat, lon=lon, coe=coe + 1, coc=coc, eoc=eoc, count=count, normals=normals,
                recon=recon, edge_lat=np.arcsin(mid[:, 2]), edge_lon=np.arctan2(mid[:, 1], mid[:, 0]), dc=dc,
                dv=dv_unit * radius, area=area, radius=radius)


def columns(n, rng, *, ter=None):
    z0 = np.zeros(n) if ter is None else ter
    top = 20000.0
    eta = np.linspace(0.0, 1.0, LEVELS + 1)
    zgrid = z0[:, None] + (top - z0[:, None]) * eta[None, :]
    zmid = 0.5 * (zgrid[:, 1:] + zgrid[:, :-1])
    # one stencil for all columns (flat-sigma columns share it to the precision these tests read)
    dz = np.diff(np.linspace(0.0, top, LEVELS + 1))
    rdzw = 1.0 / dz
    zm = 0.5 * (np.linspace(0, top, LEVELS + 1)[1:] + np.linspace(0, top, LEVELS + 1)[:-1])
    rdzu = np.empty(LEVELS)
    rdzu[1:] = 1.0 / np.diff(zm)
    rdzu[0] = rdzu[1]
    fzm, fzp = np.empty(LEVELS), np.empty(LEVELS)
    fzm[1:] = 0.5 * dz[1:] * rdzu[1:]
    fzp[1:] = 0.5 * dz[:-1] * rdzu[1:]
    fzm[0] = fzp[0] = 0.5
    zz = np.ones((n, LEVELS))
    theta_base = 300.0 + 0.004 * zm[None, :] + np.zeros((n, 1))
    from woof.hex.init_balance import CP, G, P0, RD
    exner = 1.0 - G / CP / 0.004 * np.log((300.0 + 0.004 * zm) / 300.0)
    rho_base = np.tile(P0 * exner ** (CP / RD) / (RD * exner * (300.0 + 0.004 * zm)), (n, 1))
    theta = theta_base + rng.normal(0.0, 0.2, (n, LEVELS))
    qv = np.clip(0.012 * np.exp(-zm / 1800.0)[None, :] * (1 + 0.05 * rng.normal(size=(n, LEVELS))), 0, None)
    cond = np.zeros((n, LEVELS))
    p_top = float(P0 * exner[-1] ** (CP / RD))
    rho, p, ps = zoom_roster.balanced_columns(theta=theta, qv=qv, condensate=cond, zz=zz, rho_base=rho_base,
                                              theta_base=theta_base, fzm=fzm, fzp=fzp, rdzu=rdzu, rdzw0=rdzw[0],
                                              p_top=np.full(n, p_top))
    return dict(theta=theta, qv=qv, rho=rho, rho_base=rho_base, theta_base=theta_base, zz=zz, surface_pressure=ps,
                zgrid=zgrid, fzm=fzm, fzp=fzp, rdzu=rdzu, rdzw=rdzw, qc=cond)


def write_start(path: Path, mesh, state, rng):
    n, ne = mesh["n"], mesh["coe"].shape[0]
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as d:
        for name, size in (("Time", None), ("nCells", n), ("nEdges", ne), ("maxEdges", mesh["coc"].shape[1]),
                           ("TWO", 2), ("R3", 3), ("nVertLevels", LEVELS), ("nVertLevelsP1", LEVELS + 1),
                           ("nSoilLevels", 4)):
            d.createDimension(name, size)
        d.sphere_radius = mesh["radius"]
        d.config_start_time = "2026-12-16_12:00:00"
        for name, dims, value in (("latCell", ("nCells",), mesh["lat"]), ("lonCell", ("nCells",), mesh["lon"]),
                                  ("latEdge", ("nEdges",), mesh["edge_lat"]), ("lonEdge", ("nEdges",), mesh["edge_lon"]),
                                  ("dcEdge", ("nEdges",), mesh["dc"]), ("dvEdge", ("nEdges",), mesh["dv"]),
                                  ("areaCell", ("nCells",), mesh["area"])):
            d.createVariable(name, "f4", dims)[:] = value
        d.createVariable("cellsOnEdge", "i4", ("nEdges", "TWO"))[:] = mesh["coe"]
        d.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = mesh["coc"]
        d.createVariable("edgesOnCell", "i4", ("nCells", "maxEdges"))[:] = mesh["eoc"]
        d.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = mesh["count"]
        d.createVariable("edgeNormalVectors", "f4", ("nEdges", "R3"))[:] = mesh["normals"]
        d.createVariable("coeffs_reconstruct", "f4", ("nCells", "maxEdges", "R3"))[:] = mesh["recon"]
        d.createVariable("zgrid", "f4", ("nCells", "nVertLevelsP1"))[:] = state["zgrid"]
        d.createVariable("ter", "f4", ("nCells",))[:] = state["zgrid"][:, 0]
        for name in ("fzm", "fzp", "rdzu", "rdzw"):
            d.createVariable(name, "f4", ("nVertLevels",))[:] = state[name]
        d.createVariable("zz", "f4", ("nCells", "nVertLevels"))[:] = state["zz"]
        for name in ("theta", "qv", "rho", "rho_base", "theta_base", "qc"):
            d.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[:] = state[name][None]
        d.createVariable("u", "f4", ("Time", "nEdges", "nVertLevels"))[:] = rng.normal(0, 3, (1, ne, LEVELS))
        for name, value in (("surface_pressure", state["surface_pressure"]), ("t2m", state["theta"][:, 0] - 2),
                            ("q2", state["qv"][:, 0]), ("u10", np.zeros(n)), ("v10", np.zeros(n)),
                            ("sst", np.full(n, 296.0)), ("skintemp", np.full(n, 295.0)),
                            ("tmn", np.full(n, 290.0)), ("xice", np.zeros(n))):
            d.createVariable(name, "f4", ("Time", "nCells"))[:] = np.asarray(value)[None]
        d.createVariable("tslb", "f4", ("Time", "nCells", "nSoilLevels"))[:] = np.full((1, n, 4), 290.0)
        land = (np.degrees(mesh["lon"]) < 0).astype("i4")          # the western hemisphere is land here
        d.createVariable("landmask", "i4", ("nCells",))[:] = land
    return path


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("edit")
    rng = np.random.default_rng(7)
    mesh = sphere()
    state = columns(mesh["n"], rng)
    return tmp, mesh, write_start(tmp / "start.nc", mesh, state, rng)


def variables(path):
    with netCDF4.Dataset(path) as d:
        d.set_auto_maskandscale(False)
        return {name: np.asarray(v[...]) for name, v in d.variables.items()}


def thermal(delta=2.0, balance="balanced", anchor="surface", lat=45.0, lon=30.0):
    return {"kind": "thermal", "region": {"circle": {"lat": lat, "lon": lon, "radius_km": 1500, "taper_km": 1000}},
            "layer": {"bottom_hpa": 850, "top_hpa": 500}, "delta_t_k": delta, "balance": balance, "anchor": anchor}


# ------------------------------------------------------------------------------------------------ the format
def test_the_printed_schema_is_the_file_and_the_example_validates(capsys):
    door.run_edit_command(type("A", (), {"print_schema": True})())
    assert capsys.readouterr().out == edit_spec.SCHEMA_PATH.read_text(encoding="utf-8")
    spec = {"schema": edit_spec.SCHEMA_ID, "base": {"cycle": "2026-12-16T12"},
            "members": [{"name": "warm", "edits": [thermal()]}]}
    full = edit_spec.check_spec(spec)
    assert full["base"]["mesh"] == "global-60km" and full["base"]["suite"] == "gfs_v17"
    assert full["members"][0]["edits"][0]["region"]["circle"]["taper_km"] == 1000


@pytest.mark.parametrize("change, words", [
    (lambda s: s["members"][0]["edits"].__setitem__(0, {
        "kind": "moisture", "region": {"circle": {"lat": 0, "lon": 0, "radius_km": 100}},
        "layer": {"bottom_hpa": 900, "top_hpa": 700}, "scale": 0.5, "delta_rh": 0.1}), "exactly one of"),
    (lambda s: s["members"][0]["edits"][0]["layer"].update(bottom_hpa=400), "must be greater than top_hpa"),
    (lambda s: s.update(restart_at=7), "whole multiple"),
    (lambda s: s["members"].append({"name": "control", "edits": [thermal()]}), "not allowed"),
    (lambda s: s["members"][0]["edits"][0].update(colour="red"), "colour is not a field"),
    (lambda s: (s.update(restart_at=6), s["members"][0]["edits"].append(
        {"kind": "sst", "region": {"circle": {"lat": 0, "lon": 0, "radius_km": 100}}, "delta_k": 1})), "sst edit with restart_at"),
    (lambda s: s["members"][0]["edits"].append({"kind": "physics", "multipliers": {"flow_blocking_cd": 1.5}}),
     "which suite gfs_v17 does not run"),
    (lambda s: s["base"].update(history_every_hours=5), "does not divide"),
])
def test_an_edit_set_is_refused_by_name(change, words):
    spec = {"schema": edit_spec.SCHEMA_ID, "base": {"cycle": "2026-12-16T12", "hours": 24},
            "members": [{"name": "warm", "edits": [thermal()]}]}
    change(spec)
    with pytest.raises(edit_spec.EditRefusal, match=words):
        edit_spec.check_spec(spec)


def test_a_physics_edit_is_a_model_edit_and_reaches_an_mpas_route_suite():
    edit = {"kind": "physics", "multipliers": {"flow_blocking_cd": 1.5}}
    assert "not a start edit" in edit_spec.validate_edit(edit, "start")[0]
    assert edit_spec.validate_edit(edit, "model", suite="hrrrv5") == []
    assert edit_spec.validate_edit(thermal(), "start") == []
    document = edit_apply.physics_params_document(edit)
    from woof.hex.ad.params import BY_NAME, float32_from_bits
    row = document["params"][0]
    assert float32_from_bits(row["p0_bits"]) == pytest.approx(1.5 * BY_NAME["flow_blocking_cd"].default, rel=1e-6)


def test_the_canonical_hash_ignores_key_order():
    a = {"kind": "sst", "delta_k": 1.0, "region": {"circle": {"lat": 1, "lon": 2, "radius_km": 3}}}
    b = {"region": {"circle": {"radius_km": 3, "lon": 2, "lat": 1}}, "delta_k": 1.0, "kind": "sst"}
    assert edit_spec.canonical_sha256(a) == edit_spec.canonical_sha256(b)
    assert edit_spec.canonical_json(a) == '{"delta_k":1.0,"kind":"sst","region":{"circle":{"lat":1,"lon":2,"radius_km":3}}}'


# ------------------------------------------------------------------------------------------------ geometry
def test_a_taper_reaches_exactly_zero_and_a_box_crosses_the_dateline():
    w = edit_geometry.taper(np.array([0.0, 1.0, 1.5, 2.0, 3.0]), 1.0, 1.0)
    assert w[0] == w[1] == 1.0 and 0 < w[2] < 1 and w[3] == 0.0 and w[4] == 0.0
    mesh = sphere(400)
    geom = edit_geometry.Geometry(radius=mesh["radius"], cell_xyz=mesh["xyz"], edge_xyz=None, cells_on_cell=None,
                                  cells_on_edge=None, edges_on_cell=None, edge_normals=None, reconstruct=None,
                                  zgrid=np.zeros((400, 2)), dc_mean_m=1.0)
    weight = geom.region_weight({"box": {"south": -10, "north": 10, "west": 170, "east": -170, "taper_km": 0}})
    lon = np.degrees(mesh["lon"])
    inside = (np.abs(np.degrees(mesh["lat"])) <= 10) & (np.abs(lon) >= 170)
    assert np.array_equal(weight > 0, inside) and inside.any()


def test_gradient_wind_pressure_matches_solid_rotation():
    r = np.linspace(0.0, 500e3, 5001)
    a = 1e-4
    p = edit_apply.gradient_wind_pressure(r, a * r, 1.2, 0.0)
    assert p[-1] == 0.0 and p[0] < 0
    assert p[0] == pytest.approx(-1.2 * a * a * r[-1] ** 2 / 2, rel=1e-6)


# ------------------------------------------------------------------------------------------------ the edits
def test_a_zero_edit_leaves_every_field_as_it_was(world):
    tmp, mesh, start = world
    receipt = edit_apply.apply_edits([thermal(delta=0.0)], start, tmp / "zero.nc")
    before, after = variables(start), variables(tmp / "zero.nc")
    assert receipt["footprint_cells"] == 0
    assert all(np.array_equal(before[k], after[k]) for k in before)


def test_a_warm_layer_keeps_surface_pressure_and_balance_and_turns_the_wind_above_it_anticyclonic(world):
    tmp, mesh, start = world
    receipt = edit_apply.apply_edits([thermal()], start, tmp / "warm.nc")
    assert receipt["hydrostatic"]["within"], receipt["hydrostatic"]
    assert receipt["fields"]["surface_pressure"]["change"]["max_abs"] < 1e-4          # hPa
    change = receipt["fields"]["temperature_K"]["change"]
    assert change["max"] == pytest.approx(2.0, abs=0.01) and change["min"] > -0.01
    state = edit_apply.StartState(tmp / "warm.nc")
    du = state.u - edit_apply.StartState(start).u
    centre = edit_geometry.unit_vectors(math.radians(45.0), math.radians(30.0))
    near = np.flatnonzero((state.geom.distance_m(state.geom.cell_xyz, 45.0, 30.0) > 1000e3)
                          & (state.geom.distance_m(state.geom.cell_xyz, 45.0, 30.0) < 2500e3))
    v = state.geom.reconstruct_cells(near, du)
    tangential = np.einsum("nlk,nk->nl", v, edit_apply._tangential(state.geom.cell_xyz[near], centre, 1.0))
    assert tangential[:, -2].mean() < -0.5          # anticyclonic aloft, over a warm layer with the surface held
    with_top = edit_apply.apply_edits([thermal(anchor="top")], start, tmp / "warm-top.nc")
    assert with_top["fields"]["surface_pressure"]["change"]["min"] < -0.1             # a warm column weighs less


def test_the_hydrostatic_check_can_fail_an_edit_that_skips_the_rebuild(world):
    tmp, mesh, start = world
    receipt = edit_apply.apply_edits([thermal(balance="none")], start, tmp / "raw.nc")
    assert not receipt["hydrostatic"]["within"] and receipt["hydrostatic"]["ratio"] > 10


def test_a_vortex_goes_in_as_a_low_with_cyclonic_wind_and_comes_out_again(world):
    tmp, mesh, start = world
    for lat, sign in ((25.0, 1.0), (-25.0, -1.0)):
        insert = {"kind": "vortex", "action": "insert", "lat": lat, "lon": 30.0, "vmax_ms": 30.0,
                  "radius_km": 600.0, "outer_radius_km": 2500.0, "top_hpa": 200.0}
        receipt = edit_apply.apply_edits([insert], start, tmp / f"vortex{sign:+.0f}.nc")
        row = receipt["edits"][0]
        assert row["surface_pressure_change_hpa"]["min"] < -5.0
        assert row["balance"]["rebuilt_pressure_minus_gradient_wind_max_abs_hpa"] < 0.2 * abs(
            row["balance"]["gradient_wind_pressure_hpa"]["min"])
        state = edit_apply.StartState(tmp / f"vortex{sign:+.0f}.nc")
        centre = edit_geometry.unit_vectors(math.radians(lat), math.radians(30.0))
        mean, radii = edit_apply._azimuthal_mean(state, np.arange(mesh["n"]),
                                                 state.geom.distance_m(state.geom.cell_xyz, lat, 30.0), centre,
                                                 sign, 2500e3)
        assert mean[0].max() > 10.0                        # cyclonic in its own hemisphere
    removed = edit_apply.apply_edits([{"kind": "vortex", "action": "remove", "lat": 26.0, "lon": 31.0,
                                       "outer_radius_km": 2500.0, "top_hpa": 200.0, "search_km": 800.0}],
                                     tmp / "vortex+1.nc", tmp / "removed.nc")
    row = removed["edits"][0]
    assert row["removed"]["centre_found"]["moved_km"] < 900
    assert row["surface_pressure_change_hpa"]["max"] > 3.0


def test_a_shift_moves_a_warm_blob_downstream(world):
    tmp, mesh, start = world
    edit_apply.apply_edits([thermal(delta=3.0, lat=0.0, lon=60.0)], start, tmp / "blob.nc")
    shift = {"kind": "shift", "region": {"circle": {"lat": 0.0, "lon": 60.0, "radius_km": 3500, "taper_km": 3000}},
             "east_km": 1500.0, "north_km": 0.0}
    edit_apply.apply_edits([shift], tmp / "blob.nc", tmp / "shifted.nc")
    base, blob, moved = (edit_apply.StartState(p) for p in (start, tmp / "blob.nc", tmp / "shifted.nc"))
    level = int(np.argmax((blob.temperature() - base.temperature()).max(axis=0)))     # the blob's warmest level
    lon = np.degrees(np.arctan2(base.geom.cell_xyz[:, 1], base.geom.cell_xyz[:, 0]))
    band = np.abs(np.degrees(np.arcsin(base.geom.cell_xyz[:, 2]))) < 8
    def centre_lon(state):
        anomaly = (state.temperature() - base.temperature())[:, level] * band
        weight = np.clip(anomaly, 0, None)
        return float(np.sum(weight * lon) / np.sum(weight))
    assert centre_lon(moved) - centre_lon(blob) == pytest.approx(1500 / 111.2, abs=4.0)


def test_an_sst_patch_moves_open_water_only(world):
    tmp, mesh, start = world
    patch = {"kind": "sst", "region": {"circle": {"lat": 0.0, "lon": 0.0, "radius_km": 3000}}, "delta_k": 2.0}
    receipt = edit_apply.apply_edits([patch], start, tmp / "sst.nc")
    before, after = variables(start), variables(tmp / "sst.nc")
    moved = np.flatnonzero(after["sst"][0] != before["sst"][0])
    assert moved.size and np.all(before["landmask"][moved] == 0)
    assert np.array_equal(before["theta"], after["theta"]) and receipt["fields_changed"] == ["skintemp", "sst",
                                                                                            "tmn", "tslb"]


# ------------------------------------------------------------------------------------------------ balance series
def test_the_balance_series_samples_named_cells_only_when_asked(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from woof.hex import iau_forcing
    xp = NS(zeros=np.zeros, asarray=np.asarray, asnumpy=np.asarray, sum=np.sum, abs=np.abs, float64=np.float64)

    def view(rho):
        state = NS(rho=rho, scalars=np.zeros((1,) + rho.shape))
        return NS(classes=[NS(driver=NS(atmosphere=NS(state=state)), n_owned_cells=rho.shape[1], tables=NS(rate=1))])
    rho0 = np.ones((3, 10))
    rho1 = rho0.copy()
    rho1[:, :5] += 1e-3
    monkeypatch.delenv(iau_forcing.REGIONS_ENV, raising=False)
    plain = iau_forcing.BalanceSeries.build(tmp_path / "plain.jsonl", ("qv",), np.ones(3), xp)
    plain.sample(view(rho0), 0.0, xp)
    row = plain.sample(view(rho1), 360.0, xp)
    assert "regions" not in row
    np.savez(tmp_path / "regions.npz", edited=np.arange(5), quiet=np.arange(5, 10))
    monkeypatch.setenv(iau_forcing.REGIONS_ENV, str(tmp_path / "regions.npz"))
    named = iau_forcing.BalanceSeries.build(tmp_path / "named.jsonl", ("qv",), np.ones(3), xp)
    named.sample(view(rho0), 0.0, xp)
    row = named.sample(view(rho1), 360.0, xp)
    expected = 3e-3 * iau_forcing.GRAVITY / 360.0 * 36.0
    assert row["regions"]["edited"]["mean_abs_dps_dt_hpa_per_h"] == pytest.approx(expected)
    assert row["regions"]["quiet"]["mean_abs_dps_dt_hpa_per_h"] == 0.0
    assert {k: v for k, v in row.items() if k != "regions"} == {k: v for k, v in plain.rows[-1].items()}


def test_the_balance_verdict_names_a_jolt():
    rows = [{"time_seconds": t, "mean_abs_dps_dt_hpa_per_h": 1.0,
             "regions": {"m": {"mean_abs_dps_dt_hpa_per_h": v, "max_abs_dps_dt_hpa_per_h": 2 * v}}}
            for t, v in ((360, 1.0), (1800, 1.0), (3600, 1.0))]
    jolted = [{**r, "regions": {"m": {"mean_abs_dps_dt_hpa_per_h": 4.0, "max_abs_dps_dt_hpa_per_h": 9.0}}}
              for r in rows]
    bound = {"max_excess_hpa_per_h": 1.0, "max_ratio": 2.0}
    calm = door.balance_verdict(door.first_hour(rows, "m", 0.0), door.first_hour(rows, "m", 0.0), bound)
    assert calm["verdict"] == "balanced"
    jolt = door.balance_verdict(door.first_hour(jolted, "m", 0.0), door.first_hour(rows, "m", 0.0), bound)
    assert jolt["verdict"] == "jolt" and "3.000 hPa/h more" in jolt["words"]
    assert door.first_hour(rows[:2], "m", 0.0) is None        # an hour not yet sampled is not read


def test_flags_are_replaced_in_place():
    argv = ["forecast", "--init", "a", "--out=b", "--hours", "6"]
    argv = door._set_flag(door._set_flag(argv, "--init", "x"), "--out", "y")
    assert door._flag(argv, "--init") == "x" and door._flag(argv, "--out") == "y" and argv.count("--hours") == 1


def test_a_direction_is_the_edit_per_unit_and_scales_with_it(world):
    tmp, mesh, start = world
    one = edit_apply.edit_direction(thermal(delta=1.0), start)
    two = edit_apply.edit_direction(thermal(delta=1.0), start, size=0.5)
    assert one["amount"] == "delta_t_k" and np.abs(one["theta"]).max() > 0.5
    # per unit: the same direction at half the size, to first order and to the rebuild's own targets (0.005 K and
    # 0.01 Pa, divided by the size): 2.1 % of the largest theta change on this sphere
    assert np.allclose(one["theta"], two["theta"], atol=0.04 * np.abs(one["theta"]).max())
    assert not np.allclose(one["theta"], 2.0 * two["theta"], atol=0.04 * np.abs(one["theta"]).max())
    with pytest.raises(edit_spec.EditRefusal, match="no differentiable amount"):
        edit_apply.edit_direction({"kind": "sst", "region": {"circle": {"lat": 0, "lon": 0, "radius_km": 9}},
                                   "delta_k": 1.0}, start)


def test_difference_maps_follow_the_renderers_word(tmp_path):
    from woof.hex.hillclimb import edit_products
    with_word, without = tmp_path / "fixed", tmp_path / "old"
    with_word.write_text("#!/bin/sh\necho gpuwm-rw-wrfbatch-difference-v2 difference-composite-fill\n")
    without.write_text("#!/bin/sh\necho gpuwm-rw-wrfbatch-difference-v2\n")
    for path in (with_word, without):
        path.chmod(0o755)
    assert edit_products.map_products(with_word)["mslp"]["product"] == "mslp_10m_winds"
    assert edit_products.map_products(with_word)["z500"]["product"] == "500mb_height_winds"
    assert edit_products.map_products(without)["mslp"]["product"] == "var:mslp"
    assert edit_products.map_products(tmp_path / "absent")["z500"]["product"] == "var:geopotential_height_500hpa"


def test_a_layer_moved_alone_takes_the_geostrophic_wind_of_its_new_pressure(world):
    tmp, mesh, start = world
    edit_apply.apply_edits([thermal(delta=3.0, lat=45.0, lon=60.0)], start, tmp / "blob45.nc")
    shift = {"kind": "shift", "region": {"circle": {"lat": 45.0, "lon": 60.0, "radius_km": 3500, "taper_km": 3000}},
             "east_km": 1500.0, "north_km": 0.0, "layer": {"bottom_hpa": 900, "top_hpa": 400}}
    receipt = edit_apply.apply_edits([shift], tmp / "blob45.nc", tmp / "layer-shift.nc")
    row = receipt["edits"][0]
    assert row["wind"].startswith("the geostrophic wind")
    assert row["balance"]["geostrophic_wind"]["edges"] > 0
    assert receipt["fields"]["surface_pressure"]["change"]["max_abs"] < 1e-3          # the column below is kept


def test_an_sst_patch_names_its_cells_for_the_gfs_v17_start(world, tmp_path):
    from woof.hex import gfs_v17_start
    tmp, mesh, start = world
    patch = {"kind": "sst", "region": {"circle": {"lat": 0.0, "lon": 0.0, "radius_km": 3000}}, "delta_k": 2.0}
    receipt = edit_apply.apply_edits([patch], start, tmp / "sst-env.nc")
    sea = receipt["forecast_env"][gfs_v17_start.SEA_PATCH_ENV]
    delta = np.load(sea)
    assert delta.max() == 2.0 and np.all(delta[variables(start)["landmask"] == 1] == 0.0)
    # the start's own sea fields take it on open water only
    companion = tmp_path / "start.gfs_v17.nc"
    with netCDF4.Dataset(companion, "w") as d:
        d.createDimension("nCells", delta.size)
        for name in ("gfs_tsfco", "gfs_tref", "gfs_tsfc"):
            d.createVariable(name, "f8", ("nCells",))[:] = 290.0
        land = np.zeros(delta.size)
        land[: delta.size // 2] = 1.0
        d.createVariable("gfs_slmsk", "f8", ("nCells",))[:] = land
    moved = gfs_v17_start.apply_sea_patch(companion, sea)
    with netCDF4.Dataset(companion) as d:
        tsfco = np.asarray(d["gfs_tsfco"][:])
    assert moved["fields"]["gfs_tsfco"]["max_abs_K"] == 2.0
    assert np.all(tsfco[land == 1] == 290.0) and tsfco.max() == 292.0
    assert gfs_v17_start.apply_sea_patch(companion, None) is None


def test_a_shift_that_folds_its_taper_is_refused_by_name():
    fold = {"kind": "shift", "region": {"circle": {"lat": 39.2, "lon": -103.6, "radius_km": 600, "taper_km": 300}},
            "east_km": 300, "north_km": 0}
    words = edit_spec.validate_edit(fold, "start")
    assert any("folds the field over itself" in w and "above 471" in w for w in words)
    gentle = {**fold, "region": {"circle": {**fold["region"]["circle"], "taper_km": 950}}}
    assert edit_spec.validate_edit(gentle, "start") == []
    assert edit_spec.shift_area_ratio(gentle) == pytest.approx(1 - math.pi * 300 / 1900)


@pytest.mark.parametrize("make", ["warm-layer", "layer-shift", "column-shift", "vortex"])
def test_a_balanced_wind_keeps_the_columns_mass_divergence(world, make):
    tmp, mesh, start = world
    edit = {"warm-layer": thermal(delta=3.0, lat=45.0, lon=60.0),
            "layer-shift": {"kind": "shift", "region": {"circle": {"lat": 45.0, "lon": 60.0, "radius_km": 2000,
                                                                   "taper_km": 3000}},
                            "east_km": 1000.0, "north_km": 0.0, "layer": {"bottom_hpa": 900, "top_hpa": 400}},
            "column-shift": {"kind": "shift", "region": {"circle": {"lat": 45.0, "lon": 60.0, "radius_km": 2000,
                                                                    "taper_km": 3000}},
                             "east_km": 1000.0, "north_km": 0.0},
            "vortex": {"kind": "vortex", "action": "insert", "lat": 30.0, "lon": 60.0, "vmax_ms": 30.0,
                       "radius_km": 600.0, "outer_radius_km": 2500.0, "top_hpa": 200.0}}[make]
    receipt = edit_apply.apply_edits([edit], start, tmp / f"held-{make}.nc")
    held = receipt["edits"][0]["column_mass"]
    jolt = held["first_step_dps_dt_beyond_target_hpa_per_h"]
    # what the wind change and the new density would have started: removed to round-off, by the wind alone
    assert held["held"] and jolt["before"]["max_abs"] > 0.1
    assert jolt["after"]["max_abs"] < 1e-6 * max(1.0, jolt["before"]["max_abs"])
    assert held["correction_ms"]["max_abs"] > 0.0
    assert receipt["fields"]["surface_pressure"]["change"]["max_abs"] == pytest.approx(
        edit_apply.apply_edits([{**edit}], start, tmp / f"again-{make}.nc")["fields"]["surface_pressure"]["change"]["max_abs"])


def test_a_hydrostatic_or_raw_edit_keeps_its_wind_as_asked(world):
    tmp, mesh, start = world
    for balance in ("hydrostatic", "none"):
        receipt = edit_apply.apply_edits([thermal(delta=2.0, balance=balance)], start, tmp / f"{balance}.nc")
        assert "column_mass" not in receipt["edits"][0]
        assert np.array_equal(variables(start)["u"], variables(tmp / f"{balance}.nc")["u"])


def test_a_member_out_of_hydrostatic_balance_is_named_whatever_its_surface_tendency():
    row = {"edit_summary": {"hydrostatic": {"ratio": 11760.46, "limit_ratio": 1.1, "within": False}}}
    words = door._hydrostatic_words(row)
    assert words.startswith("the edited columns' hydrostatic residual is 1.176e+04 times the start's (limit 1.1)")
    assert door._hydrostatic_words({"edit_summary": {"hydrostatic": {"ratio": 1.0, "limit_ratio": 1.1,
                                                                    "within": True}}}) is None
    assert door._hydrostatic_words({"edit_summary": {"hydrostatic": {"columns": 0}}}) is None


def test_member_forecasts_keep_no_store(tmp_path):
    from types import SimpleNamespace as NS
    run = NS(base={"forecast_argv": ["forecast", "--mesh", "m", "--init", "i", "--out", "o", "--scratch", "s",
                                     "--no-products"]},
             out=tmp_path, _member_dir=lambda name: tmp_path / name)
    argv = door.EditSetRun._argv(run, "warm", None, [])
    assert argv.count("--no-store") == 1 and argv[-1] == "--balance-series"
    run.base["forecast_argv"].append("--store")
    assert "--no-store" not in door.EditSetRun._argv(run, "warm", None, [])
