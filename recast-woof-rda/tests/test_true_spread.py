"""The control's true spread (true_spread.py): N from the kernels, recipe checks. No card needed."""
import numpy as np
import pytest

from woof_rda.engines.fourdvar.true_spread import (
    bilinear_variance, by_height, depth_matrix, hexagonal_diagonal, true_spread_settings, vertical_step,
)

PART = {"distance_km": 50, "depth_m": 1000, "u": 1.5, "v": 1.5, "th": [[0, 1.0], [2000, 0.6]], "qv": 0.0008}


def test_the_diagonal_of_the_averages_is_that_of_the_matrix_itself():
    """Three scales on a 9 x 9 x 7 torus of hexagons, as dense matrices: the pair formula gives diag(S S^T)."""
    n, nz, a, b = 9, 7, 0.45, 0.25
    H = np.zeros((n * n, n * n))
    for i in range(n):
        for j in range(n):
            H[i * n + j, i * n + j] = 1 - a
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)):
                H[i * n + j, (i + di) % n * n + (j + dj) % n] += a / 6
    V = vertical_step(nz, b)
    P = np.linalg.matrix_power
    scales = ((0.35, 1, 1), (0.35, 2, 2), (0.30, 3, 3))
    S = sum(w * np.kron(P(H, kh), P(V, 2 * kv)) for w, kh, kv in scales)
    full = (S ** 2).sum(axis=1).reshape(n * n, nz)
    pair = sum(wa * wb * hexagonal_diagonal(ha + hb, a) * np.diag(P(V, 2 * va + 2 * vb)) for wa, ha, va in scales for wb, hb, vb in scales)
    assert np.allclose(full, pair[None, :], rtol=1e-3)          # 6 steps wrap once round 9 cells: under 1e-3
    assert np.allclose(np.diag(S @ S.T).reshape(n * n, nz) / full, 1.0)


def test_the_released_scales_kept_a_tenth_of_the_named_spread():
    V, P = vertical_step(59, 0.25), np.linalg.matrix_power
    scales = ((0.35, 3, 1), (0.35, 10, 2), (0.30, 36, 3))
    var = sum(wa * wb * hexagonal_diagonal(ha + hb, 0.45) * np.diag(P(V, 2 * va + 2 * vb)) for wa, ha, va in scales for wb, hb, vb in scales)
    assert np.sqrt(var[0]) == pytest.approx(0.123, abs=0.002) and np.sqrt(var[20]) == pytest.approx(0.091, abs=0.002)


def test_a_coarse_part_read_between_its_points():
    rng = np.random.default_rng(1)
    d = np.arange(12.0)
    G = np.exp(-0.5 * (d[:, None] - d[None, :]) ** 2 / 2.0 ** 2)
    i0, w = np.array([0, 4, 10]), np.array([0.0, 0.37, 1.0])
    read = np.zeros((3, 12))
    read[np.arange(3), i0], read[np.arange(3), i0 + 1] = 1 - w, w
    assert np.allclose(bilinear_variance(G, i0, w), ((read @ G) ** 2).sum(axis=1))
    x = read @ G @ rng.standard_normal((12, 200000))
    assert np.allclose(x.var(axis=1), bilinear_variance(G, i0, w), rtol=0.02)


def test_a_part_reaches_through_the_mixed_layer():
    z = np.concatenate([[8.0, 30, 65, 115, 180, 260, 360, 480, 620, 780], 960 + 220.0 * np.arange(20)])
    G = depth_matrix(z, [[0, 1000], [1500, 1000], [2000, 500]])
    C = G @ G.T
    r = C / np.sqrt(np.diag(C)[:, None] * np.diag(C)[None, :])
    assert np.allclose(G, G.T) and r[0, 7] == pytest.approx(np.exp(-0.5 * 0.472 ** 2), abs=1e-6) and r[0, 10] == pytest.approx(np.exp(-0.5 * 0.952 ** 2), abs=1e-6)
    d = 220.0 / 500.0
    assert r[20, 24] == pytest.approx(np.exp(-0.5 * (4 * d) ** 2), abs=1e-3)      # above the layer the depth is 500 m
    assert np.allclose(np.diag(C), 1.0, atol=1e-6)


def test_spread_by_height():
    assert np.allclose(by_height([[0, 1.0], [2000, 0.6]], np.array([0.0, 1000, 5000])), [1.0, 0.8, 0.6])
    assert np.allclose(by_height(0.5, np.array([0.0, 1000])), 0.5)


def test_the_recipe_block():
    assert true_spread_settings({}) is None
    assert true_spread_settings({"true_spread": {"parts": [PART]}}) == [PART]
    own = {**PART, "depth_m": {"u": 450, "v": 450, "th": 550, "qv": [[0, 900], [1500, 1000]]}}
    assert true_spread_settings({"true_spread": {"parts": [own]}}) == [own]
    for bad in (True, {}, {"parts": []}, {"parts": [PART], "x": 1}, {"parts": [{**PART, "w": 1}]}, {"parts": [{k: v for k, v in PART.items() if k != "qv"}]},
                {"parts": [{**PART, "depth_m": 0}]}, {"parts": [{**PART, "depth_m": [[0, 500], [1000, 0]]}]}, {"parts": [{**PART, "depth_m": {"u": 450, "th": 550, "qv": 900}}]}, {"parts": [{**PART, "depth_m": {"u": 450, "v": 450, "th": 0, "qv": 900}}]},
                {"parts": [{**PART, "distance_km": True}]}, {"parts": [{**PART, "th": "1"}]},
                {"parts": [{**PART, "th": [[0, 1.0], [0, 2.0]]}]}, {"parts": [{**PART, "qv": -0.001}]}):
        with pytest.raises(ValueError):
            true_spread_settings({"true_spread": bad})


def test_a_recipe_with_a_wrong_block_is_refused_and_the_shipped_ones_have_none():
    yaml = pytest.importorskip("yaml")
    from woof_rda.config import CONFIGS_DIR, validate_fourdvar_config
    from woof_rda.errors import RefusedInputError

    for name in ("4dvar_hrrr_2026-12-07.yaml", "4dvar_rrfs_2026-12-07.yaml"):
        cfg = yaml.safe_load((CONFIGS_DIR / name).read_text(encoding="utf-8"))
        assert "true_spread" not in cfg["stage1_synoptic"] and "true_spread" not in cfg["stage2_storm"]
        assert float(cfg["stage1_synoptic"]["weights"]["w_dense_sfc"]) == 0.0      # stations in stage 1 are asked for by name
        cfg["stage2_storm"]["true_spread"] = {"parts": [PART]}
        validate_fourdvar_config(cfg)
        cfg["stage2_storm"]["true_spread"] = {"parts": [{**PART, "depth_m": -1}]}
        with pytest.raises(RefusedInputError, match="stage2_storm"):
            validate_fourdvar_config(cfg)


# ---- the map and its adjoint, with NumPy in CuPy's place ----

@pytest.fixture
def numpy_for_cupy(monkeypatch):
    import sys
    import types

    shim = types.ModuleType("cupy")
    shim.__getattr__ = lambda name: np.asarray if name == "asnumpy" else getattr(np, name)
    monkeypatch.setitem(sys.modules, "cupy", shim)


class Averages:
    """MultiScaleMpasB on a small uneven mesh: H is symmetric, and its diagonal differs from cell to cell."""

    alpha_h, beta_v = 0.45, 0.25

    def __init__(self, scales, H, nz):
        self.scales, self.H, self.nz = scales, H, nz
        self.geom = type("Geom", (), {"nCells": H.shape[0], "nVert": nz})()

    def like(self, scales):
        return Averages(scales, self.H, self.nz)

    def apply_sqrt(self, x):
        V, P = vertical_step(self.nz, self.beta_v), np.linalg.matrix_power
        return sum(w * P(self.H, kh) @ x @ P(V, 2 * kv).T for w, kh, kv in self.scales)


class Coarse:
    """SynopticCoarseB on a grid of 9 x 8 points, read at 30 places."""

    def __init__(self, dx_km, corr_km, nz):
        rng = np.random.default_rng(5)
        gauss = lambda n, r: np.exp(-0.5 * (np.arange(n)[:, None] - np.arange(n)[None, :]) ** 2 / r ** 2)
        self.Gy, self.Gx, self.nz = gauss(9, corr_km / dx_km / 2), gauss(8, corr_km / dx_km / 2), nz
        self.iy0_d, self.ix0_d = rng.integers(0, 8, 30), rng.integers(0, 7, 30)
        self.wy1_d, self.wx1_d = rng.random(30), rng.random(30)
        self.coarse_size = 72 * nz

    def matrix(self):
        read = lambda i, w, n: np.eye(n)[i] * (1 - w)[:, None] + np.eye(n)[i + 1] * w[:, None]
        y, x = read(self.iy0_d, self.wy1_d, 9) @ self.Gy, read(self.ix0_d, self.wx1_d, 8) @ self.Gx
        return np.einsum("ca,cb,kl->ckabl", y, x, self.Gz)

    def fwd(self, v):
        return np.einsum("ckabl,abl->ck", self.matrix(), v.reshape(9, 8, self.nz))

    def adj(self, x):
        return np.einsum("ckabl,ck->abl", self.matrix(), x)


def test_the_storm_part_and_its_adjoint_belong_together(numpy_for_cupy):
    """<fwd(a), b> = <a, adj(b)> with two different vectors, and the map (not its adjoint) has the spread one."""
    from woof_rda.engines.fourdvar.true_spread import ScaledAverages, gain_of_averages

    rng = np.random.default_rng(2)
    nz, link = 11, np.triu(rng.random((40, 40)) < 0.07, 1).astype(float)
    link += link.T
    L = np.diag(link.sum(1)) - link
    B = ScaledAverages(Averages(((0.35, 1, 1), (0.35, 3, 2), (0.30, 6, 3)), np.eye(40) - 0.45 / np.linalg.eigvalsh(L).max() * L, nz))
    a, b = rng.standard_normal((40, nz)), rng.standard_normal((40, nz))
    left, right = np.sum(B.apply_sqrt(a) * b), np.sum(a * B.apply_sqrt_t(b))
    size = np.linalg.norm(B.apply_sqrt(a)) * np.linalg.norm(b)
    assert B.N.std() > 0.02 * B.N.mean()                       # N differs from place to place, so the order shows
    assert abs(left - right) < 1e-6 * size
    assert abs(np.sum(B.apply_sqrt_t(a) * b) - np.sum(a * B.apply_sqrt_t(b))) > 1e-3 * size
    B.N = gain_of_averages(B.B, draws=3000)
    unit = np.eye(40 * nz).reshape(40 * nz, 40, nz)
    spread = lambda f: np.sqrt(sum(f(e) ** 2 for e in unit))
    assert abs(spread(B.apply_sqrt) - 1).max() < 0.03 < 0.06 < abs(spread(B.apply_sqrt_t) - 1).max()


def test_the_larger_parts_and_their_adjoint_belong_together(numpy_for_cupy):
    from woof_rda.engines.fourdvar.true_spread import LargeParts

    z = np.linspace(10.0, 9000.0, 7)
    P = LargeParts(lambda dx, corr: Coarse(dx, corr, z.size), [PART, {**PART, "distance_km": 240, "depth_m": [[0, 1000], [3000, 600]]}], z)
    rng = np.random.default_rng(3)
    for j, key in enumerate(("u", "v", "th", "qv")):
        a, b = rng.standard_normal(P.coarse_size), rng.standard_normal((30, z.size))
        left, right = np.sum(P.fwd(a, j) * b), np.sum(a * P.adj(b, j))
        assert abs(left - right) < 1e-5 * np.linalg.norm(P.fwd(a, j)) * np.linalg.norm(b)
        spread = np.sqrt(np.mean([P.fwd(rng.standard_normal(P.coarse_size), j) ** 2 for _ in range(1500)], axis=0).mean(axis=0))
        named = np.sqrt(2.0) * by_height(PART[key], z)
        assert np.allclose(spread, named, rtol=0.06)


def test_a_spread_by_height_holds_over_high_ground(numpy_for_cupy):
    """Levels lie closer over high ground: every cell has the spread the recipe names at its own heights, on one card and split."""
    from types import SimpleNamespace as NS

    from woof_rda.engines.fourdvar.true_spread import LargeParts, column_heights, column_of_all_ranks

    ground = np.linspace(0.0, 3265.0, 30)
    eta = np.linspace(0.004, 1.0, 9) ** 1.5
    z = eta[None, :] * (20000.0 - ground)[:, None]
    by = [[0, 1.0], [1500, 1.6], [6000, 0.5], [12000, 1.2]]
    P = LargeParts(lambda dx, corr: Coarse(dx, corr, 9), [{**PART, "u": by, "v": 0.7}], column_heights(z), z)
    units = np.eye(P.coarse_size)
    given = np.sqrt(sum(P.fwd(e, 0) ** 2 for e in units))
    assert np.allclose(given, [by_height(by, row) for row in z], rtol=1e-5)
    assert np.allclose(np.sqrt(sum(P.fwd(e, 1) ** 2 for e in units)), 0.7, rtol=1e-5)
    rng = np.random.default_rng(6)
    a, b = rng.standard_normal(P.coarse_size), rng.standard_normal(z.shape)
    assert abs(np.sum(P.fwd(a, 0) * b) - np.sum(a * P.adj(b, 0))) < 1e-5 * np.linalg.norm(P.fwd(a, 0)) * np.linalg.norm(b)
    order = rng.permutation(30)
    parts = [order[:11], order[11:]]
    whole, middle = z[:, 4], column_heights(z)
    seen = []
    for p in parts:
        turn = iter((np.array([30.0]), whole))
        comm = NS(allreduce_sum_f64=lambda x: next(turn, x))
        seen.append(column_of_all_ranks(comm, np.concatenate([z[p], z[:3]]), p))
    assert np.array_equal(seen[0] + seen[1], middle) and np.array_equal(middle, z[15])


def test_each_field_can_have_its_own_depth(numpy_for_cupy):
    from woof_rda.engines.fourdvar.true_spread import LargeParts

    z, own = np.linspace(10.0, 3010.0, 11), {"u": 300, "v": 450, "th": 600, "qv": 900}
    P = LargeParts(lambda dx, corr: Coarse(dx, corr, z.size), [{**PART, "u": 1, "v": 1, "th": 1, "qv": 1, "depth_m": own}], z)
    rng = np.random.default_rng(4)
    for j, key in enumerate(("u", "v", "th", "qv")):
        x = np.array([P.fwd(unit, j) for unit in np.eye(P.coarse_size)])      # so the sums below are S S^T itself
        assert np.allclose((x ** 2).sum(axis=0), 1.0, atol=1e-4)
        assert np.allclose((x[:, :, 0] * x[:, :, 2]).sum(axis=0), np.exp(-0.5 * (600.0 / own[key]) ** 2), atol=1e-3)      # 600 m apart
        a, b = rng.standard_normal(P.coarse_size), rng.standard_normal((30, z.size))
        assert abs(np.sum(P.fwd(a, j) * b) - np.sum(a * P.adj(b, j))) < 1e-5 * np.linalg.norm(P.fwd(a, j)) * np.linalg.norm(b)


def test_the_boundary_files_get_the_vapour_change_of_the_analysis():
    """Stage 1 hands its vapour change to the boundary files: with the block it carries qv_shape, on one card and on several."""
    from pathlib import Path

    import woof_rda.engines.fourdvar as pkg

    here = Path(pkg.__file__).parent
    assert "dqv_syn_g = dqv_syn_g * atm1.base.qv_shape" in (here / "runner.py").read_text(encoding="utf-8")
    assert "parts[3] if self.large is None else parts[3] * self.qv_shape" in (here / "distributed_4dvar.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["4dvar_hrrr_2025-table_daytime.yaml", "4dvar_hrrr_2025-table_morning.yaml"])
def test_the_measured_spread_recipes_are_locked_valid_and_never_a_default(name):
    import hashlib
    import json

    import yaml

    from woof_rda.config import resolve_config_path, validate_fourdvar_config
    from woof_rda.configs import CONFIG_LOCK_FILE, DEFAULT_CONFIGS

    path = resolve_config_path("4dvar", "hrrr", name)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == json.loads(CONFIG_LOCK_FILE.read_text())["configs"][name]
    assert path.name not in {p.name for p in DEFAULT_CONFIGS.values()}
    text = path.read_text(encoding="utf-8")
    assert "EXPERIMENTAL and not the default" in text
    cfg = yaml.safe_load(text)
    validate_fourdvar_config(cfg)
    stage = cfg["stage2_storm"]
    assert len(true_spread_settings(stage)) == 3 and not cfg["stage1_synoptic"]["enabled"]
    assert stage["weights"]["w_rh"] == 0.0068 and cfg["observations"]["station_networks"] == {"correct": "window"}


def test_one_name_takes_the_morning_or_the_daytime_file_by_the_hour_the_window_ends_in(capsys):
    from datetime import datetime, timedelta, timezone

    from woof_rda.config import RefusedInputError, resolve_config_path
    from woof_rda.configs import DEFAULT_CONFIGS

    pick = lambda t: resolve_config_path("4dvar", "hrrr", "measured-spread", start=t).name
    got = {h: pick(datetime(2025, 8, 10, h, 45, tzinfo=timezone.utc)) for h in range(24)}
    assert {h for h, n in got.items() if n == "4dvar_hrrr_2025-table_morning.yaml"} == set(range(6, 14))
    assert {h for h, n in got.items() if n == "4dvar_hrrr_2025-table_daytime.yaml"} == set(range(24)) - set(range(6, 14))
    assert "4dvar_hrrr_2025-table_daytime.yaml for a window that ends at 23 UTC" in capsys.readouterr().out
    assert pick(datetime(2025, 8, 10, 4, tzinfo=timezone(timedelta(hours=-5)))) == "4dvar_hrrr_2025-table_morning.yaml"      # 09 UTC
    from woof_rda.cli import _parse_iso_utc

    assert _parse_iso_utc("2025-08-10T12:15:00") == _parse_iso_utc("2025-08-10T12:15:00Z") == datetime(2025, 8, 10, 12, 15, tzinfo=timezone.utc)
    with pytest.raises(RefusedInputError, match="--start"):
        resolve_config_path("4dvar", "hrrr", "measured-spread")
    for eng, src in (("4dvar", "rrfs"), ("fast", "hrrr")):
        with pytest.raises(RefusedInputError, match="is a recipe for"):
            resolve_config_path(eng, src, "measured-spread", start=datetime(2025, 8, 10, 12))
    assert resolve_config_path("4dvar", "hrrr", start=datetime(2025, 8, 10, 12)) == DEFAULT_CONFIGS[("4dvar", "hrrr")].resolve()
