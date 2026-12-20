# SPDX-License-Identifier: Apache-2.0
"""Per-species transpose checks and multi-seed batching for the gfs_v17 adjoint-test door (CPU).

THE BREAKAGE THIS PREVENTS: in the pooled moisture squares pair vapour carried 2e-6 of the dot, so an adjoint off
by 1e-6 in vapour alone passed at ~1.7e-5 roundings (bar 4.0); a 1e-6 fault on the returned start-vapour gradient
was diluted to 0.84 roundings on an end-vapour pair when theta drove 90% of end vapour; and a zero end-state scale
produced lhs = rhs = 0 (roundings = 0 -> false PASS).
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import importlib.util

import numpy as np
import pytest

from woof.hex.ad import gfs_v17_door as g

_NEEDS_CUPY = pytest.mark.skipif(importlib.util.find_spec("cupy") is None,
                                 reason="drives CuPy arrays; runs where CuPy is installed")

SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "sgs_tke", "o3mr")
NZ, NC, NE = 3, 5, 7
# Scale factors on the 9 non-vapour species so vapour carries ~2e-6 of the legacy pooled moisture pair.
NON_QV_SCALE = math.sqrt((1.0 / 2e-6 - 1.0) / 9.0)


def _state_10(seed: int = 11):
    rng = np.random.default_rng(seed)
    rho = 0.8 + 0.3 * rng.random((NZ, NC))
    sc = np.stack([
        (1e-3 + 8e-3 * rng.random((NZ, NC))) * (10.0 ** (-0.2 * i))
        for i in range(len(SPECIES))
    ])
    return {
        "rho": rho,
        "rho_theta": rho * (290.0 + 15.0 * rng.random((NZ, NC))),
        "rho_u": rng.standard_normal((NZ, NE)),
        "rho_w": 0.1 * rng.standard_normal((NZ + 1, NC)),
        "scalars": sc,
    }


class TenSpeciesLinearMap:
    """Linear ten-species window map with exact TL/AD and configurable species-level spoils:
    - ``end_spoil``: {species_idx: delta} applied to the incoming end seed ``w['scalars'][i]`` in AD;
    - ``start_spoil``: {species_idx: delta} applied to the returned start gradient ``g['scalars'][i]`` in AD;
    - ``theta_to_qv``: coupling from ``rho_theta`` into end ``qv`` (e.g. 90/10 start-vapour dilution test);
    - ``qv_to_theta_only``: start ``qv`` drives end ``rho_theta`` exclusively (zero ``qv -> qv`` diagonal);
    - ``zero_tangent_species``: species indices whose tangent output is forced to zero;
    - ``mutate_seed``: AD mutates its input seed in place (tests reference-seed isolation).
    """

    def __init__(
        self,
        *,
        end_spoil: dict[int, float] | None = None,
        start_spoil: dict[int, float] | None = None,
        theta_to_qv: float = 0.0,
        qv_to_theta_only: bool = False,
        zero_tangent_species: tuple[int, ...] = (),
        mutate_seed: bool = False,
    ):
        self.end_spoil = dict(end_spoil or {})
        self.start_spoil = dict(start_spoil or {})
        self.theta_to_qv = float(theta_to_qv)
        self.qv_to_theta_only = bool(qv_to_theta_only)
        self.zero_tangent_species = set(zero_tangent_species)
        self.mutate_seed = bool(mutate_seed)
        self.ad_batch_calls = 0
        self.ad_total_seeds = 0
        self.tl_batch_calls = 0
        self.tl_total_dirs = 0
        self.window = argparse.Namespace(scalar_names=SPECIES)
        self.x0 = _state_10(11)
        self.precision = "f64"
        self.check_precision = "f32"
        self.levels, self.steps, self.dt, self.column = NZ, 2, 720.0, None
        self.mesh = {"mesh": "toy10"}
        self.geometry = {}
        self.case = {"start_time": datetime(2024, 5, 21)}
        self.receipts: list[dict] = []
        self.out = Path(".")
        self.door = "adjoint-test"

    def _scales(self) -> np.ndarray:
        s = np.full(len(SPECIES), NON_QV_SCALE, dtype=np.float64)
        s[0] = 0.0 if self.qv_to_theta_only else 1.0
        for i in self.zero_tangent_species:
            s[i] = 0.0
        return s

    def forward(self):
        self.xN = self.tangent(self.x0)
        return self.xN

    def check_base(self, jf, j0, xN, **kw):
        return j0, xN

    def start_of(self, d, h):
        return g.axpy(self.x0, h, d)

    def nudged(self, d, h):
        x = self.start_of(d, h)
        # Mild quadratic curvature in rho_theta so the bump Taylor ladder earns PASS cleanly.
        y = self.tangent(x)
        y["rho_theta"] = y["rho_theta"] + 1e-4 * (x["rho_theta"] - self.x0["rho_theta"]) ** 2
        return y

    def tangent(self, d):
        sc_scale = self._scales()
        q = np.asarray(d["scalars"], np.float64) * sc_scale[:, None, None]
        if self.theta_to_qv:
            q[0] = q[0] + self.theta_to_qv * np.asarray(d["rho_theta"], np.float64)
        rt = np.asarray(d["rho_theta"], np.float64).copy()
        if self.qv_to_theta_only:
            rt = rt + 5.0 * np.asarray(d["scalars"][0], np.float64)
        return {
            "rho": np.asarray(d["rho"], np.float64).copy(),
            "rho_theta": rt,
            "rho_u": 1.1 * np.asarray(d["rho_u"], np.float64),
            "rho_w": 0.9 * np.asarray(d["rho_w"], np.float64),
            "scalars": q,
        }

    def adjoint(self, w):
        w_in = {k: np.array(v, dtype=np.float64, copy=True) for k, v in w.items()}
        if self.mutate_seed:
            for v in w.values():
                v[...] = 0.0
        sc_scale = self._scales()
        qw = w_in["scalars"].copy()
        for idx, delta in self.end_spoil.items():
            qw[idx] = qw[idx] * (1.0 + delta)
        rt_w = w_in["rho_theta"].copy()
        rt_g = rt_w + (self.theta_to_qv * qw[0] if self.theta_to_qv else 0.0)
        q_g = qw * sc_scale[:, None, None]
        if self.qv_to_theta_only:
            q_g[0] = q_g[0] + 5.0 * rt_w
        for idx, delta in self.start_spoil.items():
            q_g[idx] = q_g[idx] * (1.0 + delta)
        return {
            "rho": w_in["rho"].copy(),
            "rho_theta": rt_g,
            "rho_u": 1.1 * w_in["rho_u"],
            "rho_w": 0.9 * w_in["rho_w"],
            "scalars": q_g,
        }

    def adjoint_many(self, seeds):
        self.ad_batch_calls += 1
        self.ad_total_seeds += len(seeds)
        return [self.adjoint(s) for s in seeds]

    def tangent_many(self, dirs):
        self.tl_batch_calls += 1
        self.tl_total_dirs += len(dirs)
        return [self.tangent(d) for d in dirs]

    def receipt(self, extra):
        self.receipts.append(json.loads(json.dumps(extra, default=str)))
        return self.out / "receipt.json"


@pytest.mark.parametrize("delta", (+1e-6, -1e-6))
def test_vapour_only_end_spoil_fails_even_when_vapour_is_2e_6_of_moisture_pair(delta):
    """A 1e-6 vapour-only end spoil passes the legacy pooled scalars pair (~1.7e-5 roundings) because vapour
    carries only 2e-6 of that pair, yet FAILS its independent end_species['qv'] pair (~8.39 roundings, bar 4.0)."""
    clean = TenSpeciesLinearMap()
    xN = _state_10(13)
    d, w = g.random_pair(clean.x0, xN, 1)
    res_clean = g.whole_state_transpose(clean, d, w, xN, 4.0, by_field=True, x0=clean.x0)
    assert res_clean["pass"] and res_clean["end_species_pass"] and res_clean["start_species_pass"]
    assert list(res_clean["end_species"]) == list(SPECIES)
    assert list(res_clean["start_species"]) == list(SPECIES)
    assert sorted(res_clean["squares"]) == ["rho", "rho_theta", "rho_u", "rho_w", "scalars"]
    # All 15 reverse seeds (4 non-scalar + 10 species + 1 random) executed in ONE adjoint_many batch,
    # and all 10 start-species TLs executed in ONE tangent_many batch.
    assert clean.ad_batch_calls == 1 and clean.ad_total_seeds == 4 + len(SPECIES) + 1
    assert clean.tl_batch_calls == 1 and clean.tl_total_dirs == len(SPECIES)

    spoiled = TenSpeciesLinearMap(end_spoil={0: delta})
    res = g.whole_state_transpose(spoiled, d, w, xN, 4.0, by_field=True, x0=spoiled.x0)
    # Legacy pooled dot alone is diluted to ~1.7e-5 roundings, while qv's own pair reads ~8.39 roundings!
    assert abs(res["squares"]["scalars"]["roundings"]) < 1e-3
    assert abs(res["end_species"]["qv"]["roundings"]) > 8.0
    assert not res["end_species"]["qv"]["pass"]
    assert not res["end_species_pass"] and not res["squares_pass"] and not res["pass"]
    assert all(q["pass"] for nm, q in res["end_species"].items() if nm != "qv")


@pytest.mark.parametrize("delta", (+1e-6, -1e-6))
def test_returned_start_vapour_spoil_fails_under_90_10_theta_coupling(delta):
    """When theta drives 90% of end vapour, a 1e-6 spoil on the returned start-vapour gradient reads only
    ~0.84 roundings on the end-vapour pair, yet FAILS start_species['qv'] at ~8.39 roundings."""
    # Choose theta_to_qv so theta's contribution to y['scalars'][0] is ~9x qv's own contribution.
    base = TenSpeciesLinearMap()
    xN = _state_10(17)
    d, w = g.random_pair(base.x0, xN, 2)
    rms_qv = float(np.sqrt(np.mean(d["scalars"][0] ** 2)))
    rms_rt = float(np.sqrt(np.mean(d["rho_theta"] ** 2)))
    coupling = 9.0 * rms_qv / rms_rt

    spoiled = TenSpeciesLinearMap(start_spoil={0: delta}, theta_to_qv=coupling)
    res = g.whole_state_transpose(spoiled, d, w, xN, 4.0, by_field=True, x0=spoiled.x0)
    assert abs(res["end_species"]["qv"]["roundings"]) < 4.0   # end-vapour pair alone is diluted under bar!
    assert abs(res["start_species"]["qv"]["roundings"]) > 8.0
    assert not res["start_species"]["qv"]["pass"]
    assert not res["start_species_pass"] and not res["squares_pass"] and not res["pass"]


def test_cross_field_only_start_vapour_spoil_fails_start_species():
    """Start vapour drives rho_theta exclusively (zero qv -> qv diagonal): a 1e-6 start spoil fails start_species."""
    clean = TenSpeciesLinearMap(qv_to_theta_only=True)
    xN = _state_10(19)
    d, w = g.random_pair(clean.x0, xN, 3)
    spoiled = TenSpeciesLinearMap(qv_to_theta_only=True, start_spoil={0: 1e-6})
    res = g.whole_state_transpose(spoiled, d, w, xN, 4.0, by_field=True, x0=spoiled.x0)
    assert abs(res["start_species"]["qv"]["roundings"]) > 8.0
    assert not res["start_species"]["qv"]["pass"] and not res["pass"]


def test_opposite_sign_species_spoils_cannot_cancel():
    """+1e-6 in qv and -1e-6 in qc cannot cancel across separately graded end_species pairs."""
    spoiled = TenSpeciesLinearMap(end_spoil={0: +1e-6, 1: -1e-6})
    xN = _state_10(23)
    d, w = g.random_pair(spoiled.x0, xN, 4)
    res = g.whole_state_transpose(spoiled, d, w, xN, 4.0, by_field=True, x0=spoiled.x0)
    assert not res["end_species"]["qv"]["pass"] and not res["end_species"]["qc"]["pass"]
    assert res["end_species"]["qv"]["roundings"] > 8.0 and res["end_species"]["qc"]["roundings"] < -8.0
    assert not res["pass"]


def test_zero_end_state_rms_uses_tangent_fallback_and_never_false_passes():
    """A species with zero end-state RMS but nonzero tangent uses 1/rms(y_s) fallback (passes clean, fails 1e-6
    spoil); a genuinely zero tangent slice is marked not_judgeable and never passes."""
    xN_zero = {k: np.zeros_like(v) for k, v in _state_10(29).items()}
    clean = TenSpeciesLinearMap()
    d, w = g.random_pair(clean.x0, _state_10(31), 5)
    res_clean = g.whole_state_transpose(clean, d, w, xN_zero, 4.0, by_field=True, x0=clean.x0)
    assert res_clean["end_species"]["qv"]["scale_source"] == "y_fallback"
    assert res_clean["end_species"]["qv"]["lhs"] > 0.0 and res_clean["end_species"]["qv"]["pass"]
    assert res_clean["pass"]

    spoiled = TenSpeciesLinearMap(end_spoil={0: 1e-6})
    res_bad = g.whole_state_transpose(spoiled, d, w, xN_zero, 4.0, by_field=True, x0=spoiled.x0)
    assert abs(res_bad["end_species"]["qv"]["roundings"]) > 8.0
    assert not res_bad["end_species"]["qv"]["pass"] and not res_bad["pass"]

    # Genuinely zero tangent slice on species 2: NOT JUDGEABLE, pass is False (never a false pass on lhs=rhs=0).
    zmap = TenSpeciesLinearMap(zero_tangent_species=(2,))
    res_z = g.whole_state_transpose(zmap, d, w, _state_10(31), 4.0, by_field=True, x0=zmap.x0)
    assert res_z["end_species"]["qr"]["status"] == "not_judgeable"
    assert res_z["end_species"]["qr"]["pass"] is False
    assert not res_z["end_species_pass"] and not res_z["pass"]


def test_reference_seed_is_isolated_from_in_place_ad_mutation():
    """An adjoint that zeros its input seed in place must not corrupt the reference seed used for lhs."""
    m = TenSpeciesLinearMap(mutate_seed=True)
    xN = _state_10(37)
    d, w = g.random_pair(m.x0, xN, 6)
    res = g.whole_state_transpose(m, d, w, xN, 4.0, by_field=True, x0=m.x0)
    assert res["pass"] and res["end_species"]["qv"]["lhs"] > 0.0


def test_adjoint_test_door_fails_on_1e_6_vapour_spoil_and_passes_clean(monkeypatch, tmp_path, capsys):
    """End-to-end through gfs_v17_door._adjoint_test on a ten-species map."""
    monkeypatch.setattr(g, "region_weights", lambda run, args, door: (np.ones(NC), "toy10", [0, 1]))
    def _bump(run, args):
        d = {k: np.zeros(np.shape(v)) for k, v in run.x0.items()}
        d["rho_theta"] = run.x0["rho"] * np.ones((NZ, NC))
        return d, {"field": "theta_m (rho held)"}
    monkeypatch.setattr(g, "direction_bump", _bump)
    args = argparse.Namespace(metric=None, seed=1, dot_directions=1, taylor=None, proof=False, dot_redraw=False)

    clean = TenSpeciesLinearMap()
    clean.out = tmp_path
    assert g._adjoint_test(clean, args) == 0
    assert clean.receipts[-1]["check"]["verdict"] == "PASS"
    assert clean.receipts[-1]["check"]["whole_state_transpose"]["end_species_pass"] is True
    assert clean.receipts[-1]["check"]["whole_state_transpose"]["start_species_pass"] is True
    capsys.readouterr()

    spoiled = TenSpeciesLinearMap(end_spoil={0: 1e-6})
    spoiled.out = tmp_path
    code = g._adjoint_test(spoiled, args)
    out = capsys.readouterr().out
    assert code == 3 and "gfs_v17 check FAIL" in out
    assert spoiled.receipts[-1]["check"]["parts"]["dot"] == "FAIL"
    assert spoiled.receipts[-1]["check"]["whole_state_transpose"]["end_species_pass"] is False


@_NEEDS_CUPY
def test_step_tape_reverse_many_matches_serial_for_singleton_reordered_repeated_and_zero():
    """Pure-CPU verification of StepTape.reverse_many lockstep semantics against serial reverse_all."""
    from woof.hex.ad.compiled import tape as T

    class CpuTape(T.StepTape):
        def __init__(self, state):
            super().__init__(max_vram_bytes=0)
            self.state = state
            self.saved = []
            self.restores = 0

        def snap(self):
            self.saved.append(self.state.copy())
            return len(self.saved) - 1

        def restore_snapshot(self, sid, dst_dev_ptr=0):
            self.restores += 1
            self.state[...] = self.saved[sid]

        def _free(self, sid):
            self.saved[sid] = None

    def run_program(seeds):
        # 2-step nonlinear map: y1 = x^2 + 0.5*x, y2 = 3*y1^2 - 2*y1
        x0 = np.array([1.2, -0.7, 0.4, 2.1], dtype=np.float64)
        cur = x0.copy()
        tp = CpuTape(cur)
        lanes = [{"g": np.array(s, dtype=np.float64, copy=True)} for s in seeds]
        active = [0]

        # Op 1: cur = cur^2 + 0.5*cur
        s1 = tp.snap()
        cur[...] = cur * cur + 0.5 * cur
        def rev1():
            lanes[active[0]]["g"] = lanes[active[0]]["g"] * (2.0 * cur + 0.5)
        tp.record_op("op1", rev1, snapshot_ids=(s1,), auto_restore=True)

        # Op 2: cur = 3*cur^2 - 2*cur
        s2 = tp.snap()
        cur[...] = 3.0 * cur * cur - 2.0 * cur
        def rev2():
            lanes[active[0]]["g"] = lanes[active[0]]["g"] * (6.0 * cur - 2.0)
        tp.record_op("op2", rev2, snapshot_ids=(s2,), auto_restore=True)

        tp.reverse_many(len(seeds), lambda i: active.__setitem__(0, i))
        return [ln["g"] for ln in lanes], tp.restores

    rng = np.random.default_rng(41)
    sA, sB, sZ = rng.standard_normal(4), rng.standard_normal(4), np.zeros(4)
    # Serial reference
    refA, r1 = run_program([sA])
    refB, _ = run_program([sB])
    refZ, _ = run_program([sZ])
    assert r1 == 2
    # Batched: reordered, repeated, and zero seeds in ONE sweep -> still only 2 restores total!
    batched, r_many = run_program([sB, sA, sA, sZ, sB])
    assert r_many == 2
    assert np.array_equal(batched[0], refB[0])
    assert np.array_equal(batched[1], refA[0])
    assert np.array_equal(batched[2], refA[0])
    assert np.array_equal(batched[3], refZ[0]) and np.all(batched[3] == 0.0)
    assert np.array_equal(batched[4], refB[0])


@_NEEDS_CUPY
def test_engine_reverse_many_offload_and_window_physics_many_replay_once(monkeypatch):
    """Verify offload reverse_many replays closures cleanly across multiple seeds without clearing early, and
    WindowPhysics.ad_step_many / tl_step_many call _replay once per chunk while matching serial results."""
    from woof.hex.ad import gfs_v17_coupled as C
    from woof.hex.ad import gfs_v17_window as W

    # (1) Engine offload reverse_many (pure Python/NumPy stub for _offload_ops and _grad_by_root)
    from woof.hex.ad.compiled import engine as E
    eng = object.__new__(E.NativeCompiledAdjointEngine)
    eng.active = False
    eng.offload_intermediates = True
    eng._host_val_by_bid = {1: np.ones(4)}
    eng._grad_by_root = {}
    eng.tape = None
    op_calls = []

    def op1():
        op_calls.append("op1")
        eng._grad_by_root[0] = eng._grad_by_root[1] * 2.5

    def op2():
        op_calls.append("op2")
        eng._grad_by_root[1] = eng._grad_by_root[2] * 3.0 + 1.0 * eng._grad_by_root.get(1, 0.0)

    eng._offload_ops = [op1, op2]
    seeds = [np.array([1.0, -2.0]), np.array([0.0, 0.0]), np.array([4.0, 3.0]), np.array([1.0, -2.0])]
    out = eng.reverse_many(
        [lambda s=s: eng._grad_by_root.__setitem__(2, s.copy()) for s in seeds],
        lambda _i: eng._grad_by_root[0].copy(),
    )
    assert op_calls == ["op2", "op1"] * len(seeds)
    assert eng._offload_ops == [] and eng._grad_by_root == {}
    for s, got in zip(seeds, out):
        assert np.array_equal(got, s * 7.5)

    # (2) WindowPhysics.ad_step_many / tl_step_many replay each chunk ONCE across all lanes and retain _radii_rec
    class _FakeCp:
        float64 = np.float64
        ndarray = np.ndarray
        @staticmethod
        def asarray(a, dtype=None):
            return np.asarray(a, dtype=dtype)
        @staticmethod
        def asnumpy(a):
            return np.asarray(a)
        @staticmethod
        def zeros(shape, dtype=np.float64):
            return np.zeros(shape, dtype=dtype)

    monkeypatch.setattr(W, "_cp", lambda: _FakeCp)
    monkeypatch.setattr(W, "release_card", lambda: None)
    monkeypatch.setattr(W, "_pool_to_card", lambda p: dict(p) if isinstance(p, dict) else None)
    monkeypatch.setattr(W, "_pool_to_host", lambda p, **_kw: dict(p) if isinstance(p, dict) else None)  # keep_on_gpu

    replays = []
    radii_seen = []

    class _FakeTwin:
        def pool(self):
            return {}

    def fake_replay(self, k, c, sl, dt):
        replays.append((k, c))
        self._radii_rec = ("rec", k, c)
        return {"step_twins": {k: _FakeTwin()}, "step_rad_twins": {k: None}, "step_rad_snaps": {k: None},
                "step_mp_twins": {k: None}, "step_atm": {k: None}, "step_scal": {k: None},
                "step_gfs_after": {k: None}}

    def fake_ad(self, k, atend_c, ap, dt):
        scale = 2.0 + 0.1 * k
        aa = {"temperature": atend_c["dtheta"] * scale}
        asc = {"qv": atend_c["dqv"] * (scale + 1.0)}
        ap_out = {"p": (ap["p"] if ap else 0.0) + atend_c["dtheta"] * 0.5}
        return aa, asc, ap_out

    def fake_tl(self, k, datm_c, dscal_c, dp, dt):
        scale = 2.0 + 0.1 * k
        dtend = {"dtheta": datm_c["temperature"] * scale, "dqv": dscal_c["qv"] * (scale + 1.0)}
        dp_out = {"p": (dp["p"] if dp else 0.0) + datm_c["temperature"] * 0.5}
        return dtend, dp_out

    def fake_radii_ad(self, ap, aa, asc):
        assert self._radii_rec == ("rec", 0, self._cur_c)
        radii_seen.append(("ad", self._radii_rec))

    def fake_radii_tl(self, dp, da, ds):
        assert self._radii_rec == ("rec", 0, self._cur_c)
        radii_seen.append(("tl", self._radii_rec))

    monkeypatch.setattr(W.WindowPhysics, "_replay", fake_replay)
    monkeypatch.setattr(W.WindowPhysics, "_radii_ad", fake_radii_ad)
    monkeypatch.setattr(W.WindowPhysics, "_radii_tl", fake_radii_tl)
    monkeypatch.setattr(W.WindowPhysics, "_zero_reset", lambda self, ap: None)
    monkeypatch.setattr(C.StepPhysicsOperator, "ad_step", fake_ad)
    monkeypatch.setattr(C.StepPhysicsOperator, "tl_step", fake_tl)

    orig_cols = W.column_chunks
    def tracked_chunks(ncol, chunk):
        for idx, sl in enumerate(orig_cols(ncol, chunk)):
            wp._cur_c = idx
            yield sl
    monkeypatch.setattr(W, "column_chunks", tracked_chunks)

    wp = W.WindowPhysics(chunk_cols=3, ncol=7)   # 3 chunks: [0:3], [3:6], [6:7]
    rng = np.random.default_rng(43)
    atends = [{"dtheta": rng.standard_normal((2, 7)), "dqv": rng.standard_normal((2, 7))} for _ in range(4)]
    atends[2] = {"dtheta": np.zeros((2, 7)), "dqv": np.zeros((2, 7))}
    aatms, ascals, pools = wp.ad_step_many(0, atends, [None] * 4, 720.0)
    assert len(replays) == 3 and wp._radii_rec is None     # 1 replay per chunk across all 4 lanes!
    assert len(radii_seen) == 3 * 4
    # Compare against serial ad_step
    for lane, at in enumerate(atends):
        aa_s, asc_s, _ = wp.ad_step(0, at, None, 720.0)
        assert np.array_equal(aatms[lane]["temperature"], aa_s["temperature"])
        assert np.array_equal(ascals[lane]["qv"], asc_s["qv"])

    replays.clear()
    radii_seen.clear()
    datms = [{"temperature": rng.standard_normal((2, 7))} for _ in range(4)]
    dscals = [{"qv": rng.standard_normal((2, 7))} for _ in range(4)]
    dtends, _ = wp.tl_step_many(0, datms, dscals, [None] * 4, 720.0)
    assert len(replays) == 3 and wp._radii_rec is None
    for lane in range(4):
        dt_s, _ = wp.tl_step(0, datms[lane], dscals[lane], None, 720.0)
        assert np.array_equal(dtends[lane]["dtheta"], dt_s["dtheta"])
        assert np.array_equal(dtends[lane]["dqv"], dt_s["dqv"])

    # (3) Pool container privacy: passing the same dict instance for two lanes must not alias lane outputs
    shared_pool = {}
    _, _, pools_priv = wp.ad_step_many(0, atends[:2], [shared_pool, shared_pool], 720.0)
    assert pools_priv[0] is not pools_priv[1] and not np.array_equal(pools_priv[0][0]["p"], pools_priv[1][0]["p"])


@_NEEDS_CUPY
def test_exact_f32_transpose_with_cancelling_direction_passes_and_offload_descriptors_survive():
    """P1-B1 + P0-1 regressions:
    (a) An exact f32 TL map y = d1 + d2 on direction (1, -1 + 4.5e-8) must pass at 0 roundings because d is rounded
        once to f32 for both TL and <d, M* w>;
    (b) _keep_offload_descriptors stays True until the final lane in engine.reverse_many so real offload closures
        do not clear saved_args before subsequent lanes read them."""
    class F32SumMap:
        precision = "f32"
        def __init__(self):
            self.x0 = {"rho": np.array([[1.0, 1.0]], dtype=np.float32),
                       "scalars": np.array([[[1.0, 1.0]]], dtype=np.float32)}
        def tangent(self, d):
            d_r = np.asarray(d["rho"], np.float32).astype(np.float64)
            d_s = np.asarray(d["scalars"], np.float32).astype(np.float64)
            return {"rho": np.full_like(d_r, d_r.sum()), "scalars": np.full_like(d_s, d_s.sum())}
        def adjoint(self, w):
            w_r = np.asarray(w["rho"], np.float64)
            w_s = np.asarray(w["scalars"], np.float64)
            return {"rho": np.full_like(w_r, w_r.sum()), "scalars": np.full_like(w_s, w_s.sum())}

    m = F32SumMap()
    d = {"rho": np.array([[1.0, -1.0 + 4.5e-8]]), "scalars": np.array([[[1.0, -1.0 + 4.5e-8]]])}
    w = {"rho": np.array([[1.0, 0.5]]), "scalars": np.array([[[1.0, 0.5]]])}
    res = g.whole_state_transpose(m, d, w, m.x0, 4.0, by_field=True, x0=m.x0)
    assert res["pass"] and abs(res["roundings"]) < 1e-6
    assert res["end_species"]["scalars[0]"]["pass"] and res["start_species"]["scalars[0]"]["pass"]
    json.dumps(res, allow_nan=False)

    # Offload descriptor retention across lanes (mirrors real _rev_offload finally block)
    from woof.hex.ad.compiled import engine as E
    eng = object.__new__(E.NativeCompiledAdjointEngine)
    eng.active = False
    eng.offload_intermediates = True
    eng._host_val_by_bid = {}
    eng._grad_by_root = {}
    eng._keep_offload_descriptors = False
    eng.tape = None
    saved_args = [np.array([2.0, 3.0])]

    def real_like_offload_op():
        try:
            assert len(saved_args) == 1, "saved_args cleared before final lane!"
            eng._grad_by_root[0] = eng._grad_by_root[1] * saved_args[0]
        finally:
            if not eng._keep_offload_descriptors:
                saved_args.clear()

    eng._offload_ops = [real_like_offload_op]
    out = eng.reverse_many(
        [lambda v=v: eng._grad_by_root.__setitem__(1, np.array([v, v])) for v in (1.0, 2.0, 3.0)],
        lambda _i: eng._grad_by_root[0].copy(),
    )
    assert len(saved_args) == 0 and eng._keep_offload_descriptors is False
    assert [a.tolist() for a in out] == [[2.0, 3.0], [4.0, 6.0], [6.0, 9.0]]


def test_truncated_batch_duplicate_names_and_three_way_inactive_species_verdict(monkeypatch, tmp_path, capsys):
    """P1-B2 + P1-B3 regressions:
    - Truncated tangent_many / adjoint_many results FAIL (never pass on remaining lanes);
    - Duplicate scalar_names are disambiguated so no slot overwrites another;
    - A genuinely inactive (zero-tangent) species yields door-level NOT JUDGEABLE (exit 4), not FAIL (exit 3)."""
    # Duplicate species names
    dup = TenSpeciesLinearMap()
    dup.window = argparse.Namespace(scalar_names=("qv", "qv") + SPECIES[2:])
    xN = _state_10(51)
    d, w = g.random_pair(dup.x0, xN, 9)
    res_dup = g.whole_state_transpose(dup, d, w, xN, 4.0, by_field=True, x0=dup.x0)
    assert len(res_dup["end_species"]) == 10 and "qv#0" in res_dup["end_species"] and "qv#1" in res_dup["end_species"]

    # Truncated tangent_many (9 results for 10 species) -> FAIL
    trunc = TenSpeciesLinearMap()
    orig_tm = trunc.tangent_many
    trunc.tangent_many = lambda dirs: orig_tm(dirs)[:-1]
    res_t = g.whole_state_transpose(trunc, d, w, xN, 4.0, by_field=True, x0=trunc.x0)
    assert res_t["verdict"] == "FAIL" and not res_t["pass"]
    json.dumps(res_t, allow_nan=False)

    # Door-level three-way verdict: inactive species -> NOT JUDGEABLE (exit 4), never FAIL (exit 3)
    monkeypatch.setattr(g, "region_weights", lambda run, args, door: (np.ones(NC), "toy10", [0, 1]))
    def _bump(run, args):
        db = {k: np.zeros(np.shape(v)) for k, v in run.x0.items()}
        db["rho_theta"] = run.x0["rho"] * np.ones((NZ, NC))
        return db, {"field": "theta_m (rho held)"}
    monkeypatch.setattr(g, "direction_bump", _bump)
    inactive = TenSpeciesLinearMap(zero_tangent_species=(2,))
    inactive.out = tmp_path
    args = argparse.Namespace(metric=None, seed=1, dot_directions=1, taylor=None, proof=False, dot_redraw=False)
    code = g._adjoint_test(inactive, args)
    capsys.readouterr()
    assert code == 4 and inactive.receipts[-1]["check"]["verdict"] == "NOT JUDGEABLE"
    assert inactive.receipts[-1]["check"]["parts"]["dot"] == "NOT JUDGEABLE"
    json.dumps(inactive.receipts[-1], allow_nan=False)


def test_reaudit_b_primary_f32_rounding_malformed_outputs_sign_contradiction_and_batch_chunking(
    monkeypatch, tmp_path, capsys
):
    """Regressions for all Problem B re-audit findings:
    (1) Primary bump gate in _adjoint_test rounds d once to f32 so exact f32 transpose under two-term
        cancellation does NOT fail with millions of roundings;
    (2) Missing required key in an adjoint result, extra tangent result, or shape mismatch all FAIL cleanly
        without raising ValueError;
    (3) Opposite-sign squares pair (+2 vs -2) is a measured contradiction -> FAIL (never NOT JUDGEABLE);
    (4) ad_batch_lanes chunking bounds concurrent host lanes and host_need_mib accounts for batch_lanes."""
    # (1) Primary bump gate f32 rounding under extreme two-term cancellation
    class _F32PrimaryRun(TenSpeciesLinearMap):
        precision = "f32"
        def tangent(self, d):
            d_f32 = {k: np.asarray(v, np.float32).astype(np.float64) for k, v in d.items()}
            return super().tangent(d_f32)
        def tangent_many(self, dirs):
            return [self.tangent(di) for di in dirs]

    monkeypatch.setattr(g, "region_weights", lambda run, args, door: (np.ones(NC), "toy10", [0, 1]))
    def _cancelling_bump(run, args):
        db = {k: np.zeros(np.shape(v), np.float64) for k, v in run.x0.items()}
        # Two cells that nearly cancel in f64 vs f32 (would blow up primary dot if d not rounded to f32 first!)
        db["rho_theta"][0, 0] = 1.0
        db["rho_theta"][0, 1] = -1.0 + 4.5e-8
        return db, {"field": "theta_m (cancelling f32 bump)"}
    monkeypatch.setattr(g, "direction_bump", _cancelling_bump)
    args = argparse.Namespace(metric=None, seed=1, dot_directions=1, taylor=None, proof=False, dot_redraw=False)
    r_f32 = _F32PrimaryRun()
    r_f32.out = tmp_path
    code_f32 = g._adjoint_test(r_f32, args)
    capsys.readouterr()
    assert abs(r_f32.receipts[-1]["check"]["dot"]["readings"][0]) < 1.0
    assert r_f32.receipts[-1]["check"]["parts"]["dot"] == "PASS"

    # (2a) Missing required key from one adjoint result -> FAIL (never PASS!)
    xN = _state_10(61)
    m_miss = TenSpeciesLinearMap()
    d, w = g.random_pair(m_miss.x0, xN, 11)
    orig_am = m_miss.adjoint_many
    def _drop_key(seeds):
        outs = orig_am(seeds)
        outs[0] = {k: v for k, v in outs[0].items() if k != "rho_u"}
        return outs
    m_miss.adjoint_many = _drop_key
    res_miss = g.whole_state_transpose(m_miss, d, w, xN, 4.0, by_field=True, x0=m_miss.x0)
    assert res_miss["verdict"] == "FAIL" and not res_miss["pass"]

    # (2b) Extra tangent result from tangent_many -> FAIL!
    m_extra = TenSpeciesLinearMap()
    orig_tm = m_extra.tangent_many
    m_extra.tangent_many = lambda dirs: orig_tm(dirs) + [orig_tm(dirs)[-1]]
    res_extra = g.whole_state_transpose(m_extra, d, w, xN, 4.0, by_field=True, x0=m_extra.x0)
    assert res_extra["verdict"] == "FAIL" and not res_extra["pass"]

    # (2c) Shape mismatch in adjoint output -> FAIL cleanly (never raises ValueError!)
    m_shape = TenSpeciesLinearMap()
    orig_am2 = m_shape.adjoint_many
    def _bad_shape(seeds):
        outs = orig_am2(seeds)
        outs[0] = {**outs[0], "rho": np.zeros((1, 1))}
        return outs
    m_shape.adjoint_many = _bad_shape
    res_shape = g.whole_state_transpose(m_shape, d, w, xN, 4.0, by_field=True, x0=m_shape.x0)
    assert res_shape["verdict"] == "FAIL" and not res_shape["pass"]

    # (3) Opposite-sign squares pair (+2 vs -2) -> FAIL (never NOT JUDGEABLE!)
    pair_opp = g._grade_pair(2.0, -2.0, 4.0, ["scalars:qv"], require_positive=True)
    assert pair_opp["verdict"] == "FAIL" and pair_opp["pass"] is False
    pair_zero_contra = g._grade_pair(2.0, 0.0, 4.0, ["scalars:qv"], require_positive=True)
    assert pair_zero_contra["verdict"] == "FAIL" and pair_zero_contra["pass"] is False
    pair_both_zero = g._grade_pair(0.0, 0.0, 4.0, ["scalars:qv"], require_positive=True)
    assert pair_both_zero["verdict"] == "NOT JUDGEABLE" and pair_both_zero["pass"] is False

    # (4) Bounded host-memory chunking via ad_batch_lanes + host_need_mib admission accounting
    m_chunk = TenSpeciesLinearMap()
    m_chunk.ad_batch_lanes = 4
    res_chunk = g.whole_state_transpose(m_chunk, d, w, xN, 4.0, by_field=True, x0=m_chunk.x0)
    assert res_chunk["pass"] and res_chunk["verdict"] == "PASS"
    assert m_chunk.ad_batch_calls == 4 and m_chunk.ad_total_seeds == 15
    assert m_chunk.tl_batch_calls == 3 and m_chunk.tl_total_dirs == 10
    h1 = g.host_need_mib(163842, 491520, 55, 2, batch_lanes=1, door="adjoint-test")
    h4 = g.host_need_mib(163842, 491520, 55, 2, batch_lanes=4, door="adjoint-test")
    h15 = g.host_need_mib(163842, 491520, 55, 2, batch_lanes=15, door="adjoint-test")
    assert h1 < h4 < h15
    chosen = g.choose_ad_batch_lanes(163842, 491520, 55, 2, avail_mib=h4)
    assert chosen == 4


def test_reaudit_v3_b_colliding_names_subnormal_nan_end_malformed_redraw_and_peak_memory():
    """Regressions for all v3 Problem B re-audit findings:
    (1) Colliding species names ['qv', 'qv', 'qv#0', ...] yield 10 unique keys and catch 1e-6 spoil on slot 2;
    (2) Subnormal opposite-sign pair (+5e-324 vs -5e-324) yields FAIL without ZeroDivisionError;
    (3) Inactive species with NaN end state yields FAIL (never NOT JUDGEABLE);
    (4) Malformed redraw tangent yields FAIL cleanly without ValueError;
    (5) tracemalloc verifies peak host allocation of chunked whole_state_transpose stays well under budget."""
    # (1) Colliding names ['qv', 'qv', 'qv#0', ...]
    col = TenSpeciesLinearMap(end_spoil={2: 1e-6})
    col.window = argparse.Namespace(scalar_names=("qv", "qv", "qv#0") + SPECIES[3:])
    xN = _state_10(71)
    d, w = g.random_pair(col.x0, xN, 13)
    res_col = g.whole_state_transpose(col, d, w, xN, 4.0, by_field=True, x0=col.x0)
    assert len(res_col["end_species"]) == 10 and len(res_col["start_species"]) == 10
    assert res_col["verdict"] == "FAIL" and not res_col["pass"]

    # (2) Subnormal opposite-sign pair (+5e-324 vs -5e-324) -> FAIL without ZeroDivisionError
    sub = float(np.nextafter(0.0, 1.0))
    pair_sub = g._grade_pair(sub, -sub, 4.0, ["scalars:qv"], require_positive=True)
    assert pair_sub["verdict"] == "FAIL" and pair_sub["pass"] is False

    # (3) Inactive (zero tangent) species whose end state has NaN -> FAIL (not NOT JUDGEABLE)
    nan_xN = {k: np.array(v, copy=True) for k, v in xN.items()}
    nan_xN["scalars"][2, 0, 0] = np.nan
    zmap = TenSpeciesLinearMap(zero_tangent_species=(2,))
    res_nan = g.whole_state_transpose(zmap, d, w, nan_xN, 4.0, by_field=True, x0=zmap.x0)
    assert res_nan["end_species"]["qr"]["verdict"] == "FAIL"
    assert res_nan["verdict"] == "FAIL"

    # (4) Malformed redraw tangent -> FAIL cleanly (no ValueError)
    m_rd = TenSpeciesLinearMap()
    orig_t = m_rd.tangent
    calls = [0]
    def _bad_redraw_tangent(di):
        calls[0] += 1
        if calls[0] == 2:   # redraw call
            return {**orig_t(di), "rho": np.zeros((1, 1))}
        return orig_t(di)
    m_rd.tangent = _bad_redraw_tangent
    res_rd = g.whole_state_transpose(m_rd, d, w, xN, 4.0, by_field=True, redraw=True, x0=m_rd.x0)
    assert res_rd["verdict"] == "FAIL" and not res_rd["pass"]

    # (5) Peak host memory measurement under chunking (ad_batch_lanes=4), in a fresh process: tracemalloc counts
    # every thread's allocations, so threads and pools left by earlier tests in one long run inflated the peak
    # (58,729 against a 53,040 bar late in the CPU job, under the bar alone). Same inputs as above; one untraced
    # call first, as parts (1) to (4) are in this process, so one-time imports and caches are not counted.
    peak_code = (
        'import argparse, importlib.util, json, sys, tracemalloc\n'
        "spec = importlib.util.spec_from_file_location('species_transpose_case', sys.argv[1])\n"
        'm = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n'
        'col = m.TenSpeciesLinearMap(end_spoil={2: 1e-6})\n'
        "col.window = argparse.Namespace(scalar_names=('qv', 'qv', 'qv#0') + m.SPECIES[3:])\n"
        'xN = m._state_10(71); d, w = m.g.random_pair(col.x0, xN, 13)\n'
        'mm = m.TenSpeciesLinearMap(); mm.ad_batch_lanes = 4\n'
        'sb = sum(m.np.asarray(v, m.np.float64).nbytes for v in mm.x0.values())\n'
        'w0 = m.TenSpeciesLinearMap(); w0.ad_batch_lanes = 4\n'
        'm.g.whole_state_transpose(w0, d, w, xN, 4.0, by_field=True, x0=w0.x0)\n'
        'tracemalloc.start()\n'
        'r = m.g.whole_state_transpose(mm, d, w, xN, 4.0, by_field=True, x0=mm.x0)\n'
        'peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()\n'
        "print(json.dumps({'pass': bool(r['pass']), 'peak': peak, 'state_bytes': sb}))\n")
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-c", peak_code, str(Path(__file__).resolve())],
                         capture_output=True, text=True, check=True, timeout=300)
    mem = json.loads(out.stdout.strip().splitlines()[-1])
    assert mem["pass"] and mem["peak"] < (5 * 4 + 10) * mem["state_bytes"], mem

    # (6) NaN redraw tangents -> FAIL (never ignored as judged=False -> PASS!)
    m_nan_rd = TenSpeciesLinearMap()
    orig_t2 = m_nan_rd.tangent
    c2 = [0]
    def _nan_redraw_t(di):
        c2[0] += 1
        out = orig_t2(di)
        if c2[0] == 2:
            out["rho"] = np.full_like(out["rho"], np.nan)
        return out
    m_nan_rd.tangent = _nan_redraw_t
    res_nan_rd = g.whole_state_transpose(m_nan_rd, d, w, xN, 4.0, by_field=True, redraw=True, x0=m_nan_rd.x0)
    assert res_nan_rd["verdict"] == "FAIL" and not res_nan_rd["pass"]

    # (7) Outer _safe_dot_verdict handles subnormal (+5e-324, -5e-324) without ZeroDivisionError
    sdv = g._safe_dot_verdict([(sub, -sub)], g.bars()["table"])
    assert sdv["pass"] is False

    # (8) batch_host_extra_mib scales with pool_bytes_per_column
    e_def = g.batch_host_extra_mib(1000, 3000, 55, 4, pool_bytes_per_column=0.0)
    e_big = g.batch_host_extra_mib(1000, 3000, 55, 4, pool_bytes_per_column=4 * 1024 * 1024)
    assert e_big > e_def







class RoundingTangentMap(TenSpeciesLinearMap):
    """The ten-species map whose tangent carries a rounding of its own on the scalars: each output word is the exact
    one times (1 + eps u), u in [-1, 1) a hash of the word's bits, so the tangent of 3 v over 3 and the
    tangent of v round differently, as binary32 rules in a binary64 tangent do. The reverse is exact."""

    def __init__(self, eps: float, **kw):
        super().__init__(**kw)
        self.eps = float(eps)

    def tangent(self, d):
        y = super().tangent(d)
        q = y["scalars"]
        bits = np.ascontiguousarray(q, np.float64).view(np.uint64)
        u = ((bits * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(11)).astype(np.float64) / 2.0 ** 52 - 1.0
        y["scalars"] = q * (1.0 + self.eps * u)
        return y


def _start_pairs(run, seed=6):
    xN = _state_10(37)
    d, w = g.random_pair(run.x0, xN, seed)
    return g.whole_state_transpose(run, d, w, xN, 4.0, by_field=True, x0=run.x0)


def test_start_species_pair_over_the_bar_by_the_tangents_own_rounding_is_read_against_its_residual():
    """THE BREAKAGE THIS PREVENTS: at 120 km, two steps, start snow read +9.41 roundings (bar 4) on a reverse that is
    the transpose of its tangent, because the pair's random end weight makes it a cancelling sum and the window's
    tangent keeps binary32 transport rules; the door failed the adjoint while it accepted the random pair, built on
    the same weight, for the same rounding. The pair is now read against the tangent's own linearity residual."""
    run = RoundingTangentMap(eps=1e-5)
    res = _start_pairs(run)
    over = {k: q for k, q in res["start_species"].items() if abs(q["roundings"]) > 4.0}
    assert over, "the rounding tangent must put a start-species pair over the bar of 4"
    for k, q in over.items():
        lin = q["tangent_linearity"]
        assert lin["consistent"] and lin["gap_over_floor"] <= g.RANDOM_PAIR_FLOORS, (k, lin)
        assert q["consistent_with_tangent_rounding"] and q["pass"] and q["verdict"] == g.V.PASS
    assert res["start_species_pass"]
    # every squares and end-species pair stays at the bar, and none of them is read against a residual
    assert all("tangent_linearity" not in q for q in res["end_species"].values())


def test_a_start_species_fault_beyond_the_tangents_rounding_still_fails():
    """A reverse off by 1e-3 on returned start snow, on the same rounding tangent: the gap is far beyond the residual
    and the pair FAILS; an exactly linear tangent (no residual) keeps the plain bar of 4 for a 1e-6 fault."""
    qs = SPECIES.index("qs")
    run = RoundingTangentMap(eps=1e-5, start_spoil={qs: 1e-3})
    res = _start_pairs(run)
    q = res["start_species"]["qs"]
    assert not q["pass"] and q["verdict"] == g.V.FAIL
    assert q["tangent_linearity"]["gap_over_floor"] > g.RANDOM_PAIR_FLOORS
    assert not res["start_species_pass"] and not res["pass"]

    exact = TenSpeciesLinearMap(start_spoil={qs: 1e-6})
    res2 = _start_pairs(exact)
    q2 = res2["start_species"]["qs"]
    assert abs(q2["roundings"]) > 4.0 and not q2["pass"] and not res2["pass"]


def test_proof_holds_start_species_pairs_to_the_bar():
    """Under --proof no start-species pair is read against the residual: one over the bar fails."""
    run = RoundingTangentMap(eps=1e-5)
    xN = _state_10(37)
    d, w = g.random_pair(run.x0, xN, 6)
    res = g.whole_state_transpose(run, d, w, xN, 4.0, proof=True, by_field=True, x0=run.x0)
    over = [q for q in res["start_species"].values() if abs(q["roundings"]) > 4.0]
    assert over and all(not q["pass"] and "tangent_linearity" not in q for q in over)
    assert not res["pass"]
