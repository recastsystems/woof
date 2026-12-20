# SPDX-License-Identifier: Apache-2.0
"""Secondary-field directional checks for the gfs_v17 sensitivity door (CPU).

THE BREAKAGE THIS PREVENTS: a 3 % spoil left the theta ladder passing while momentum sensitivity was 37 % off,
and default sensitivity withheld momentum, density and vapour into sensitivity.UNCHECKED.nc instead of checking
and offering them. Every exported sensitivity field (dJ_dtheta_m, dJ_dqv, dJ_drho, dJ_drho_u, dJ_drho_w) is now
checked independently (two resolved sizes by default, full ladder under --check-all or --proof) and carries its own
verdict: one that could not be judged withholds itself alone, one found wrong refuses them all.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from woof.hex.ad import gfs_v17_door as g
from woof.hex.ad import gfs_v17_verdict as V

NZ, NC, NE = 3, 6, 9
ALL_FIELDS = ["dJ_dqv", "dJ_drho", "dJ_drho_u", "dJ_drho_w", "dJ_dtheta_m"]
SECONDARY = ("dJ_dqv", "dJ_drho", "dJ_drho_u", "dJ_drho_w")


def _x0():
    rng = np.random.default_rng(7)
    rho = 0.8 + 0.4 * rng.random((NZ, NC))
    return {
        "rho": rho,
        "rho_theta": rho * (290.0 + 20.0 * rng.random((NZ, NC))),
        "rho_u": rng.standard_normal((NZ, NE)),
        "rho_w": 0.1 * rng.standard_normal((NZ + 1, NC)),
        "scalars": (1e-3 + 1e-2 * rng.random((NZ, NC)))[None],
    }


def _f32(a):
    return np.asarray(a, np.float32).astype(np.float64)


class _CoupledMap:
    """Smooth nonlinear 5-field map with optional independent per-field adjoint spoils."""

    def __init__(self, *, spoil: dict[str, float] | None = None, zero_field: str | None = None, f32: bool = False):
        self.spoil = dict(spoil or {})
        self.zero_field = zero_field
        self.f32 = bool(f32)

    def forward(self, x):
        rho, rt = x["rho"], x["rho_theta"]
        u_c = x["rho_u"][:, :NC]
        w_c = x["rho_w"][:NZ, :]
        qv = x["scalars"][0]
        rt_out = (rt + 1e-3 * rt * rt / 300.0
                  + 0.30 * u_c + 0.02 * u_c * u_c
                  + 0.50 * w_c + 0.06 * w_c * w_c
                  + 70.0 * qv + 50.0 * qv * qv)
        out = {
            "rho": rho.copy(),
            "rho_theta": rt_out,
            "rho_u": x["rho_u"].copy(),
            "rho_w": x["rho_w"].copy(),
            "scalars": x["scalars"].copy(),
        }
        if self.f32:
            out = {k: _f32(v) for k, v in out.items()}
        return out

    def adjoint(self, x, w):
        rt = x["rho_theta"]
        u_c = x["rho_u"][:, :NC]
        w_c = x["rho_w"][:NZ, :]
        qv = x["scalars"][0]
        wrt = w["rho_theta"]
        g_out = {
            "rho": w["rho"].copy(),
            "rho_theta": wrt * (1.0 + 2e-3 * rt / 300.0),
            "rho_u": w["rho_u"].copy(),
            "rho_w": w["rho_w"].copy(),
            "scalars": w["scalars"].copy(),
        }
        g_out["rho_u"][:, :NC] += (0.30 + 0.04 * u_c) * wrt
        g_out["rho_w"][:NZ, :] += (0.50 + 0.12 * w_c) * wrt
        g_out["scalars"][0] += (70.0 + 100.0 * qv) * wrt

        field_to_slot = {
            "dJ_drho": ("rho", None),
            "dJ_drho_u": ("rho_u", None),
            "dJ_drho_w": ("rho_w", None),
            "dJ_dqv": ("scalars", 0),
        }
        for fname, delta in self.spoil.items():
            key, idx = field_to_slot[fname]
            if idx is None:
                g_out[key] = g_out[key] * (1.0 + delta)
            else:
                g_out[key][idx] = g_out[key][idx] * (1.0 + delta)
        if self.zero_field is not None:
            key, idx = field_to_slot[self.zero_field]
            if idx is None:
                g_out[key] = np.zeros_like(g_out[key])
            else:
                g_out[key][idx] = 0.0
        return g_out


class _SensRun:
    def __init__(self, model: _CoupledMap, out: Path, *, check_precision: str = "f32"):
        self.model = model
        self.door = "sensitivity"
        self.out = out
        self.x0 = {k: _f32(v) for k, v in _x0().items()} if model.f32 else _x0()
        self.precision = "f32" if model.f32 else "f64"
        self.check_precision = check_precision
        self.levels, self.steps, self.dt, self.column = NZ, 2, 720.0, None
        self.mesh = {"mesh": "toy5"}
        self.geometry = {}
        self.case = {"start_time": datetime(2024, 5, 21)}
        self.receipts: list[dict] = []
        self.forwards = 0

    def forward(self):
        self.xN = self.model.forward(self.x0)
        return self.xN

    f64_parity = None

    def check_base(self, jf, j0, xN, **kw):
        if self.check_precision == "f64":
            self.f64_parity = {"within": True}
            xN = self.nudged({k: np.zeros_like(v) for k, v in self.x0.items()}, 0.0)
            self.forwards -= 1
            return jf(xN), xN
        return j0, xN

    def start_of(self, d, h):
        if self.check_precision == "f64":
            self.small_sizes = getattr(self, "small_sizes", 0) + 1
            return g.axpy_f64(self.x0, h, d)
        x = g.axpy(self.x0, h, d)
        return {k: _f32(v) for k, v in x.items()} if self.model.f32 else x

    def nudged(self, d, h):
        self.forwards += 1
        x, kept = self.start_of(d, h), self.model.f32
        self.model.f32 = kept and self.check_precision != "f64"
        try:
            return self.model.forward(x)
        finally:
            self.model.f32 = kept

    def adjoint(self, seed):
        return self.model.adjoint(self.x0, {k: np.asarray(v, np.float64) for k, v in seed.items()})

    def receipt(self, extra):
        self.receipts.append(json.loads(json.dumps(extra, default=str)))
        return self.out / "receipt.json"


def _args(**kw):
    base = {"metric": None, "seed": None, "dot_directions": 1, "taylor": None, "no_map": True, "map_level": None,
            "proof": False, "check_all": False}
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def sens_env(monkeypatch):
    from woof.hex import ad_doors as D
    written: dict[str, list[str]] = {}
    monkeypatch.setattr(g, "region_weights", lambda run, args, door: (np.ones(NC), "toy5", [0, 1]))
    def save(path, fields, attrs, coords=None):
        import re
        p = Path(path)
        name = re.sub(r"\.[^.]+\.tmp(?=\.nc$)", "", p.name.lstrip("."))
        written[name] = sorted(fields)
        p.write_bytes(b"nc")
    monkeypatch.setattr(D, "write_mesh_fields", save)
    monkeypatch.setattr(D, "mesh_coordinates", lambda geometry: None)
    return written


def test_clean_default_offers_all_five_fields_in_16_extra_forwards(sens_env, tmp_path, capsys):
    """Default sensitivity checks all 4 secondary fields at two resolved sizes (16 extra forwards total),
    offers all 5 fields in sensitivity.nc with overall AGREES TO FIRST ORDER, exit 0; --check-all and --proof
    run full ladders on all 5 fields and earn PASS."""
    r = _SensRun(_CoupledMap(), tmp_path)
    code = g._sensitivity(r, _args())
    capsys.readouterr()
    doc = r.receipts[-1]
    assert code == 0 and doc["check"]["verdict"] == V.AGREES and doc["check"]["offered"] is True
    assert sorted(doc["outputs"]["offered"]) == ALL_FIELDS
    assert doc["outputs"]["withheld"] == [] and doc["outputs"]["unchecked"] is None
    assert sens_env["sensitivity.nc"] == ALL_FIELDS
    theta_fwds = 2 * len(doc["check"]["taylor"]["rows"])
    assert r.forwards == theta_fwds + 4 * 4     # exactly 2 forward pairs (4 forwards) per secondary field!
    for f in SECONDARY:
        assert doc["check"]["fields"][f]["verdict"] == V.AGREES
        assert len(doc["check"]["fields"][f]["rows"]) == 2

    # --proof implies --check-all: full ladders on all 5 fields, PASS, exit 0
    sens_env.clear()
    (tmp_path / "sensitivity.nc").unlink()
    r_proof = _SensRun(_CoupledMap(), tmp_path)
    code_p = g._sensitivity(r_proof, _args(proof=True))
    capsys.readouterr()
    assert code_p == 0 and r_proof.receipts[-1]["check"]["verdict"] == V.PASS
    assert sens_env["sensitivity.nc"] == ALL_FIELDS
    assert all(r_proof.receipts[-1]["check"]["fields"][f]["mode"] == "ladder" for f in ALL_FIELDS)


@pytest.mark.parametrize("field", SECONDARY)
@pytest.mark.parametrize("delta", (0.03, 0.37))
@pytest.mark.parametrize("mode", ("default", "check_all", "proof"))
def test_spoil_on_any_secondary_field_fails_in_all_modes(sens_env, tmp_path, capsys, field, delta, mode):
    """Independent 3 % and 37 % spoils on momentum (dJ_drho_u, dJ_drho_w), density (dJ_drho), or vapour (dJ_dqv)
    while dJ_dtheta_m stays exact must FAIL that field and the overall sensitivity door in default, --check-all,
    and --proof modes."""
    r = _SensRun(_CoupledMap(spoil={field: delta}), tmp_path)
    kw = {"check_all": mode == "check_all", "proof": mode == "proof"}
    code = g._sensitivity(r, _args(**kw))
    capsys.readouterr()
    doc = r.receipts[-1]
    assert code == 3 and doc["check"]["verdict"] == V.FAIL and doc["check"]["offered"] is False
    assert doc["check"]["fields"]["dJ_dtheta_m"]["verdict"] == V.PASS
    assert doc["check"]["fields"][field]["verdict"] == V.FAIL
    assert doc["outputs"]["offered"] == [] and doc["check"]["offered_fields"] == []
    assert sorted(doc["outputs"]["withheld"]) == ALL_FIELDS
    assert field not in doc["outputs"]["field_passed"] and len(doc["outputs"]["field_passed"]) == 4
    assert not (tmp_path / "sensitivity.nc").exists()
    assert (tmp_path / "sensitivity.FAILED-CHECK.nc").is_file()
    assert not (tmp_path / "sensitivity.UNCHECKED.nc").exists()


def test_zeroed_out_coupled_gradient_fails_via_deterministic_probe(sens_env, tmp_path, capsys):
    """A bug that zeros out dJ_drho_u when the forward genuinely depends on rho_u must FAIL (never silently pass)."""
    for mode_kw in ({}, {"check_all": True}, {"proof": True}):
        r = _SensRun(_CoupledMap(zero_field="dJ_drho_u"), tmp_path)
        code = g._sensitivity(r, _args(**mode_kw))
        capsys.readouterr()
        assert code == 3 and r.receipts[-1]["check"]["fields"]["dJ_drho_u"]["verdict"] == V.FAIL
        assert not (tmp_path / "sensitivity.nc").exists()
        for p in tmp_path.glob("sensitivity*.nc"):
            p.unlink()


class _ScalarProbeRun:
    """Minimal 1-D synthetic run for testing check_secondary_field on exact analytic scalar maps J(h)."""

    def __init__(self, j_fn, *, slope=1.0, floor=1e-12, f32=False, unequal_step=False, top=1.0,
                 x0_val=1.0, check_precision="f32"):
        self.j_fn = j_fn
        self.slope = float(slope)
        self.floor = float(floor)
        self.f32 = bool(f32)
        self.unequal_step = bool(unequal_step)
        self.top = float(top)
        self.precision = "f32" if f32 else "f64"
        self.check_precision = check_precision
        self.f64_parity = {"within": True} if check_precision == "f64" else None
        self.x0 = {"rho_u": np.array([[x0_val]], dtype=np.float32 if f32 else np.float64)}
        self.forwards = 0

    def start_of(self, d, h):
        x0 = self.x0["rho_u"]
        delta = h * d["rho_u"]
        if self.unequal_step:
            # Represent asymmetric rounding: +h moves 1.005*h, -h moves -0.995*h.
            delta = (1.005 if h > 0 else 0.995) * delta
        out = np.asarray(x0, np.float64) + delta
        if self.f32:
            out = out.astype(np.float32)
        return {"rho_u": out}

    def nudged(self, d, h):
        self.forwards += 1
        x = self.start_of(d, h)
        # Map scalar displacement back to effective h along d["rho_u"]
        dx = float(np.asarray(x["rho_u"], np.float64).item() - float(np.asarray(self.x0["rho_u"], np.float64).item()))
        scale = float(d["rho_u"].item())
        h_eff = dx / scale if scale != 0.0 else 0.0
        return {"J": float(self.j_fn(h_eff))}


def _run_secondary(monkeypatch, run: _ScalarProbeRun, *, grad_val: float = 1.0, bar: float = 0.01):
    # Choose t so vdot(d, gf) == run.slope * (FIELD_STEP * rms(x0)) * |grad_val| -> normalize grad_val directly.
    t = np.array([[grad_val]], dtype=np.float64)
    monkeypatch.setattr(V, "noise_floor", lambda seed, xN, cprec: run.floor)
    return g.check_secondary_field(run, "dJ_drho_u", ("rho_u", None), t, lambda st: st["J"],
                                   float(run.j_fn(0.0)), {}, {}, bar, run.top)


def test_odd_cubic_cancellation_is_caught_and_fails(monkeypatch):
    """J(h) = 1.03*S*h - 0.03*S*h^3 / h1^2 gives ratio=1.000 and asymmetry=0 at h1=1e-4, fooling any 1-pair
    screen, yet two sizes + third-size confirmation expose r(h1/sqrt10)=1.027 and r(h1/10)=1.0297 -> FAIL."""
    S = g.FIELD_STEP * 1.0   # d = FIELD_STEP * rms(x0=1), gf = 1 -> slope S = FIELD_STEP
    h1 = 1e-4
    j = lambda h: 1.03 * S * h - 0.03 * S * (h ** 3) / (h1 ** 2)
    run = _ScalarProbeRun(j, slope=S, floor=1e-14)
    doc = _run_secondary(monkeypatch, run)
    assert doc["verdict"] == V.FAIL
    assert len(doc["rows"]) == 3
    assert abs(doc["rows"][0]["ratio"] - 1.0) < 1e-9 and doc["rows"][0]["asymmetry"] < 1e-9
    assert doc["rows"][1]["ratio"] > 1.025 and doc["rows"][2]["ratio"] > 1.029


def test_high_asymmetry_kink_is_not_judgeable(monkeypatch):
    """A kink J(h) = S*h + 0.05*S*|h| has ratio=1.000 but asymmetry=0.05 > 0.02 -> NOT JUDGEABLE."""
    S = g.FIELD_STEP
    run = _ScalarProbeRun(lambda h: S * h + 0.05 * S * abs(h), slope=S, floor=1e-14)
    doc = _run_secondary(monkeypatch, run)
    assert doc["verdict"] == V.NOT_JUDGEABLE and "asymmetry" in doc["reason"]


def test_nonlinear_coarse_size_superseded_by_two_agreeing_smaller_sizes(monkeypatch):
    """Coarse h1 has high asymmetry (>0.02) and misses, triggering h3 = h2/sqrt(10); the two smallest sizes
    agree cleanly -> AGREES TO FIRST ORDER, while all 3 observations (including coarse h1) are retained."""
    S = g.FIELD_STEP
    # Choose floor so h1 = 4*floor/(0.01*S) = 0.1; quadratic term 0.8*S*h^2 gives asym(0.1) = 0.08 > 0.02,
    # asym(0.0316) = 0.025 > 0.02? Wait: use 0.45*S*h^2 so asym(0.1)=0.045 (>0.02), asym(0.0316)=0.014 (<=0.02),
    # asym(0.01)=0.0045 (<=0.02), and q(0.01) = 0.0025 * 10 = 0.025? Keep floor small enough that 0.01 resolves!
    # Put cubic + quadratic so h1=1e-4 fails asymmetry (0.04) while h2=3.16e-5 (0.0126) and h3=1e-5 (0.004) agree!
    j = lambda h: S * h + 400.0 * S * h * h
    run = _ScalarProbeRun(j, slope=S, floor=1e-14)
    doc = _run_secondary(monkeypatch, run)
    assert doc["verdict"] == V.AGREES
    assert len(doc["rows"]) == 3                           # coarse h1 is retained, never concealed
    assert doc["rows"][0]["asymmetry"] > 0.02
    assert len(doc["judged_sizes"]) == 2 and max(doc["judged_sizes"]) < doc["rows"][0]["h"]


def test_steady_miss_unsteady_miss_and_lone_resolved_size(monkeypatch):
    S = g.FIELD_STEP
    # Steady miss (4 % off): FAIL in 2 sizes (4 forwards)
    run_miss = _ScalarProbeRun(lambda h: 1.04 * S * h, slope=S, floor=1e-14)
    doc_miss = _run_secondary(monkeypatch, run_miss)
    assert doc_miss["verdict"] == V.FAIL and run_miss.forwards == 4

    # Unsteady miss (ratio changes by > 0.02 at every consecutive pair of sizes): NOT JUDGEABLE
    def unsteady(h):
        if abs(h) > 5e-5:
            fac = 1.03
        elif abs(h) > 2e-5:
            fac = 0.96
        else:
            fac = 1.05
        return fac * S * h
    run_u = _ScalarProbeRun(unsteady, slope=S, floor=1e-14)
    doc_u = _run_secondary(monkeypatch, run_u)
    assert doc_u["verdict"] == V.NOT_JUDGEABLE

    # Lone resolved size: only h = top resolves (q = 0.006 < 0.01 at h=1, q = 0.019 >= 0.01 at h=1/sqrt10)
    run_lone = _ScalarProbeRun(lambda h: S * h, slope=S, floor=0.006 * S, top=1.0)
    doc_lone = _run_secondary(monkeypatch, run_lone)
    assert doc_lone["verdict"] == V.NOT_JUDGEABLE and len(doc_lone["rows"]) == 1 and "only 1 distinct resolved" in doc_lone["reason"]


def test_unequal_represented_steps_f32_quantization_f64_start_and_top_clipping(monkeypatch):
    S = g.FIELD_STEP
    # Unequal represented steps (+1.005*h, -0.995*h): asymmetry subtracts p_+ and p_- cleanly -> AGREES!
    run_uneq = _ScalarProbeRun(lambda h: S * h, slope=S, floor=1e-14, unequal_step=True)
    doc_uneq = _run_secondary(monkeypatch, run_uneq)
    assert doc_uneq["verdict"] == V.AGREES and all(r["asymmetry"] < 1e-9 for r in doc_uneq["rows"])

    # f32 rounded-away step at h_star=1e-4 (since 1e-4 * FIELD_STEP = 3.3e-7 < 0.5*eps32? Actually at x0=100,
    # 1e-4 * FIELD_STEP * 100 = 3.3e-5, ulp(100) = 7.6e-6; at x0=1 and small step it quantizes away -> searches upward!)
    run_f32 = _ScalarProbeRun(lambda h: S * h, slope=S, floor=1e-8 * S, f32=True, x0_val=1.0)
    # At h=1e-4, delta = 3.33e-7 (about 2.8 ulp of 1.0 in f32 -> survives); test a smaller h or tiny floor where
    # h_star=1e-4 resolves at h1=1e-4 and h2=3.16e-5 (delta=1.05e-7 -> ~1 ulp, unequal or rounded!)
    doc_f32 = _run_secondary(monkeypatch, run_f32)
    assert doc_f32["verdict"] == V.AGREES and all(r["p_plus"] > 0 and r["p_minus"] < 0 for r in doc_f32["rows"])

    # f64 starting-size selection: floor=1e-15 -> h_star == 1e-4
    run_f64 = _ScalarProbeRun(lambda h: S * h, slope=S, floor=1e-15, check_precision="f64")
    doc_f64 = _run_secondary(monkeypatch, run_f64)
    assert doc_f64["h_star"] == pytest.approx(1e-4) and doc_f64["verdict"] == V.AGREES

    # Top clipping on BOTH sides of the resolution threshold:
    # (a) H*S*b <= F (floor = 0.02*S -> q(1.0) = 0.02 >= 0.01) -> NOT JUDGEABLE with 0 forwards!
    run_unres = _ScalarProbeRun(lambda h: S * h, slope=S, floor=0.02 * S, top=1.0)
    doc_unres = _run_secondary(monkeypatch, run_unres)
    assert doc_unres["verdict"] == V.NOT_JUDGEABLE and run_unres.forwards == 0
    # (b) Quarter-bar target 4*F/(b*S) > H (e.g. floor = 0.005*S -> 4F/(bS) = 2.0 > 1.0, clipped to H=1.0),
    # yet realized top step still resolves (q(1.0) = 0.005 < 0.01) -> evaluated (1 resolved size -> NOT JUDGEABLE)
    run_clip_ok = _ScalarProbeRun(lambda h: S * h, slope=S, floor=0.005 * S, top=1.0)
    doc_clip_ok = _run_secondary(monkeypatch, run_clip_ok)
    assert doc_clip_ok["h_star"] == pytest.approx(1.0) and len(doc_clip_ok["rows"]) == 1 and doc_clip_ok["verdict"] == V.NOT_JUDGEABLE


def test_sensitivity_fields_overall_never_returns_pass_with_incomplete_coverage():
    """Override of multipliers_overall: theta PASS + qv NOT JUDGEABLE must yield NOT JUDGEABLE and exit 4."""
    checks = {
        "dJ_dtheta_m": {"verdict": V.PASS},
        "dJ_drho": {"verdict": V.PASS},
        "dJ_drho_u": {"verdict": V.PASS},
        "dJ_drho_w": {"verdict": V.PASS},
        "dJ_dqv": {"verdict": V.NOT_JUDGEABLE},
    }
    verdict, offered, withheld = V.sensitivity_fields_overall(checks, proof=False)
    assert verdict == V.NOT_JUDGEABLE and withheld == ["dJ_dqv"] and "dJ_dqv" not in offered
    assert V.EXIT[verdict] == 4

    # Under --proof: AGREES TO FIRST ORDER is NOT offered and yields NOT JUDGEABLE.
    checks_ag = {**checks, "dJ_dqv": {"verdict": V.AGREES}}
    v_def, off_def, wh_def = V.sensitivity_fields_overall(checks_ag, proof=False)
    assert v_def == V.AGREES and len(off_def) == 5 and wh_def == []
    v_prf, off_prf, wh_prf = V.sensitivity_fields_overall(checks_ag, proof=True)
    assert v_prf == V.NOT_JUDGEABLE and wh_prf == ["dJ_dqv"] and "dJ_dqv" not in off_prf

    # FAIL always dominates NOT JUDGEABLE.
    checks_fail = {**checks, "dJ_drho_u": {"verdict": V.FAIL}}
    v_f, _, _ = V.sensitivity_fields_overall(checks_fail, proof=False)
    assert v_f == V.FAIL

    # Missing required field or unknown verdict string cannot yield PASS.
    v_miss, off_m, wh_m = V.sensitivity_fields_overall({"dJ_dtheta_m": {"verdict": V.PASS}}, required=ALL_FIELDS)
    assert v_miss == V.NOT_JUDGEABLE and len(wh_m) == 4 and off_m == ["dJ_dtheta_m"]
    v_unk, _, wh_u = V.sensitivity_fields_overall({"dJ_dtheta_m": {"verdict": "BOGUS"}}, required=["dJ_dtheta_m"])
    assert v_unk == V.NOT_JUDGEABLE and wh_u == ["dJ_dtheta_m"]

    # ``lead``, as the door calls it: the temperature's own check decides, an unjudged field withholds itself alone
    lead = lambda c, **kw: V.sensitivity_fields_overall(c, required=ALL_FIELDS, lead="dJ_dtheta_m", **kw)
    v, off, held = lead({**checks, "dJ_dtheta_m": {"verdict": V.AGREES}})
    assert v == V.AGREES and held == ["dJ_dqv"] and len(off) == 4
    assert lead({**checks, "dJ_dtheta_m": {"verdict": V.NOT_JUDGEABLE}})[0] == V.NOT_JUDGEABLE
    assert lead({"dJ_dtheta_m": {"verdict": V.AGREES}})[:2] == (V.AGREES, ["dJ_dtheta_m"])
    assert lead(checks_fail)[0] == V.FAIL and lead(checks, proof=True)[0] == V.NOT_JUDGEABLE


def test_duplicate_represented_endpoints_correct_zero_cubic_zero_rms_nonfinite_and_exporter_spoil(
    monkeypatch, sens_env, tmp_path, capsys
):
    """P1-C1 through P1-C5 regressions:
    - Duplicate represented f32 input pairs (u=2^-149, x0=360u, h*=0.8, H=1 -> both x0 +/- u) -> NOT JUDGEABLE;
    - Correct zero derivative with cubic curvature J(t) = t^3 -> NOT JUDGEABLE (not false FAIL);
    - Zero input-field RMS -> NOT JUDGEABLE (never invents unit amplitude);
    - Non-finite forward -> NOT JUDGEABLE with strict RFC-8259 JSON (no bare NaN/Inf);
    - Exporter-boundary spoil (scaling f32 payload in _sensitivity_fields) -> FAIL;
    - Stale .UNCHECKED.nc is removed on a subsequent clean run offering all fields."""
    # (1) Duplicate represented endpoints in f32 subnormals
    u = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
    x0_sub = np.float32(360.0 * u)
    # With x0=360u, d=x0/300=1.2u: at h=0.8 (delta=0.96u -> rounds to 1u) AND at h=1.0 (delta=1.2u -> rounds to 1u)!
    run_dup = _ScalarProbeRun(lambda h: g.FIELD_STEP * float(x0_sub) * h, slope=g.FIELD_STEP * float(x0_sub),
                              floor=0.002 * g.FIELD_STEP * float(x0_sub), f32=True, x0_val=float(x0_sub), top=1.0)
    doc_dup = _run_secondary(monkeypatch, run_dup)
    assert doc_dup["verdict"] == V.NOT_JUDGEABLE
    assert len(doc_dup["rows"]) == 1   # duplicate state_digest rejected!

    # (2) Correct zero derivative with cubic curvature J(t) = t^3 -> NOT JUDGEABLE (not false FAIL)
    run_zero_cubic = _ScalarProbeRun(lambda h: (h ** 3), slope=0.0, floor=1e-9, top=1.0)
    doc_zc = _run_secondary(monkeypatch, run_zero_cubic, grad_val=0.0)
    assert doc_zc["verdict"] == V.NOT_JUDGEABLE and "higher-order curvature" in doc_zc["reason"]

    # (3) Zero input-field RMS -> NOT JUDGEABLE (zero forwards)
    run_zrms = _ScalarProbeRun(lambda h: h, slope=1.0, floor=1e-12, x0_val=0.0)
    doc_zrms = _run_secondary(monkeypatch, run_zrms)
    assert doc_zrms["verdict"] == V.NOT_JUDGEABLE and run_zrms.forwards == 0

    # (4) Non-finite forward -> NOT JUDGEABLE + strict JSON
    run_nan = _ScalarProbeRun(lambda h: (0.0 if h == 0.0 else float("nan")), slope=g.FIELD_STEP, floor=1e-14)
    doc_nan = _run_secondary(monkeypatch, run_nan)
    assert doc_nan["verdict"] == V.NOT_JUDGEABLE
    json.dumps(doc_nan, allow_nan=False)

    # (5) Exporter-boundary spoil (scaling dJ_drho_u in _sensitivity_fields only) -> caught and FAILS!
    orig_sf = g._sensitivity_fields
    def spoiled_exporter(r, x0, grad):
        f = orig_sf(r, x0, grad)
        arr, u_str, desc, loc = f["dJ_drho_u"]
        f["dJ_drho_u"] = ((arr * np.float32(1.37)).astype(np.float32), u_str, desc, loc)
        return f
    with monkeypatch.context() as m:
        m.setattr(g, "_sensitivity_fields", spoiled_exporter)
        r_exp = _SensRun(_CoupledMap(), tmp_path)
        code_exp = g._sensitivity(r_exp, _args())
        capsys.readouterr()
        assert code_exp == 3 and r_exp.receipts[-1]["check"]["fields"]["dJ_drho_u"]["verdict"] == V.FAIL
        assert r_exp.receipts[-1]["outputs"]["offered"] == []
        assert not (tmp_path / "sensitivity.nc").exists()
        assert (tmp_path / "sensitivity.FAILED-CHECK.nc").is_file()

    # (6) Stale .UNCHECKED.nc is cleaned up on subsequent clean run offering all fields
    (tmp_path / "sensitivity.UNCHECKED.nc").write_text("stale", encoding="utf-8")
    r_clean = _SensRun(_CoupledMap(), tmp_path)
    code_c = g._sensitivity(r_clean, _args())
    capsys.readouterr()
    assert code_c == 0 and (tmp_path / "sensitivity.nc").is_file()
    assert not (tmp_path / "sensitivity.UNCHECKED.nc").exists()


def test_reaudit_c_digests_strict_grid_quadratic_zero_overflow_elementwise_and_omission(
    monkeypatch, sens_env, tmp_path, capsys
):
    """Regressions for all Problem C re-audit findings:
    (1) Duplicate rows without state_digest in directional_field_verdict -> NOT JUDGEABLE;
    (2) h* = 0.6 with H = 1.0 selects strictly on-grid H / sqrt(10)**k sizes (never off-grid);
    (3) Smooth quadratic J(x) = (x1 - 1)^2 at f32 x0 = (1.0, 0.375) with true zero derivative -> NOT JUDGEABLE (not FAIL);
    (4) Finite forward overflow J+=1e308, J-=-1e308 in _zero_gradient_probe -> NOT JUDGEABLE (not TypeError);
    (5) Elementwise sign flip [1, 1e-8] vs [1, -1e-8] in exported f32 payload -> FAIL;
    (6) Exporter omitting secondary fields (returning only dJ_dtheta_m) -> FAIL, exit 3, no sensitivity.nc."""
    # (1) Duplicate rows lacking state_digest cannot earn AGREES TO FIRST ORDER
    row_no_dig = {"h": 1e-4, "ratio": 1.0, "q": 1e-4, "asymmetry": 0.0, "resolved": True}
    v_nodig = V.directional_field_verdict([row_no_dig, dict(row_no_dig)], 0.01)
    assert v_nodig["verdict"] == V.NOT_JUDGEABLE
    v_nodig2 = V.directional_field_verdict([row_no_dig, {**row_no_dig, "h": 3e-4}], 0.01)
    assert v_nodig2["verdict"] == V.NOT_JUDGEABLE

    # (2) h* = 0.6 with H = 1.0 -> strictly on the h* * sqrt(10)**m <= H grid (0.6 and 0.6/sqrt(10), never 1.0!)
    S = g.FIELD_STEP
    run_grid = _ScalarProbeRun(lambda h: S * h, slope=S, floor=0.0015 * S, top=1.0)
    doc_grid = _run_secondary(monkeypatch, run_grid)
    assert doc_grid["h_star"] == pytest.approx(0.6)
    assert doc_grid["verdict"] == V.AGREES
    sqrt10 = math.sqrt(10.0)
    hs_got = sorted((r["h"] for r in doc_grid["rows"]), reverse=True)
    assert hs_got == pytest.approx([0.6, 0.6 / sqrt10], rel=1e-9)

    # (3) Smooth quadratics with true zero derivative at f32 powers of two -> NOT JUDGEABLE (never FAIL!)
    class _QuadF32ZeroRun:
        precision = "f32"
        check_precision = "f32"
        f64_parity = None
        def __init__(self, x0_pair, c_y):
            self.x0 = {"rho_u": np.array([x0_pair], dtype=np.float32)}
            self.c_y = float(c_y)
        def start_of(self, d, h):
            return {"rho_u": (self.x0["rho_u"].astype(np.float64) + h * d["rho_u"]).astype(np.float32)}
        def nudged(self, d, h):
            x = self.start_of(d, h)["rho_u"].astype(np.float64)
            x0 = self.x0["rho_u"].astype(np.float64)
            dx = x[0, 0] - x0[0, 0]
            dy = x[0, 1] - x0[0, 1]
            return {"J": float(dx * dx - self.c_y * dy * dy)}

    monkeypatch.setattr(V, "noise_floor", lambda seed, xN, cprec: 1e-16)
    for x0_pair, c_y in (((1.0, 0.375), 0.0), ((1.0, 431.0 / 512.0), 1.52341211)):
        doc_quad = g.check_secondary_field(_QuadF32ZeroRun(x0_pair, c_y), "dJ_drho_u", ("rho_u", None),
                                           np.zeros((1, 2), np.float64), lambda st: st["J"], 0.0, {}, {}, 0.01, 1.0)
        assert doc_quad["verdict"] == V.NOT_JUDGEABLE

    # (4) Finite forward values J+=1e308, J-=-1e308 overflow subtraction -> NOT JUDGEABLE (no TypeError)
    run_ovf = _ScalarProbeRun(lambda h: (0.0 if h == 0.0 else (1e308 if h > 0 else -1e308)),
                              slope=0.0, floor=1e-12, top=1.0)
    doc_ovf = _run_secondary(monkeypatch, run_ovf, grad_val=0.0)
    assert doc_ovf["verdict"] == V.NOT_JUDGEABLE
    json.dumps(doc_ovf, allow_nan=False)

    # (5) Elementwise sign flip [1.0, 1e-8] vs [1.0, -1e-8], FLT_MAX vs 1.0, AND subnormal 2^-149 vs 2^-126 -> FAIL
    raw_g = {"rho_u": np.array([[1.0, 1e-8]], dtype=np.float64)}
    bad_fields = {"dJ_drho_u": (np.array([[1.0, -1e-8]], dtype=np.float32), "u", "d", "edge")}
    val_t, val_err = g._validate_exported_payload("dJ_drho_u", ("rho_u", None), raw_g, bad_fields)
    assert val_t is None and val_err is not None and val_err["verdict"] == V.FAIL
    flt_max = float(np.finfo(np.float32).max)
    raw_max = {"rho_u": np.array([[flt_max]], dtype=np.float64)}
    bad_max = {"dJ_drho_u": (np.array([[1.0]], dtype=np.float32), "u", "d", "edge")}
    vt2, ve2 = g._validate_exported_payload("dJ_drho_u", ("rho_u", None), raw_max, bad_max)
    assert vt2 is None and ve2 is not None and ve2["verdict"] == V.FAIL
    sub32 = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
    tiny32 = float(np.finfo(np.float32).tiny)
    vt3, ve3 = g._validate_exported_payload(
        "dJ_drho_u", ("rho_u", None),
        {"rho_u": np.array([[sub32]], dtype=np.float64)},
        {"dJ_drho_u": (np.array([[tiny32]], dtype=np.float32), "u", "d", "edge")},
    )
    assert vt3 is None and ve3 is not None and ve3["verdict"] == V.FAIL
    vt4, ve4 = g._validate_exported_payload(
        "dJ_drho_u", ("rho_u", None),
        {"rho_u": np.array([[1.0, 2.0 ** -200]], dtype=np.float64)},
        {"dJ_drho_u": (np.array([[1.0, -sub32]], dtype=np.float32), "u", "d", "edge")},
    )
    assert vt4 is None and ve4 is not None and ve4["verdict"] == V.FAIL

    # (5b) Strict cap H=1.0 never overshoots, and J(t) = 5t^3-4t^5 & 21t^3-84t^5+64t^7 stay NOT JUDGEABLE
    h_near = 1.0000000000005 / math.sqrt(10.0)
    run_cap = _ScalarProbeRun(lambda h: S * h, slope=S, floor=(h_near * 0.01 * S) / 4.0, top=1.0)
    doc_cap = _run_secondary(monkeypatch, run_cap)
    assert all(row["h"] <= 1.0 for row in doc_cap["rows"])
    for odd_poly in (
        lambda h: 5.0 * (h ** 3) - 4.0 * (h ** 5),
        lambda h: 21.0 * (h ** 3) - 84.0 * (h ** 5) + 64.0 * (h ** 7),
    ):
        run_poly = _ScalarProbeRun(odd_poly, slope=0.0, floor=1e-12, top=1.0)
        doc_p = _run_secondary(monkeypatch, run_poly, grad_val=0.0)
        assert doc_p["verdict"] == V.NOT_JUDGEABLE

    # (6) Exporter omission, unexpected extra field, 1-D theta with no_map=False, empty tuple (), 5-tuple,
    # and failing diagnostic/map cleanup -> ALL yield FAIL, exit 3, remove sensitivity.nc, and write receipt!
    orig_sf = g._sensitivity_fields
    for bad_fn, no_map in (
        (lambda r, x0, grad: {"dJ_dtheta_m": orig_sf(r, x0, grad)["dJ_dtheta_m"]}, True),
        (lambda r, x0, grad: {**orig_sf(r, x0, grad), "bogus_field": orig_sf(r, x0, grad)["dJ_drho"]}, True),
        (lambda r, x0, grad: {**orig_sf(r, x0, grad), "dJ_dtheta_m": (np.ones(4, np.float32), "u", "d", "cell")}, False),
        (lambda r, x0, grad: {**orig_sf(r, x0, grad), "dJ_drho_u": ()}, True),
        (lambda r, x0, grad: {**orig_sf(r, x0, grad), "dJ_drho_u": orig_sf(r, x0, grad)["dJ_drho_u"] + ("extra",)}, True),
    ):
        (tmp_path / "sensitivity.nc").write_bytes(b"stale")
        with monkeypatch.context() as m:
            m.setattr(g, "_sensitivity_fields", bad_fn)
            r_bad = _SensRun(_CoupledMap(), tmp_path)
            code_bad = g._sensitivity(r_bad, _args(no_map=no_map))
            capsys.readouterr()
            assert code_bad == 3 and r_bad.receipts[-1]["check"]["verdict"] == V.FAIL
            assert r_bad.receipts[-1]["outputs"]["offered"] == []
            assert not (tmp_path / "sensitivity.nc").exists()
            json.dumps(r_bad.receipts[-1], allow_nan=False)

    # Diagnostic writer crash on a failing run still deletes sensitivity.nc and writes the failure receipt!
    from woof.hex import ad_doors as D
    (tmp_path / "sensitivity.nc").write_bytes(b"stale")
    with monkeypatch.context() as m:
        m.setattr(D, "write_mesh_fields", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
        r_crash = _SensRun(_CoupledMap(spoil={"dJ_drho_u": 0.37}), tmp_path)
        code_cr = g._sensitivity(r_crash, _args())
        capsys.readouterr()
        assert code_cr == 3 and r_crash.receipts[-1]["check"]["verdict"] == V.FAIL
        assert not (tmp_path / "sensitivity.nc").exists()
        assert "diagnostic_write_error" in r_crash.receipts[-1]["outputs"]



def _reach(monkeypatch, run, *, bar: float = 0.01, reach=g.FIELD_REACH):
    monkeypatch.setattr(V, "noise_floor", lambda seed, xN, cprec: run.floor)
    return g.check_secondary_field(run, "dJ_drho_u", ("rho_u", None), np.array([[1.0]]), lambda st: st["J"],
                                   float(run.j_fn(0.0)), {}, {}, bar, run.top, reach=reach)


@pytest.mark.parametrize("smallest_resolved", [0.4738, 3.925])
def test_a_field_with_under_two_sizes_up_to_the_first_is_read_at_larger_ones(monkeypatch, smallest_resolved):
    """The 120 km surface-pressure aim: vapour resolves from h 0.47 and vertical momentum from 3.9, so the sizes up to
    1 held one and none, and a right gradient was withheld. Read at the next larger sizes it is offered; without the
    reach it is withheld as before."""
    S = g.FIELD_STEP
    floor = smallest_resolved * 0.01 * S
    before = _reach(monkeypatch, _ScalarProbeRun(lambda h: S * h, slope=S, floor=floor), reach=None)
    assert before["verdict"] == V.NOT_JUDGEABLE
    run = _ScalarProbeRun(lambda h: S * h, slope=S, floor=floor)
    doc = _reach(monkeypatch, run)
    assert doc["verdict"] == V.AGREES and run.forwards == 4
    assert max(doc["judged_sizes"]) > 1.0 and max(doc["judged_sizes"]) <= g.FIELD_REACH
    assert all(row["q"] < 0.01 for row in doc["rows"])            # every size read is resolved to the same bar
    assert doc["reach"]["first_size"] == 1.0 and "larger ones were read" in doc["reason"]


def test_the_reach_never_offers_a_derivative_outside_the_bar(monkeypatch):
    S = g.FIELD_STEP
    floor = 3.925 * 0.01 * S
    for off in (0.97, 1.03, 1.37, 0.0):
        doc = _reach(monkeypatch, _ScalarProbeRun(lambda h, off=off: off * S * h, slope=S, floor=floor))
        assert doc["verdict"] == V.NOT_JUDGEABLE, off             # not offered; and not called wrong at these sizes
    bent = _reach(monkeypatch, _ScalarProbeRun(lambda h: S * h * (1.0 + 0.004 * h * h), slope=S, floor=floor))
    assert bent["verdict"] == V.NOT_JUDGEABLE
    far = _ScalarProbeRun(lambda h: S * h, slope=S, floor=g.FIELD_REACH * 0.01 * S)
    doc = _reach(monkeypatch, far)                                # nothing up to the cap resolves it: no forward is run
    assert doc["verdict"] == V.NOT_JUDGEABLE and far.forwards == 0 and "up to h=30" in doc["reason"]


def test_two_sizes_up_to_the_first_are_read_there_whatever_the_reach(monkeypatch):
    S = g.FIELD_STEP
    for floor in (1e-14, 0.0015 * S, 0.003 * S):
        one = _reach(monkeypatch, _ScalarProbeRun(lambda h: 1.04 * S * h, slope=S, floor=floor), reach=None)
        two = _reach(monkeypatch, _ScalarProbeRun(lambda h: 1.04 * S * h, slope=S, floor=floor))
        assert one == two and one["verdict"] == V.FAIL and "reach" not in two


def test_a_full_ladder_begins_where_a_decade_is_resolved():
    assert g.field_ladder_top(1.0, 1e-6, 0.01, 1.0) == 1.0
    top = g.field_ladder_top(0.546, 2.587e-3, 0.01, 1.0)
    assert top / 10.0 == pytest.approx(0.4738, rel=2e-3)
    assert g.field_ladder_top(0.0659, 2.587e-3, 0.01, 1.0) == g.FIELD_REACH


class _Cornered(_CoupledMap):
    """The map with a corner at the start in one field: a change up and a change down of it differ however small they are."""

    def __init__(self, key, gain):
        super().__init__()
        self.key, self.gain = key, float(gain)

    def forward(self, x):
        out = super().forward(x)
        moved = np.abs(np.asarray(x[self.key], np.float64) - _x0()[self.key])
        return {**out, "rho_theta": out["rho_theta"] + self.gain * (moved[0] if self.key == "scalars" else moved)}


@pytest.fixture
def drawn(sens_env, monkeypatch):
    """What the door wrote, file by file: each field's words and the file's own; and a map from a renderer that draws nothing."""
    from woof.hex import ad_doors as D
    files, save = {}, D.write_mesh_fields

    def keep(path, fields, attrs, coords=None):
        save(path, fields, attrs, coords)
        files[tuple(sorted(fields))] = {"words": {f: v[2] for f, v in fields.items()}, "attrs": dict(attrs)}

    def draw(out, geometry, values, *, variable, title, units, valid):
        folder = Path(out) / f"map-{variable}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{variable}.png").write_bytes(b"map")
        return {"variable": variable, "images": [str(folder / f"{variable}.png")]}
    monkeypatch.setattr(D, "write_mesh_fields", keep)
    monkeypatch.setattr(D, "render_cell_map", draw)
    return files


def test_a_field_that_was_not_judged_withholds_itself_alone(sens_env, drawn, tmp_path, capsys):
    """THE BREAKAGE THIS PREVENTS (the guide's own example, 120 km, 2 steps, 20 Dec 2026): the temperature gradient agreed with the
    model to 1 %, and its map was saved as NOT-JUDGEABLE because of the vapour, the density and the momentum."""
    run = _SensRun(_Cornered("scalars", 14.0), tmp_path)                       # a change up gets 1.2 of the gradient, one down 0.8
    assert g._sensitivity(run, _args(no_map=False)) == 0
    out, doc = capsys.readouterr().out, run.receipts[-1]
    check, outs = doc["check"], doc["outputs"]
    assert check["verdict"] == V.AGREES and check["offered"] is True and check["pass"] is False
    assert check["fields"]["dJ_dqv"]["verdict"] == V.NOT_JUDGEABLE and check["withheld_fields"] == ["dJ_dqv"]
    rest = [f for f in ALL_FIELDS if f != "dJ_dqv"]
    assert sens_env["sensitivity.nc"] == rest == sorted(outs["offered"]) and sens_env["sensitivity.UNCHECKED.nc"] == ["dJ_dqv"]
    assert "dJ_dqv NOT JUDGEABLE" in drawn[tuple(rest)]["attrs"]["not_in_this_file"]
    assert drawn[("dJ_dqv",)]["words"]["dJ_dqv"].startswith("not a checked derivative (NOT JUDGEABLE)")
    assert outs["map_files"] == [str(tmp_path / "map-dJ_dtheta_m" / "dJ_dtheta_m.png")] and not list(tmp_path.rglob("*NOT-JUDGEABLE*"))
    last = out.strip().splitlines()[-1]
    assert "Passed: " in last and "dJ_dtheta_m (temperature) " in last
    assert "Not judged: dJ_dqv (water vapour), kept apart in sensitivity.UNCHECKED.nc" in last


def test_a_temperature_gradient_that_was_not_judged_names_its_own_map_and_holds_no_other_field_back(sens_env, drawn, tmp_path, capsys):
    class Erratic(_CoupledMap):
        """The map throwing a switch one way or the other, by as much as 1 K does, with any change of the start's temperature."""

        def forward(self, x):
            out, d = super().forward(x), np.asarray(x["rho_theta"], np.float64) - _x0()["rho_theta"]
            size = float(np.abs(d).sum())
            return {**out, "rho_theta": out["rho_theta"] + (2.0 * np.sin(7.0 * np.log(size) + np.sign(d.sum())) if size > 0.0 else 0.0)}
    run = _SensRun(Erratic(), tmp_path)
    assert g._sensitivity(run, _args(no_map=False)) == V.EXIT[V.NOT_JUDGEABLE]
    out, doc = capsys.readouterr().out, run.receipts[-1]
    check, outs = doc["check"], doc["outputs"]
    assert check["verdict"] == V.NOT_JUDGEABLE and check["offered"] is False and not V.places_edits(check)[0]
    assert sens_env["sensitivity.nc"] == sorted(outs["offered"]) and "dJ_dqv" in outs["offered"]
    assert "dJ_dtheta_m" in sens_env["sensitivity.NOT-JUDGEABLE.nc"] and "dJ_dtheta_m" in check["withheld_fields"]
    assert outs["sensitivity"].endswith("sensitivity.NOT-JUDGEABLE.nc") and outs["passed"].endswith("sensitivity.nc")
    assert [Path(p).name for p in outs["map_files"]] == ["dJ_dtheta_m.NOT-JUDGEABLE.png"]
    last = out.strip().splitlines()[-1]
    assert "dJ_dqv (water vapour)" in last.split("Not judged")[0] and "dJ_dtheta_m (temperature)" in last.split("Not judged")[1]


def test_the_last_line_says_what_an_edit_gets_where_the_model_bends(sens_env, tmp_path, capsys):
    run = _SensRun(_Switching(0.933), tmp_path)
    assert g._sensitivity(run, _args(check="one")) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert "at the size of an edit, not judged as an exact derivative: dJ_dtheta_m (temperature), in sensitivity.nc" in last
    assert "A 1 K edit gets about 93 % of what this predicts" in last and "Not judged: dJ_dqv (water vapour)" in last


def test_one_field_found_wrong_refuses_them_all_and_the_last_line_says_which(sens_env, tmp_path, capsys):
    run = _SensRun(_CoupledMap(spoil={"dJ_drho": 0.03}), tmp_path)
    assert g._sensitivity(run, _args()) == 3
    assert "Found wrong: dJ_drho (density). One reverse run gives every field" in capsys.readouterr().out.strip().splitlines()[-1]


def test_the_line_names_the_fields_that_withhold_the_result():
    assert g.withheld_by(V.NOT_JUDGEABLE, V.AGREES, ["dJ_dqv", "dJ_drho_w"])[0].startswith(
        "withheld for dJ_dqv, dJ_drho_w, not for the temperature gradient")
    assert g.withheld_by(V.AGREES, V.AGREES, []) == [] and g.withheld_by(V.FAIL, V.FAIL, ["dJ_dqv"]) == []


# -------------------------------------------- the two verdicts: is the derivative right, and how far does it hold
def _row(h, ratio, asym=0.001, q=0.001):
    return {"h": h, "ratio": ratio, "asymmetry": asym, "q": q, "resolved": True}


def test_the_derivative_is_wrong_when_two_small_sizes_miss_alike():
    doc = V.one_direction_verdict([_row(1e-4, 0.9300), _row(1e-5, 0.9302)], 0.01)
    assert doc["verdict"] == V.FAIL and doc["judged_sizes"] == [1e-4, 1e-5]
    assert doc["ratio_at_zero_step"] == pytest.approx(0.9302, abs=1e-3)


def test_a_forward_on_its_way_back_to_the_gradient_is_not_called_wrong():
    """A right gradient of a forward that bends: the ratio 1 - 200 h reads 0.98, 0.998 and 0.9998 at the three sizes."""
    rows = [_row(h, 1.0 - 200.0 * h) for h in (1e-4, 1e-5, 1e-6)]
    assert V.one_direction_verdict(rows[:2], 0.01)["verdict"] == V.NOT_JUDGEABLE
    assert V.one_direction_verdict(rows, 0.01)["verdict"] == V.AGREES
    curved = [_row(1.0, 0.975), _row(0.316228, 0.987)]          # outside the bar twice, but on its way back to it
    assert V.one_direction_verdict(curved, 0.01)["verdict"] == V.NOT_JUDGEABLE


@pytest.mark.parametrize("rows, why", [
    ([_row(1.0, 0.9, asym=0.05), _row(0.316228, 0.9)], "not smooth"),
    ([_row(1.0, 0.95), _row(0.316228, 0.9)], "moves by more than"),
    ([_row(1.0, 0.9)], "fewer than two sizes"),
    ([], "none"),
])
def test_one_direction_decides_nothing_it_cannot_read(rows, why):
    doc = V.one_direction_verdict(rows, 0.01)
    assert doc["verdict"] == V.NOT_JUDGEABLE and why in doc["reason"]


@pytest.mark.parametrize("share, places, says", [
    (0.8832, True, "a 1 K edit gets about 88 % of what this predicts"), (1.168, True, "about 117 %"),
    (0.55, False, "outside 0.7 to 1.3, so it places no edit"), (1.6, False, "outside 0.7 to 1.3"),
    (-0.2, False, "the other way"), (None, False, "could not be read")])
def test_the_reach_is_a_number_and_decides_whether_an_edit_is_placed(share, places, says):
    """0.8832 at 1 K and 1.168 at 0.003 K are readings of the 120 km window of 19 Dec 2026, whose gradient was right."""
    far = V.reach([{"h": 1.0, "ratio": share, "asymmetry": 0.0}])
    assert far["places_edits"] is places and says in far["words"]
    allowed, why = V.places_edits({"verdict": V.RIGHT, "reach": far})
    assert allowed is places and (places or why == far["words"])


def test_which_gradients_place_an_edit():
    """A wrong one never does; one that could not be judged does where the model was seen to follow it at the size of an
    edit; with no reach read the first verdict stands."""
    near, off = (V.reach([{"h": 1.0, "ratio": x, "asymmetry": 0.0}]) for x in (1.0, 0.4))
    assert V.places_edits({"verdict": V.FAIL, "reach": near, "line": "ratio 0.9"}) == (
        False, "the gradient failed its own check against the model: ratio 0.9")
    assert V.places_edits({"verdict": V.NOT_JUDGEABLE, "reach": near})[0] is True
    for check in ({"verdict": V.NOT_JUDGEABLE, "reach": off}, {"verdict": V.NOT_JUDGEABLE}, {}, None):
        assert V.places_edits(check)[0] is False
    assert V.places_edits({"verdict": V.AGREES})[0] is True


def test_the_reach_names_the_few_columns_and_is_judged_without_them():
    rows = lambda x: [{"h": 1.0, "ratio": x, "asymmetry": 0.0}]
    where = {"columns": list(range(25)), "of_columns": 40962, "share_without": 0.99}
    far = V.reach(rows(0.9), where=where)
    assert far["share"] == 0.9 and far["places_edits"]
    assert far["words"] == ("a 1 K edit gets about 90 % of what this predicts; the physics of the first step bends, mostly in "
                            "25 of 40,962 columns, and with those left out it gets about 99 %")
    assert V.reach(rows(0.5), where=where)["places_edits"]                       # the edit is placed without them
    assert not V.reach(rows(0.9), where={**where, "share_without": 0.4})["places_edits"]
    assert V.reach(rows(0.9), where={"columns": [], "of_columns": 40962})["words"] == "a 1 K edit gets about 90 % of what this predicts"


def test_the_model_follows_the_gradient_at_the_size_of_an_edit_only_both_ways():
    """0.933 and 0.936 at 1 and 0.316 K, up and down within 0.7 %, are the 120 km window's of 19 Dec 2026."""
    rows = lambda a, b, uneven=0.007: {"rows": [{"h": 1.0, "ratio": a, "asymmetry": uneven},
                                                {"h": 0.316, "ratio": b, "asymmetry": uneven}], "share": a}
    assert V.holds(rows(0.933, 0.936))
    assert not V.holds(rows(0.933, 0.5)) and not V.holds(rows(0.933, 0.936, 0.3)) and not V.holds(rows(-0.933, 0.936))
    assert not V.holds({"rows": rows(0.933, 0.936)["rows"][:1], "share": 0.933}) and not V.holds(None) and not V.holds({})
    far = V.reach([{"h": 1.0, "ratio": 0.95, "asymmetry": 0.4}])                # 1.35 of it up and 0.55 of it down
    assert not far["places_edits"] and "the change up and the change down differ" in far["words"]


class _Switching(_CoupledMap):
    """The map answering a temperature change by ``share`` of what its adjoint says, with a switch that any change of the start
    throws one way or the other: J moves by a few thousandths of what 1 K does, however small the change."""

    def __init__(self, share, **kw):
        super().__init__(**kw)
        self.share = float(share)

    def forward(self, x):
        t, first = (np.asarray(v["rho_theta"], np.float64) for v in (x, _x0()))
        out = super().forward({**x, "rho_theta": first + self.share * (t - first)})
        rt, moved = out["rho_theta"].astype(np.float64), float(np.abs(t - first).sum())
        rt = rt + (0.003 * np.sin(1.0 + 1e3 * np.log(moved)) if moved > 0.0 else 0.0)
        return {**out, "rho_theta": _f32(rt) if self.f32 else rt}


@pytest.mark.parametrize("check", ["one", "full"])
def test_a_gradient_the_small_sizes_cannot_judge_is_offered_at_the_size_of_an_edit(sens_env, tmp_path, capsys, check):
    """The number of the second verdict decides for a user; what could not be judged is a line of the report, the file and the
    map keep their names, and a field not read at that size is written apart."""
    run = _SensRun(_Switching(0.933), tmp_path)
    assert g._sensitivity(run, _args(check=check)) == 0
    doc, said = run.receipts[-1]["check"], capsys.readouterr().out
    assert doc["verdict"] == V.HOLDS and doc["offered"] is True and doc["pass"] is False
    assert doc["fields"]["dJ_dtheta_m"]["verdict"] == V.HOLDS and "dJ_dtheta_m" in doc["offered_fields"]
    assert (tmp_path / "sensitivity.nc").exists() and not (tmp_path / f"sensitivity.{V.MARK[V.NOT_JUDGEABLE]}.nc").exists()
    assert f"could not be judged at {g.RIGHT_SIZES[0]:g} K and below" in doc["line"] and "of what this predicts" in doc["line"]
    assert V.places_edits(doc)[0]
    if check == "one":
        assert doc["offered_fields"] == ["dJ_dtheta_m"] and (tmp_path / "sensitivity.UNCHECKED.nc").exists()
        assert doc["one_direction"]["verdict"] == V.NOT_JUDGEABLE
        assert "dJ_dqv is NOT a checked derivative" in said


def test_a_gradient_neither_size_supports_is_still_withheld(sens_env, tmp_path):
    """The small sizes cannot judge it and the model gives 1 K 0.45 of the prediction: nothing speaks for it."""
    run = _SensRun(_Switching(0.45), tmp_path)
    assert g._sensitivity(run, _args(check="one")) == V.EXIT[V.NOT_JUDGEABLE]
    doc = run.receipts[-1]["check"]
    assert doc["verdict"] == V.NOT_JUDGEABLE and not doc["reach"]["places_edits"]
    assert not (tmp_path / "sensitivity.nc").exists()


@pytest.mark.parametrize("stops_at, verdict", [((1e-5,), V.AGREES), ((1e-5, 1e-6, 1e-7), V.HOLDS)])
def test_a_small_size_that_stops_costs_its_reading_and_not_the_door(sens_env, tmp_path, stops_at, verdict):
    """240 km, 19 Dec 2026: with the switches held, the forward moved by 1e-3 K refused a candidate that was not a number.
    After a ten minute reverse the gradient would have gone with it."""
    run = _SensRun(_CoupledMap(), tmp_path)
    real = run.nudged

    def nudged(d, h):
        if run.check_precision == "f64" and any(abs(abs(h) - s) < 1e-3 * s for s in stops_at):
            raise FloatingPointError("binary64 Phase-2 recovery refused non-finite candidate at step 0 (invalid=1)")
        return real(d, h)
    run.nudged = nudged
    assert g._sensitivity(run, _args(check="one")) == 0
    doc = run.receipts[-1]["check"]
    assert doc["verdict"] == verdict and (tmp_path / "sensitivity.nc").exists()
    assert [bool(r.get("stopped")) for r in doc["one_direction"]["rows"]] == [h in stops_at for h in g.RIGHT_SIZES][:len(
        doc["one_direction"]["rows"])]
    if verdict == V.HOLDS:
        assert "with its switches held stopped at h=1e-05, 1e-06, 1e-07" in doc["line"]


def test_the_forward_at_the_size_of_an_edit_still_stops_the_door(sens_env, tmp_path):
    """Nothing is held there: a forward that stops is the model's own."""
    run = _SensRun(_CoupledMap(), tmp_path)
    run.nudged = lambda d, h: (_ for _ in ()).throw(FloatingPointError("the model stopped"))
    with pytest.raises(FloatingPointError):
        g._sensitivity(run, _args(check="one"))


def test_the_small_sizes_hold_the_microphysics_switches(monkeypatch):
    """TEMPO's sedimentation leaves a level with no rain on its floor exactly, and the next test against the floor is decided
    by the last digit. The first run inside takes its own switches; every later one takes those, call by call, tile by tile."""
    import types
    from woof.hex.ad import f64_comparison as F64
    from woof.ad.tempo_gfs import phase2 as P2, runtime as R
    monkeypatch.setattr(F64, "_cp", lambda: np)
    nz, nc = 3, 70

    class Twin:
        """A column has 1 + its number switches; each adds 1 to its vapour when the column is past 300 K."""
        def record(self, fields, ctx, cols, *, keep=True, log_branches=False, replay=None, prune=True):
            assert keep is False, "the whole tape was built"
            n, many = len(cols), 1 + np.asarray(cols)
            words = (int(many.max()) + 31) // 32 + 1
            own = np.repeat((fields["t"][0, cols] > 300.0)[None], int(many.max()), 0)
            br = np.zeros((words, n), np.uint32)
            if replay is not None and getattr(replay["br"].data, "ptr", 1):       # a log to take, not only one to write
                for b in range(own.shape[0]):
                    own[b] = (replay["br"][b >> 5] >> (b & 31)) & 1
            on = own & (np.arange(own.shape[0])[:, None] < many)
            for b in range(own.shape[0]):
                br[b >> 5] |= on[b].astype(np.uint32) << np.uint32(b & 31)
            y = np.zeros((len(R.OUT_FIELDS) * nz + len(R.OUT_SURFACE), n))
            for i, k in enumerate(R.OUT_FIELDS):
                y[i * nz:(i + 1) * nz] = fields[k][:, cols]
            y[R.OUT_FIELDS.index("qv") * nz] += on.sum(0)
            counts = np.zeros((n, 6), np.int32)
            counts[:, 1] = many
            out = {"yout": y, "counts": counts, "bcap": int(many.max()), "icap": 0}
            return {**out, "br": br, "il": np.zeros((1, n), np.int32)} if replay is not None else out
    phase2 = F64.TempoPhase2F64(types.SimpleNamespace(nz=nz, dt=600.0, n_sub=2, sub_dt=300.0, mp_tend_lim=1.0, tile=40,
                                                      rt=None, tw=Twin(), cfg=None, ctx=None))
    zi = np.linspace(0.0, 4000.0, nz + 1)[:, None] * np.ones((1, nc))
    species = {k: np.zeros((nz, nc)) for k in P2.SPECIES}

    def rain(t, steps=2):
        phase2.call = 0
        return [phase2.forward(np.full((nz, nc), t + s), np.full((nz, nc), 1e5), zi, np.zeros((nz + 1, nc)), species)
                ["species"]["qv"][0].copy() for s in range(steps)]
    free = rain(300.0 - 1e-9)
    assert not free[0].any() and rain(300.0 + 1e-9)[0].any()                     # each run its own: the last digit decides
    held = F64.HeldSwitches()
    with held.kept():
        for t in (300.0 - 1e-9, 300.0 + 1e-9, 305.0):
            assert all(np.array_equal(a, b) for a, b in zip(rain(t), free))
    assert rain(300.0 + 1e-9)[0].any() and F64.TempoPhase2F64.switches is None   # and each run its own again
    assert len(held.logs) == 2 * 2 * 2                                           # steps, calls, tiles
    used = held.logs[((1, 0), 0, 40)]["br"]
    assert used[0].size == sum((c + 32) // 32 for c in range(40)) and used[0].any()


def test_a_column_that_cannot_follow_the_held_switches_takes_its_own_and_is_counted(monkeypatch):
    """At 120 km over 15 steps two columns lost the cloud their held switches were for and gave what is not a number, and the
    check read nothing at any size (19 Dec 2026)."""
    from woof.hex.ad import f64_comparison as F64
    monkeypatch.setattr(F64, "_cp", lambda: np)
    asked = []

    class Twin:
        def record(self, fields, ctx, cols, *, keep=True, log_branches=False, replay=None):
            asked.append((list(cols), replay is not None))
            y = 10.0 * np.asarray(cols, float)[None] + fields["t"][:, cols]
            if replay is not None and isinstance(replay["br"], np.ndarray):
                y[0, [c in lost for c in cols]] = np.nan
            return {"yout": y, "br": np.ones((1, len(cols)), np.uint32), "il": np.zeros((1, len(cols)), np.int32),
                    "counts": np.ones((len(cols), 6), np.int32), "bcap": 1, "icap": 0}
    twin, lost, held, fields = Twin(), (), F64.HeldSwitches(), {"t": np.zeros((2, 9))}
    held.record(twin, fields, None, 3, 9, (0, 0))
    asked.clear()
    assert np.isfinite(held.record(twin, fields, None, 3, 9, (0, 0))["yout"]).all() and held.own == 0 and len(asked) == 1
    lost = (4, 7)
    asked.clear()
    out = held.record(twin, {"t": np.ones((2, 9))}, None, 3, 9, (0, 0))["yout"]
    assert np.array_equal(out, 10.0 * np.arange(3, 9)[None] + np.ones((2, 6)))
    assert held.own == 2 and asked == [([3, 4, 5, 6, 7, 8], True), ([4, 7], False)]


def test_few_columns_are_named_only_when_they_are_few():
    from woof.hex.ad import gfs_v17_bends as B
    miss = np.full(4000, -1e-6)
    miss[[7, 90, 2500]] = [-0.05, -0.03, -0.02]
    miss[11] = 0.001                                                             # one that answers more, not less
    assert list(B.few_columns(miss)) == [7, 90, 2500]
    assert B.few_columns(np.full(4000, -1e-4)).size == 0 and B.few_columns(np.zeros(5)).size == 0
    assert B.few_columns(np.array([np.nan, 1.0])).size == 0


class _ThetaSpoiled(_CoupledMap):
    """The map with its temperature gradient multiplied by ``1 + theta``."""

    def __init__(self, theta, **kw):
        super().__init__(**kw)
        self.theta = theta

    def adjoint(self, x, w):
        out = super().adjoint(x, w)
        out["rho_theta"] = out["rho_theta"] * (1.0 + self.theta)
        return out


class _Bending(_CoupledMap):
    """The map with one cell that answers a small change ``gain`` times as strongly as the rest and gives up past
    ``soft`` K, as the boundary layer's worst columns do; its derivative is right."""

    def __init__(self, gain, soft=0.003, **kw):
        super().__init__(**kw)
        self.gain, self.soft, self.start = float(gain), float(soft), _x0()["rho_theta"][0, 0]

    def forward(self, x):
        out = super().forward(x)
        rt = out["rho_theta"].copy()
        rt[0, 0] += self.gain * self.soft * np.tanh((x["rho_theta"][0, 0] - self.start) / self.soft)
        return {**out, "rho_theta": _f32(rt) if self.f32 else rt}

    def adjoint(self, x, w):
        out = super().adjoint(x, w)
        out["rho_theta"][0, 0] += self.gain * w["rho_theta"][0, 0]
        return out


def test_check_one_gives_two_verdicts_in_at_most_ten_runs(sens_env, tmp_path, capsys):
    run = _SensRun(_CoupledMap(), tmp_path)
    assert g._sensitivity(run, _args(check="one")) == 0
    doc = run.receipts[-1]["check"]
    one = doc["one_direction"]
    assert doc["verdict"] == V.AGREES and one["forward_runs"] in (4, 6) and run.forwards == one["forward_runs"] + 4
    assert run.check_precision == "f32" and one["precision"] == "f64"
    assert sum(one["shares"].values()) == pytest.approx(1.0)
    assert one["shares"]["dJ_dtheta_m"] >= g.ONE_CHECK_TEMPERATURE_SHARE - 1e-9
    reached = [f for f in ALL_FIELDS if f not in one["not_reached"]]
    assert sorted(doc["offered_fields"]) == reached and (tmp_path / "sensitivity.nc").exists()
    assert all(doc["fields"][f]["verdict"] is None for f in one["not_reached"])
    assert doc["reach"]["places_edits"] and doc["reach"]["share"] == pytest.approx(1.0, abs=0.01)
    said = capsys.readouterr().out
    assert "is the derivative right" in said and "a 1 K edit gets about 100 % of what this predicts" in said


@pytest.mark.parametrize("check", ["one", "full"])
@pytest.mark.parametrize("gain, places", [(0.6, True), (3.0, False)])
def test_a_right_gradient_of_a_forward_that_bends_is_offered_with_its_reach(sens_env, tmp_path, capsys, check, gain, places):
    """THE BREAKAGE THIS PREVENTS (120 km, 19 Dec 2026): the gradient was right, the forward answered 0.1 to 1 K by 0.90 of
    it, and the door called the derivative wrong.  Now it is offered with that number, and places an edit where the number
    is inside the range."""
    run = _SensRun(_Bending(gain, soft=2e-4, f32=True), tmp_path)
    assert g._sensitivity(run, _args(check=check)) == 0
    doc = run.receipts[-1]["check"]
    assert doc["verdict"] == V.RIGHT and doc["offered"] and (tmp_path / "sensitivity.nc").exists()
    if check == "full":       # the ten sizes in binary32 say wrong or unjudged, and the small ones settle it
        assert doc["taylor"]["verdict"] in (V.FAIL, V.NOT_JUDGEABLE) and "dJ_dtheta_m" in doc["small_sizes"]
        assert doc["fields"]["dJ_dtheta_m"]["at_its_own_sizes"] == doc["taylor"]["verdict"]
    assert (0.7 < doc["reach"]["share"] < 0.98) if places else doc["reach"]["share"] < 0.7
    assert V.places_edits(doc)[0] is places
    assert "% of what this predicts" in capsys.readouterr().out


class _WindowRun(_SensRun):
    """The run with a window whose physics is its own step: what gfs_v17_bends reads."""

    def __init__(self, model, out, **kw):
        super().__init__(model, out, **kw)
        run, self.one_steps = self, 0

        class Op:
            def forward_step(self, k, x, dt):
                y = run.model.forward(x)["rho_theta"]
                return {"theta": y - x["rho_theta"]}

            def ad_step(self, k, atend, pool, dt):
                return run.model.adjoint(run.x0, {**{n: np.zeros_like(v) for n, v in run.x0.items()}, "rho_theta": atend["theta"]})

        class Window:
            x0, physics_op = self.x0, Op()

            def forward_from(self, x, n):
                assert n == 1
                run.one_steps += 1
                kept, run.model.f32 = run.model.f32, run.model.f32 and run.check_precision != "f64"
                try:
                    self.physics_op.forward_step(0, x, 720.0)
                finally:
                    run.model.f32 = kept
        self.window = Window()

    def f64_shadow(self):
        return self.window

    def adjoint(self, seed):
        self.window.physics_op.ad_step(0, {"theta": np.asarray(seed["rho_theta"], np.float64)}, None, 720.0)
        return super().adjoint(seed)


@pytest.mark.parametrize("check", ["one", "full"])
def test_the_door_finds_the_column_that_bends_and_reads_the_rest_without_it(sens_env, tmp_path, monkeypatch, capsys, check):
    """One cell of the toy gives up past 2e-4 K.  The door names its column, reads the share without it, and an edit is
    placed although the share with it is outside the range."""
    from woof.hex.ad import gfs_v17_bends as B
    monkeypatch.setattr(B, "FEW", 0.3)                                            # the toy has a handful of columns
    run = _WindowRun(_Bending(3.0, soft=2e-4, f32=True), tmp_path)
    assert g._sensitivity(run, _args(check=check)) == 0
    doc = run.receipts[-1]["check"]
    far = doc["reach"]
    assert doc["verdict"] == V.RIGHT and far["share"] < 0.7 and run.one_steps == 4
    assert far["where"]["columns"] == [0] and far["where"]["share_without"] == pytest.approx(1.0, abs=0.01)
    assert far["where"]["their_miss"] == pytest.approx(far["share"] - 1.0, abs=0.02)
    assert V.places_edits(doc)[0] and "with those left out it gets about 100 %" in capsys.readouterr().out
    assert "ad_step" not in vars(run.window.physics_op) and "forward_step" not in vars(run.window.physics_op)


def test_the_small_sizes_hold_the_radiations_cloud_draw(sens_env, tmp_path, monkeypatch):
    """The window's radiation draws a cloudy sub-column where a fixed random number is under the cloud fraction, which
    follows temperature: every size then carries a step of J that does not shrink with it.
    The toy makes that step large; in a 240 km window (19 Dec 2026) it is 0.9 % of the prediction at 1e-3 K and nothing at
    1e-4 K and below. The draw is held by mesh cell, so a run in chunks of another width gets the same one."""
    from woof.ad.gfs_v17.radiation import step as RSM
    draws, step = [], 3e-6
    numbers = np.random.default_rng(3).random(40000)

    def engine(f, *, ctx, radii, capture=False, sampling=None, **kw):
        def fn(grid, block, args):
            draws.append(1)
            cloud = 0.5 + 40.0 * f["moved"][np.asarray(ctx["cells"])]
            args[-1][...] = np.stack([numbers < c for c in cloud]).astype(np.uint32).reshape(-1)
        out = np.zeros(len(ctx["cells"]) * numbers.size, np.uint32)
        if sampling is None:
            fn(None, None, (out,))
        else:
            sampling._begin()
            sampling._launch(fn, None, None, (out,))
            sampling._end()
        f["cloudy"] = f.get("cloudy", 0) + int(out.sum())
    monkeypatch.setattr(RSM, "run_forward", engine)

    class Clouds(_Bending):
        width = 2

        def forward(self, x):
            y = super().forward(x)
            t = np.asarray(x["rho_theta"], np.float64)
            moved = (t - self.unmoved).reshape(-1, t.shape[-1]).sum(0)
            f, n = {"moved": moved, RSM.TRC: np.zeros((1, 1, 1))}, t.shape[-1]
            self.width = 3 if self.width == 2 else 2
            for a in range(0, n, self.width):
                cells = np.arange(a, min(n, a + self.width))
                f[RSM.TRC] = np.zeros((1, 1, cells.size))
                RSM.run_forward(f, ctx={"cells": cells, "nmesh": n, "valid": "00Z"}, radii={})
            y["rho_theta"] = y["rho_theta"] + step * (f["cloudy"] - getattr(self, "first", f["cloudy"]))
            if not hasattr(self, "first"):
                self.first = f["cloudy"]
            return y
    model = Clouds(0.0, f32=False)
    run = _SensRun(model, tmp_path)
    model.unmoved = np.asarray(run.x0["rho_theta"], np.float64).copy()
    g._sensitivity(run, _args(check="one"))
    right = run.receipts[-1]["check"]["one_direction"]
    assert len(draws) > 3 and right["verdict"] == V.AGREES, right
    assert all(x["ratio"] == pytest.approx(1.0, abs=1e-3) for x in right["rows"])
    assert RSM.run_forward is engine and run.check_precision == "f32"


@pytest.mark.parametrize("check", ["one", "full"])
@pytest.mark.parametrize("theta", [0.1166, -0.10, 0.03])
def test_a_wrong_temperature_gradient_is_still_refused(sens_env, tmp_path, theta, check):
    """The same miss from a wrong derivative: it is there at small sizes too."""
    run = _SensRun(_ThetaSpoiled(theta), tmp_path)
    assert g._sensitivity(run, _args(check=check)) == V.EXIT[V.FAIL]
    assert run.receipts[-1]["check"]["verdict"] == V.FAIL and "reach" not in run.receipts[-1]["check"]
    assert not (tmp_path / "sensitivity.nc").exists()
    assert (tmp_path / f"sensitivity.{V.MARK[V.FAIL]}.nc").exists()


def test_a_wrong_gradient_of_a_forward_that_bends_is_refused(sens_env, tmp_path):
    """Both at once: the bend does not excuse a derivative that is off at small sizes."""
    class Both(_Bending, _ThetaSpoiled):
        def __init__(self):
            _Bending.__init__(self, 0.6, theta=0.05)
    run = _SensRun(Both(), tmp_path)
    assert g._sensitivity(run, _args(check="full")) == V.EXIT[V.FAIL]


def test_proof_never_takes_the_small_sizes_for_a_pass(sens_env, tmp_path):
    run = _SensRun(_Bending(0.6, soft=2e-4, f32=True), tmp_path)
    assert g._sensitivity(run, _args(proof=True)) != 0
    assert not (tmp_path / "sensitivity.nc").exists() and not hasattr(run, "small_sizes")


def test_check_one_goes_with_no_fuller_check():
    for more in ({"proof": True}, {"check_all": True}, {"taylor": "1,0.1"}):
        with pytest.raises(g.GfsV17DoorError, match="--check one"):
            g.refuse_words(argparse.Namespace(suite="gfs_v17", check="one", **more), "sensitivity")
    with pytest.raises(g.GfsV17DoorError, match="--check one"):
        g.refuse_words(argparse.Namespace(suite="gfs_v17", check="one"), "adjoint-test")


@pytest.mark.parametrize("check", ["one", "full"])
@pytest.mark.parametrize("too_large, verdict", [(0.2, "HOLDS"), (1.0, "NOT_JUDGEABLE")])
def test_a_damped_gradient_is_judged_by_the_edits_alone(sens_env, tmp_path, monkeypatch, check, too_large, verdict):
    """THE BREAKAGE THIS PREVENTS: under WOOF_AD_STABILIZE=1 the gradient is not the exact derivative, so the small sizes call it
    wrong in every window short enough to read them (15 steps at 120 km, 19 Dec 2026: 0.003 of the prediction undamped, 0.59 damped)."""
    plain = _SensRun(_ThetaSpoiled(too_large), tmp_path / "plain")
    (tmp_path / "plain").mkdir()
    assert g._sensitivity(plain, _args(check=check)) == V.EXIT[V.FAIL]
    run = _SensRun(_ThetaSpoiled(too_large), tmp_path)
    monkeypatch.setattr(g, "stabilised", lambda r: True)
    code = g._sensitivity(run, _args(check=check))
    doc = run.receipts[-1]["check"]
    assert doc["verdict"] == getattr(V, verdict) and code == V.EXIT[doc["verdict"]]
    assert V.places_edits(doc)[0] is (verdict == "HOLDS") and doc["reach"]["share"] == pytest.approx(1.0 / (1.0 + too_large), abs=0.02)
    assert run.forwards == 4 and "damped" in doc["line"] and doc["fields"]["dJ_dqv"]["verdict"] is None
