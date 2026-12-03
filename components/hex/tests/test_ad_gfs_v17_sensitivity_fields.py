# SPDX-License-Identifier: Apache-2.0
"""Secondary-field directional checks for the gfs_v17 sensitivity door (CPU).

THE BREAKAGE THIS PREVENTS: a 3 % spoil left the theta ladder passing while momentum sensitivity was 37 % off,
and default sensitivity withheld momentum, density and vapour into sensitivity.UNCHECKED.nc instead of checking
and offering them. Every exported sensitivity field (dJ_dtheta_m, dJ_dqv, dJ_drho, dJ_drho_u, dJ_drho_w) is now
checked independently (two resolved sizes by default, full ladder under --check-all or --proof) and offered only
when every exported field passes the mode's offering rule.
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

    def check_base(self, jf, j0, xN, **kw):
        return j0, xN

    def start_of(self, d, h):
        x = g.axpy(self.x0, h, d)
        return {k: _f32(v) for k, v in x.items()} if self.model.f32 else x

    def nudged(self, d, h):
        self.forwards += 1
        return self.model.forward(self.start_of(d, h))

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

