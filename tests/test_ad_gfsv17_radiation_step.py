"""The GFS v17 radiation step's twin (woof.ad.gfs_v17.radiation.step, experimental, opt-in): the host's own
radiation step (surface albedo and emissivity, aerosol optics on prep's layer state, RRTMGP, upwelling fluxes)
differentiated link by link.  CPU: what the step registers and refuses.  Card: tangent against finite differences
and the dot test on real 60 km columns (tools/ad_gfs_v17/check_radiation_step.py runs the 2,048-column gates)."""
import ast
from pathlib import Path

import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]


def test_the_step_registers_the_host_radiation_step():
    """THE BREAKAGE: GFS_radiation's twin was RRTMGP alone (aerosols, surface albedo and emissivity and the upwelling
    fluxes held) and the coupled step never ran it.  The registered twin is now the host's whole step."""
    src = (ROOT / "woof/ad/gfs_v17/step.py").read_text()
    assert '"woof.ad.gfs_v17.radiation.step",' in src
    tree = ast.parse((ROOT / "woof/ad/gfs_v17/radiation/slots.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "TWINS" for t in node.targets):
            keys = [k.value for k in node.value.keys]
            assert keys == ["dcyc2t3"], keys


def test_one_substitution_of_the_inputs_real_type():
    """The tangent of the albedo, emissivity and aerosol kernels is their own source with REAL a dual number."""
    from woof.ad.gfs_v17.radiation import step as RS
    src = (ROOT / RS._INPUTS_CU).read_text()
    assert src.count(RS._DUAL_REAL) == 1


def test_radii_are_never_made_up():
    """The radiation step reads TEMPO's radii: with none given and none in the pool it refuses by name."""
    from woof.ad.gfs_v17.radiation import step as RS
    with pytest.raises(KeyError, match="effective_radius_of_stratiform_cloud_liquid_water_particle"):
        RS._radii({}, None)
    got = RS._radii({}, {n: k for k, n in RS.RADII})
    assert sorted(got.values()) == sorted(k for k, _ in RS.RADII)


def test_the_step_differentiates_its_surface_and_aerosol_links():
    """Inputs include the surface fields the albedo and emissivity read and TEMPO's radii; outputs include the
    upwelling fluxes and the emissivities the step writes."""
    from woof.ad.gfs_v17.radiation import step as RS
    for n in ("surface_skin_temperature_over_ice", "surface_albedo_direct_visible_over_land",
              "surface_longwave_emissivity_over_land", "surface_snow_thickness_water_equivalent_over_ice",
              "effective_radius_of_stratiform_cloud_ice_particle", "convective_cloud_condensate_mixing_ratio"):
        assert n in RS.INPUTS, n
    for n in ("surface_upwelling_direct_nir_shortwave_flux_on_radiation_timestep", "surface_longwave_emissivity",
              "surface_longwave_emissivity_over_ice",
              "tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep"):
        assert n in RS.OUTPUTS, n


def test_no_forecast_module_imports_the_step_twin():
    for p in (ROOT / "woof").rglob("*.py"):
        # (Recast WOOF) and the folded hex model's derivative package, woof/hex/ad
        if p.relative_to(ROOT / "woof").parts[0] == "ad" or p.relative_to(ROOT / "woof").parts[:2] == ("hex", "ad"):
            continue
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("woof.ad.gfs_v17.radiation"):
                raise AssertionError(p)


def test_held_sampling_hands_the_trajectory_masks_to_later_runs():
    """THE BREAKAGE: the radiation step's gate differenced a forward that samples McICA again, a staircase in every
    input that moves the cloud fraction: 915 of 916 daytime columns of 2,048 real ones were switch columns of air
    temperature -> surface shortwave, the pair was read off the one column left, and a wrong tangent in a cloudy
    column could not be seen.  HeldSampling records the trajectory's masks and hands them to every later run."""
    import numpy as np
    from woof.ad.gfs_v17.radiation import step as RS

    class Mod:
        marker = "kept"
        launches = 0

        def get_function(self, name):
            def mask(grid, block, args):
                Mod.launches += 1
                args[-1][...] = (args[0] > 0.5).astype(np.uint32)

            def other(grid, block, args):
                args[-1][...] = 7.0
            return mask if name == "gfs_rad_mask" else other

    hold = RS.HeldSampling()
    mod = RS._SamplingModule(Mod(), hold)
    assert mod.marker == "kept"

    def run(cf):
        # one radiation call launches the mask kernel twice (longwave, shortwave), as GfsRadiation.run does
        hold._begin()
        lw, sw = np.zeros(4, np.uint32), np.zeros(4, np.uint32)
        mod.get_function("gfs_rad_mask")((1,), (1,), (cf, lw))
        mod.get_function("gfs_rad_mask")((1,), (1,), (cf * 0.5, sw))
        hold._end()
        return lw, sw

    cf0 = np.array([0.2, 0.6, 0.49, 1.2])
    lw0, sw0 = run(cf0)
    assert Mod.launches == 2 and lw0.tolist() == [0, 1, 0, 1] and sw0.tolist() == [0, 0, 0, 1]
    # the cloud fraction crosses a sampling threshold: a forward that samples again would flip word 2
    lw1, sw1 = run(cf0 + 0.02)
    assert Mod.launches == 2, "a run with held sampling sampled again"
    assert lw1.tolist() == lw0.tolist() and sw1.tolist() == sw0.tolist()
    lw1[...] = 9                                     # a run's own mask array is a copy, never the record
    assert run(cf0)[0].tolist() == lw0.tolist()
    out = np.zeros(1)
    mod.get_function("gfs_rad_prep")((1,), (1,), (out,))
    assert out[0] == 7.0                             # every other kernel is the module's own
    hold._begin()
    with pytest.raises(RuntimeError, match="held sampling"):
        mod.get_function("gfs_rad_mask")((1,), (1,), (cf0, np.zeros(5, np.uint32)))
    hold._begin()
    mod.get_function("gfs_rad_mask")((1,), (1,), (cf0, np.zeros(4, np.uint32)))
    with pytest.raises(RuntimeError, match="held sampling"):
        hold._end()                                  # one launch where the trajectory made two


def test_a_level_that_holds_no_rain_is_held_at_none():
    """THE BREAKAGE: at a level with no rain the tangent answered with the adding side's slope (the rain path is
    clamped at zero and then used; the substituted real type passes a tangent through a clamp it sits on), twice
    the centred difference, where cloud water, cloud ice and snow answer zero by the forward's own tests.  One
    rule: a level that holds none is held at none, for the tangent and, the same mask, for the adjoint."""
    import numpy as np
    from woof.ad.gfs_v17.radiation import step as RS
    assert RS.HELD_AT_NONE == ("qr",)
    cols = {"qr": np.array([[0.0, 2e-6], [-1e-9, 0.0], [3e-40, 1e-3]]), "qc": np.zeros((3, 2)),
            "qs": np.zeros((3, 2))}
    d = {"qr": np.full((3, 2), 7.0), "qc": np.full((3, 2), 5.0), "qs": np.full((3, 2), 3.0), "tgrs": np.ones(2)}
    keep = d["qr"]
    out = RS.hold_none(cols, d)
    assert out is d
    assert d["qr"].tolist() == [[0.0, 7.0], [0.0, 0.0], [7.0, 7.0]]       # zero and below zero: held; a trace: not
    assert keep.tolist() == [[7.0, 7.0]] * 3                               # the caller's array is not written
    assert d["qc"].tolist() == [[5.0, 5.0]] * 3 and d["qs"].tolist() == [[3.0, 3.0]] * 3
    # its own transpose: <hold(v), w> == <v, hold(w)>
    rng = np.random.default_rng(1)
    v, w = rng.standard_normal((3, 2)), rng.standard_normal((3, 2))
    hv, hw = RS.hold_none(cols, {"qr": v})["qr"], RS.hold_none(cols, {"qr": w})["qr"]
    assert float((hv * w).sum()) == float((v * hw).sum())
    # the step applies it to the call's tangents and to the call's adjoints
    src = (ROOT / "woof/ad/gfs_v17/radiation/step.py").read_text()
    assert src.count("hold_none(cc, dcc)") == 1 and src.count("hold_none(cc, grads)") == 1


def test_the_gate_differences_the_forward_the_tangent_linearises():
    """The 2,048-column tool hands the trajectory's sampling to every perturbed run unless asked for the old
    receipt, and writes the gates on the forward that samples again beside the verdict."""
    src = (ROOT / "tools/ad_gfs_v17/check_radiation_step.py").read_text()
    tree = ast.parse(src)
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    calls = [n for n in ast.walk(fns["binding"]) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", "") == "run_forward"]
    assert len(calls) == 1 and any(k.arg == "sampling" for k in calls[0].keywords)
    main_src = ast.get_source_segment(src, fns["main"])
    assert "hold_sampling(pool)" in main_src and "free_sampling_only" in main_src
    assert 'rep["slot_free_sampling"]' in main_src
    # and it looks at each tracer's own words, which the slot gates' tie excuse leaves out
    assert 'rep["tracer_rows"]' in main_src and "tracer_rows" in fns


def test_the_repeat_check_draws_each_field_from_a_recorded_seed_every_process_shares():
    """THE BREAKAGE: the repeat check seeded each field's draw with Python's hash of its name, which is salted per
    process (two processes gave 457 and 408 for one field): no repeat receipt could be drawn again. The seed is
    read from the name's bytes and written into the receipt."""
    import subprocess
    import sys
    src = (ROOT / "tools/ad_gfs_v17/check_radiation_step.py").read_text()
    assert "hash(n)" not in src and 'seeds[n] = field_seed(n)' in src and '"field_seeds": seeds' in src
    code = ("import importlib.util, sys; s = importlib.util.spec_from_file_location('c', sys.argv[1]); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "print([m.field_seed(n) for n in ('air_temperature', 'specific_humidity', 'surface_skin_temperature')])")
    got = set()
    for salt in ("1", "2", "3"):
        env = {"PYTHONHASHSEED": salt, "PATH": ""}
        out = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT / "tools/ad_gfs_v17/check_radiation_step.py")],
                             env=env, capture_output=True, text=True, check=True).stdout.strip()
        got.add(out)
    assert len(got) == 1, got


ORACLE = ROOT / "tests" / "data" / "oracles" / "gfs_radiation" / "columns-2024052112.npz"


@pytest.mark.gpu
@requires_gpu
def test_with_the_sampling_held_the_difference_is_of_the_forward_the_tangent_linearises():
    """Card, 112 real 60 km columns: vapour moves the cloud fraction (through relative humidity), so a forward that
    samples again flips subcolumns; with the trajectory's masks handed back the forward is the one the tangent
    linearises.  At a size of 1e-3 of the vapour (70 mask words flip when sampling again, and the centred
    difference then reads 3e-3 to 1e-1 off the tangent) the held forward's difference is within 1e-4 of the
    tangent for every output, shortwave included (read: 1.6e-05 at worst)."""
    import cupy as cp
    import numpy as np
    from woof.ad.gfs_v17.radiation import step as RS
    from woof.ad.gfs_v17.radiation import twin as tw
    from woof.core import gfs_radiation as gr
    from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
    o = dict(np.load(ORACLE))
    T = lambda a: cp.asarray(np.ascontiguousarray(a.T))
    cols = dict(prsl=T(o["in_p_lay"]), tgrs=T(o["in_t_lay"]), prsi=T(o["in_p_lev"]), q=T(o["in_q"]),
                o3=T(o["in_o3"]), qc=T(o["in_qc"]), qi=T(o["in_qi"]), qr=T(o["in_qr"]), qs=T(o["in_qs"]),
                effc=T(o["in_effc"]), effi=T(o["in_effi"]), effs=T(o["in_effs"]), cnvw=T(o["in_cnvw"]))
    for k in ("tsfc", "semis", "lat", "lon", "alb_nir_dir", "alb_nir_dif", "alb_vis_dir", "alb_vis_dif"):
        cols[k] = cp.asarray(o["in_" + k])
    hdr = o["hdr"]
    idate4 = (int(hdr[11]), int(hdr[9]), int(hdr[10]), int(hdr[8]))
    jdate8 = (int(hdr[2]), int(hdr[3]), int(hdr[4]), 0, int(hdr[5]), int(hdr[6]), 0, 0)
    L = int(cols["prsl"].shape[0])
    data = ensure_radiation_data_dir()
    fwd = gr.GfsRadiation(nlay=L, precision="double", data_dir=data)
    ts = fwd.time_scalars(idate4, jdate8, float(o["sec"]), float(o["dt"]))
    cells, nmesh = o["cells"], int(o["nmesh"])
    hold = RS.HeldSampling()
    plain = fwd.mod

    def run(c, held=True):
        fwd.mod = RS._SamplingModule(plain, hold) if held else plain
        hold._begin()
        try:
            r = fwd.run(c, ts, cells, nmesh)
        finally:
            fwd.mod = plain
        if held:
            hold._end()
        return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in r.items()}

    base = run(cols)
    rng = np.random.default_rng(3)
    dx = cp.asarray(rng.uniform(-1.0, 1.0, cols["q"].shape)) * cols["q"]
    # 2 % more or less vapour: sampling again flips subcolumns, the held run keeps the trajectory's
    moved = dict(cols, q=cols["q"] + 0.02 * dx)
    again, kept = run(moved, held=False), run(moved)
    flipped = int(cp.count_nonzero(again["mask_sw"] != base["mask_sw"])) + int(
        cp.count_nonzero(again["mask_lw"] != base["mask_lw"]))
    assert flipped > 0, "the case moves no subcolumn"
    assert int(cp.count_nonzero(kept["mask_sw"] != base["mask_sw"])) == 0
    assert int(cp.count_nonzero(kept["mask_lw"] != base["mask_lw"])) == 0
    tl = tw.GfsRadiationTwin(nlay=L, mode="tl", data_dir=data)
    _, tan = tw.tangent_linear(tl, cols, {"q": dx}, ts, cells, nmesh)
    h = 1e-3
    rp, rm = run(dict(cols, q=cols["q"] + h * dx)), run(dict(cols, q=cols["q"] - h * dx))
    assert int(cp.count_nonzero(rp["mask_sw"] != base["mask_sw"])) == 0
    for k in ("sfcdsw", "sfcnsw", "fswd", "htrsw", "sfcdlw", "htrlw"):
        fd = (rp[k] - rm[k]) / (2 * h)
        t = tan[k]
        assert float((t * t).sum()) > 0.0, k
        r = float((fd * t).sum()) / float((t * t).sum())
        assert abs(r - 1) < 1e-4, (k, r)


def test_run_forward_restores_state_on_setup_failure(monkeypatch, tmp_path):
    """Exception safety: if run_forward fails during setup (e.g. missing radius key) or inside _radiation,
    cached rad.mod, rad.run, and inp.k must be fully restored so a subsequent default call never inherits
    the factored module or capture wrappers."""
    import sys
    import numpy as np
    from types import SimpleNamespace
    from datetime import datetime
    from woof.ad.gfs_v17.radiation import step as RS
    from woof.core import gfs_v17_host as HV

    # These objects hold no device arrays and read no radiation tables.
    # Supply the cache key without opening a card or fetching into the checkout.
    from woof.core import gfs_radiation_fix

    monkeypatch.setattr(gfs_radiation_fix, "ensure_radiation_data_dir",
                        lambda directory, *, year: directory)
    cuda = SimpleNamespace(Device=lambda: SimpleNamespace(id=-1))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=cuda))

    orig_mod = object()
    factored_mod = object()
    orig_k = {"gfs_sfc_alb_emis": object(), "merra2_vinterp": object(), "gocart_optics": object()}

    class StubRad:
        nlay = 2
        lw = {"ngpt": 1}
        sw = {"ngpt": 1}
        def __init__(self):
            self.mod = orig_mod
        def run(self, *a, **kw):
            return {"nirbm": 0, "nirdf": 0, "visbm": 0, "visdf": 0}

    rad = StubRad()
    inp = SimpleNamespace(k=dict(orig_k))
    seen_mods = []
    fail_inside = {"on": False}

    def fake_objects(*a, **kw):
        return rad, inp

    def fake_factored(r):
        return factored_mod

    def fake_radiation(self, seam, valid):
        seen_mods.append(self._rad.mod)
        if fail_inside["on"]:
            assert "run" in rad.__dict__
            assert all(inp.k[name] is not value for name, value in orig_k.items())
            raise RuntimeError("injected _radiation failure")

    monkeypatch.setattr(RS, "_objects", fake_objects)
    monkeypatch.setattr(RS, "_factored_sw_beam_mod", fake_factored)
    monkeypatch.setattr(HV.GfsV17Host, "_radiation", fake_radiation)

    f = {RS.TRC: np.zeros((1, 2, 2)), "latitude": np.zeros(2), "longitude": np.zeros(2)}
    ctx = {"start_time": datetime(2024, 5, 21), "valid": datetime(2024, 5, 21), "dt": 60.0, "radiation_data": tmp_path}
    full_radii = {n: np.zeros((2, 2)) for _, n in RS.RADII}
    bad_radii = dict(full_radii)
    bad_radii.pop(RS.RADII[0][1])

    # 1. Setup failure (missing radius KeyError) with capture=True & factored_sw_beam=True
    with pytest.raises(KeyError) as missing:
        RS.run_forward(f, ctx=ctx, radii=bad_radii, capture=True, factored_sw_beam=True)
    assert missing.value.args == (RS.RADII[0][1],)
    assert not seen_mods
    assert rad.mod is orig_mod
    assert "run" not in rad.__dict__
    assert inp.k == orig_k

    # 2. Failure inside _radiation with capture=True & factored_sw_beam=True
    fail_inside["on"] = True
    with pytest.raises(RuntimeError, match="injected _radiation failure"):
        RS.run_forward(f, ctx=ctx, radii=full_radii, capture=True, factored_sw_beam=True)
    assert seen_mods == [factored_mod]
    assert rad.mod is orig_mod
    assert "run" not in rad.__dict__
    assert inp.k == orig_k

    # 3. Subsequent default call (factored_sw_beam=False) sees orig_mod, never factored_mod
    fail_inside["on"] = False
    RS.run_forward(f, ctx=ctx, radii=full_radii)
    assert seen_mods == [factored_mod, orig_mod]
    assert rad.mod is orig_mod


def test_sw_beam_60digit_identity_and_resonance_boundary():
    """60-digit exact arithmetic proves the raw 1/(1-(k mu0)^2) and factored gfs_rad_sw_beam.cuh expressions
    are algebraically identical at ref03 col=40, lev=42, g1=82 (exact IEEE-754 inputs, |1 - k mu0| = 1.082e-6),
    and verifies continuity through exact resonance k*mu0 = 1 and both adjacent binary64 floats."""
    import decimal
    import math
    from woof.ad.gfs_v17.radiation import twin as tw

    tw.check_pins()
    assert "gfs_sw_beam" not in (ROOT / "woof/core/kernels/gfs_rrtmgp.cu").read_text()

    ts_f = float.fromhex("0x1.5856ea74f0f86p-10")
    w0_f = float.fromhex("0x1.f9a7590af40c7p-2")
    gs_f = float.fromhex("0x1.4222d35daa697p-3")
    mu_f = float.fromhex("0x1.8dc38aab7f55ap-1")

    def eval_raw_fac(ts_v, w0_v, gs_v, mu_v):
        with decimal.localcontext() as ctx:
            ctx.prec = 60
            D = decimal.Decimal
            to_d = lambda x: x if isinstance(x, D) else D.from_float(x)
            ts, w0, gs, mu = to_d(ts_v), to_d(w0_v), to_d(gs_v), to_d(mu_v)
            g1 = (8 - w0 * (5 + 3 * gs)) * D("0.25")
            g2 = 3 * w0 * (1 - gs) * D("0.25")
            k = ((g1 - g2) * (g1 + g2)).sqrt()
            e1 = (-ts * k).exp(); e2 = e1 * e1
            k_mu = k * mu
            g3 = (2 - 3 * mu * gs) * D("0.25"); g4 = 1 - g3
            a1 = g1 * g4 + g2 * g3; a2 = g1 * g3 + g2 * g4
            kg3, kg4 = k * g3, k * g4; Tn = (-ts / mu).exp()
            u = ts * (k - 1 / mu)
            expm1_over_u = D(1) if u == 0 else ((u.exp() - 1) / u)
            Dd = -(ts / mu) * e1 * expm1_over_u
            q = w0 / (k * (1 + e2) + g1 * (1 - e2)) / (1 + k_mu)
            R_fac = q * ((a2 + kg3) * (1 - e2) - 2 * (kg3 - a2 * k_mu) * e1 * Dd)
            T_fac = -q * ((a1 - kg4) * (e1 - e2 * Tn) + (1 + k_mu) * (a1 + kg4) * Dd)
            if k_mu == 1:
                return None, None, R_fac, T_fac, k
            RT2 = w0 / (k * (1 + e2) + g1 * (1 - e2)) / (1 - k_mu * k_mu)
            R_raw = RT2 * ((1 - k_mu) * (a2 + kg3) - (1 + k_mu) * (a2 - kg3) * e2 - 2 * (kg3 - a2 * k_mu) * e1 * Tn)
            T_raw = -RT2 * ((1 + k_mu) * (a1 + kg4) * Tn - (1 - k_mu) * (a1 - kg4) * e2 * Tn - 2 * (kg4 + a1 * k_mu) * e1)
            return R_raw, T_raw, R_fac, T_fac, k

    R_raw, T_raw, R_fac, T_fac, k_d = eval_raw_fac(ts_f, w0_f, gs_f, mu_f)
    assert abs(R_raw - R_fac) < decimal.Decimal("1e-50")
    assert abs(T_raw - T_fac) < decimal.Decimal("1e-50")

    # Exact resonance fixture in 60-digit Decimal (asserting k_mu == 1 and u == 0 limit branch execute):
    # w0 = 0.5, gs = 0.25 -> g1 = 1.28125, g2 = 0.28125, k = sqrt(1.0 * 1.5625) = 1.25 exact, mu = 0.8 -> k*mu = 1 exact.
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        D = decimal.Decimal
        ts_e, w0_e, gs_e, mu_e = D("0.01"), D("0.5"), D("0.25"), D("0.8")
        rr_e, tr_e, rf_e, tf_e, k_e = eval_raw_fac(ts_e, w0_e, gs_e, mu_e)
        assert k_e == D("1.25") and k_e * mu_e == D(1)
        assert rr_e is None and tr_e is None, "exact resonance center must hit k_mu == 1 / u == 0 branch"
        # Verify limit continuity against +/- 1e-20 Decimal perturbation around exact resonance
        for eps_d in (D("-1e-20"), D("1e-20")):
            rr_p, tr_p, rf_p, tf_p, _ = eval_raw_fac(ts_e, w0_e, gs_e, mu_e + eps_d)
            assert rr_p is not None and tr_p is not None
            assert abs(rr_p - rf_p) < D("1e-35") and abs(tr_p - tf_p) < D("1e-35")
            assert abs(rr_p - rf_e) < D("1e-18") and abs(tr_p - tf_e) < D("1e-18")

    # Binary64 resonance center mu_res = float(1/k) and both adjacent IEEE-754 neighbors for ref03 (40,42,82)
    mu_res = float(decimal.Decimal(1) / k_d)
    for mu_nb in (math.nextafter(mu_res, 0.0), mu_res, math.nextafter(mu_res, 2.0)):
        rr, tr, rf, tf, _ = eval_raw_fac(ts_f, w0_f, gs_f, mu_nb)
        if rr is not None:
            assert abs(rr - rf) < decimal.Decimal("1e-40")
            assert abs(tr - tf) < decimal.Decimal("1e-40")
        assert abs(rf - R_fac) < decimal.Decimal("1e-8")
        assert abs(tf - T_fac) < decimal.Decimal("1e-8")


@pytest.mark.gpu
@requires_gpu
def test_factored_sw_beam_fd_resolves_near_k_mu0_one_and_catches_bad_tangent():
    """THE BREAKAGE (the direct-beam case): near k mu0 = 1, the unfactored binary64 forward carries cancellation noise of
    ~eps / |1 - k mu0| in its direct-beam terms (e.g. 7.4e-11 in Tdir at ref03 col=40, lev=42, g1=82 where
    |1 - k mu0| = 1.082e-6), inflating _measured_rounding in air_temperature -> shortwave heating above 1e-6 of
    the tangent. Evaluating the FD probe with the algebraically identical factored form (gfs_rad_sw_beam.cuh)
    resolves the tangent on the same direction without modifying the forward file, while the real slot_gates
    checker still rejects a localized tangent defect."""
    import math
    import cupy as cp
    import numpy as np
    from woof.ad.gfs_v17 import check as CK
    from woof.ad.gfs_v17.radiation import step as RS
    from woof.ad.gfs_v17.radiation import twin as tw
    from woof.core import gfs_radiation as gr
    from woof.core.gfs_radiation_fix import ensure_radiation_data_dir

    # 1. Direct GPU near-resonance kernel control on exact ref03 col=40, lev=42, g1=82 + exact resonance & neighbors
    ts_f = float.fromhex("0x1.5856ea74f0f86p-10")
    w0_f = float.fromhex("0x1.f9a7590af40c7p-2")
    gs_f = float.fromhex("0x1.4222d35daa697p-3")
    mu_f = float.fromhex("0x1.8dc38aab7f55ap-1")
    g1_f = (8.0 - w0_f * (5.0 + 3.0 * gs_f)) * 0.25
    g2_f = 3.0 * w0_f * (1.0 - gs_f) * 0.25
    mu_res = 1.0 / math.sqrt((g1_f - g2_f) * (g1_f + g2_f))

    probe_code = f"""
    #include "{tw.BEAM}"
    __device__ void raw_beam(double ts, double w0, double gs, double mu, double& Rdir, double& Tdir) {{
      const double min_k = 1.e4 * 2.220446049250313e-16;
      const double g1 = (8.0 - w0 * (5.0 + 3.0 * gs)) * 0.25;
      const double g2 = 3.0 * (w0 * (1.0 - gs)) * 0.25;
      const double k = sqrt(fmax((g1 - g2) * (g1 + g2), min_k));
      const double e1 = exp(-ts * k), e2 = e1 * e1;
      double RT = 1.0 / (k * (1.0 + e2) + g1 * (1.0 - e2));
      const double k_mu = k * mu, d1 = 1.0 - k_mu * k_mu;
      RT = w0 * RT / ((fabs(d1) >= 2.220446049250313e-16) ? d1 : 2.220446049250313e-16);
      const double g3 = (2.0 - 3.0 * mu * gs) * 0.25, g4 = 1.0 - g3;
      const double a1 = g1 * g4 + g2 * g3, a2 = g1 * g3 + g2 * g4;
      const double kg3 = k * g3, kg4 = k * g4, Tn = exp(-ts / mu);
      Rdir = RT * ((1.0 - k_mu) * (a2 + kg3) - (1.0 + k_mu) * (a2 - kg3) * e2 - 2.0 * (kg3 - a2 * k_mu) * e1 * Tn);
      Tdir = -RT * ((1.0 + k_mu) * (a1 + kg4) * Tn - (1.0 - k_mu) * (a1 - kg4) * e2 * Tn - 2.0 * (kg4 + a1 * k_mu) * e1);
      Rdir = fmax(0.0, fmin(Rdir, 1.0 - Tn));
      Tdir = fmax(0.0, fmin(Tdir, 1.0 - Tn - Rdir));
    }}
    extern "C" __global__ void eval_pair(int n, const double* pts, double* out) {{
      int i = blockIdx.x * blockDim.x + threadIdx.x;
      if (i >= n) return;
      double ts = pts[4*i+0], w0 = pts[4*i+1], gs = pts[4*i+2], mu = pts[4*i+3];
      double rr, tr;
      raw_beam(ts, w0, gs, mu, rr, tr);
      gsb::J jr, jt;
      gsb::beam(ts, w0, gs, mu, jr, jt);
      out[6*i+0] = rr; out[6*i+1] = tr;
      out[6*i+2] = jr.v; out[6*i+3] = jt.v;
      out[6*i+4] = jr.d[0]; out[6*i+5] = jt.d[0];
    }}
    """
    pmod = cp.RawModule(code=probe_code, options=("-std=c++17", "--fmad=false", f"-I{tw._HERE}"))
    h_fd = 1e-7
    pts = np.array([
        [ts_f, w0_f, gs_f, mu_f],
        [ts_f + h_fd * ts_f, w0_f, gs_f, mu_f],
        [ts_f - h_fd * ts_f, w0_f, gs_f, mu_f],
        [ts_f, w0_f, gs_f, math.nextafter(mu_res, 0.0)],
        [ts_f, w0_f, gs_f, mu_res],
        [ts_f, w0_f, gs_f, math.nextafter(mu_res, 2.0)],
    ], dtype=np.float64)
    out_d = cp.zeros((len(pts), 6), dtype=np.float64)
    pmod.get_function("eval_pair")((1,), (len(pts),), (len(pts), cp.asarray(pts), out_d))
    res = out_d.get()
    # Same-direction FD along ts at h=1e-7 on ref03 col=40, lev=42, g1=82:
    # Raw FD loses resolution from binary64 cancellation; factored FD matches exact dTdir/dts cleanly
    dt_exact = res[0, 5]
    fd_raw = (res[1, 1] - res[2, 1]) / (2.0 * h_fd * ts_f)
    fd_fac = (res[1, 3] - res[2, 3]) / (2.0 * h_fd * ts_f)
    assert abs(fd_raw / dt_exact - 1.0) > 1e-3, f"raw control must lose resolution: {fd_raw/dt_exact}"
    assert abs(fd_fac / dt_exact - 1.0) < 1e-7, f"factored FD must resolve cleanly: {fd_fac/dt_exact}"
    # Exact resonance and both neighboring floats stay continuous in factored beam (finite limit ~4.932e-4)
    for row_i in (3, 4, 5):
        assert abs(res[row_i, 3] - res[0, 3]) < 1e-8
        assert abs(res[row_i, 2] - res[0, 2]) < 1e-8

    # 2. Full 112-column oracle: require actual near-branch execution (>0 diff) AND run REAL slot_gates
    #    on both clean and localized-defect tangents!
    o = dict(np.load(ORACLE))
    T = lambda a: cp.asarray(np.ascontiguousarray(a.T))
    cols = dict(prsl=T(o["in_p_lay"]), tgrs=T(o["in_t_lay"]), prsi=T(o["in_p_lev"]), q=T(o["in_q"]),
                o3=T(o["in_o3"]), qc=T(o["in_qc"]), qi=T(o["in_qi"]), qr=T(o["in_qr"]), qs=T(o["in_qs"]),
                effc=T(o["in_effc"]), effi=T(o["in_effi"]), effs=T(o["in_effs"]), cnvw=T(o["in_cnvw"]))
    for k_ in ("tsfc", "semis", "lat", "lon", "alb_nir_dir", "alb_nir_dif", "alb_vis_dir", "alb_vis_dif"):
        cols[k_] = cp.asarray(o["in_" + k_])
    hdr = o["hdr"]
    idate4 = (int(hdr[11]), int(hdr[9]), int(hdr[10]), int(hdr[8]))
    jdate8 = (int(hdr[2]), int(hdr[3]), int(hdr[4]), 0, int(hdr[5]), int(hdr[6]), 0, 0)
    L = int(cols["prsl"].shape[0])
    data = ensure_radiation_data_dir()
    fwd = gr.GfsRadiation(nlay=L, precision="double", data_dir=data)
    ts = fwd.time_scalars(idate4, jdate8, float(o["sec"]), float(o["dt"]))
    cells, nmesh = o["cells"], int(o["nmesh"])
    fac_mod = RS._factored_sw_beam_mod(fwd)
    hold = RS.HeldSampling()
    plain = fwd.mod

    def run_mod(c, mod):
        fwd.mod = RS._SamplingModule(mod, hold)
        hold._begin()
        try:
            r = fwd.run(c, ts, cells, nmesh)
        finally:
            fwd.mod = plain
        hold._end()
        return {k_: (v_.copy() if hasattr(v_, "copy") else v_) for k_, v_ in r.items()}

    r_raw = run_mod(cols, plain)
    r_fac = run_mod(cols, fac_mod)
    base_diff = float(cp.max(cp.abs(r_fac["htrsw"] - r_raw["htrsw"])))
    assert 0.0 < base_diff < 1e-11, f"expected near-branch hit with tiny binary64 diff, got {base_diff}"

    # Build a real slot_gates harness for q -> htrsw using factored_sw_beam FD forward
    from types import SimpleNamespace
    tl = tw.GfsRadiationTwin(nlay=L, mode="tl", data_dir=data)
    ad = tw.GfsRadiationTwin(nlay=L, mode="ad", data_dir=data)
    pre = {
        "physics_timestep_initial_air_temperature": cols["tgrs"].copy(),
        "q": cols["q"].copy(),
        "htrsw": cp.zeros_like(r_fac["htrsw"]),
    }

    def oracle_binding(state, ctx):
        c_cur = dict(cols, q=state.fields["q"])
        state.fields["htrsw"][...] = run_mod(c_cur, fac_mod)["htrsw"]

    class OracleSwTwin:
        slot = "gfs_rad_oracle_sw"
        reads = ("q",)
        writes = ("htrsw",)
        switches = ()
        def __init__(self, defect=None):
            self._defect = defect
        def inputs_for(self, snap):
            return ("q",)
        def outputs_for(self, snap):
            return ("htrsw",)
        def tl(self, snap, d):
            c_cur = dict(cols, q=snap["q"])
            _, tan = tw.tangent_linear(tl, c_cur, {"q": d("q")}, ts, cells, nmesh)
            out = tan["htrsw"].copy()
            if self._defect is not None:
                lv_d, cl_d = self._defect
                out[lv_d, cl_d] *= 1.05
            d("htrsw")[...] = out
        def ad(self, snap, a):
            c_cur = dict(cols, q=snap["q"])
            _, grd = tw.adjoint(ad, c_cur, ts, cells, nmesh, {"htrsw": a("htrsw")})
            a("q")[...] += grd["q"]

    sizes = (1e-2, 3e-3, 1e-3, 1e-5, 1e-6, 1e-7)
    # Clean twin passes the REAL slot_gates
    clean_res = CK.slot_gates(oracle_binding, OracleSwTwin(), pre, SimpleNamespace(iteration=0), sizes=sizes, seed=17)
    p_clean = clean_res["pairs"][0]
    assert p_clean.get("best") is not None and p_clean["best"]["dev"] < 1e-6, p_clean
    assert clean_res.get("pairs_with_wrong_words", []) == [], clean_res.get("pairs_with_wrong_words")
    assert clean_res.get("unresolved_pairs_off_pointwise", []) == []

    # Localized 5% defect on a single high-amplitude cell MUST be rejected by the REAL slot_gates
    _, tan_probe = tw.tangent_linear(tl, cols, {"q": cols["q"] * 0.1}, ts, cells, nmesh)
    flat_max = int(cp.argmax(cp.abs(tan_probe["htrsw"])))
    lv_max, cl_max = divmod(flat_max, int(cols["q"].shape[1]))
    bad_res = CK.slot_gates(oracle_binding, OracleSwTwin(defect=(lv_max, cl_max)), pre,
                            SimpleNamespace(iteration=0), sizes=sizes, seed=17)
    assert len(bad_res.get("pairs_with_wrong_words", [])) > 0, (
        f"real slot_gates MUST reject localized 5% tangent defect at ({lv_max},{cl_max}), got: {bad_res}"
    )
    assert bad_res["pairs"][0]["wrong_words"]["fails"] is True
