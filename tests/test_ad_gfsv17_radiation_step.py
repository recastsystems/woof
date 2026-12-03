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
