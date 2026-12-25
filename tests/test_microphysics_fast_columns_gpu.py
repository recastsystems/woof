"""Every microphysics fast form against its ordinary form on 3,072 built columns (tests/fast_form_columns.py)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.config import MP_PHYSICS_ACCEPTED
from fast_form_columns import NX, NY, NZ, columns, corrections, faults, forget_compiled, nudge

pytestmark = [requires_gpu, pytest.mark.gpu]

NUMBER = {"nc": "nqc", "nr": "nqr", "ni": "nqi", "ns": "nqs", "ng": "nqg", "nh": "nqh"}
AEROSOL = {"nwfa": 3e8, "nifa": 1e6, "nwfa2d": 1e5, "nifa2d": 1e2, "nccn": 6e8, "nn": 6e8}
ORDINARY = {"WOOF_FAST_DEFAULTS": "0", "ARWEN_PLUS": "0"}
FAST = {"WOOF_FAST_DEFAULTS": "1", "ARWEN_PLUS": "1"}
#: TEMPO's own arithmetic is 64 bits wide, so its ordinary form is the column in binary64.
WIDE = {"WOOF_TEMPO_FAST_FLOAT": "0"}
GFS = {"tempo_profile": "gfs_v17"}
#: Off land, GFS v17's fused kernel starts from the sea's droplet number (5e7 per m3) and the ordinary column from the
#: land's.  That is a documented choice (woof.core.gfs_v17_fast_graph), so this file runs both with the land's.
LAND_DROPS = {"WOOF_GFS_V17_SEA_DROPLETS": "0"}


def start(mp, seed=None, dt=18.0, **options):
    """The built columns as a run's state, its configuration, and the names of the fields given."""
    import cupy as cp
    from woof.config import RunConfig
    from woof.core.state import DomainState
    made = columns()
    f32 = lambda a: cp.asarray(np.ascontiguousarray(a), cp.float32)
    cfg = RunConfig(nx=NX, ny=NY, nz=NZ, dx=3000.0, dy=3000.0, dt=dt, ztop=20000.0, run_seconds=3600.0, moist=True,
                    mp_physics=mp, **options)
    state = DomainState(cfg)
    state.p[...], state.thb[...], state.phb[...] = f32(made["p"]), 300.0, 0.0
    state.thp[...], state.qv[...] = f32(made["theta"] - 300.0), f32(made["qv"])
    state.alt[...] = f32(287.0 * made["t"] * (1 + 1.608 * made["qv"]) / made["p"])
    state.php[...], state.w[...] = f32(made["z_interface"] * 9.81), f32(made["w"])
    held = ["thp", "qv"]
    for name, source in [(q, q) for q in ("qc", "qr", "qi", "qs", "qg", "qh")] + list(NUMBER.items()):
        array = getattr(state, name, None)
        if array is not None:
            array[...] = f32(made[source])
            held.append(name)
    if getattr(state, "qir", None) is not None:             # P3's rimed mass and volume
        state.qir[...] = state.qi * f32(np.random.default_rng(3).choice([0, 0.3, 0.95], (NY, NX)))
        state.qib[...] = state.qi / 400.0
        held += ["qir", "qib"]
    for name, source in (("qvolg", "qg"), ("volg", "qg"), ("qvolh", "qh")):
        array = getattr(state, name, None)
        if array is not None and array.shape == state.p.shape:
            array[...] = getattr(state, source) / 500.0
            held.append(name)
    for name, value in AEROSOL.items():
        if getattr(state, name, None) is not None:
            getattr(state, name)[...] = value
            held.append(name)
    if seed is not None:
        rng = np.random.default_rng(seed)
        for name in held:
            if getattr(state, name).ndim == 3:
                nudge(getattr(state, name), rng)
    land = cp.asarray(np.where(np.arange(NX) % 3 == 0, 2.0, 1.0) * np.ones((NY, 1)), cp.float32)      # XLAND, which WDM6/7 read
    # not the run's first call: there TEMPO seeds its numbers, in the ordinary runtime whatever the form
    state.physics = SimpleNamespace(refl_10cm=None, microphysics_updates=1, state=state, mp_physics=mp,
                                    fields={"xland": land, "xice": cp.zeros((NY, NX), cp.float32)})
    if mp == 11:
        state.physics.fields.update(_cam_fields(state, cfg, made))
    if mp == 18:
        from woof.core.nssl2_contract import resolve_nssl2_mode_for_config
        from woof.core.nssl2_default_hooks import make_nssl2_production_binding
        from woof.core.nssl2_runtime import _PRECIPITATION_SLOTS
        state.physics.microphysics = SimpleNamespace(**{part: state.scratch((NY, NX), slot) for part, slot in _PRECIPITATION_SLOTS})
        state.physics.nssl2_binding = make_nssl2_production_binding(
            state, dt, mode=resolve_nssl2_mode_for_config(cfg), nssl_cccn=cfg.nssl_cccn,
            shapes=(cfg.nssl_alphah, cfg.nssl_alphahl, cfg.nssl_icdx, cfg.nssl_icdxhl))
    if mp == 95:                                            # its saturation tables are filled when a domain is made
        from woof.core.etanew import initialize_state
        initialize_state(state, cfg)
    return state, cfg, held


def _cam_fields(state, cfg, made):
    """What CAM 5.1's clouds read from the driver: the air of the step's start, and a turbulence that makes droplets."""
    import cupy as cp
    from woof.core.cam5_coupling import field_shapes
    fields = {name: cp.zeros(shape, cp.float32) for name, shape in field_shapes(cfg).items()}
    middle, p = 0.5 * (made["z_interface"][1:] + made["z_interface"][:-1]), np.log(made["p"])
    slope = np.diff(p, axis=0) / np.diff(middle, axis=0)
    at = lambda k, level: p[level] + slope[min(level, NZ - 2)] * (made["z_interface"][k] - middle[level])
    faces = np.exp(np.stack([at(k, min(k, NZ - 1)) for k in range(NZ + 1)]))
    given = {"cam_p_hyd": made["p"], "cam_t_phy": made["t"], "cam_p8w": faces, "tke_pbl": np.full((NZ + 1, NY, NX), 0.4),
             "cam_kvh": np.full((NZ + 1, NY, NX), 5.0), "snowh": np.zeros((NY, NX))}
    fields.update({name: cp.asarray(np.ascontiguousarray(value), cp.float32) for name, value in given.items()})
    return fields


def run(monkeypatch, mp, switches, seed=None, **options):
    """One 18 s call of scheme ``mp``: every array it leaves, in float64."""
    import cupy as cp
    from woof.core import microphysics
    for name, value in switches.items():
        monkeypatch.setenv(name, value)
    state, cfg, held = start(mp, seed, **options)
    done = microphysics.apply(state, cfg, 18.0, refl_10cm_due=True)
    fields = {name: getattr(state, name) for name in held}
    fields.update({name: getattr(state, name) for name in ("effc", "effi", "effs", "h_diabatic")
                   if isinstance(getattr(state, name, None), cp.ndarray)})
    for name in ("rainnc", "snownc", "graupelnc", "sr"):
        if isinstance(getattr(done, name, None), cp.ndarray):
            fields["surface " + name] = getattr(done, name)
    if state.physics.refl_10cm is not None:
        fields["refl"] = state.physics.refl_10cm
    return {name: cp.asnumpy(array).astype(np.float64) for name, array in fields.items()}


def _ordinary(options):
    """The options of the ordinary run: the mixed column is a form of its own, named by an option."""
    return {k: v for k, v in options.items() if k != "tempo_precision"}


def _fused_tempo(monkeypatch):
    """Whether each call of WOOF-ArWen+ TEMPO took its fused column, in order."""
    from woof.core.arwen_plus_tempo import ArwenPlusTempoRuntime
    taken, real = [], ArwenPlusTempoRuntime._can_use_arwen_fast
    monkeypatch.setattr(ArwenPlusTempoRuntime, "_can_use_arwen_fast",
                        lambda *a, **k: taken.append(real(*a, **k)) or taken[-1])
    return taken


def _one_snow(monkeypatch):
    """TEMPO v3.2.5's own snow moments in both widths.  A plain run takes the moments TEMPO 3.3.0 corrected and the
    rain-snow table built for them, in binary32 only: a documented correction (woof.core.tempo_fast._SNOW_MASS), worth
    0.5 percent of the surface precipitation of columns like these in an hour, and not what this file judges."""
    from woof import tempo_assets
    monkeypatch.setattr(tempo_assets, "corrected_snow_tables", lambda *args, **kwargs: None)


def _exact_growth(monkeypatch):
    """P3's ``1 - exp(-x)`` taken exactly in both forms.

    WRF's line (module_mp_p3.F :3202-3228) takes it in binary32 and divides by x: at x below 1e-5 its last bit decides
    how much of the supersaturation becomes rain and how much cloud, in either form, so the two scatter by 5 percent
    of the rain in columns like these while every other line agrees to 7e-6.  That scatter is WRF's own; with the line
    exact in both, any other difference shows."""
    from woof.core import p3_device
    real = p3_device.p3_source
    lines = {"(1.0f - expf(-(xx * dt)))": "(-expm1f(-(xx * dt)))",
             "(1.0f - (float)exp(-(double)(xx * dt)))": "((float)(-expm1(-(double)(xx * dt))))"}

    def source(**options):
        text = real(**options)
        for line, exact in lines.items():
            if options.get("fast") or "expf" not in line:
                assert text.count(line) == 3, (line, text.count(line))
            text = text.replace(line, exact)
        return text
    monkeypatch.setattr(p3_device, "p3_source", source)


#: By scheme, fields whose allowance is WRF's own arithmetic, in the field's unit.  Aerosol-aware Thompson freezes haze by
#: Koop's law (module_mp_thompson.F :5521-5546), ten to the power of a cubic in the supersaturation, on RSLF's eighth-order
#: polynomial.  Near -78 C the polynomial's terms cancel to 0.15 Pa from 3,500, so its last bits are 0.7 percent of the
#: vapour pressure and up to a factor of 25 in the crystals frozen, either way, in the ordinary form as in the fast one.
#: P3 (50 to 53) keeps the number of a rain or cloud that froze or was collected whole as long as 1e-14 kg/kg of it is
#: left, and what is left is the last bit of one subtraction (p3.cu, iice_loop3).  Below -40 C that number becomes crystals
#: without mass.  A fused subtraction leaves a remainder more often than WRF's two roundings: in 1 of 50 cells with ice, all
#: of a few crystals per kg, the crystals are half as many again or as few, and the mean size over all cells is 1 to 2 um lower.
#: NTU (56) scatters about eight times as far as a nudge.  Of the 271 cells of 153,600 whose rain moves by 1e-6 kg/kg, 176 gain
#: it, which chance does not give: a one-sided cause is still to be found.  It is not contraction (without it: 201 of 335).
#: So the scatter alone has more room here, and the mean is held to its ordinary bound.
WRF_SCATTER = {28: {"ni": 2e4, "nwfa": 2e4, "effi": 0.2}, **dict.fromkeys((50, 51, 52, 53), {"effi": 20.0}),
               56: {name: (room, None) for name, room in {"qv": 4e-8, "qc": 4e-8, "qr": 1.1e-5, "qg": 2.6e-6, "qh": 1.7e-6,
                                                          "nh": 3.4, "h_diabatic": 1e-5}.items()}}


HRRR = dict(thompson_version="wrf_39_noaa", thompson_fork_snow_fall="wrf_39_noaa")      # what the HRRR recipes run
CASES = {**{str(mp): (mp, {}, {}) for mp in (3, 4, 5, 6, 8, 10, 14, 15, 16, 26, 28, 38, 40, 50, 900)},
         "6 with hail": (6, dict(wsm6_hail_opt=1), {}), "28 of the HRRR": (28, HRRR, {}),
         "900 from binary64": (900, {}, WIDE), "900 from binary64, no WOOF-ArWen+": (900, {}, WIDE, {"ARWEN_PLUS": "0"}),
         "900 mixed from binary64": (900, {"tempo_precision": "mixed"}, WIDE, {"ARWEN_PLUS": "0"}),
         "900 of GFS v17": (900, GFS, {"WOOF_TEMPO_GFS_FAST": "0"}, {"ARWEN_PLUS": "0", **LAND_DROPS}),
         "900 of GFS v17 from binary64": (900, GFS, WIDE, {"ARWEN_PLUS": "0", **LAND_DROPS})}

#: TEMPO in 32 bits against its own column in 64 (and GFS v17's fused form against the plain one): what 32 bits cost, as a share
#: of the field.  Measured 22 Dec 2026: at most 5.2e-5 (crystal number), 4.7e-5 (heating), 3e-5 (snow).  The mean over the columns
#: is still judged at 1e-6, but for the crystals of GFS v17: its thinnest ice is 0.5 um smaller, and its radiation forms its own sizes.
SIZE = {case: 6e-5 for case in CASES if "from binary64" in case or "GFS v17" in case}
SHIFTED = {"900 of GFS v17 from binary64": {"effi": 6.0, "h_diabatic": 2e-6}}


@pytest.mark.parametrize("case", CASES)
def test_the_fast_form_is_the_ordinary_scheme(monkeypatch, case):
    mp, options, ordinary_too, *more = CASES[case]
    fast_too = more[0] if more else {}
    from woof import numerics
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    if mp == 50:
        _exact_growth(monkeypatch)
    if ordinary_too is WIDE:
        _one_snow(monkeypatch)
    if ordinary_too:
        forget_compiled()
    ordinary, nudged = (run(monkeypatch, mp, {**ORDINARY, **ordinary_too}, seed=seed, **_ordinary(options))
                        for seed in (None, 11))
    if ordinary_too:
        forget_compiled()
    for name in ordinary_too:
        monkeypatch.delenv(name)
    taken = _fused_tempo(monkeypatch) if mp == 900 and "ARWEN_PLUS" not in fast_too else None
    fast = run(monkeypatch, mp, {**FAST, **fast_too}, **options)
    if ordinary_too:
        forget_compiled()
    assert taken is None or taken[-1], "WOOF-ArWen+ left TEMPO to the ordinary runtime"
    rain = (ordinary["surface rainnc"] > 0.01).sum()
    assert ordinary["qr"].max() > 1e-3 and rain > 100, f"the columns do not rain: {ordinary['qr'].max()}, {rain}"
    assert any((fast[name] != ordinary[name]).any() for name in ("qv", "qr", "qi", "thp")), "both runs were one form"
    said = faults(ordinary, fast, nudged, size=SIZE.get(case, 2e-6),
                  absolute={"refl": 0.02, **WRF_SCATTER.get(mp, {}), **SHIFTED.get(case, {})})
    assert not said, "; ".join(said)


def test_arwen_plus_tempo_drops_the_rain_plain_tempo_drops(monkeypatch):
    """Both in 32 bits, so nothing but the form differs.  WOOF-ArWen+ skipped the rain's second weighing in columns where cloud
    condensed and no rain evaporated: the air had thinned, the rain fell with the density of before, and every column
    that differed had more rain on the ground (up to 0.0017 mm in one 18 s step)."""
    from woof import numerics
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    plain = run(monkeypatch, 900, {**FAST, "ARWEN_PLUS": "0"})
    taken = _fused_tempo(monkeypatch)
    plus = run(monkeypatch, 900, FAST)
    assert taken[-1], "WOOF-ArWen+ left TEMPO to the ordinary runtime"
    ground, aloft = (plus[name] - plain[name] for name in ("surface rainnc", "qr"))
    grew = plus["qc"] > 1e-6
    assert (grew.any(axis=0) & (plain["surface rainnc"] > 1e-3)).sum() > 100, "no column both condensed cloud and rained"
    assert np.abs(ground).max() < 2e-5, f"{(ground > 1e-6).sum()} columns rain more, {(ground < -1e-6).sum()} less, by up to {np.abs(ground).max():.2g} mm"
    assert np.abs(aloft).max() < 2e-8, f"rain aloft differs by {np.abs(aloft).max():.2g} kg/kg"


#: Thompson 38 has one form, whose words are WRF's under strict numerics.
STRICT = {"GPUWM_NUMERICS": "strict"}
FROZEN = {"8": (8, {}, {}, "0"), "28": (28, {}, {}, "0"), "38": (38, {}, STRICT, "0"), "28 of the HRRR": (28, HRRR, {}, "0"), "900": (900, {}, WIDE, "0"),
          "900 of WOOF-ArWen+": (900, {}, WIDE, "1"), "900 mixed": (900, {"tempo_precision": "mixed"}, WIDE, "0"), "900 of GFS v17": (900, GFS, WIDE, "0")}


@pytest.mark.parametrize("dt", [18.0, 20.0, 60.0])
@pytest.mark.parametrize("case", FROZEN)
def test_a_cloud_frozen_below_minus_38_leaves_as_much_as_in_the_ordinary_scheme(monkeypatch, case, dt):
    """THE BREAKAGE THIS PREVENTS (21 Dec 2026): Thompson and TEMPO freeze all cloud below -38 C at the end of a step,
    ``qcten - xrc*odt`` and then ``qc + qcten*dt``.  What is left is the rounding of those two products, 1e-12 to 1e-10
    kg/kg in WRF's 32 bits, and nothing in TEMPO's 64.  It is cloud to the next step, which freezes it again.  On these
    columns WRF's Thompson leaves cloud in 6 of 100 frozen cells and TEMPO in none; with the products fused into the
    sums, aerosol-aware Thompson and TEMPO in 32 bits both left it in 36 to 37."""
    import cupy as cp
    from woof import numerics
    from woof.core import microphysics
    mp, options, ordinary_too, plus = FROZEN[case]
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    taken = _fused_tempo(monkeypatch) if plus == "1" else None

    back = {"GPUWM_NUMERICS": "fast"} if ordinary_too is STRICT else {name: "1" for name in ordinary_too}

    def left(switches, options):
        for name, value in switches.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(numerics, "_mode", switches.get("GPUWM_NUMERICS", "fast"))
        if ordinary_too:
            forget_compiled()
        state, cfg, _ = start(mp, dt=dt, **options)
        cold = (state.thp + 300.0) * (state.p / 1e5) ** (287.0 / 1004.0) < 234.0
        rng = np.random.default_rng(5)
        state.qc[...] = cp.asarray(np.where(cp.asnumpy(cold), 10.0 ** rng.uniform(-4.5, -2.7, cold.shape), 0.0), cp.float32)
        for name in ("qi", "ni", "qs", "qg", "qr", "nr"):
            getattr(state, name)[...] = 0.0
        if getattr(state, "nc", None) is not None:
            state.nc[...] = cp.where(cold, cp.float32(1e8), cp.float32(0.0))
        microphysics.apply(state, cfg, dt)
        assert int(cold.sum()) > 5000 and float(state.qi[cold].mean()) > 1e-5, "nothing froze"
        return float((state.qc[cold] > 0).mean()), int(cold.sum())
    (ordinary, cells), (fast, _) = left({**ORDINARY, **ordinary_too}, _ordinary(options)), left({"WOOF_FAST_DEFAULTS": "1", "ARWEN_PLUS": plus, **back}, options)
    assert taken is None or taken[-1], "WOOF-ArWen+ left TEMPO to the ordinary runtime"
    chance = (max(ordinary * (1 - ordinary), 1e-3) / cells) ** 0.5
    assert abs(fast - ordinary) < 0.01 + 5 * chance, (
        f"cloud is left in {100 * fast:.1f} percent of the frozen cells, {100 * ordinary:.1f} in the ordinary scheme")


#: Every scheme a run may name but dry air's and TEMPO, whose strict column is 64 bits wide and is held above.
EVERY = tuple(mp for mp in sorted(MP_PHYSICS_ACCEPTED) if mp not in (0, 900))
ROOT = Path(__file__).resolve().parents[1]
_CHILD = """
import json, os, sys
sys.path[:0] = [sys.argv[1] + "/tests", sys.argv[1]]
if os.environ.get("WOOF_BRANCHES_ROOT"):
    import fast_form_branches                 # counts the branches of this process's kernels
import numpy as np, pytest
from test_microphysics_fast_columns_gpu import _exact_growth, run
from fast_form_columns import one_text
one_text()
mp, patch = int(sys.argv[2]), pytest.MonkeyPatch()
if mp in (50, 51, 52, 53):
    _exact_growth(patch)
np.savez(sys.argv[4], **run(patch, mp, {}, json.loads(sys.argv[3])))
"""


def _rcon_table():
    """RCON's table, staged as a user stages it.  WRF has no file of it to download, and the set-up script of the card tests
    (tools/battery/provision_gpu_leg.sh) leaves it out: in a fresh home scheme 29 stopped on a missing file."""
    from woof.tables import status
    if status({"mp_physics": 29}).missing:
        done = subprocess.run([sys.executable, "-m", "woof.cli", "fetch-tables", "--schemes", "rcon"], cwd=ROOT,
                              capture_output=True, text=True, timeout=2400)
        assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-1500:]


@pytest.mark.parametrize("mp", EVERY)
def test_a_plain_run_is_the_strict_one(tmp_path, mp):
    """What the numerics mode chooses at once, scheme by scheme: the loader's second texts, the math library, contraction and
    the binary32 rewrite.  The test above switches the fused forms alone."""
    def process(mode, seed=None):
        out, both = tmp_path / f"{mode}{seed}.npz", corrections("0")
        switches = {"strict": {"GPUWM_NUMERICS": "strict", **ORDINARY}, "plain": {"GPUWM_NUMERICS": "fast", **FAST}}[mode]
        done = subprocess.run([sys.executable, "-c", _CHILD, str(ROOT), str(mp), json.dumps(seed), str(out)],
                              env={**os.environ, **both, **switches}, capture_output=True, text=True, timeout=1800)
        assert done.returncode == 0, done.stderr[-1500:]
        return dict(np.load(out))
    if mp == 29:
        _rcon_table()
    ordinary, nudged, fast = process("strict"), process("strict", 11), process("plain")
    said = faults(ordinary, fast, nudged, absolute={"refl": 0.02, **WRF_SCATTER.get(mp, {})})
    assert not said, "; ".join(said)
