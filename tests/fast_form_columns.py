"""Built columns that reach a scheme's branches, and one judge for a fast form against the ordinary form.

THE BREAKAGE THIS PREVENTS (3.0.20): the fused MYNN plume kernel left out two pieces of WRF's code, and its test passed
because its columns grew no such plume; the fused longwave gave every layer's lower edge the wrong Planck fraction, 0.005
K/day one way, and its test allowed 1.2 K/day.  A fast form is run here on columns that range from the tropics to the
polar night, dry to a quarter supersaturated, and its difference is held to what one bit in the inputs does to the
ordinary form: in size, and in the mean over the columns, which rounding leaves at zero and a missing term does not.
"""
from __future__ import annotations

import numpy as np

NZ, NY, NX = 50, 48, 64
ETA = 1 - np.linspace(0, 1, NZ + 1) ** 1.6

#: Surface temperature, lapse rate (K/km) and tropopause temperature of eight climates, a band of columns each.
CLIMATES = ((302.0, 6.3, 196.0), (295.0, 6.5, 212.0), (274.0, 6.2, 215.0), (246.0, 4.5, 218.0),
            (308.0, 8.0, 210.0), (288.0, 6.0, 214.0), (277.0, 5.0, 206.0), (235.0, 3.0, 214.0))

#: One particle's mass, for the number that goes with each species' mass.
PARTICLE = {"qc": 1.3e-9, "qr": 5e-7, "qi": 1e-11, "qs": 1e-7, "qg": 1e-6, "qh": 1e-5}


def columns(seed=7, near_ground=False, top=5000.0, eta=None):
    """Pressure, temperature, vapour, six water species and their numbers, and vertical motion, in float64.

    ``near_ground``: the first layers are 20 to 60 m deep, as a boundary-layer scheme needs, not 230 m; the levels are
    then those of ``eta`` (:data:`ETA`).  ``top``: the pressure at the model's top."""
    r, shape = np.random.default_rng(seed), (NY, NX)
    climate = np.array(CLIMATES)[np.arange(NX) // (NX // 8)]
    surface, lapse, tropopause = (np.broadcast_to(climate[:, j], shape) for j in range(3))
    ps = 1.01e5 - 1.6e4 * r.random(shape) * (np.arange(NY)[:, None] % 3 == 0)
    s = (ETA if eta is None else eta)[:, None, None] if near_ground else np.linspace(1, 0, NZ + 1)[:, None, None] ** 1.35
    edge = top + s * (ps - top)
    p = np.sqrt(edge[1:] * edge[:-1])
    z = -7.6 * np.log(p / ps)
    t = np.maximum(surface - lapse * z, tropopause) + r.normal(0, 2, shape) + np.sin(z / 1.5 + 6.28 * r.random(shape))
    t = t + (r.random(shape) < 0.3) * 6 * np.exp(-((z - 1.2) / 0.5) ** 2)
    over_water = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    over_ice = 611.2 * np.exp(21.8745584 * (t - 273.16) / (t - 7.66))
    q_water, q_ice = (0.622 * e / np.maximum(p - e, 0.2 * p) for e in (over_water, over_ice))
    humidity = r.choice([0.25, 0.7, 0.95, 1.0, 1.02, 1.25], shape) * (1 + 0.1 * np.sin(z / 0.8 + 6.28 * r.random(shape)))
    qv = np.maximum(humidity * np.where((t < 258) & (r.random(shape) < 0.5), q_ice, q_water), 1e-7)
    mixed, depth = np.zeros(shape, bool), np.full(shape, 0.3)
    if near_ground:
        # Over half the columns hold a daytime layer stirred to one potential temperature, warmest at the ground, whose
        # top is anywhere from dry to over-moist: without it no dry plume rises, and few cloudy ones.
        mixed, depth = r.random(shape) < 0.55, r.uniform(0.3, 3.0, shape)
        level = np.argmin(np.abs(z - depth), 0)[None]
        pick = lambda a: np.take_along_axis(a, level, 0)
        exner, stirred = (p / 1e5) ** (287.0 / 1004.0), mixed & (z < depth)
        t = np.where(stirred, (pick(t / exner) - 0.3 + r.uniform(0.2, 2.5, shape) * np.exp(-z / 0.06)) * exner, t)
        moist = pick(q_water) * r.choice([0.2, 0.6, 0.9, 1.05, 1.2], shape)
        qv = np.where(stirred, np.maximum(moist * (1.08 - 0.08 * z / depth), 1e-7), qv)
    out = {}
    for name, particle in PARTICLE.items():
        on, middle, width = r.random(shape) < 0.65, r.uniform(0, 14, shape), r.uniform(0.4, 4, shape)
        peak = 10 ** np.where(r.random(shape) < 0.15, r.uniform(-13, -7, shape), r.uniform(-7, -2.3, shape))
        q = on * peak * np.exp(-((z - middle) / width) ** 2)
        out[name] = np.where(q > 1e-14, q, 0)
        out["n" + name] = out[name] / particle * 10 ** r.uniform(-1.5, 1.5, shape)
    dz = 287.0 / 9.81 * t * (1 + 0.608 * qv) * np.log(edge[:-1] / edge[1:])
    w = np.zeros((NZ + 1, *shape))
    w[1:-1] = r.choice([-3, 0, 0.1, 2, 15], shape) * np.sin(np.pi * np.arange(1, NZ) / NZ)[:, None, None]
    return dict(out, mixed=mixed, depth=1000 * depth, ps=ps, p=p, t=t, theta=t / (p / 1e5) ** (287.0 / 1004.0), qv=qv, w=w,
                z_interface=np.concatenate([np.zeros((1, *shape)), np.cumsum(dz, 0)]))


def ground(made, seed=5):
    """What lies under :func:`columns`: day and night, land and sea, calm to storm winds, and the wind above them.

    Fluxes run from a clear night's -80 W/m2 to a desert afternoon's 500, and the friction velocity from 0.03 to 1.5 m/s."""
    r, shape = np.random.default_rng(seed), (NY, NX)
    z = 0.5 * (made["z_interface"][1:] + made["z_interface"][:-1])
    sea = r.random(shape) < 0.3
    heat = np.where(made["mixed"], r.uniform(15, 500, shape), np.where(r.random(shape) < 0.7, r.uniform(-80, 0, shape),
                                                                       r.uniform(0, 80, shape)))
    heat = np.where(sea, np.clip(heat * 0.4, -30, 200), heat)
    moisture = np.maximum(heat, -20) * r.uniform(0.05, 3, shape) / 2.5e6
    speed = r.choice([0.3, 2, 5, 10, 20, 35], shape) * r.uniform(0.7, 1.3, shape)
    turn = 6.28 * r.random(shape)
    profile = np.log(z / 0.1 + 1) / np.log(10 / 0.1 + 1)
    shear = r.uniform(-1, 5, shape) * z / 1000
    u, v = speed * profile * np.cos(turn) + shear, speed * profile * np.sin(turn) + 0.3 * shear
    first = np.hypot(u[0], v[0])
    ust = np.clip(0.4 * first / np.log(z[0] / np.where(sea, 2e-4, 0.1)), 0.03, 1.5)
    t0, rho0 = made["t"][0], made["p"][0] / (287.0 * made["t"][0])
    return dict(u=u, v=v, xland=np.where(sea, 2.0, 1.0), hfx=heat, qfx=moisture, ust=ust, wspd=np.maximum(first, 0.1),
                tsk=t0 + np.clip(heat / (rho0 * 1004.5 * 0.01 * np.maximum(first, 1.0)), -15, 25), psfc=1.0002 * made["p"][0] + rho0 * 9.81 * z[0],
                rmol=np.clip(-0.4 * 9.81 * heat / (rho0 * 1004.5 * made["theta"][0] * ust ** 3), -2, 2),
                pblh=np.where(made["mixed"], made["depth"], r.uniform(40, 400, shape)))


WATER, ICE, WATER_SOIL = 17, 15, 14


def surface(made, under, layers, seed=9):
    """What a land model starts from under :func:`ground`: every land use and soil, snow from a trace to a metre, sea
    ice whole and broken, soil from frozen to 310 K and from dust to soaked, noon sun and polar night."""
    r, shape = np.random.default_rng(seed), (NY, NX)
    sea, t0 = under["xland"] > 1.5, made["t"][0]
    ice = sea & (t0 < 271)
    land = ~sea
    snow = np.where((land & ((t0 < 274) | (r.random(shape) < 0.05))) | (ice & (r.random(shape) < 0.5)),
                    10 ** r.uniform(-2, 2.4, shape), 0.0)
    skin = np.where(sea & ~ice, np.clip(under["tsk"], 271.4, 304), np.where(snow > 0, np.minimum(under["tsk"], 273.1), under["tsk"]))
    skin = np.clip(skin, 215, 335)
    deep = np.clip(0.5 * (skin + t0), 230, 305)
    depth = np.linspace(0, 1, layers)[:, None, None]
    moisture = np.where(land, r.uniform(0.03, 0.45, shape) + 0.05 * depth * r.uniform(-1, 1, shape), 1.0).clip(0.02, 1)
    soil_t = skin * (1 - depth) + deep * depth
    day = under["hfx"] > 0
    pick = lambda skip, top: r.choice([c for c in range(1, top) if c not in skip], shape)
    return dict(landmask=land.astype(float), tsk=skin, soil_temperature=soil_t, soil_moisture=moisture,
                liquid_moisture=np.where((soil_t < 273.15) & land, 0.3 * moisture, moisture),
                ivgtyp=np.where(ice, ICE, np.where(sea, WATER, pick((WATER, ICE), 21))),
                isltyp=np.where(ice, 16, np.where(sea, WATER_SOIL, pick((WATER_SOIL, 16), 20))),
                vegfra=r.uniform(1, 99, shape), tmn=deep, snow=snow, snow_depth=snow / r.uniform(90, 400, shape),
                xice=np.where(ice, np.where(r.random(shape) < 0.5, 1.0, r.uniform(0.2, 0.95, shape)), 0.0),
                canwat=np.where(land, r.uniform(0, 0.5, shape) * (r.random(shape) < 0.4), 0.0),
                swdown=np.where(day, r.uniform(20, 1000, shape), 0.0), glw=5.67e-8 * t0 ** 4 * r.uniform(0.65, 1.0, shape),
                pblh=under["pblh"])


def nudge(array, rng):
    """Move each value of a binary32 card array by one bit down, none, or one bit up."""
    import cupy as cp
    bits = array.view(cp.int32)
    bits += cp.asarray(rng.integers(-1, 2, array.shape), cp.int32) * (array != 0)


#: A scheme's particle radius is a number of its own where the species is all but gone: it is compared where both forms
#: hold more than this (kg/kg).  One form ends a used-up cloud at 0 and the other at one last bit, 2e-10.
RADIUS_OF = {"effc": "qc", "effi": "qi", "effs": "qs"}
PRESENT = 1e-8

#: The share of columns left out before the means and sizes are taken: a fall speed that rounds across a whole number of
#: sub-steps moves a column's rain in either form.
SET_ASIDE = 0.01


def _reduced(difference, keep):
    """Mean over the columns, its standard error, and the size of a difference over the kept cells, without the columns
    where it is largest and smallest."""
    axes = tuple(range(difference.ndim - 2))
    count = np.maximum(keep.sum(axes) if axes else keep, 1)
    mean = (difference * keep).sum(axes) / count if axes else difference * keep
    square = (difference ** 2 * keep).sum(axes) / count if axes else difference ** 2 * keep
    n = int(SET_ASIDE * mean.size)
    middle = np.sort(mean.ravel())[n:mean.size - n]
    return (middle.mean(), middle.std() / np.sqrt(middle.size),
            float(np.sqrt(np.sort(square.ravel())[:square.size - n].mean())))


def faults(ordinary, fast, nudged, *, size=2e-6, shift=1e-6, absolute=None):
    """What a fast form does that one bit in the inputs does not: a phrase a field, ``[]`` when there is nothing.

    ``size``: how much larger than four times the nudge's difference the form's may be, as a share of the field.
    ``shift``: the same for the mean over the columns, which rounding leaves within five of its standard errors of zero.
    ``absolute``: by field, in the field's unit, where a share of it means nothing (dBZ); a tenth of it for the mean.  A pair
    (scatter, None) widens the scatter alone: the mean keeps its share of the field."""
    said = []
    for name, reference in ordinary.items():
        other, moved = fast.get(name), nudged[name]
        if other is None or other.shape != reference.shape:
            said.append(f"{name}: missing")
            continue
        finite = np.isfinite(reference)
        if (finite != np.isfinite(other)).any():
            said.append(f"{name}: finite in one form only in {int((finite != np.isfinite(other)).sum())} cells")
        keep = finite & np.isfinite(other) & np.isfinite(moved)
        water = RADIUS_OF.get(name)
        if water in ordinary:
            for form in (ordinary, fast, nudged):
                keep = keep & (form[water] > PRESENT)
        a, b, c = (np.where(keep, form[name], 0.0) for form in (ordinary, fast, nudged))
        scale = float(np.sqrt((a ** 2).sum() / max(keep.sum(), 1)))
        (mean, error, rms), (chance, _, spread) = _reduced(b - a, keep), _reduced(c - a, keep)
        floor = (absolute or {}).get(name)
        floor, mean_floor = floor if isinstance(floor, tuple) else (floor, None if floor is None else floor / 10)
        if rms > 4 * spread + (size * scale if floor is None else floor):
            said.append(f"{name}: differs by {rms:.2g} (a nudge: {spread:.2g}, the field {scale:.2g})")
        if abs(mean) > 5 * error + 3 * abs(chance) + (shift * scale if mean_floor is None else mean_floor):
            said.append(f"{name}: shifted by {mean:+.2g} on average (a nudge: {chance:+.2g}, the field {scale:.2g})")
    return said


def forget_compiled():
    """One process holds one form's kernels in a forecast; here the caches are emptied between the two forms."""
    import cupy as cp
    from woof.core import kernels
    for fn in vars(kernels).values():
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()
    cp.clear_memo()
    from woof.core import tempo
    tempo._RUNTIME.clear()                  # its key does not say whether the column was built in 32 or 64 bits
    from woof.core import column_scratch
    column_scratch.release()                # and a card that other work shares gets its memory back between the forms
    cp.get_default_memory_pool().free_all_blocks()


def one_text():
    """Call it in the process of each form: both then run one text, and only its arithmetic differs.

    ``corrections`` sets the corrections of WRF that have a switch.  The others ask for the numerics mode, in the loader
    (kernels._FAST_FIX_DEFINES, _FAST_FIX_HEADER_DEFINES), in the saturation fits of the cold, or in a function of the scheme.  They
    stand in the strict process too, so the text judged is the one a plain run ships."""
    from woof import fp32, numerics
    from woof.core import gf, kernels, microphysics, mynn_plume_heat, ntu, ntu_corrections, p3_device, refl, udm
    fp32._plain = lambda: True                                  # the fits of the cold
    numerics.strict_promised = lambda: False                    # the radar echo: no melting term of WSM6's kind, moments of SBM's own
    ntu_text = ntu.module_source
    if numerics.mode() == "strict":                             # NTU's are edits, made as a plain run's text is composed
        ntu.module_source = lambda *args, **how: ntu_corrections.corrected(ntu_text(*args, **how))
    microphysics.kessler_closed_fall = p3_device.dry_air_density = lambda: True

    def plume_heat(name, text):                                 # the buoyancy of the cloud in MYNN's plumes (correct_mode MY10)
        for wrf, ours in mynn_plume_heat.REPAIRS[name]:
            assert text.count(wrf) == 1, (name, wrf)
            text = text.replace(wrf, ours)
        return text
    mynn_plume_heat.repaired = plume_heat
    refl.wdm6_rain_number_floor = lambda: np.float32(1.0e-2)
    gf.wrf_publication = lambda: False                          # the Grell schemes' closed column
    headers = kernels._extra_header_text

    def lines(table, name):
        return "".join(f"#define {macro} 1\n" for macro in table.get(name, ()))

    def with_corrections(name, *args, **how):
        text, first = headers(name, *args, **how), lines(kernels._FAST_FIX_HEADER_DEFINES, name)
        return text if text.startswith(first) else first + text
    kernels.fast_fix_text = lambda name: lines(kernels._FAST_FIX_DEFINES, name)

    def words(name, source):                                    # without strict Thompson's line, which takes two ice repairs out
        if name == "udm":                                       # its repairs hang on the word that also picks WRF's math library
            source = source.replace("#if !GPUWM_WRF_EXACT", "#if 1").replace("#if GPUWM_WRF_EXACT\n        // WRF's", "#if 0\n        // WRF's")
        return source
    kernels._strict_words = words
    udm_text = udm.module_source                                # UDM of WRF 4.8.0, the default, compiles without the loader above
    udm.module_source = lambda *args, **how: words("udm", udm_text(*args, **how))
    kernels._extra_header_text = with_corrections


def corrections(word):
    """The deliberate corrections of WRF that are on by default, all set to ``word``: they are no part of a form's
    arithmetic, so the two forms of a comparison are given the same ones.  The number of radiation layers is no switch."""
    from woof.core.regional_speed import FIXES_ON_BY_DEFAULT_ENVS, LID_LAYERS_ENV
    return {name: word for name in FIXES_ON_BY_DEFAULT_ENVS if name != LID_LAYERS_ENV}
