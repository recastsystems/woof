"""RC3 on the RRFS suites' other microphysics: the first radiation call reads NSSL's and Thompson's sizes of the start.

THE BREAKAGE THIS PREVENTS (to 0.7.15): only TEMPO's were formed; a run on NSSL or Thompson microphysics gave its first
radiation call, 15 minutes of the forecast, no sizes at all."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof.hex.mpasphys import thompson_start_sizes
from woof.hex.mpasphys.rrfs import nssl_start_sizes as sizes, radiation_rrfs as rad, tempo_start_sizes

NZ, NC, HALO = 6, 6, 2


@pytest.mark.parametrize("scheme, module", [("mp_nssl2m", sizes), ("mp_thompson", thompson_start_sizes),
                                            ("mp_thompson_aerosols", thompson_start_sizes), ("mp_tempo", tempo_start_sizes),
                                            ("mp_wsm6", None)])
def test_each_microphysics_brings_its_own_sizes(scheme, module):
    assert rad.start_sizes({"config_microp_scheme": scheme}) is module


class Provider(dict):
    session = NS(layout=NS(indices={("state", "index_" + n): i for i, n in enumerate(("nc", "ni", "ns"), 1)}))
    thompson_v842_resources = {"device_math_source": "x"}


@pytest.mark.parametrize("scheme", ["mp_nssl2m", "mp_thompson", "mp_thompson_aerosols"])
@pytest.mark.parametrize("corrections, step, radii, bound", [
    (("RC3",), 1, True, True), ((), 1, True, False), (("RC3",), 2, True, False), (("RC3",), 1, False, False)],
    ids=["first", "exact", "later", "no-radii"])
def test_only_the_first_call_of_a_corrected_run_is_bound(scheme, corrections, step, radii, bound):
    field = np.zeros((NZ, NC), np.float32)
    provider = Provider(state={"scalars": np.zeros((3, NZ, NC), np.float32)},
                        diag_physics=dict(nt_c=field[0], re_cloud=field, re_ice=field, re_snow=field))
    options = {"config_microp_scheme": scheme, "config_microp_re": radii}
    call = NS(corrections=frozenset(corrections), itimestep=step, options=options)
    assert (rad.start_sizes(options).bind(provider, call) is not None) is bound


def test_the_correction_list_names_the_three():
    from woof.hex.mpasphys.rrfs.fork_corrections import FORK_CORRECTIONS
    assert set(FORK_CORRECTIONS["RC3"]["microphysics"]) == set(rad.START_SIZES)


@pytest.mark.gpu
def test_the_first_radiation_call_gets_the_sizes_a_step_of_nssl_leaves():
    cp = pytest.importorskip("cupy")
    from woof.hex.mpasphys.rrfs.mp_nssl2m import PREPARED_FIELDS, Nssl2Moment
    from woof.hex.mpasphys.rrfs.nssl_math import source
    f32 = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float32))
    width = NC + HALO
    level = lambda *values: np.repeat(np.array(values, np.float32)[:, None], width, 1)
    t, p = level(285, 268, 255, 243, 232, 220), level(95e3, 75e3, 60e3, 48e3, 38e3, 28e3)
    qv = level(9e-3, 3.4e-3, 1.3e-3, 5e-4, 1.8e-4, 6e-5)
    rho = p / (287.0 * t)
    held = {name: np.zeros((NZ, width), np.float32) for name in ("qc", "qi", "qs", "nc", "ni", "ns")}
    held["qs"][2:, 1], held["qs"][2:, 2] = 5e-6, 1e-4                             # snow without a number
    held["qi"][4:, 3], held["ni"][4:, 3] = 2e-5, 3e5
    held["qc"][0, 2], held["nc"][0, 2], held["qc"][0, 4], held["qi"][5, 4] = 3e-4, 1e8, 3e-4, 1e-5
    held["qs"][2:, 5], held["ns"][2:, 5] = 1e-4, 5e3
    diag = {name: f32(np.zeros((NZ, width))) for name in (*sizes.RADII, "cldfrac")}
    bound = dict(numbers={name: f32(held[name]) for name in sizes.NUMBERS}, radii={name: diag[name] for name in sizes.RADII})
    pools = dict(prepared=dict(qv=f32(qv), t=f32(t), pres=f32(p), pres_hyd=f32(p), rho=f32(rho),
                               **{name: f32(held[name]) for name in sizes.MASSES}), diag_physics=diag, nCellsSolve=NC,
                 itimestep=1, fresh_start=True, mesh=dict(meshDensity=f32(np.ones(width))),
                 sfc_input=dict(xland=f32(np.ones(width))), len_disp=3000.0, f_qc=1, f_qi=1, start_sizes=bound)
    options = {"config_microp_scheme": "mp_nssl2m", "config_microp_re": True, "config_convection_scheme": "off"}
    rad.cloudiness_slot(NS(pools=pools, scheme="cld_fraction", corrections=("RC3",), options=options))
    got = {name: 1e6 * cp.asnumpy(diag[name]) for name in sizes.RADII}

    pi = (p / 1e5) ** np.float32(287.0 / 1004.0)
    names = {"th_p": t / pi, "qv_p": qv, **{name + "_p": words for name, words in held.items()}, "nccn_p": level(*[5e8] * NZ)}
    fields = {"state": f32(np.stack([names.get(name, np.zeros_like(t)) for name in PREPARED_FIELDS["state"]])),
              "environment": f32(np.stack([rho, p, pi, np.full_like(t, 500.0), np.zeros_like(t)])),
              "surface": f32(np.zeros((7, width))), "diagnostics": f32(np.zeros((4, NZ, width))),
              "refl1km": f32(np.zeros(width)), "rainprod": f32(np.zeros_like(t)), "evapprod": f32(np.zeros_like(t))}
    errors = Nssl2Moment(shared_math_source=source()).run(fields, nt=1, nmicro=1, diagnose=0, dbz_due=0, reqc=1, reqi=1,
                                                          reqs=1, dt=0.01)
    assert not bool(errors.any())
    left = dict(zip(sizes.RADII, 1e6 * cp.asnumpy(fields["diagnostics"][1:4])))
    for name, mass in zip(sizes.RADII, sizes.MASSES):
        cloud = held[mass][:, :NC] > 0
        print(name, got[name][:, :NC][cloud], left[name][:, :NC][cloud])
        np.testing.assert_allclose(got[name][:, :NC][cloud], left[name][:, :NC][cloud], rtol=0.03)
    assert got["re_snow"][2:, 1:3].min() > 300.0 and 5.0 < got["re_cloud"][0, 2] < 20.0
    np.testing.assert_allclose([got[name][1, 0] for name in sizes.RADII], [2.51, 10.01, 25.0], rtol=1e-6)   # no cloud
    assert not any(got[name][:, NC:].any() for name in sizes.RADII)               # the halo is not the kernel's

    diag["re_snow"][...] = cp.float32(123e-6)                                      # a restart's, a moved region's
    rad.cloudiness_slot(NS(pools=pools, scheme="cld_fraction", corrections=("RC3",), options=options))
    np.testing.assert_array_equal(cp.asnumpy(diag["re_snow"]), np.float32(123e-6))
