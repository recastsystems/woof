"""GFS v17 drag (woof.core.ugwpv1_gsldrag) against the public Fortran.

The deck (WOOF_GFSV17_DRAG_DECK, an npz) holds 4,001 real columns of the 60 km case (x1.163842, L55, GFS
2024-05-21 00Z, +12 h of a tempo_edmf forecast: sea, land, land ice, sea ice, tropics, south polar night, deep
convection, terrain over 1,500 m, active blocking) and the outputs of ccpp-physics ugwpv1_gsldrag_run
(8b1a00854f) built with GFS's 64-bit flags (-fdefault-real-8) and its 32-bit build (CCPP_32BIT), driven at
dtp 150 s (or the deck's own "dtp") by a Fortran reference driver that calls ugwpv1_gsldrag_run as GFS does.
"""
import os

import numpy as np
import pytest

from woof.core import ugwpv1_gsldrag as m

DECK = os.environ.get("WOOF_GFSV17_DRAG_DECK")
TOTALS = ("dudt_gw", "dvdt_gw", "dtdt_gw")
PORT = {"dudt_gw": "du_gw", "dvdt_gw": "dv_gw", "dtdt_gw": "dt_gw", "kdis_gw": "kdis_ngw",
        "dudt_ngw": "du_ngw", "dvdt_ngw": "dv_ngw", "dtdt_ngw": "dt_ngw",
        "dudt_ogw": "dtau_ls_x", "dvdt_ogw": "dtau_ls_y", "dudt_obl": "dtau_bl_x", "dvdt_obl": "dtau_bl_y",
        "dudt_ofd": "dtau_fd_x", "dvdt_ofd": "dtau_fd_y", "dusfcg": "dusfc", "dvsfcg": "dvsfc",
        "tau_ngw": "tau_ngw", "zngw": "zngw", "rdxzb": "rdxzb"}


def test_gfs_resolution_ladder_picks_c192_for_the_60km_mesh():
    s = m.GfsV17DragSettings.for_mesh(55797.6)
    assert (s.resolution, s.knob_ugwp_tauamp, s.psl_gwd_dx_factor) == ("C192", 1.5e-3, 6.0)
    assert m.GfsV17DragSettings.for_mesh(13000.0).resolution == "C768"
    assert m.GfsV17DragSettings.for_mesh(3000.0).knob_ugwp_tauamp == 0.13e-3
    r = s.receipt()
    assert r["gwd_opt"] == 2 and r["do_gwd_opt_psl"] and not r["do_gsl_drag_ss"] and r["do_gsl_drag_tofd"]


def _deck():
    if not DECK or not os.path.isfile(DECK):
        pytest.skip("WOOF_GFSV17_DRAG_DECK not set")
    return dict(np.load(DECK))


def test_tables_are_the_fortrans():
    z = _deck()
    t = m.ngw_tables(z["zu"], m.GfsV17DragSettings.for_mesh(float(np.sqrt(np.mean(z["area"])))))
    for name in ("zci", "zdci", "zcosang", "kvg", "kion"):
        assert np.array_equal(getattr(t, name), z["ref64_" + name]), name
    # zsinang(2) = sin(pi/2): the reference build's libm gives 1 - 2**-53, glibc's correctly rounded sin 1.
    assert np.max(np.abs(t.zsinang - z["ref64_zsinang"])) <= 2.0 ** -53


def _run(z, precision):
    pytest.importorskip("cupy")
    import cupy as cp
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    s = m.GfsV17DragSettings.for_mesh(float(np.sqrt(np.mean(z["area"]))))
    drag = m.GfsV17Drag(z["zu"], s, precision=precision, threads=2048)
    cols = {k: z[k] for k in m.MASS_FIELDS + m.INTERFACE_FIELDS + m.SURFACE_FIELDS + ("kpbl", "vtype")}
    stat = {k: z[k] for k in m.STATIC_FIELDS + m.STATIC_PLANES}
    out = drag.run(cols, stat, dtp=float(z.get("dtp", 150.0)), components=True)
    return {k: cp.asnumpy(v) for k, v in out.items()}


def _rel(ref, got):
    scale = float(np.max(np.abs(ref)))
    return float(np.max(np.abs(got - ref))) / scale if scale > 0 else float(np.max(np.abs(got - ref)))


def test_strict_binary64_is_the_fortran_to_rounding():
    z = _deck()
    got = _run(z, "double")
    for name, key in PORT.items():
        ref = z["ref64_" + name]
        # The NGW chain (saturation, then three-point diffusion of the deposited tendencies) carries the
        # libm's last-bit differences (CUDA's exp/log/pow/sqrt against glibc) up to about 1e-12 of the field.
        tol = 1e-10 if name in ("dtdt_gw", "dtdt_ngw") else (1e-11 if "ngw" in name or name.endswith("_gw") else 1e-12)
        assert _rel(ref, got[key]) <= tol, (name, _rel(ref, got[key]))
    assert np.array_equal(got["zngw"], z["ref64_zngw"])
    assert np.array_equal(got["rdxzb"], z["ref64_rdxzb"])


def test_fast_binary32_within_gfs_own_32bit_build():
    """The FP32 path differs from the 64-bit Fortran as GFS's own 32-bit build does: RMS within 1.5x of
    that build's, largest difference within 3x (a blocking-level or saturation decision that flips in binary32
    flips in both, at slightly different columns), and agrees with that 32-bit build closely."""
    z = _deck()
    got = _run(z, "single")

    def rms(ref, x):
        return float(np.sqrt(np.mean((x - ref) ** 2)) / max(np.sqrt(np.mean(ref ** 2)), 1e-300))

    for name in TOTALS + ("dusfcg", "dvsfcg", "tau_ngw"):
        ref = z["ref64_" + name]
        ours, theirs = _rel(ref, got[PORT[name]]), _rel(ref, z["ref32_" + name])
        assert ours <= 3.0 * theirs + 1e-6, (name, ours, theirs)
        ours, theirs = rms(ref, got[PORT[name]]), rms(ref, z["ref32_" + name])
        assert ours <= 1.5 * theirs + 1e-6, (name, "rms", ours, theirs)
    for name in ("dudt_gw", "dvdt_gw", "dusfcg", "dvsfcg"):
        assert _rel(z["ref32_" + name], got[PORT[name]]) <= 1e-3, name


def test_group_slot_writes_the_ccpp_outputs():
    z = _deck()
    pytest.importorskip("cupy")
    import cupy as cp
    from types import SimpleNamespace
    s = m.GfsV17DragSettings.for_mesh(float(np.sqrt(np.mean(z["area"]))))
    n = 256
    drag = m.GfsV17Drag(z["zu"], s, precision="double", threads=n)
    f = {name: cp.asarray(z[key][..., :n]) for key, name in m.SLOT_READS.items()}
    # A state whose geopotential is above sea level: the slot measures it from the surface.
    lift = cp.asarray(np.linspace(0.0, 5.0e4, n))
    f["geopotential"] = f["geopotential"] + lift
    f["geopotential_at_interface"] = f["geopotential_at_interface"] + lift
    state = SimpleNamespace(fields=f)
    geometry = {k: cp.asarray(z[k][:n]) for k in ("dx", "xlat_d", "sinlat")}
    statics = {k: cp.asarray(z[k][..., :n]) for k in m.STATIC_FIELDS + m.STATIC_PLANES}
    m.GfsV17DragSlot(drag, statics, geometry)(state, SimpleNamespace(dt=float(z.get("dtp", 150.0))))
    for name in m.SLOT_WRITES.values():
        assert name in f
    ref = z["ref64_dudt_gw"][:, :n]
    assert _rel(ref, cp.asnumpy(f["tendency_of_x_wind"])) <= 1e-12


def test_slot_writes_both_kdis_standard_names():
    assert m.SLOT_WRITES["kdis_gw"] == "atmosphere_momentum_diffusivity_due_to_gravity_wave_drag"
    assert m.SLOT_WRITES["kdis_ngw"] == "atmosphere_momentum_diffusivity_due_to_nonorographic_gravity_wave_drag"


def test_bind_drag_statics_prefers_ccpp_hprime_and_unpacked_fields():
    from woof.core.gfs_v17_bind import GfsV17Bindings

    b = GfsV17Bindings(4, 5, numerics="strict")
    mnt = np.arange(24 * 4, dtype=np.float64).reshape(24, 4)
    hprime = np.array([100.0, 200.0, 300.0, 400.0])
    oc = np.array([1.0, 2.0, 3.0, 4.0])
    f = {
        "statistical_measures_of_subgrid_orography_collection_array": mnt,
        "standard_deviation_of_subgrid_orography": hprime,
        "convexity_of_subgrid_orography": oc,
    }
    st = b._drag_statics_from_pool(f)
    assert np.array_equal(st["var"], hprime)
    assert np.array_equal(st["oc1"], oc)
    assert np.array_equal(st["oa4"], mnt[2:6])
    assert np.array_equal(st["ol4"], mnt[6:10])
    assert np.array_equal(st["elvmax"], mnt[13])
    assert np.array_equal(st["varss"], mnt[14])
