# SPDX-License-Identifier: Apache-2.0
"""The GFS v17 drag and photochemistry twins differentiate the forward that ran (woof.ad.gfsv17_drag_photochem.slots).

THE BREAKAGE THIS PREVENTS: the drag twin rebuilt its settings from the pool's own cell area and the defaults, and its
statistics from the collection array, where the forward honours overrides, the whole mesh's resolution row and
separately supplied statistics: drag physics switched off by an override stayed on in the derivative, a whole-mesh
input gave the forward the C768 row and the twin C192, and every supplied hprime was lost.  The forward copies the
non-orographic diffusivity to the generic gravity-wave diffusivity, which neither derivative carried.  With both
photochemistry switches off the forward returns zero tendencies while both derivatives raised.

No card: the kernel derivatives are replaced by a linear stand-in; what is tested is the slot around them (what it
takes from the forward, how it maps the kernels' outputs onto the pool in both directions, the off-branch).
"""
from __future__ import annotations

from dataclasses import replace
import sys

import numpy as np
import pytest

from woof.ad.gfs_v17 import pool as PL
from woof.ad.gfsv17_drag_photochem import slots as S
from woof.core import ugwpv1_gsldrag as U
from woof.core.gfs_group import StepContext

W, R = U.SLOT_WRITES, U.SLOT_READS
GENERIC, NONORO = W["kdis_gw"], W["kdis_ngw"]
L, N = 6, 5


class _Pool(dict):
    """A derivative pool on the host: ``p(std)`` creates zeros of the recorded shape, KeyError for an unknown name."""

    def __init__(self, shapes):
        super().__init__()
        self.shapes = shapes

    def __call__(self, std):
        if std not in self:
            if std not in self.shapes:
                raise KeyError(std)
            self[std] = np.zeros(self.shapes[std])
        return self[std]


def _shapes():
    out = {std: (L, N) for std in (R["u"], R["v"], R["t"], R["q"], R["prsl"], R["prslk"], R["phil"])}
    out.update({R["prsi"]: (L + 1, N), R["phii"]: (L + 1, N)})
    out.update({R[k]: (N,) for k in ("br1", "hpbl", "rain")})
    out.update({std: (L, N) for std in S.DRAG_OUTPUTS})
    out.update({W[k]: (N,) for k in ("dusfc", "dvsfc", "tau_ngw", "zngw", "rdxzb")})
    out["tendency_of_tracer_concentration"] = (3, L, N)
    return out


class _Kernels:
    """A linear stand-in for GfsV17DragTwin: every kernel output is its own multiple of the u tangent."""

    def __init__(self):
        self.c = {k: float(i + 2) for i, k in enumerate(S.DRAG_KERNEL_OUTPUTS)}

    def _shape(self, k, du):
        return du if k not in ("dusfc", "dvsfc", "tau_ngw") else du[0]

    def tl(self, cols, statics, dtp, dcols):
        return None, {k: c * self._shape(k, dcols["u"]) for k, c in self.c.items()}

    def ad(self, cols, statics, dtp, cot):
        gu = np.zeros((L, N))
        for k, c in self.c.items():
            if k in cot:
                if k in ("dusfc", "dvsfc", "tau_ngw"):
                    gu[0] += c * cot[k]
                else:
                    gu += c * cot[k]
        g = {k: np.zeros((L, N)) for k in ("u", "v", "t", "q", "prsl", "prslk", "phil")}
        g.update({k: np.zeros((L + 1, N)) for k in ("prsi", "phii")})
        g.update({k: np.zeros(N) for k in ("br1", "hpbl", "rain")})
        g["u"] = gu
        return g


def _stand_in(monkeypatch):
    k = _Kernels()
    monkeypatch.setattr(S.Ugwpv1Gsldrag, "_build_twin", lambda self, f: k)
    monkeypatch.setattr(S.Ugwpv1Gsldrag, "_pack", lambda self, f: (None, None, 60.0))
    return k


# ------------------------------------------------------------------------------------------- the rules, read
def test_the_drag_output_rules_are_read_from_the_forward():
    rules = S.DRAG_OUTPUTS
    assert rules[W["du_gw"]] == ("du_oro", "du_ngw") and rules[W["dt_gw"]] == ("dt_oro", "dt_ngw")
    assert rules[GENERIC] == ("kdis_ngw",) and rules[NONORO] == ("kdis_ngw",)
    assert rules["tendency_of_tracer_concentration"] == ()
    assert GENERIC in S.Ugwpv1Gsldrag.outputs
    from woof.ad.gfsv17_drag_photochem import drag as D
    assert tuple(D.OUTPUTS) == S.DRAG_KERNEL_OUTPUTS


def test_a_forward_rule_the_reader_does_not_know_is_refused():
    def run(self, columns, statics, *, dtp, components=False):
        out = {}
        out["du_gw"] = 2.0 * out["du_oro"]
        return out

    with pytest.raises(RuntimeError, match="regenerate"):
        S.drag_output_rules(run=run)


def test_the_photochemistry_off_branch_is_read_from_the_forward():
    assert S.PHOTO_SWITCHES == ("flag_for_nrl_2015_ozone_scheme", "flag_for_stratospheric_water_vapor_physics")
    assert set(S.PHOTO_ZEROED) == {"tendency_of_tracer_concentration", "tendency_of_air_temperature",
                                   "tendency_of_x_wind", "tendency_of_y_wind"}

    def photochemistry(self, state, ctx):
        oz_on = bool(scalar(f, "flag_for_nrl_2015_ozone_scheme"))      # noqa: F821
        if oz_on:
            return

    with pytest.raises(RuntimeError, match="regenerate"):
        S.photochemistry_off_branch(forward=photochemistry)


# ------------------------------------------------------------------- the generic diffusivity, both directions
def test_the_tangent_carries_the_generic_diffusivity(monkeypatch):
    k = _stand_in(monkeypatch)
    rng = np.random.default_rng(1)
    d = _Pool(_shapes())
    d(R["u"])[...] = rng.standard_normal((L, N))
    d(GENERIC)[...] = 99.0
    S.Ugwpv1Gsldrag().tl({}, d)
    np.testing.assert_array_equal(d(GENERIC), k.c["kdis_ngw"] * d(R["u"]))
    np.testing.assert_array_equal(d(NONORO), k.c["kdis_ngw"] * d(R["u"]))
    np.testing.assert_array_equal(d(W["du_gw"]), k.c["du_oro"] * d(R["u"]) + k.c["du_ngw"] * d(R["u"]))
    assert not d(W["zngw"]).any() and not d("tendency_of_tracer_concentration").any()


def test_the_adjoint_is_the_tangents_transpose_through_every_output(monkeypatch):
    _stand_in(monkeypatch)
    rng = np.random.default_rng(2)
    v = rng.standard_normal((L, N))
    d = _Pool(_shapes())
    d(R["u"])[...] = v
    S.Ugwpv1Gsldrag().tl({}, d)
    for only in (GENERIC, NONORO, None):
        a = _Pool(_shapes())
        lhs = 0.0
        for std in S.Ugwpv1Gsldrag.outputs:
            if only is not None and std != only:
                continue
            w = rng.standard_normal(a(std).shape)
            a(std)[...] = w
            lhs += float(np.sum(d(std) * w))
        S.Ugwpv1Gsldrag().ad({}, a)
        rhs = float(np.sum(a(R["u"]) * v))
        assert lhs != 0.0 and abs(lhs - rhs) <= 1e-12 * abs(lhs), (only, lhs, rhs)
        for std in S.DRAG_OUTPUTS:                 # every output the forward overwrites is cleared
            assert std not in a or not a[std].any(), std


# ------------------------------------------------------------- the forward's own settings, statistics, geometry
class _FwdDrag:
    precision = "double"

    def __init__(self, settings):
        self.settings = settings
        self.levels = L

    def run(self, cols, statics, *, dtp):
        for x in (*cols.values(), *statics.values()):            # the record stands whatever the launch leaves behind
            if x.flags.writeable and x.flags.owndata:
                x[...] = -1.0
        return {k: np.zeros_like(cols["u"]) for k in U.SLOT_WRITES}


class _HostArrays:
    """cupy's array functions on the host: the real GfsV17DragSlot packs, only the kernels are not there."""
    asnumpy = staticmethod(np.asarray)

    def __getattr__(self, name):
        return getattr(np, name)


def _record(settings, statics, geometry, monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", _HostArrays())
    rng = np.random.default_rng(3)
    snap = {std: rng.standard_normal(shape) for std, shape in _shapes().items() if std in R.values()}
    for std in R.values():                                       # kpbl, land mask, vegetation type
        snap.setdefault(std, rng.integers(1, 4, N).astype(np.float64))
    snap["statistical_measures_of_subgrid_orography_collection_array"] = rng.standard_normal((24, N))
    snap["cell_area"] = np.full(N, 55.0e3 ** 2)                  # the pool's own cells: the C192 row
    snap["timestep_for_physics"] = 60.0
    fwd = _FwdDrag(settings)
    tw = S.Ugwpv1Gsldrag()

    class State:
        fields = {k: v.copy() if hasattr(v, "copy") else v for k, v in snap.items()}

    ctx = StepContext(dt=20.0, kdt=1)
    rec = PL.record_slot(U.GfsV17DragSlot(fwd, statics, geometry), tw, State(), ctx)
    assert ctx.extra == {}                                       # the forecast's own context carries no recorder after
    return tw, snap, rec, fwd


def test_the_twin_takes_the_forwards_effective_settings_statistics_and_geometry(monkeypatch):
    settings = replace(U.GfsV17DragSettings.for_mesh(15.0e3), do_ugwp_v1=False)     # whole mesh C768, NGW off
    rng = np.random.default_rng(4)
    statics = {k: rng.uniform(1, 2, N) for k in U.STATIC_FIELDS}
    statics.update({k: rng.uniform(1, 2, (4, N)) for k in U.STATIC_PLANES})
    geometry = {k: rng.uniform(1, 2, N) for k in ("dx", "xlat_d", "sinlat")}
    want = {k: v.copy() for k, v in (*statics.items(), *geometry.items())}
    tw, snap, rec, fwd = _record(settings, statics, geometry, monkeypatch)
    twin = tw._build_twin(rec)
    assert twin.drag is fwd and twin.drag.settings.resolution == "C768" and not twin.drag.settings.do_ugwp_v1
    cols, stat, dtp = tw._pack(rec)
    assert dtp == 20.0                                           # the launch's step, not the pool's 60 s
    for k in statics:                                            # copies, as the forward packed them when it ran
        np.testing.assert_array_equal(stat[k], want[k])
    for k in geometry:
        np.testing.assert_array_equal(cols[k], want[k])
    np.testing.assert_array_equal(cols["u"], snap[R["u"]])
    np.testing.assert_array_equal(cols["phii"], snap[R["phii"]] - snap[R["phii"]][0:1])
    np.testing.assert_array_equal(cols["phil"], snap[R["phil"]] - snap[R["phii"]][0:1])


def test_a_record_without_the_forward_is_refused_by_name():
    tw = S.Ugwpv1Gsldrag()
    with pytest.raises(KeyError, match="record_slot"):
        tw._build_twin({})
    with pytest.raises(ValueError, match="launched no drag"):
        PL.record_slot(lambda state, ctx: None, tw, None, StepContext(dt=20.0, kdt=1))


# ---------------------------------------------------------------------------- photochemistry, both switches off
def _photo_off(monkeypatch):
    def built(self, f):
        raise AssertionError("the scheme was built on the forward's off-branch")
    monkeypatch.setattr(S.GfsPhotochemistry, "_get_twin", built)
    snap = {"flag_for_nrl_2015_ozone_scheme": False, "flag_for_stratospheric_water_vapor_physics": False,
            "flag_for_nrl_2006_ozone_scheme": False}
    shapes = {"tendency_of_tracer_concentration": (3, L, N), "tracer_concentration": (3, L, N),
              **{n: (L, N) for n in ("tendency_of_air_temperature", "tendency_of_x_wind", "tendency_of_y_wind",
                                     "air_temperature", "air_pressure",
                                     "air_pressure_difference_between_midlayers")}}
    p = _Pool(shapes)
    rng = np.random.default_rng(5)
    for n, s in shapes.items():
        p(n)[...] = rng.standard_normal(s)
    return snap, p


def test_with_both_switches_off_the_tangent_is_the_forwards_zero(monkeypatch):
    snap, d = _photo_off(monkeypatch)
    t0 = d("air_temperature").copy()
    S.GfsPhotochemistry().tl(snap, d)
    for n in S.PHOTO_ZEROED:
        assert not d(n).any(), n
    np.testing.assert_array_equal(d("air_temperature"), t0)


def test_with_both_switches_off_the_adjoint_clears_the_outputs_and_moves_no_input(monkeypatch):
    snap, a = _photo_off(monkeypatch)
    keep = {n: a(n).copy() for n in ("air_temperature", "tracer_concentration", "air_pressure")}
    S.GfsPhotochemistry().ad(snap, a)
    for n in S.PHOTO_ZEROED:
        assert not a(n).any(), n
    for n, v in keep.items():
        np.testing.assert_array_equal(a(n), v)
