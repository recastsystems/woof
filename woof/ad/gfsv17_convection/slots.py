# SPDX-License-Identifier: Apache-2.0
"""SlotTwin adapters for GFS v17 convection (SAMF fused chain and cnvc90) in woof.ad.gfs_v17.step.

- ``TWINS["samfdeepcnv"]`` covers the fused run ``samfdeepcnv -> GFS_DCNV_generic_post -> samfshalcnv ->
  GFS_SCNV_generic_post`` (matching ``woof.core.gfs_v17_bind.FUSED``), wrapping the generated
  :class:`woof.ad.samf_twin.SamfChainTwin` and pinning all forward kernel sources plus
  ``GfsV17Bindings.samf_chain``.
- ``TWINS["cnvc90"]`` wraps the generated :class:`woof.ad.samf_twin.Cnvc90Twin` and pins ``samf_post.cu``
  plus ``GfsV17Bindings.cnvc90``.

Exact generated derivatives by default; ``SamfChainSlotTwin(held_massflux=True)`` enables the optional
regularized cloud-base mass-flux-held mode (off by default, exact linear transpose pair).
"""
from __future__ import annotations

from woof.ad.gfs_v17.interstitials import SlotTwin
from woof.ad.samf_twin import Cnvc90Twin, SamfChainTwin
from woof.core import gfs_v17_bind as B
from woof.core import samf_ccpp as S

# Active real inputs of GfsV17Bindings.samf_chain (excluding integer masks islimsk/kcnv, fixed grid cell_area,
# and write-only state fields cnvw_phy_f3d / rainc overwritten before reading in DCNV post).
_SAMF_IN_KEYS = (
    "gt0", "gu0", "gv0", "gq0", "clw", "prsl", "delp", "phil", "dot", "q",
    "prevsq", "qmicro", "tkeh", "tmf", "psp", "hpbl", "cldwrk",
    "sigmain", "sigmaout", "ca_deep",
)

# State fields updated in-place in the pool by samf_chain (tkeh is read-only in SAMF).
_SAMF_STATE_OUT_KEYS = (
    "gt0", "gu0", "gv0", "gq0", "clw", "cnvw_phy_f3d", "rainc", "cldwrk", "sigmaout",
)

# Diagnostic outputs written into the pool by GfsV17Bindings.samf_chain via put().
_SAMF_DIAG_OUT = (
    ("cnvc", "convective_cloud_cover"),
    ("cnvw", "convective_cloud_water_mixing_ratio"),
    ("ten_t", "tendency_of_air_temperature"),
    ("ten_u", "tendency_of_x_wind"),
    ("ten_v", "tendency_of_y_wind"),
    ("ten_q", "tendency_of_tracer_concentration"),
    ("dqtr", "tendency_of_convective_transportable_tracers"),
    ("ud_mf", "instantaneous_atmosphere_updraft_convective_mass_flux"),
    ("dt_mf", "instantaneous_atmosphere_detrainment_convective_mass_flux"),
    ("dd_mf", "instantaneous_atmosphere_downdraft_convective_mass_flux"),
    ("cldwrk_b", "cloud_work_function"),
    ("rn_deep", "lwe_thickness_of_deep_convective_precipitation_amount"),
    ("rn", "lwe_thickness_of_shallow_convective_precipitation_amount"),
)


def _dv(pool, std):
    try:
        return pool(std)
    except KeyError:
        return None


class SamfChainSlotTwin(SlotTwin):
    slot = "samfdeepcnv"
    forward = (
        "file:core/kernels/samf_deep_ccpp.cuh",
        "file:core/kernels/samf_deep_ccpp.json",
        "file:core/kernels/samf_shal_ccpp.cuh",
        "file:core/kernels/samf_shal_ccpp.json",
        "file:core/kernels/samf_post.cu",
        "file:core/kernels/glibc_flt64.cuh",
        "GfsV17Bindings.samf_chain",
    )
    reads = tuple(S.STANDARD_NAMES.values())
    switches = (
        "deep/shallow convective triggers, parcel launch/cloud-base/cloud-top indices (kb, kbcon, ktcon), "
        "downdraft onset, closure branches, positivity/stability limiters, and fpvs table bins (trajectory held)"
    )
    # Surface pressure and the boundary-layer height reach SAMF only through level indices: ps sets kmax, kbmax,
    # kbm and kd94 (prsl/ps against 0.04, 0.45, 0.60, 0.70, 0.94) and hpbl is compared with heights (zo <= sfclfac
    # hpbl, zi(kbcon) > hpbl), in samfdeepcnv and samfshalcnv alike.  The vertical velocity (dot) at the cloud base
    # sets only the trigger's critical inhibition (cinpcr, compared with the parcel's); the one branch that reads it
    # continuously (hwrf_samfdeep/hwrf_samfshal, the updraft's cloud-base velocity) is off in GFS v17.  Their exact derivative is zero off the switch.
    held_inputs = (S.STANDARD_NAMES["psp"], S.STANDARD_NAMES["hpbl"], S.STANDARD_NAMES["dot"])

    def __init__(self, *, held_massflux: bool | None = None, stabilize_policy=None):
        if held_massflux is None:
            if stabilize_policy is None:
                from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy
                stabilize_policy = AdStabilizationPolicy.from_env()
            self.held_massflux = bool(getattr(stabilize_policy, "samf_held_massflux", False))
        else:
            self.held_massflux = bool(held_massflux)
        self.stabilize_policy = stabilize_policy
        self._tl = None
        self._ad = None

    def _dims(self, f):
        t = B.get(f, S.STANDARD_NAMES["gt0"])
        return int(t.shape[0]), int(t.shape[1])

    def _twin(self, mode, km, ncol):
        import os
        use_an = os.environ.get("WOOF_GFS_V17_ANALYTICAL_AD", "0").strip().lower() in ("1", "true", "yes", "on")
        cache = getattr(self, "_twin_cache", None)
        if cache is None:
            cache = self._twin_cache = {}
        import cupy as cp
        key = (int(cp.cuda.Device().id), mode, int(km), int(ncol), bool(self.held_massflux), bool(use_an))
        tw = cache.get(key)
        if tw is None:
            if use_an:
                from woof.ad.gfs_v17.analytical.samf_ad_fast import SamfAnalyticalF32Twin
                tw = SamfAnalyticalF32Twin(km, ncol, mode=mode, held_massflux=self.held_massflux)
                tw._is_analytical_f32 = True
            else:
                tw = SamfChainTwin(km, ncol, mode=mode, held_massflux=self.held_massflux)
                tw._is_analytical_f32 = False
            if len(cache) >= 4:
                cache.clear()
            cache[key] = tw
        setattr(self, "_tl" if mode == "tl" else "_ad", tw)
        return tw

    def inputs_for(self, f) -> tuple:
        return tuple(S.STANDARD_NAMES[k] for k in _SAMF_IN_KEYS if B.get(f, S.STANDARD_NAMES[k]) is not None)

    def outputs_for(self, f) -> tuple:
        outs = [S.STANDARD_NAMES[k] for k in _SAMF_STATE_OUT_KEYS
                if k != "sigmaout" or B.get(f, S.STANDARD_NAMES[k]) is not None]
        outs += [std for _, std in _SAMF_DIAG_OUT]
        return tuple(outs)

    def _pack_x(self, f, km, ncol, nn):
        import cupy as cp
        x = {}
        clw_n = None
        for k, std in S.STANDARD_NAMES.items():
            if k in S._INT_KEYS:
                continue
            v = B.get(f, std)
            if v is None:
                continue
            arr = cp.asarray(v, dtype=cp.float64)
            if k == "clw":
                clw_n = int(arr.shape[0])
                if clw_n < nn:
                    wide = cp.zeros((nn,) + arr.shape[1:], dtype=cp.float64)
                    wide[:clw_n] = arr
                    arr = wide
            x[k] = arr
        kints = {}
        for k in S._INT_KEYS:
            v = B.get(f, S.STANDARD_NAMES[k])
            if v is not None:
                kints[k] = cp.ascontiguousarray(v, dtype=cp.int32)
        kw = dict(
            kints=kints,
            delt=float(B.scalar(f, "timestep_for_physics")),
            first_time_step=bool(B.scalar(f, "flag_for_first_timestep", False)),
            restart=bool(B.scalar(f, "flag_for_restart", False)),
        )
        return x, clw_n, kw

    def _host_state(self, f, nn):
        """The chain's host state and int arrays from the pool, on the processor, as _pack_x packs them (clw at the
        kernels' nn rows; the pool's cumulative cloud work function under the probe's name st_cldwrk)."""
        import cupy as cp
        import numpy as np

        def host(a):
            return cp.asnumpy(a) if isinstance(a, cp.ndarray) else np.asarray(a)
        st, kints, clw_n = {}, {}, None
        for k, std in S.STANDARD_NAMES.items():
            a = B.get(f, std)
            if a is None:
                continue
            if k in S._INT_KEYS:
                kints[k] = np.ascontiguousarray(host(a), dtype=np.int32)
                continue
            a = np.ascontiguousarray(host(a), dtype=np.float64)
            if k == "clw":
                clw_n = int(a.shape[0])
                if clw_n < nn:
                    wide = np.zeros((nn,) + a.shape[1:])
                    wide[:clw_n] = a
                    a = wide
            st["st_cldwrk" if k == "cldwrk" else k] = a
        return st, kints, clw_n, host

    def forward_difference_hp(self, f, name, v, sizes=(1e-6, 1e-8), side=0):
        """Centred differences of the fused chain's forward along ``v`` in the input ``name`` (a CCPP standard
        name), from the chain's own kernel sources evaluated in binary128 on the processor
        (woof.ad.samf_host_probe): {size: {output standard name: host array}}.  For a gate to consult where a
        binary64 difference cannot judge: the wind after convection is u + dt du beside a 30 m/s word.  ``side``
        +1 or -1: the forward or backward one-sided slopes instead.  Raises host_probe.HostProbeUnavailable, with
        the reason, where the probe cannot be built; it never answers in binary64."""
        import numpy as np
        from woof.ad import samf_host_probe as SP
        key = {std: k for k, std in S.STANDARD_NAMES.items()}.get(name)
        if key not in _SAMF_IN_KEYS:
            raise KeyError(f"{name} is not an active input of {self.slot}")
        km, ncol = self._dims(f)
        probe = SP.SamfHostProbe(km, ncol)
        nn = probe.tr.nn
        st, kints, clw_n, host = self._host_state(f, nn)
        pkey = "st_cldwrk" if key == "cldwrk" else key
        v = np.asarray(host(v), dtype=np.float64).reshape(host(B.get(f, name)).shape)
        if key == "clw" and v.shape[0] < nn:
            wide = np.zeros((nn,) + v.shape[1:])
            wide[: v.shape[0]] = v
            v = wide
        kw = dict(delt=float(B.scalar(f, "timestep_for_physics")),
                  first_time_step=bool(B.scalar(f, "flag_for_first_timestep", False)),
                  restart=bool(B.scalar(f, "flag_for_restart", False)))
        out = {}
        for h in sizes:
            d = probe.difference(st, kints, {pkey: v}, h, side=side, **kw)
            r = {}
            for k in _SAMF_STATE_OUT_KEYS:
                std = S.STANDARD_NAMES[k]
                if B.get(f, std) is None:
                    continue
                a = d["st_cldwrk" if k == "cldwrk" else k]
                r[std] = a[:clw_n] if (k == "clw" and clw_n is not None and clw_n < nn) else a
            diag = {"cnvc": d["cnvc"], "cnvw": d["cnvw"], "ten_t": d["ten_t"], "ten_u": d["ten_u"],
                    "ten_v": d["ten_v"], "ten_q": d["ten_q"], "ud_mf": d["ud_mf"], "dt_mf": d["dt_mf"],
                    "dd_mf": d["deep_dd_mf"], "cldwrk_b": d["deep_cldwrk"], "rn_deep": d["deep_rn"], "rn": d["rn"],
                    "dqtr": d["dqtr"][:clw_n] if (clw_n is not None and clw_n < nn) else d["dqtr"]}
            for k, std in _SAMF_DIAG_OUT:
                r[std] = diag[k]
            out[h] = r
        return out

    def tl(self, f, d):
        import cupy as cp
        km, ncol = self._dims(f)
        tw = self._twin("tl", km, ncol)
        nn = tw.tr.nn
        x, clw_n, kw = self._pack_x(f, km, ncol, nn)
        dx = {}
        for k in _SAMF_IN_KEYS:
            std = S.STANDARD_NAMES[k]
            if B.get(f, std) is None:
                continue
            v = _dv(d, std)
            if v is None:
                continue
            if k == "clw" and clw_n is not None and clw_n < nn:
                wide = cp.zeros((nn,) + v.shape[1:], dtype=cp.float64)
                wide[:clw_n] = v
                dx[k] = wide
            else:
                dx[k] = v
        _, dy, _ = tw.run(x, dx=dx, **kw)
        for k in _SAMF_STATE_OUT_KEYS:
            std = S.STANDARD_NAMES[k]
            if k == "sigmaout" and B.get(f, std) is None:
                continue
            v = _dv(d, std)
            if v is None:
                continue
            if k == "clw" and clw_n is not None and clw_n < nn:
                v[...] = dy[k].reshape((nn,) + v.shape[1:])[:clw_n]
            else:
                v[...] = dy[k].reshape(v.shape)
        for k, std in _SAMF_DIAG_OUT:
            v = _dv(d, std)
            if v is not None:
                if k == "dqtr" and v.shape[0] < nn:
                    v[...] = dy[k].reshape((nn,) + v.shape[1:])[:v.shape[0]]
                else:
                    v[...] = dy[k].reshape(v.shape)

    def ad(self, f, a):
        import cupy as cp
        km, ncol = self._dims(f)
        tw = self._twin("ad", km, ncol)
        nn = tw.tr.nn
        x, clw_n, kw = self._pack_x(f, km, ncol, nn)
        ybar = {}
        overwritten = []
        for k in _SAMF_STATE_OUT_KEYS:
            std = S.STANDARD_NAMES[k]
            if k == "sigmaout" and B.get(f, std) is None:
                continue
            v = _dv(a, std)
            if v is None:
                continue
            overwritten.append(std)
            if k == "clw" and clw_n is not None and clw_n < nn:
                wide = cp.zeros((nn,) + v.shape[1:], dtype=cp.float64)
                wide[:clw_n] = v
                ybar[k] = wide
            else:
                ybar[k] = v.copy()
        for k, std in _SAMF_DIAG_OUT:
            v = _dv(a, std)
            if v is None:
                continue
            overwritten.append(std)
            if k == "dqtr" and v.shape[0] < nn:
                wide = cp.zeros((nn,) + v.shape[1:], dtype=cp.float64)
                wide[:v.shape[0]] = v
                ybar[k] = wide
            else:
                ybar[k] = v.copy()
        _, xbar, _ = tw.run(x, ybar=ybar, **kw)
        for std in overwritten:
            v = _dv(a, std)
            if v is not None:
                v[...] = 0.0
        for k in _SAMF_IN_KEYS:
            std = S.STANDARD_NAMES[k]
            if B.get(f, std) is None:
                continue
            v = _dv(a, std)
            if v is None:
                continue
            if k == "clw" and clw_n is not None and clw_n < nn:
                v[...] += xbar[k].reshape((nn,) + v.shape[1:])[:clw_n]
            else:
                v[...] += xbar[k].reshape(v.shape)


class Cnvc90SlotTwin(SlotTwin):
    slot = "cnvc90"
    forward = (
        "file:core/kernels/samf_post.cu",
        "GfsV17Bindings.cnvc90",
    )
    switches = "rain > 0 trigger, cloud-base/top min/max, integer round(acvt)/round(acvb) level lookup, and 9-bin cv table"
    # acvb / acvt carry the running min / max of the cloud-base and cloud-top level indices: whole numbers.
    discrete_outputs = (
        "cumulative_min_vertical_index_at_cloud_base_between_sw_radiation_calls",
        "cumulative_max_vertical_index_at_cloud_base_between_sw_radiation_calls",
    )

    @classmethod
    def _cmap(cls) -> dict:
        return B.local_to_standard("cnvc90")

    def __init__(self):
        self._tl = None
        self._ad = None

    reads = (
        "lwe_thickness_of_convective_precipitation_amount_on_dynamics_timestep",
        "vertical_index_at_cloud_base",
        "vertical_index_at_cloud_top",
        "air_pressure_at_interface",
        "cumulative_lwe_thickness_of_convective_precipitation_amount_between_sw_radiation_calls",
        "cumulative_min_vertical_index_at_cloud_base_between_sw_radiation_calls",
        "cumulative_max_vertical_index_at_cloud_base_between_sw_radiation_calls",
        "convective_cloud_area_fraction_between_sw_radiation_calls_from_cnvc90",
        "pressure_at_convective_cloud_base_between_sw_radiation_calls_from_cnvc90",
        "pressure_at_convective_cloud_top_between_sw_radiation_calls_from_cnvc90",
    )
    inputs = (
        "lwe_thickness_of_convective_precipitation_amount_on_dynamics_timestep",
        "air_pressure_at_interface",
        "cumulative_lwe_thickness_of_convective_precipitation_amount_between_sw_radiation_calls",
        "cumulative_min_vertical_index_at_cloud_base_between_sw_radiation_calls",
        "cumulative_max_vertical_index_at_cloud_base_between_sw_radiation_calls",
        "convective_cloud_area_fraction_between_sw_radiation_calls_from_cnvc90",
        "pressure_at_convective_cloud_base_between_sw_radiation_calls_from_cnvc90",
        "pressure_at_convective_cloud_top_between_sw_radiation_calls_from_cnvc90",
    )
    outputs = (
        "cumulative_lwe_thickness_of_convective_precipitation_amount_between_sw_radiation_calls",
        "cumulative_min_vertical_index_at_cloud_base_between_sw_radiation_calls",
        "cumulative_max_vertical_index_at_cloud_base_between_sw_radiation_calls",
        "convective_cloud_area_fraction_between_sw_radiation_calls_from_cnvc90",
        "pressure_at_convective_cloud_base_between_sw_radiation_calls_from_cnvc90",
        "pressure_at_convective_cloud_top_between_sw_radiation_calls_from_cnvc90",
    )

    def _dims(self, f):
        n = self._cmap()
        prsi = B.get(f, n["prsi"])
        return int(prsi.shape[0]) - 1, int(prsi.shape[1])

    def _twin(self, mode, km, ncol):
        import os
        use_an = os.environ.get("WOOF_GFS_V17_ANALYTICAL_AD", "0").strip().lower() in ("1", "true", "yes", "on")
        cache = getattr(self, "_twin_cache", None)
        if cache is None:
            cache = self._twin_cache = {}
        import cupy as cp
        key = (int(cp.cuda.Device().id), mode, int(km), int(ncol), bool(use_an))
        tw = cache.get(key)
        if tw is None:
            if use_an:
                from woof.ad.gfs_v17.analytical.samf_ad_fast import Cnvc90AnalyticalF32Twin
                tw = Cnvc90AnalyticalF32Twin(km, ncol, mode=mode)
                tw._is_analytical_f32 = True
            else:
                tw = Cnvc90Twin(km, ncol, mode=mode)
                tw._is_analytical_f32 = False
            if len(cache) >= 4:
                cache.clear()
            cache[key] = tw
        setattr(self, "_tl" if mode == "tl" else "_ad", tw)
        return tw

    def _pack(self, f):
        import cupy as cp
        n = self._cmap()
        x = {k: cp.asarray(B.get(f, n[k]), dtype=cp.float64) for k in Cnvc90Twin.INPUTS}
        kbot = cp.ascontiguousarray(B.get(f, n["kbot"]), dtype=cp.int32)
        ktop = cp.ascontiguousarray(B.get(f, n["ktop"]), dtype=cp.int32)
        clstp = float(B.scalar(f, n["clstp"]))
        return x, kbot, ktop, clstp, n

    def tl(self, f, d):
        km, ncol = self._dims(f)
        x, kbot, ktop, clstp, n = self._pack(f)
        dx = {k: v for k in Cnvc90Twin.INPUTS if (v := _dv(d, n[k])) is not None}
        _, dy = self._twin("tl", km, ncol).run(x, dx=dx, kbot=kbot, ktop=ktop, clstp=clstp)
        for k in Cnvc90Twin.OUTPUTS:
            v = _dv(d, n[k])
            if v is not None:
                v[...] = dy[k].reshape(v.shape)

    def ad(self, f, a):
        km, ncol = self._dims(f)
        x, kbot, ktop, clstp, n = self._pack(f)
        ybar = {k: v.copy() for k in Cnvc90Twin.OUTPUTS if (v := _dv(a, n[k])) is not None}
        _, xbar = self._twin("ad", km, ncol).run(x, ybar=ybar, kbot=kbot, ktop=ktop, clstp=clstp)
        for k in Cnvc90Twin.OUTPUTS:
            v = _dv(a, n[k])
            if v is not None:
                v[...] = 0.0
        for k in Cnvc90Twin.INPUTS:
            v = _dv(a, n[k])
            if v is not None:
                v[...] += xbar[k].reshape(v.shape)


TWINS = {
    "samfdeepcnv": SamfChainSlotTwin,
    "cnvc90": Cnvc90SlotTwin,
}
