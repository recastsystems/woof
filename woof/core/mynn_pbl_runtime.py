"""The MYNN PBL coupling layer: WRF's ``mynnedmf_wrapper_run``, on device.

``module_pbl_driver.F:1660-1721`` does **not** call ``mynn_bl_driver``.  It
calls ``mynnedmf_wrapper_run`` (``module_bl_mynn_wrapper.F``), and that
wrapper owns three things the column solver does not:

* the mixing-ratio to specific-humidity conversion on the way in
  (``:453-475``) and the reverse on the tendencies and the subgrid cloud
  water on the way out (``:587-607``);
* ``initflag = 1`` on ``itimestep == 1`` and 0 afterwards (``:1643-1647``),
  which is what selects ``mym_initialize`` over the carried state; and
* the per-``j``-row packing that woof replaces with a single
  level-major column chunk, since every column is independent.

Keeping it in its own module rather than inside :mod:`woof.core.physics`
means the unit conversions live next to the source anchor that justifies
them.  Losing either one is a silent O(qv) bias in the moisture tendency,
not a crash, which is the kind of defect that survives a smoke test.
"""

from __future__ import annotations

from collections.abc import Mapping

import threading
import numpy as np

from woof.core.kernels import get_kernel
from woof.core.mynn_pbl_gpu import (
    _flag_launch,
    _flag_mask,
    _nonfinite,
    mynn_bl_driver_cuda,
    mynn_pbl_kernel,
)
from woof.core.mynn_pbl_scratch import (
    MYNN_PBL_COLUMN_CHUNK,
    MYNN_PBL_STAGE_LAYERS,
    MYNN_PBL_TENDENCY_FIELDS,
    MynnPblScratch,
    SLOT_STAGE_DX,
    SLOT_STAGE_LAYER,
    SLOT_ZERO_COLUMN,
    mynn_pbl_tendency_field_shapes,
    mynn_column_pieces,
    resolve_mynn_column_chunk,
)
# CuPy, or None on a machine without it (woof.core.state): planning a physics selection imports this module and
# touches no card, so CuPy is needed only where the card is used.
from woof.core.state import DTYPE, cp


from woof.core.physics_inventory import MYNN_PBL_STATE_3D  # noqa: F401  (one home; re-exported here)


#: Solver output name -> the ``PhysicsDriver.fields`` key it persists into.
_STATE_FIELD = {
    "qke": "qke", "tsq": "tsq", "qsq": "qsq", "cov": "cov",
    "el": "el_pbl", "sh": "sh3d", "sm": "sm3d",
    "qc_bl": "qc_bl", "qi_bl": "qi_bl", "cldfra_bl": "cldfra_bl",
}

from woof.core.physics_inventory import (  # noqa: F401  (one home; re-exported here)
    MYNN_PBL_DIAGNOSTICS_2D,
    MYNN_PBL_DIAGNOSTICS_INT_2D,
)


_TPB = 128
#: Full MYNN wrapper call requires the lowest five model levels.
VERTICAL_LEVEL_BOUNDS = (5, None)

#: WRF Registry packages whose moist state declares ``F_QS``.  The PBL
#: driver forwards that generated flag at ``module_pbl_driver.F:873-878``.
#:
#: ``28`` (Registry.EM_COMMON:3036, package ``thompsonaero``:
#: ``moist:qv,qc,qr,qi,qs,qg``) belongs here for exactly the reason 8 does,
#: and was missing while mp_physics=28 was being ported: with the flag false
#: ``module_bl_mynn.F:734`` and ``:876`` substitute ``sqs = 0``, so MYNN saw
#: no snow at all under the one Thompson variant whose package declares it,
#: and ``:1324`` skipped ``rqsblten``.  MEASURED on the committed WRF v4.6.1
#: MYNN driver oracle's ``snow_anvil`` column (max sqs 4.08e-05): the
#: substitution drove ``qi_bl`` from 5.4863e-07 to exactly 0 and moved
#: ``qc_bl``, ``cldfra_bl``, ``rqvblten``, ``rthblten`` and ``exch_h`` with
#: it.  ``woof/physics_registry_v2.json`` has published 28 as a
#: flag_qs-true selector since the scheme was registered; the two are bound
#: together by ``tests/test_physics_registry.py::
#: test_the_registry_flag_qs_contract_is_the_one_the_shipped_runtime_applies``.
#: 9 (Milbrandt-Yau) belongs here for the same Registry reason:
#: ``Registry.EM_COMMON:3025`` declares ``package milbrandt2mom
#: mp_physics==9 - moist:qv,qc,qr,qi,qs,qg,qh``, so F_QS is true and
#: MYNN must see the scheme's snow.
#:
#: ``mp_physics = 50`` (P3 one-category) is deliberately ABSENT, and it is
#: the one selector whose absence needs no apology: P3 carries a single ice
#: category and its Registry package is ``moist:qv,qc,qr,qi`` with no ``qs``
#: at all (``Registry.EM_COMMON:3038``), so WRF's ``F_QS`` is false and
#: MYNN's ``sqs = 0`` is the scheme's own answer rather than a withheld
#: field.  Contrast mp=28, which HAD snow and was wrongly excluded here.
#:
#: 16 (WDM6) belongs here on the same Registry reading:
#: ``Registry.EM_COMMON:3031`` declares ``package wdm6scheme
#: mp_physics==16 - moist:qv,qc,qr,qi,qs,qg;scalar:qnn,qnc,qnr``, so F_QS
#: is true and the scheme's snow is MYNN's to see.
#: 13 (SBU-YLin): ``package sbu_ylinscheme mp_physics==13 -
#: moist:qv,qc,qr,qi,qs`` (Registry.EM_COMMON:3029), so F_QS is true.
#:
#: A named scheme (woof/microphysics_schemes.py) joins from its own row: it
#: belongs here exactly when its mass species carry ``qs``.
from woof.core.mynn_pbl_metadata import MYNN_SNOW_MICROPHYSICS  # noqa: E402



def mynn_flag_qs(mp_physics: int) -> bool:
    """Return WRF v4.6.1's Registry-derived ``FLAG_QS`` for ``mp_physics``."""

    return int(mp_physics) in MYNN_SNOW_MICROPHYSICS


#: Layer inputs the driver reads straight out of ``atmosphere``, paired with
#: the key they arrive under.  ``w`` is WRF's staggered vertical velocity
#: indexed kts..kte -- the LOWER interface of each mass layer, not a layer
#: mean (``module_pbl_driver.F:1663`` binds ``w=w``).
_ATMOSPHERE_LAYERS = (
    ("dz", "dz"), ("u", "u"), ("v", "v"), ("th", "theta"),
    ("p", "pressure"), ("exner", "exner"), ("rho", "rho"),
    ("tk", "temperature"), ("qv", "qv"), ("qc", "qc"), ("qi", "qi"),
    ("qs", "qs"),
)
#: Per-column inputs that are contiguous prefixes of a ``(ny, nx)`` field and
#: therefore need no staging buffer at all: a chunk of one is a contiguous
#: slice.
_COLUMN_FIELDS = (
    ("xland", "xland"), ("ts", "tsk"), ("ps", "psfc"), ("ust", "ust"),
    ("hfx", "hfx"), ("qfx", "qfx"), ("wspd", "wspd"), ("pblh", "pblh"),
    ("rmol", "rmol"),
)
#: Solver output -> the returned A-grid tendency name.
_TENDENCY_OUT = (
    ("rublten", "du"), ("rvblten", "dv"), ("rthblten", "dtheta"),
    ("rqvblten", "dqv"), ("rqcblten", "dqc"), ("rqiblten", "dqi"),
)


#: Stage B (W4 full admission): solver qn name -> (state scalar attribute,
#: returned tendency name).  ``qnbca`` is absent because WOOF's mp=28 state
#: carries no black-carbon number.  WRF v4.6.1's mp=28 Registry package DOES
#: declare it (Registry.EM_COMMON:3036 ``thompsonaero``
#: ``scalar:...,qnifa,qnbca``), so WRF runs this solve with F_QNBCA true on
#: its own qnbca field.  The runtime therefore passes FLAG_QNBCA true, as
#: WRF does, with a zero column: the solve on an exactly-zero column with an
#: exactly-zero flux is exactly zero, and no qnbca tendency is returned.
#: tests/test_mynn_wrf461_wrapper_columns_gpu.py grades this option set
#: (``mixscalars``) against WRF's own wrapper with the same zero column.
MYNN_MIXSCALARS_QN = (
    ("qnc", "nc", "dnc"),
    ("qni", "ni", "dni"),
    ("qnwfa", "nwfa", "dnwfa"),
    ("qnifa", "nifa", "dnifa"),
)


_MYNN_SCALAR_WORK: dict[tuple[int, int, int], cp.ndarray] = {}


def _borrow_mynn_scalar_work(size: int) -> cp.ndarray:
    """Per-(device, thread, stream) reusable scalar-diffusion scratch (PTDS-safe)."""
    stream = cp.cuda.get_current_stream()
    if stream.ptr and stream.is_capturing():
        # Kept alive for the captured graph's replays, one per capturing stream
        # and size (device_cache.capture_scratch).
        from woof.core.device_cache import capture_scratch, keep_capture_scratch
        key, kept = capture_scratch("mynn_scalar_work", size, DTYPE)
        if kept is not None:
            return kept
        return keep_capture_scratch(key, cp.empty(size, dtype=DTYPE))
    key = (int(cp.cuda.runtime.getDevice()), threading.get_ident(), int(stream.ptr))
    buf = _MYNN_SCALAR_WORK.get(key)
    if buf is None or buf.size < size:
        buf = cp.empty(size, dtype=DTYPE)
        _MYNN_SCALAR_WORK[key] = buf
    return buf[:size]


def release_mynn_scalar_work_cache() -> None:
    """Drop cached MYNN scalar-diffusion work buffers."""
    _MYNN_SCALAR_WORK.clear()


def mynn_pbl_step(
    atmosphere: Mapping[str, cp.ndarray],
    fields: Mapping[str, cp.ndarray],
    *,
    w: cp.ndarray,
    dx: float | cp.ndarray,
    delt: float,
    itimestep: int,
    mp_physics: int,
    state=None,
    column_chunk: int | None = None,
    qn_scalars: Mapping[str, cp.ndarray] | None = None,
    scalar_pblmix: int = 0,
    spp_pbl: int = 0,
    pattern_spp_pbl=None,
    **options,
) -> dict[str, cp.ndarray]:
    """Run one MYNN PBL call and write its state back into ``fields``.

    Returns the A-grid tendency set (``du``/``dv``/``dtheta``/``dqv``/
    ``dqc``/``dqi``) in the same shape and units
    :func:`woof.core.physics.couple_ysu_tendencies` consumes, so the
    mass-coupling and C-grid interpolation stay one implementation.

    ``itimestep`` is WRF's, one-based: the first model step is 1 and selects
    the ``mym_initialize`` cold start.  ``options`` are the MYNN identity
    knobs, forwarded verbatim to the driver so the refusal for an unported
    branch comes from the routine that would have had to implement it.

    The domain is walked in equal pieces of at most ``column_chunk``
    columns (:func:`woof.core.mynn_pbl_scratch.resolve_mynn_column_chunk`,
    this process's settled width, by default -- the same width the
    preflight registry sized the shared arena with;
    :func:`woof.core.mynn_pbl_scratch.mynn_column_pieces` makes the pieces
    equal, so no call is a short remainder).
    Every MYNN kernel gives one CUDA thread one complete column and reads no
    neighbour, so the chunk boundary is not a seam: the split is bitwise
    identical to the single wide call at every width measured, and that is
    asserted in ``tests/test_mynn_pbl_scratch.py`` rather than assumed.  What
    it buys is a working set that no longer grows with ``ny * nx`` -- the
    whole reason a preflight could not price this scheme before.
    """

    if int(itimestep) < 1:
        raise ValueError("MYNN PBL itimestep is one-based and starts at 1")
    theta = atmosphere["theta"]
    nz, ny, nx = theta.shape
    if nz < VERTICAL_LEVEL_BOUNDS[0]:
        raise ValueError(
            f"MYNN PBL requires at least {VERTICAL_LEVEL_BOUNDS[0]} "
            "vertical levels")
    ncol = ny * nx
    from woof.core.spp_kernel_sources import spp_flag
    stochastic = spp_flag(spp_pbl, "spp_pbl")
    stochastic_flat = None
    if stochastic:
        if (not isinstance(pattern_spp_pbl, cp.ndarray)
                or pattern_spp_pbl.shape != (nz, ny, nx)
                or pattern_spp_pbl.dtype != DTYPE
                or pattern_spp_pbl.device.id != theta.device.id):
            raise ValueError("MYNN SPP requires float32 pattern_spp_pbl[nz,ny,nx] on the atmosphere device")
        if not bool(cp.all(cp.isfinite(pattern_spp_pbl)).item()):
            raise ValueError("MYNN SPP pattern must be finite")
        stochastic_flat = pattern_spp_pbl.reshape(nz, ncol)
    if w.shape[0] < nz:
        raise ValueError("MYNN PBL needs w on the lower interface of each "
                         "layer, i.e. at least nz levels")

    chunk = (resolve_mynn_column_chunk(nz) if column_chunk is None
             else int(column_chunk))
    if chunk < 1:
        raise ValueError("MYNN PBL column_chunk must be a positive integer")
    chunk = min(chunk, ncol)

    if state is None:
        work = MynnPblScratch.standalone(chunk, nz)
        tendencies = {name: cp.zeros((nz, ny, nx), dtype=DTYPE)
                      for name in MYNN_PBL_TENDENCY_FIELDS}
    else:
        work = MynnPblScratch.from_state(state, chunk, nz,
                                        bl_mynn_version=options.get("bl_mynn_version", "wrf_461"))
        tendencies = {
            name: state.scratch(shape, slot) for name, (slot, shape) in zip(
                MYNN_PBL_TENDENCY_FIELDS,
                mynn_pbl_tendency_field_shapes(nz, ny, nx).items())
        }
        if options.get("bl_mynn_version", "wrf_461") == "wrf_471":
            work._mynn471_graph_owner = state

    # Stage B (W4 full admission): the qn columns for the five stock
    # mixscalars solves.  Key-off runs never enter this block, stage no
    # extra arrays, and pass no extra driver keys -- bit-identity of the
    # mixscalars=0 path is by construction.  The per-chunk level-major
    # copies below are plain pool allocations, accepted behind the key
    # (the priced-scratch discipline covers the always-on path only).
    # wrf_471 and wrf_480 are the two whole-column generated solvers; they
    # share the wrapper staging below. wrf480 marks 4.8.0's driver changes.
    wrf480 = options.get("bl_mynn_version") == "wrf_480"
    wrf471 = options.get("bl_mynn_version") == "wrf_471" or wrf480
    mixscalars_on = int(options.get("bl_mynn_mixscalars", 0)) == 1
    scalar_diffusion_on = scalar_pblmix == 1
    qn_source: dict[str, cp.ndarray] = {}
    qn_out: dict[str, cp.ndarray] = {}
    if mixscalars_on or scalar_diffusion_on:
        if qn_scalars is None:
            raise TypeError(
                "PBL scalar mixing requires qn_scalars (the mp=28 "
                "nc/ni/nwfa/nifa fields); the caller owns the presence "
                "check so the refusal names the missing state, not a "
                "KeyError inside a chunk loop")
        for solver_name, state_name, _ in MYNN_MIXSCALARS_QN:
            if state_name in qn_scalars:
                qn_source[solver_name] = qn_scalars[state_name].reshape(nz, ncol)
        qn_out = {out_name: cp.zeros((nz, ny, nx), dtype=DTYPE)
                  for _, _, out_name in MYNN_MIXSCALARS_QN}
    if mixscalars_on:
        # The driver's fixture-pinned combo requires all five qn flags.
        for flag in ("flag_qnc", "flag_qni", "flag_qnwfa", "flag_qnifa",
                     "flag_qnbca"):
            solver_name = flag.removeprefix("flag_")
            if wrf471:
                from woof.config import MYNN_QN_FLAG_SPECIES
                options.setdefault(flag, solver_name in MYNN_QN_FLAG_SPECIES.get(int(mp_physics),()))
            else:
                options.setdefault(flag, True)

    # Flat (nz, ncol) / (ncol,) views.  Reshape on a C-contiguous field is a
    # view, so nothing here is a copy.
    source = {name: atmosphere[key].reshape(nz, ncol)
              for name, key in _ATMOSPHERE_LAYERS}
    source["w"] = cp.ascontiguousarray(w[:nz]).reshape(nz, ncol)
    for solver_name, field_name in _STATE_FIELD.items():
        source[solver_name] = fields[field_name].reshape(nz, ncol)
    if options.get("bl_mynn_tkeadvect", False) and int(itimestep) != 1:
        # Stage the transported carrier into the existing priced QKE
        # column slot. A cold call still stages QKE for initialization,
        # whose source routine replaces QKE_ADV with its initialized QKE.
        source["qke"] = fields["qke_adv"].reshape(nz, ncol)
    flat_columns = {name: fields[key].reshape(ncol)
                    for name, key in _COLUMN_FIELDS}
    flat_kpbl = fields["kpbl"].reshape(ncol)
    out_state = {name: fields[field].reshape(nz, ncol)
                 for name, field in _STATE_FIELD.items()}
    out_state["exch_h"] = fields["exch_h"].reshape(nz, ncol)
    out_state["exch_m"] = fields["exch_m"].reshape(nz, ncol)
    flat_tendencies = {name: array.reshape(nz, ncol)
                       for name, array in tendencies.items()}

    initflag = 1 if int(itimestep) == 1 else 0
    if initflag and options.get("cycling", False):
        # WRF v4.6.1 :661-671 and the fork :4007-4018: a cycled
        # start keeps the input QKE unless its lowest-level maximum is
        # below 0.0002.  WRF reduces over its tile; the decision here is the
        # domain's, made once before the column pieces, so every piece
        # takes the same branch (one WRF tile spanning the domain).
        options = dict(options, initialize_qke=bool(
            float(cp.max(source["qke"][0])) < float(DTYPE(0.0002))))
    from woof.core import mynn_w30
    w30 = mynn_w30.enabled()
    if w30:
        mynn_w30.check_version(options.get("bl_mynn_version", "wrf_461"))
    piece = mynn_column_pieces(ncol, chunk)
    if scalar_diffusion_on:
        from woof.core.mynn_scalar_mix_gpu import scalar_pblmix_columns_cuda
        from woof.core import regional_speed as _rs
        need = piece * (5 * nz + 1)
        from woof.core.device_cache import stream_capturing
        # Inside a graph capture the work is the capture's retained one.
        scalar_work = (_borrow_mynn_scalar_work(need)
                       if (_rs.mynn_scratch_enabled() or stream_capturing())
                       else cp.empty(need, dtype=DTYPE))
    # ARWEN_PLUS (experimental, opt-in): the warm gsd_41 step in eleven launches, read and written in place.
    from woof.core import arwen_plus
    fused = None
    if arwen_plus.on("ARWEN_PLUS_MYNN"):
        from woof.core import arwen_plus_mynn
        if arwen_plus_mynn.applies(options, source, initflag=initflag, stochastic=bool(stochastic)):
            fused = arwen_plus_mynn.columns
    for lo in range(0, ncol, piece):
        hi = min(lo + piece, ncol)
        n = hi - lo
        if fused is not None:
            fused(lo, hi, work=work, source=source, flat_columns=flat_columns, out_state=out_state,
                  flat_tendencies=flat_tendencies, fields=fields, dx=dx, delt=delt, options=options,
                  scalars=((qn_source, qn_out, MYNN_MIXSCALARS_QN, scalar_work)
                           if scalar_diffusion_on else None))
            continue
        stage = work.group(SLOT_STAGE_LAYER, MYNN_PBL_STAGE_LAYERS, (n, nz))
        # The generated routes' pack reads any strided input, so only the
        # mixing ratios the specific-content conversion and post_run use are
        # staged; every other input is packed straight from its state
        # field (the same words the staging copy would have carried).
        direct = wrf471 and not scalar_diffusion_on
        # One batched launch for the staging copies (the same words as the
        # per-field assignments; perf/308-hrrr-suite-memory: 27 copy launches
        # a chunk on the split solver).
        from woof.core.mynn471_gpu import copy_many
        copy_many([(stage[name].T, source[name][:, lo:hi])
                   for name in (("qv", "qc", "qi", "qs") if direct else source)])

        def staged(name):
            return source[name][:, lo:hi].T if direct and name not in ("qv", "qc", "qi", "qs") else stage[name]

        # --- module_bl_mynn_wrapper.F:453-475 mixing ratio -> specific -----
        count = n * nz
        blocks = (count + _TPB - 1) // _TPB
        get_kernel("mynn_pbl", "mynn_wrapper_to_specific")(
            (blocks,), (_TPB,),
            (stage["qv"], stage["qc"], stage["qi"], stage["qs"],
             stage["sqv"], stage["sqc"], stage["sqi"], stage["sqs"],
             np.int32(count)),
        )

        spacing = work.one(SLOT_STAGE_DX, (n,))
        spacing[...] = DTYPE(dx) if np.ndim(dx) == 0 else dx.reshape(-1)[lo:hi]
        zeros_column = work.one(SLOT_ZERO_COLUMN, (n,))
        values = {name: stage[name] for name in ("sqv", "sqc", "sqi", "sqs")}
        values.update({name: staged(name) for name in
                       ("dz", "u", "v", "w", "th", "p", "exner", "rho", "tk")})
        if options.get("bl_mynn_version", "wrf_461") == "gsd_41":
            values.update({name: stage[name] for name in ("qv", "qc", "qi")})
        if w30:
            # WOOF_MYNN_W30=1: the columns are dry mixing ratios over dry-air
            # density, in and out; no conversion either way.
            values.update({"s" + name: stage[name] for name in ("qv", "qc", "qi", "qs")})
            stage["rho"][...] = stage["rho"] / (DTYPE(1.0) + stage["qv"])
        for solver_name in _STATE_FIELD:
            values[solver_name] = staged(solver_name)
        if options.get("bl_mynn_tkeadvect", False):
            values["qke_adv"] = staged("qke")
        values["dx"] = spacing
        # woof has no ocean-current coupling; WRF's uncoupled path passes
        # the zero-initialised UOCE/VOCE arrays (Registry default 0.0).
        values["uoce"] = zeros_column
        values["voce"] = zeros_column
        for name in flat_columns:
            values[name] = flat_columns[name][lo:hi]
        values["kpbl"] = flat_kpbl[lo:hi]
        if wrf471:
            # WRF 4.7.1's active top-down radiative input is held between
            # radiation calls; the compile-time topdown switch is zero.
            if "rthraten" in fields:
                values["rthraten1"] = cp.asfortranarray(fields["rthraten"].reshape(nz,ncol)[:,lo:hi].T)
        if stochastic:
            values["rstoch"] = cp.asfortranarray(stochastic_flat[:, lo:hi].T)
        if mixscalars_on:
            for solver_name, _, _ in MYNN_MIXSCALARS_QN:
                if solver_name in qn_source:
                    values[solver_name] = cp.asfortranarray(qn_source[solver_name][:, lo:hi].T)
            # WOOF's mp=28 carries no qnbca; the zero column solves to
            # exactly zero (see MYNN_MIXSCALARS_QN).
            values["qnbca"] = cp.zeros((n, nz), dtype=DTYPE, order="F")

        out = mynn_bl_driver_cuda(
            values, initflag=initflag, delt=DTYPE(delt), scratch=work,
            flag_qs=mynn_flag_qs(mp_physics), spp_pbl=spp_pbl, **options,
        )

        # --- module_bl_mynn_wrapper.F:587-607 specific -> mixing ratio -----
        # gsd_41 already returns mixing-ratio tendencies from the updated
        # vapour and keeps its in-cloud QC_BL as written.
        if wrf480:
            from woof.core.mynn480_gpu import post_run
            post_run(stage, out, delt, column_mass=options.get("mynn_column_mass", False))
        elif wrf471:
            from woof.core.mynn471_gpu import post_run
            post_run(stage, out, delt, icloud=options.get("icloud_bl",1),
                     column_mass=options.get("mynn_column_mass", False))
        elif not w30:
            mynn_pbl_kernel("mynn_wrapper_from_specific",
                        options.get("bl_mynn_version", "wrf_461"))(
            (blocks,), (_TPB,),
            (stage["sqv"], out["rqvblten"], out["rqcblten"],
             out["rqiblten"], out["qc_bl"], out["qi_bl"], np.int32(count)),
        )

        # Every route's write-backs go out as one batched copy
        # (woof.core.mynn471_gpu.copy_many), the same words as the plain
        # assignments: about 40 copy launches a chunk became one.
        copies = []

        def put(target, value):
            if copies is None:
                target[...] = value
            else:
                copies.append((target, value))
        for name, target in out_state.items():
            if wrf471 and not wrf480 and options.get("icloud_bl",1)==0 and name in ("qc_bl","qi_bl","cldfra_bl"):
                continue
            put(target[:, lo:hi], out[name].T)
        if wrf471:
            from woof.core.mynn471_gpu import BUDGET, PLUMES
            for name in (*BUDGET,*PLUMES):
                if name in out and name in fields:
                    put(fields[name][:nz].reshape(nz,ncol)[:,lo:hi], out[name].T)
        if wrf480:
            # WRF 4.8.0 driver :633-642: written only when EDMF is on.
            from woof.core.mynn480_gpu import EDMF_2D_NEW
            for name in EDMF_2D_NEW:
                if name in fields and options.get("bl_mynn_edmf", 1) > 0:
                    put(fields[name].reshape(ncol)[lo:hi], out[name])
        if options.get("bl_mynn_tkeadvect", False):
            put(fields["qke_adv"].reshape(nz, ncol)[:, lo:hi], out["qke_adv"].T)
        for name in ("pblh", "rmol", "kpbl"):
            put(fields[name].reshape(ncol)[lo:hi], out[name])
        for name in (*MYNN_PBL_DIAGNOSTICS_2D, *MYNN_PBL_DIAGNOSTICS_INT_2D):
            if wrf471 and (options.get("bl_mynn_edmf",1)==0 or name=="ktop_plume"):
                continue
            put(fields[name].reshape(ncol)[lo:hi], out[name])
        for solver_name, tendency_name in _TENDENCY_OUT:
            put(flat_tendencies[tendency_name][:, lo:hi], out[solver_name].T)
        if copies:
            from woof.core.mynn471_gpu import copy_many
            copy_many(copies)
        if mixscalars_on:
            for solver_name, _, out_name in MYNN_MIXSCALARS_QN:
                qn_out[out_name].reshape(nz, ncol)[:, lo:hi] = (
                    out[f"r{solver_name}blten"].T)
        if scalar_diffusion_on:
            # module_pbl_driver.F calls diff4d after MYNN. Its local solve
            # replaces, rather than adds to, any MYNN scalar plume rate.
            # Precipitating number scalars are excluded by WRF's diff4d.
            for solver_name, _, out_name in MYNN_MIXSCALARS_QN:
                solved, rate = scalar_pblmix_columns_cuda(
                    cp.asfortranarray(qn_source[solver_name][:, lo:hi].T),
                    stage["dz"], stage["rho"], out["exch_h"],
                    DTYPE(delt), scratch=scalar_work[:n * (5 * nz + 1)].reshape(
                        (n, 5 * nz + 1), order="F"))
                qn_out[out_name].reshape(nz, ncol)[:, lo:hi] = rate.T
                # The stream orders the copy before allocator reuse. Drop
                # both outputs before the next species builds its buffers.
                del solved, rate

    # Every view of the borrowed workspace is dead here: the chunk loop has
    # copied each output into its state field or tendency slot.
    work.close()
    result = dict(tendencies)
    if w30:
        mynn_w30.check_step(result, fields, options.get("bl_mynn_version", "wrf_461"))
    result.update(qn_out)
    return result


#: Validity words for :func:`validate_mynn_tendencies`, which has no
#: workspace to draw from because ``physics.py`` calls it on the returned
#: fields.  Built on first use rather than at import so a CPU-only test run
#: can import this module, and held for the life of the process: six int32 words,
#: allocated once per device and stream, never per step.
#:
#: KEYED BY DEVICE AND STREAM, so concurrent slabs never share writable words.  Held as a single array
#: it was allocated on whichever device ran MYNN first, and a second device
#: in the same process then reduced into it -- CuPy refuses that outright
#: ("The device where the array resides (0) is different from the current
#: device (1). Peer access is unavailable"), which is the polite version of
#: the same defect that kills RRTMGP's k-distribution with an illegal
#: address.  MEASURED on a dual-4090: with this held per process, the
#: ``full+MYNN`` and ``full+MYNN+Noah-MP`` rungs cannot run on two cards in
#: one process at all.
_VALIDITY_FLAGS: dict[tuple[int, int], cp.ndarray] = {}


def release_mynn_stream_scratch(*, device_id, stream):
    """Retire the completed member queue's mutable tendency validity words."""
    device_id = int(device_id)
    if int(cp.cuda.runtime.getDevice()) != device_id:
        raise ValueError("MYNN scratch release requires the owning CUDA device")
    stream.synchronize()
    key = (device_id, int(stream.ptr))
    present = key in _VALIDITY_FLAGS
    _VALIDITY_FLAGS.pop(key, None)
    _DEFERRED_VALIDITY_FLAGS.pop(key, None)
    return {"validity_flags": int(present)}


def _validity_flags() -> cp.ndarray:
    key = (int(cp.cuda.Device().id), int(cp.cuda.get_current_stream().ptr))
    flags = _VALIDITY_FLAGS.get(key)
    if flags is None:
        flags = cp.zeros(len(MYNN_PBL_TENDENCY_FIELDS), dtype=cp.int32)
        _VALIDITY_FLAGS[key] = flags
    return flags


_DEFERRED_VALIDITY_FLAGS: dict[tuple[int, int], cp.ndarray] = {}


def _deferred_validity_flags() -> cp.ndarray:
    """33 int32 words per device and stream: up to 32 verdicts and the
    status word the health ledger reads (held for the process, like
    :func:`_validity_flags`)."""
    key = (int(cp.cuda.Device().id), int(cp.cuda.get_current_stream().ptr))
    flags = _DEFERRED_VALIDITY_FLAGS.get(key)
    if flags is None:
        flags = cp.zeros(33, dtype=cp.int32)
        _DEFERRED_VALIDITY_FLAGS[key] = flags
    return flags


def validate_mynn_tendencies(out: Mapping[str, cp.ndarray]) -> None:
    """Refuse a non-finite MYNN tendency before it reaches RK3.

    The YSU path has the same guard for the same reason: a NaN that enters
    the slow-tendency slot is unattributable one step later.

    ``bool(cp.isfinite(a).all())`` per field allocated a full ``(nz, ny,
    nx)`` boolean temporary and synchronised six times -- 105.8 MiB of
    per-step churn at the d04 nest, on arrays that had just been produced
    without any.  The reduction writes one int32 word per field and the six
    are read together; ``tests/test_mynn_pbl_scratch.py`` pins the two
    spellings against each other rather than assuming they agree.
    """

    names = tuple(out)
    if not names:
        return
    from woof.core import health_ledger
    if health_ledger.active() is not None and len(names) <= 32:
        # Inside a forecast step with a health ledger: fold the words into
        # one status word the ledger reads when the step returns, as
        # mynn_pbl_gpu._first_refusal does for MYNN's input checks, instead
        # of draining the launch queue on every step (perf/308-hrrr-suite-
        # memory: the one per-step host read the MYNN path still made).
        # Error-only, so a healthy step is unchanged; a non-finite tendency
        # raises the same message at the drain.
        flags = _deferred_validity_flags()
        _flag_launch(_nonfinite(), [out[name] for name in names],
                     flags[:len(names)])
        status = flags[len(names):len(names) + 1].view(cp.uint32)
        from woof.core import joined_planes
        if not joined_planes.flag_word(flags[:len(names)], status):
            status.fill(0)
            for bit in range(len(names)):
                status |= (flags[bit:bit + 1] != 0).astype(cp.uint32) << cp.uint32(bit)

        def describe(bits: int) -> None:
            first = (bits & -bits).bit_length() - 1
            raise FloatingPointError(
                f"MYNN PBL produced a non-finite {names[first]} tendency"
                + health_ledger.deferred_note())

        health_ledger.read_status(status, site="mynn-tendency-output",
                                  describe=describe)
        return
    mask = _flag_mask(_nonfinite(), [out[name] for name in names],
                      _validity_flags())
    for name, nonfinite in zip(names, mask):
        if nonfinite:
            raise FloatingPointError(
                f"MYNN PBL produced a non-finite {name} tendency")


__all__ = [
    "MYNN_PBL_DIAGNOSTICS_2D",
    "MYNN_PBL_DIAGNOSTICS_INT_2D",
    "MYNN_SNOW_MICROPHYSICS",
    "MYNN_PBL_STATE_3D",
    "mynn_flag_qs",
    "mynn_pbl_step",
    "validate_mynn_tendencies",
]
