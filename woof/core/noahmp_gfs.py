"""GFS v17 Noah-MP (lsm 2) on the GPU: ccpp-physics ``noahmpdrv_run``, one thread a column.

Experimental, opt-in: nothing in an existing suite calls this module.  It is the land piece of the gfs_v17 suite.

SOURCE AND LICENCE.  The kernel ``kernels/noahmp_gfs/noahmp_gfs_gen.cuh`` is a mechanical transcription
(tools/noahmp_gfs/f2cu_noahmp.py) of ufs-community/ccpp-physics 8b1a00854f
physics/SFC_Models/Land/Noahmp/{noahmpdrv.F90 (noahmpdrv_run, transfer_mp_parameters, penman),
module_sf_noahmplsm.F90, module_sf_noahmp_glacier.F90} and physics/SFC_Layer/UFS/sfc_diff.f (stability), all
in the Apache-2.0 ccpp-physics repository (NOTICE in kernels/noahmp_gfs).  This in-tree GFS Noah-MP is the
Noah-MP 4.x lineage NOAA carries in its physics; it is not the UCAR-licensed NCAR/noahmp v5, which this package
does not use and which was not read.  ``noahmptable.tbl`` is the same repository's table file.

WHAT RUNS.  ``noahmpdrv_run``'s column body for each column ``i`` with ``flag_iter(i) .and. dry(i)``: table
transfer, Noah-MP (``noahmp_sflx``) or the glacier model on the IGBP ice category, then the driver's GFS surface
stability (``gfs_stability``, iopt_sfc 3) that rewrites cm/ch/rb/fm/fh/ustar/stress/fm10/fh2 over land, the unit
changes and Penman potential evaporation.  Arguments keep noahmpdrv_run's names, units and Fortran layout
(``(im)`` and column-fastest ``(im, k)`` arrays; snow arrays ``(im, -2:0)``, snow+soil ``(im, -2:4)``).

OPTIONS.  The GFS v17 option set (the lsm 2 block of the CCPP SCM namelist input_GFS_v17_p8_ugwpv1_tempo.nml, NCAR/ccpp-scm 23afadd4) is compiled in as macros, so
the compiler drops every branch GFS does not take.  Another option set (experimental, opt-in) runs the forward: the
process word ``WOOF_GFS_V17_NOAHMP_OPTIONS`` (``"CRS=1,RUN=3"``; from Python :func:`use_options`) changes the
words for every build of the forward (binary64, binary32, the fast compact kernel) and for GFS's 2 m diagnostic
(``DIAG``), and ``NoahmpGFS(options=...)`` changes them for one instance.  Each value must be one the kernel has a
branch for (:data:`OPTION_VALUES`); the words the GFS driver cannot run are refused by name
(:data:`NOT_RUN_BY_THE_DRIVER`).  The tangent-linear and adjoint are generated and checked for the GFS v17 set only
and refuse any other (:func:`derivative_options`).  The words are NOAA's; only the GFS v17 set is compared with
NOAA's Fortran below.

LAND HEAT.  With GFS v17's words the pinned source closes the canopy of short vegetation in full sun: 60 to 85 C
skin on dry afternoon land.  NOAA's own compiled Fortran does the same on the same columns, so this is the scheme,
not the port.  The kernel carries one correction under the option word HEAT, in the form NOAA's source uses for the
same quantity elsewhere (LAND_HEAT in tools/noahmp_gfs/f2cu_noahmp.py names the lines): the Jarvis canopy resistance
takes the lowest-level air temperature, as the same form in Noah's sflx.f does, not the leaf's.  With it go two
rows of the vegetation table (noahmp_gfs_tables.land_tables): woody savanna's minimum resistance and both savannas'
least leaf area are the values NOAA's operational Noah holds for those types.  The thermal
roughness is NOAA's as written.  On in every fast-numerics run.  Strict numerics and ``WOOF_GFS_V17_LAND_HEAT=0`` run the source as
written, which is what the word-for-word figures below are of.

LAND WATER.  NOAA's driver turns the land's latent heat into water with the heat of vaporisation (noahmpdrv.F90 line 1526);
the land model made that heat with the heat of sublimation where the ground or the canopy is frozen, and with a slightly
different heat of vaporisation elsewhere.  The air was handed 1.1376 times the water snow and frozen soil lost and 1.0042
times it elsewhere, in NOAA's own compiled Fortran too.  Under the option word WATER (LAND_WATER in
tools/noahmp_gfs/f2cu_noahmp.py) the air is handed the water the land model itself took out of its canopy, plants and
ground.  On in every fast-numerics run; strict numerics and ``WOOF_GFS_V17_LAND_WATER=0`` run the source as written.

PRECISION.  ``"f64"`` (strict): binary64, no contraction, the engine's glibc-equal exp/log/pow
(glibc_flt64.cuh) and fdlibm log10 on it, so a call reproduces gfortran -O2 -fdefault-real-8 word for word on
99.5 % of words of 2,048 real columns and to <= 3e-13 relative on the rest.  ``"f64-fast"``: binary64 with FMA and
CUDA's libm.  ``"f32"``: binary32 with FMA and CUDA's libm; ``1 - exp(a)`` is evaluated as ``-expm1(a)`` there
(binary64 keeps the source form), because in binary32 GFS's canopy snow interception ``1-exp(-snow*dt/maxsno)``
cancels to 0 for drizzle-level snow and its ``canice > 0`` switch then picks the other wet-canopy branch.  Against
the binary64 Fortran: one call within 4.5e-4 K skin, 0.012 W m-2 fluxes; 240 free-running calls within 0.042 K
skin, 0.11 K soil, 0.74 W m-2 fluxes (2,048 columns).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from woof.core import noahmp_gfs_tables as _tables

KDIR = Path(__file__).resolve().parent / "kernels" / "noahmp_gfs"
GLIBC64 = Path(__file__).resolve().parent / "kernels" / "glibc_flt64.cuh"

#: GFS v17 Noah-MP option words (iopt_* in noahmpdrv_run; the last six are noahmpdrv_run's own fixed words).
GFS_V17_OPTIONS = {
    "DVEG": 4, "CRS": 2, "BTR": 1, "RUN": 1, "SFC": 3, "FRZ": 1, "INF": 1, "RAD": 3, "ALB": 1, "SNF": 4,
    "TBOT": 2, "STC": 3, "TRS": 2, "DIAG": 2,
    "RSF": 4, "SOIL": 1, "PEDO": 1, "CROP": 0, "GLA": 2, "Z0M": 1,
    # not a GFS word: the engine's land heat correction (LAND HEAT above)
    "HEAT": 1,
    # not a GFS word: the air is handed the water the land gives up (LAND WATER above)
    "WATER": 1,
}

#: The same words on the pinned source as NOAA wrote it: what the Fortran reference ran.
SOURCE_OPTIONS = dict(GFS_V17_OPTIONS, HEAT=0, WATER=0)

#: ``0`` runs the pinned source as written; unset, a fast-numerics run takes the land heat correction.
LAND_HEAT_ENV = "WOOF_GFS_V17_LAND_HEAT"

#: ``0`` hands the air NOAA's number; unset, a fast-numerics run hands it the water the land gives up.
LAND_WATER_ENV = "WOOF_GFS_V17_LAND_WATER"

#: The engine's correction words and the switch of each.
CORRECTIONS = {"HEAT": LAND_HEAT_ENV, "WATER": LAND_WATER_ENV}


def land_heat() -> bool:
    """Whether this process runs Noah-MP with the land heat correction.  The forward, its binary32 forms and the
    tangent-linear and adjoint all ask here, so a run's derivative is of the land its forecast ran."""
    return _correction(LAND_HEAT_ENV)


def land_water() -> bool:
    """Whether this process hands the air the water Noah-MP takes from the land; asked where :func:`land_heat` is."""
    return _correction(LAND_WATER_ENV)


def _correction(env: str) -> bool:
    from woof.core import regional_speed
    raw = os.environ.get(env, "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"{env} takes 1 or 0, got {raw!r}")
    strict = regional_speed.strict_requested()
    if raw == "1" and strict:
        raise ValueError(f"{env}=1 is refused under strict numerics: those runs are NOAA's GFS v17 "
                         "land model as written")
    return raw == "1" if raw else not strict


#: The process word for another Noah-MP option set (experimental, opt-in): ``WORD=value`` pairs over the GFS v17 set,
#: separated by commas or spaces, e.g. ``"CRS=1,RUN=3"``.  Unset or empty, the set is GFS v17's.
OPTIONS_ENV = "WOOF_GFS_V17_NOAHMP_OPTIONS"

#: The values of each option word the kernel has a branch for: the branches of noahmp_gfs_gen.cuh, which are the
#: pinned module_sf_noahmplsm's, module_sf_noahmp_glacier's and noahmpdrv_run's.  Any other value takes no branch,
#: so it would run as no option at all; it is refused by name.
OPTION_VALUES = {
    "DVEG": (1, 2, 3, 4, 5, 6, 7, 8, 9), "CRS": (1, 2), "BTR": (1, 2, 3), "RUN": (1, 2, 3, 4), "SFC": (1, 2, 3, 4),
    "FRZ": (1, 2), "INF": (1, 2), "RAD": (1, 2, 3), "ALB": (1, 2), "SNF": (1, 2, 3, 4, 5), "TBOT": (1, 2),
    "STC": (1, 2, 3), "TRS": (1, 2, 3, 4), "DIAG": (1, 2, 3), "RSF": (1, 2, 3, 4), "SOIL": (1,), "PEDO": (1,),
    "CROP": (0,), "GLA": (1, 2), "Z0M": (1, 2), "HEAT": (0, 1), "WATER": (0, 1),
}

#: ``(word, value)`` -> why the GFS driver cannot run it.  Each is a Noah-MP option whose code is in the land model
#: but whose inputs or companion step noahmpdrv_run does not have, so the run would silently be another option.
NOT_RUN_BY_THE_DRIVER = {
    ("RUN", 5): "MMF groundwater needs the lateral groundwater flow between cells and its maps (equilibrium water "
                "table, river bed, fdepth), which noahmpdrv_run does not carry",
    ("SOIL", 2): "noahmpdrv_run reads soil parameters from the table by soil type only; it has no soil composition",
    ("SOIL", 3): "noahmpdrv_run reads soil parameters from the table by soil type only; it has no soil composition",
    ("SOIL", 4): "noahmpdrv_run reads soil parameters from the table by soil type only; it has no soil composition",
    ("PEDO", 2): "noahmpdrv_run has no soil composition for a pedotransfer function",
    ("CROP", 1): "noahmpdrv_run sets the crop type to 0 in every column, so the crop model never runs",
    ("CROP", 2): "noahmpdrv_run sets the crop type to 0 in every column, so the crop model never runs",
}


def check_options(opts: dict) -> dict:
    """``opts`` when every word is a Noah-MP option word with a value the forward runs; else ValueError naming it."""
    for word, value in opts.items():
        if word not in OPTION_VALUES:
            raise ValueError(f"GFS Noah-MP has no option word {word!r}; the words are {', '.join(OPTION_VALUES)}")
        why = NOT_RUN_BY_THE_DRIVER.get((word, value))
        if why:
            raise ValueError(f"GFS Noah-MP {word}={value} is refused: {why}")
        if value not in OPTION_VALUES[word]:
            raise ValueError(f"GFS Noah-MP {word}={value}: the land model has no branch for that value "
                             f"({word} takes {', '.join(str(v) for v in OPTION_VALUES[word])})")
    return opts


def parse_options(text: str) -> dict:
    """``"CRS=1, run=3"`` -> ``{"CRS": 1, "RUN": 3}`` (words upper-cased, values integers), checked."""
    out = {}
    for item in text.replace(",", " ").split():
        word, sep, value = item.partition("=")
        try:
            out[word.strip().upper()] = int(value)
        except ValueError:
            raise ValueError(f"{OPTIONS_ENV}: {item!r} is not WORD=integer (e.g. CRS=1)") from None
        if not sep or not word.strip():
            raise ValueError(f"{OPTIONS_ENV}: {item!r} is not WORD=integer (e.g. CRS=1)")
    return check_options(out)


def requested_options() -> dict:
    """The words :data:`OPTIONS_ENV` sets ({} when it is unset or empty)."""
    raw = os.environ.get(OPTIONS_ENV, "").strip()
    if not raw:
        return {}
    asked = parse_options(raw)
    for word in CORRECTIONS.keys() & asked.keys():
        raise ValueError(f"{OPTIONS_ENV} does not set {word}: that correction is {CORRECTIONS[word]}'s word")
    return asked


def use_options(options: dict | None) -> dict:
    """The Python door: run Noah-MP with ``options`` (word -> value over the GFS v17 set; None or {} for GFS v17's)
    in this process and in every process it starts.  Checked here; sets :data:`OPTIONS_ENV`, which every build of
    the forward and the derivative read.  Returns the option set the forecast will run."""
    words = check_options({str(k).upper(): int(v) for k, v in (options or {}).items()})
    for word in CORRECTIONS.keys() & words.keys():
        raise ValueError(f"use_options does not set {word}: that correction is {CORRECTIONS[word]}'s word")
    if words:
        os.environ[OPTIONS_ENV] = ",".join(f"{k}={v}" for k, v in words.items())
    else:
        os.environ.pop(OPTIONS_ENV, None)
    return suite_options()


def suite_options() -> dict:
    """The option words this process runs Noah-MP with: GFS v17's (the correction words as :func:`land_heat` and
    :func:`land_water` say) with the words of :data:`OPTIONS_ENV` over them."""
    opts = dict(GFS_V17_OPTIONS, HEAT=int(land_heat()), WATER=int(land_water()))
    opts.update(requested_options())
    return opts


def is_gfs_v17_set(opts: dict) -> bool:
    """True for the GFS v17 set, with the engine's land corrections or without them."""
    return dict(opts, **{w: 1 for w in CORRECTIONS}) == GFS_V17_OPTIONS


def _changed_words(opts: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in opts.items() if k not in CORRECTIONS and GFS_V17_OPTIONS.get(k) != v)


class OptionSetNotDifferentiated(ValueError):
    """A tangent-linear or adjoint of Noah-MP asked for in a process that runs another option set."""


def derivative_options() -> dict:
    """The words the tangent-linear and adjoint build with: :func:`suite_options`, refused by name unless it is the
    GFS v17 set, because the twins were generated and checked against that set's forward only."""
    opts = suite_options()
    if not is_gfs_v17_set(opts):
        raise OptionSetNotDifferentiated(
            "the GFS Noah-MP tangent-linear and adjoint are built and checked for the GFS v17 option set only; this "
            f"process runs Noah-MP with {_changed_words(opts)} ({OPTIONS_ENV}), so its derivative would not be of "
            f"the land its forecast ran: unset {OPTIONS_ENV} for a derivative")
    return opts


_ANNOUNCED: set = set()


def announce(opts: dict) -> None:
    """Say once a process, on standard error, that Noah-MP runs another option set than GFS v17's."""
    if is_gfs_v17_set(opts):
        return
    words = _changed_words(opts)
    if words in _ANNOUNCED:
        return
    _ANNOUNCED.add(words)
    import sys
    print(f"woof: GFS Noah-MP runs with {words} over the GFS v17 option set (experimental; its tangent-linear "
          "and adjoint refuse this set)", file=sys.stderr, flush=True)

#: Layer set-up GFS v17 runs (noahmpdrv_run: zsoil -0.1,-0.4,-1.0,-2.0 m; 3 snow layers; lsnowl -2).
NSOIL, NSNOW, LSNOWL = 4, 3, -2
ZSOIL = (-0.1, -0.4, -1.0, -2.0)

#: Prognostic Noah-MP state carried step to step and through restart: (noahmpdrv_run name, extent of dim 2 or 0).
STATE_FIELDS = (
    ("weasd", 0), ("snwdph", 0), ("tskin", 0), ("tsurf", 0), ("canopy", 0), ("zorl", 0),
    ("smc", NSOIL), ("stc", NSOIL), ("slc", NSOIL),
    ("snowxy", 0), ("tvxy", 0), ("tgxy", 0), ("canicexy", 0), ("canliqxy", 0), ("eahxy", 0), ("tahxy", 0),
    ("cmxy", 0), ("chxy", 0), ("fwetxy", 0), ("sneqvoxy", 0), ("alboldxy", 0), ("qsnowxy", 0), ("wslakexy", 0),
    ("zwtxy", 0), ("waxy", 0), ("wtxy", 0), ("tsnoxy", NSNOW), ("zsnsoxy", NSNOW + NSOIL), ("snicexy", NSNOW),
    ("snliqxy", NSNOW), ("lfmassxy", 0), ("rtmassxy", 0), ("stmassxy", 0), ("woodxy", 0), ("stblcpxy", 0),
    ("fastcpxy", 0), ("xlaixy", 0), ("xsaixy", 0), ("taussxy", 0), ("smoiseq", NSOIL), ("smcwtdxy", 0),
    ("deeprechxy", 0), ("rechxy", 0),
)


class NoahmpGFS:
    """Compile once; ``bind`` device arrays by noahmpdrv_run argument name; ``launch`` once per surface pass."""

    def __init__(self, precision: str = "f64", options: dict | None = None, *, allow_unverified_options=False,
                 table_file: str | Path | None = None):
        import cupy as cp
        self.cp = cp
        if precision not in ("f64", "f64-fast", "f32"):
            raise ValueError(f"GFS Noah-MP precision {precision!r}: use 'f64', 'f64-fast' or 'f32'")
        self.rt = np.float32 if precision == "f32" else np.float64
        opts = suite_options()
        if options:
            opts.update({k.upper(): int(v) for k, v in options.items()})
            check_options(opts)
        # allow_unverified_options: accepted as before; any option set the forward runs is checked above, and the
        # tangent-linear and adjoint refuse a set that is not GFS v17's (derivative_options)
        del allow_unverified_options
        announce(opts)
        self.options = opts
        self.precision = precision
        self.layout = json.loads((KDIR / "noahmp_gfs_layout.json").read_text())
        tm = json.loads((KDIR / "noahmp_gfs_table_map.json").read_text())
        tabs = _tables.build_tables(table_file or (KDIR / "noahmptable.tbl"), self.layout, tm)
        rec = _tables.pack_tables(_tables.land_tables(tabs, opts), self.layout, fp32=(precision == "f32"))
        self.d_tables = cp.asarray(rec.view(np.uint8))
        self.d_fpvs = cp.asarray(_tables.fpvs_table().view(np.uint8))
        src = (KDIR / "noahmp_gfs_gen.cuh").read_text()
        if precision == "f64":
            src = GLIBC64.read_text() + "\n#define NMP_GLIBC64 1\n" + src
        flags = ["-std=c++17", "-diag-suppress=177,550,549"]
        flags.append("--fmad=false" if precision == "f64" else "--fmad=true")
        if precision == "f64-fast":
            flags.append("-DNMP_FAST")
        if precision == "f32":
            flags.append("-DNMP_FP32")
        flags += [f"-DNMP_OPT_{k}={v}" for k, v in sorted(opts.items())]
        self.source_sha256 = hashlib.sha256(src.encode()).hexdigest()
        from woof.certify.kernel_manifest import record_module
        self.module = cp.RawModule(code=src, options=tuple(flags), backend="nvrtc")
        record_module('gfs_v17:noahmp_gfs:__init__', source=src, options=tuple(flags), module=self.module)
        self.kernel = self.module.get_function("noahmpdrv_run_kernel")
        self._args = None
        self._ncol = 0

    # ---- argument table --------------------------------------------------------------------------
    def arg_specs(self):
        return list(self.layout["drv_args"])

    def bind(self, arrays: dict, scalars: dict, ncol: int):
        """arrays: noahmpdrv_run array argument -> cupy array (float64, or float32 for 'f32'; int32; bool;
        Fortran layout, contiguous);
        scalars: scalar argument -> value.  Optional outputs may be omitted (not written).  ``errflg`` is made
        here.  Packs the pointer table once (one small upload); ``launch`` then only launches."""
        cp = self.cp
        fields, keep = [], {}
        for f in self.layout["drv_args"]:
            nm = f["name"]
            if f["kind"] in ("array", "scalar_ptr"):
                fields.append((nm, np.uint64))
            else:
                fields.append((nm, {"real_t": self.rt, "double": np.float64, "int": np.int32,
                                    "bool": np.bool_}[f["ctype"]]))
        rec = np.zeros(1, np.dtype(fields, align=True))
        self._errflg = cp.zeros(1, cp.int32)
        for f in self.layout["drv_args"]:
            nm = f["name"]
            if f["kind"] == "array":
                a = arrays.get(nm)
                if a is None:
                    if not f.get("optional"):
                        raise KeyError(f"noahmpdrv_run array {nm} not given")
                    continue
                want = {"real_t": self.rt, "double": np.float64, "int": np.int32, "bool": np.bool_}[f["ctype"]]
                if a.dtype != want or not a.flags.c_contiguous:
                    raise TypeError(f"{nm}: need contiguous {np.dtype(want).name}, got {a.dtype}")
                rec[nm] = a.data.ptr
                keep[nm] = a
            elif f["kind"] == "scalar_ptr":
                rec[nm] = self._errflg.data.ptr
            else:
                if nm == "im":
                    rec[nm] = ncol
                elif nm == "lsnowl":
                    rec[nm] = scalars.get(nm, LSNOWL)
                elif nm == "km":
                    rec[nm] = scalars.get(nm, NSOIL)
                else:
                    rec[nm] = scalars[nm]
        self._keep = keep
        self._args = cp.asarray(rec.view(np.uint8))
        self._ncol = ncol

    def launch(self, stream=None, threads: int = 128):
        if self._args is None:
            raise RuntimeError("bind() first")
        blocks = (self._ncol + threads - 1) // threads
        if stream is None:
            self.kernel((blocks,), (threads,), (self.d_tables, self.d_fpvs, self._args))
        else:
            with stream:
                self.kernel((blocks,), (threads,), (self.d_tables, self.d_fpvs, self._args))
