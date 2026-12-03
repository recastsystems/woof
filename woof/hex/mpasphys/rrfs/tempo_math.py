# SPDX-License-Identifier: Apache-2.0
"""Opt-in mixed-precision TEMPO math selection across woof and hexcore.

==================  ===================================  ==========================================
value               door (``--physics KEY=VALUE``)       env var
==================  ===================================  ==========================================
default (OFF)       unset / ``config_tempo_math=default`` unset, or ``WOOF_TEMPO_MIXED_PRECISION=0``
mixed               ``config_tempo_math=mixed``           ``WOOF_TEMPO_MIXED_PRECISION=1``
exact               ``config_tempo_math=exact``           ``WOOF_TEMPO_FAST_FLOAT=0`` (FP64 ref)
==================  ===================================  ==========================================

OFF by default: strict 0 B unchanged when unset or ``0``.
"""
from __future__ import annotations

import os
import re
from typing import Any, Mapping

KEY = "config_tempo_math"
KEYS = (KEY,)
WORD = "WOOF_TEMPO_MIXED_PRECISION"
VALUES = ("default", "mixed", "exact")

SELECTED = "default"
_EXPLICIT_DEFAULT = False


#: THE BREAKAGE THIS REFUSAL PREVENTS: with the guardrails below, hex's 3 km hrrrv5 forecast (51,671 cells, HRRR
#: 2023-03-31 18Z, 1 h, RTX 5090, 27 Nov 2026) wrote NaN in 18 to 21 % of refl10cm from the first diagnostic frame on
#: (549,466 of 3,048,589 values at 18:15Z; 637,628 at 19:00Z), most of them where the default column has echo, so
#: the renderer refused the run's maps.  The prognostic fields stayed finite.  Lift it when the reflectivity
#: guardrail writes finite values on that case.
MIXED_REFUSAL = (f"{KEY}=mixed is refused on hex's own TEMPO column: its binary64 reflectivity wrote NaN in 18 to "
                 "21 % of refl10cm on a 3 km hrrrv5 forecast; the tempo_edmf suite's TEMPO is the engine's, "
                 "--physics tempo_precision=mixed")


class TempoMathRefusal(ValueError):
    """A TEMPO arithmetic selection the run cannot honour, refused by name before any step."""


def selection(explicit: Mapping[str, Any] | None = None, environ: Mapping[str, str] | None = None) -> str:
    """``default``, ``mixed``, or ``exact`` from ``--physics config_tempo_math=...`` and env var."""
    environ = os.environ if environ is None else environ
    explicit = {k.strip().casefold(): v for k, v in dict(explicit or {}).items()}
    if KEY in explicit:
        value = str(explicit[KEY]).strip().strip('"\'').casefold()
        if value not in VALUES:
            raise TempoMathRefusal(f"{KEY}={explicit[KEY]!r}: not one of {list(VALUES)}")
        return value
    return "mixed" if environ.get(WORD, "0").strip() == "1" else "default"


def configure(config, explicit: Mapping[str, Any] | None = None):
    """Install the run's selection; refuse ``mixed`` named under strict numerics."""
    global SELECTED, _EXPLICIT_DEFAULT
    from woof.hex import numerics as _numerics

    explicit_keys = {k.strip().casefold() for k in (explicit or {})}
    value = selection(explicit)
    _EXPLICIT_DEFAULT = (KEY in explicit_keys and value == "default")
    if value == "mixed" and _numerics.mode() != "fast":
        if KEY in explicit_keys:
            raise TempoMathRefusal(
                f"{KEY}=mixed is a fast-numerics option; strict numerics runs the exact TEMPO column it proves"
            )
        value = "default"
    if value == "mixed":
        if KEY in explicit_keys:
            raise TempoMathRefusal(MIXED_REFUSAL)
        # The word alone: hex's own TEMPO keeps its default column (MIXED_REFUSAL); the engine's
        # tempo_edmf TEMPO still reads the word (woof tempo_precision).
        value = "default"
    SELECTED = value
    if value == "mixed":
        os.environ[WORD] = "1"
    elif value == "exact":
        os.environ[WORD] = "0"
        os.environ["WOOF_TEMPO_FAST_FLOAT"] = "0"
    elif _EXPLICIT_DEFAULT:
        os.environ[WORD] = "0"
    return config


def mixed_selected() -> bool:
    """True only when opt-in mixed-precision TEMPO is explicitly enabled in fast mode."""
    from woof.hex import numerics as _numerics

    if _numerics.mode() != "fast":
        return False
    # Refused on this column (MIXED_REFUSAL): configure never installs "mixed", and the word does not reach it.
    return SELECTED == "mixed"


def exact_selected() -> bool:
    """True when ``--physics config_tempo_math=exact`` forces FP64 TEMPO."""
    return SELECTED == "exact"


# ---------------------------------------------------------------------------
# Guardrail promotion for hexcore's all-float TEMPO column (tempo_v303 / tempo_v325).
# Keeps bulk TempoWork / TempoTend / TPV slabs, TempoBlob (__ldg), and constant-bank
# TempoScalarsF in float32 while promoting numerically sensitive physics blocks
# (saturation vapor pressure, cloud condensation Newton, snow moments, Koop cubic,
# Berry-Reinhardt dc_b, gamma slope/table indices, conservation sums, sedimentation
# flux/precip accumulation, reflectivity 6th/7th moments) to double (mp_acc) using
# CUDA hardware double math.
# ---------------------------------------------------------------------------

_MIXED_PRELUDE = r"""// Opt-in mixed-precision TEMPO guardrails (woof.hex.mpasphys.rrfs.tempo_math, -DGPUWM_TEMPO_MIXED_PRECISION=1)
using mp_real = float;
using mp_acc = double;
TEMPO_HD double tempo_exp(double x) { return exp(x); }
TEMPO_HD double tempo_log(double x) { return log(x); }
TEMPO_HD double tempo_log10(double x) { return log10(x); }
TEMPO_HD double tempo_pow(double x, double y) { return pow(x, y); }
TEMPO_HD double tempo_gamma(double x) { return tgamma(x); }
TEMPO_HD double tmax(double a, double b) { return a > b ? a : b; }
TEMPO_HD double tmin(double a, double b) { return a < b ? a : b; }
TEMPO_HD double tsign(double a, double b) { return copysign(fabs(a), b); }
TEMPO_HD int tnint(double x) { double t = trunc(x); double f = x - t; if (f >= 0.5) t += 1.0; else if (f <= -0.5) t -= 1.0; return (int)t; }
TEMPO_HD double tpowi(double x, int m) {
  unsigned int n = m < 0 ? (unsigned int)(-m) : (unsigned int)m;
  double y = (n % 2) ? x : 1.0;
  while (n >>= 1) { x = x * x; if (n % 2) y = y * x; }
  return m < 0 ? 1.0 / y : y;
}
"""

_RRFS_GUARDRAILS = frozenset((
    "calc_rslf",
    "calc_rsif",
    "calc_gamma_series",
    "calc_gamma_cf",
    "calc_gamma_p",
    "snow_moments",
    "koop_nucleation",
    "cloud_condensation",
    "reflectivity_10cm",
))

_RRFS_FUNC = re.compile(r"^(?:TEMPO_HDN\s+inline|TEMPO_HD)\s+[\w:*&<>\s]+?\b(\w+)\s*\(", re.M)
_FLOAT_LIT = re.compile(r"(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)f(?![\w.])")
_FLOAT_KW = re.compile(r"\bfloat\b")
_PS_REF = re.compile(r"\bPS\((\w+)\)")


def _matching(text: str, start: int, op: str, cl: str) -> int:
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == op:
            depth += 1
        elif ch == cl:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("tempo_math: unbalanced delimiters")


def apply_mixed_guardrails(source: str) -> str:
    """Promote numerically sensitive functions in hexcore's all-float TEMPO source to mp_acc (double).

    Keeps all bulk 3D arrays, TempoWork/TempoTend/TPV views, TempoBlob (__ldg), and
    constant-bank scalars in float32 while executing sensitive physics guardrails in double.
    """
    anchor = "TEMPO_HD float tempo_gamma(float x) {return tgammaf(x);}\n"
    if source.count(anchor) != 1:
        raise ValueError(f"tempo_math: expected one tempo_gamma anchor, found {source.count(anchor)}")
    source = source.replace(anchor, anchor + _MIXED_PRELUDE, 1)

    # Promote TempoPowBaseF in snow_moments etc. to double-precision pow inside guardrails only:
    # guardrails call tempo_pow_base_d / tempo_pow_with_d (hardware double log/exp).
    pow_d = (
        "struct TempoPowBaseD { double x; };\n"
        "TEMPO_HD TempoPowBaseD tempo_pow_base_d(double x) { TempoPowBaseD b; b.x = x; return b; }\n"
        "TEMPO_HD double tempo_pow_with_d(const TempoPowBaseD& b, double y) { return pow(b.x, y); }\n"
    )
    source = source.replace(anchor + _MIXED_PRELUDE, anchor + _MIXED_PRELUDE + pow_d, 1)

    pieces: list[str] = []
    pos = 0
    for m in _RRFS_FUNC.finditer(source):
        start = m.start()
        if start < pos:
            continue
        fname = m.group(1)
        if fname not in _RRFS_GUARDRAILS:
            continue
        lp = m.end() - 1
        rp = _matching(source, lp, "(", ")")
        after = source[rp + 1:rp + 40].lstrip()
        if not after.startswith("{"):
            continue
        lb = source.index("{", rp)
        rb = _matching(source, lb, "{", "}")
        pieces.append(source[pos:start])
        sig = source[start:lb]
        body = source[lb:rb + 1]
        # Keep pointer / TPV parameters in float; promote scalar local vars & literals in body to mp_acc (double).
        # Also promote return type / scalar value params for pure scalar functions (calc_rslf/rsif, koop, calc_gamma_*).
        if fname in ("calc_rslf", "calc_rsif", "calc_gamma_series", "calc_gamma_cf",
                     "calc_gamma_p", "koop_nucleation", "tempo_decade"):
            sig = _FLOAT_KW.sub("mp_acc", sig)
        # Promote body locals & literals to double, keeping pointer casts untouched.
        body = re.sub(r"\bTempoPowBaseF\b", "TempoPowBaseD", body)
        body = re.sub(r"\btempo_pow_base_f\(", "tempo_pow_base_d(", body)
        body = re.sub(r"\btempo_pow_with_f\(", "tempo_pow_with_d(", body)
        # Only replace `float` declarations (not `float*` or `TPV<float>`)
        body = re.sub(r"\bfloat\b(?!\s*\*|\s*>)", "mp_acc", body)
        body = _FLOAT_LIT.sub(r"\1", body)
        body = _PS_REF.sub(r"((mp_acc)PS(\1))", body)
        pieces.append(sig)
        pieces.append(body)
        pos = rb + 1
    pieces.append(source[pos:])
    out = "".join(pieces)

    # Also promote register flux sedimentation accumulator (tempo_fsed) precip & flux balance to double!
    old_fsed_acc = "float pacc = 0.0f;"
    new_fsed_acc = "mp_acc pacc = 0.0;"
    if old_fsed_acc in out:
        out = out.replace(old_fsed_acc, new_fsed_acc, 1)
    old_fsed_store = "if (precip && TEMPO_LANE == 0) *precip = *precip + pacc;"
    new_fsed_store = "if (precip && TEMPO_LANE == 0) *precip = (float)((mp_acc)(*precip) + pacc);"
    if old_fsed_store in out:
        out = out.replace(old_fsed_store, new_fsed_store, 1)
    return out
