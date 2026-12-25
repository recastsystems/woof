"""The buoyancy of the cloud in MYNN's plumes, in the generations before WRF 4.8.0 (woof.correct_mode MY10).

THE BREAKAGE THIS PREVENTS (3.0.20).  A plume carries liquid-water potential temperature, so the warmth of its cloud is
``theta = thl + Lv/(cp exner) qc``.  WRF 4.6.1 (module_bl_mynn.F condensation_edmf), NOAA's WRF 3.9 fork (gsd_41) and WRF 4.7.1
(there the downdraft too) add only ``Lv/cp qc`` where they work out how buoyant the plume is; where the same scheme hands the
plume's cloud on, the exner is there.  A plume with 1 g/kg of cloud was 0.12 K too heavy at 850 hPa and 0.27 K at 700 hPa.
NCAR/MYNN-EDMF has the exner since 20 May 2025 (97a1392) and WRF since 4.8.0.

The exchange is made in the text before it is compiled.  Strict numerics (GPUWM_WRF_EXACT=1) compiles WRF's words;
WOOF_MYNN_W30=1 has a condensation of its own, which holds the exner, and none of these statements."""
from __future__ import annotations

#: text -> (WRF's words, the repair's words); each stands exactly once in its text.
REPAIRS = {
    "mynn_pbl": (("        MYNN_ADD(thl, MYNN_MUL(xlvcp, qc)),\n",
                  "        MYNN_ADD(thl, MYNN_MUL(MYNN_DIV(xlvcp, exn), qc)),  // the cloud's theta, MY10\n"),),
    "mynn471": (("*thv = (*thl + xlvcp * *qc) * (", "*thv = (*thl + xlvcp / exn * *qc) * ("),
                ("*thv = (*thl + xlvcp * *qc + xlscp * *qi) * (", "*thv = (*thl + xlvcp / exn * *qc + xlscp / exn * *qi) * (")),
}


def repaired(name: str, text: str) -> str:
    """``text`` of ``name`` with its repairs, or as it is in a strict process; a text whose words moved is refused, not run
    half repaired."""
    from woof.numerics import is_strict
    if is_strict():
        return text
    for old, new in REPAIRS[name]:
        if text.count(old) != 1:
            raise RuntimeError(f"MYNN plume heat (MY10): {text.count(old)} of {old.strip()!r} in the text of {name}, 1 expected")
        text = text.replace(old, new)
    return text


__all__ = ["REPAIRS", "repaired"]
