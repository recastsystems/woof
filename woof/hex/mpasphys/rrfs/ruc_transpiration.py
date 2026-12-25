"""RUC's transpiration by the leaf area of the vegetation, by name, as an edit to the pinned RUC source.

The pinned RUC (NOAA-GSL/RUCLSM 8c9f1a8, and WRF 4.6.1's) lets a closed, well-watered canopy transpire at 0.8 of the
potential rate only where the leaf area passes 4. Below that it uses the land class's plant coefficient whatever the leaf
area: 0.40 for crops and grass, 0.55 for forest. Iowa's maize and soybeans in late July have a leaf area of 2.3, so they
transpire at half the rate of a closed canopy, and the air over them ends the day several degrees too dry and too warm.

The scheme's authors left the other form in the source as a comment (module_ruc_land.F90:5309-5310, "could lead to lh
increase and higher 2-m q during the day"): the coefficient times the leaf area, never below the coefficient and never above
0.8. It leaves sparse and dormant vegetation (leaf area 1 or less) as it was, and the soil's water still limits every plant.

``leaf`` is the default of every suite that runs this RUC. ``WOOF_HEX_RUC_TRANSPIRATION=ruclsm`` brings the pinned form
back; strict numerics, which matches the pinned Fortran, runs it unless the setting names another.

``crop`` (named only) scales the coefficient of RUC's crop and natural classes alone (croplands and grasslands on MODIS
land use) and leaves forest, shrubs and the crop and natural mosaic as they were.

``fao56`` (experimental, named only) is ``leaf`` with FAO-56's water stress: a plant transpires at its full rate until
half of the root zone's plant-available water is gone, then less in proportion (FAO Irrigation and Drainage Paper 56,
table 22: depletion fraction 0.5 to 0.6, maize 0.55, soybeans 0.50). RUC's own stress falls in proportion from field
capacity down. Over Iowa on 28 July 2026, from ECMWF, GFS and HRRR starts, ``leaf`` left the afternoon dew point 2 to
3 C too low; ``fao56`` closes most of that and is worse on French, Arkansas and Spanish summer days
(docs/physics-suites.md).
"""
from __future__ import annotations

import os

FORMS = ("ruclsm", "leaf", "crop", "fao56")
FORM_ENV = "WOOF_HEX_RUC_TRANSPIRATION"

_PINNED = "pctot = pc; // L5307"
_LEAF = ("pctot = ruc_min<float>(0.8f, ruc_max<float>(pc, __fmul_rn(pc, lai))); "
         "// L5307, by leaf area: the authors' own alternative, L5310")
_MOSAIC = "pc = __fadd_rn(pc, __fmul_rn(tb.pctbl(k), lufrac(k))); // L5765"
_CROPS = ("pc = __fadd_rn(pc, __fmul_rn((((k == tb.crop) || (k == tb.natural)) ? ruc_min<float>(0.8f, ruc_max<float>("
          "tb.pctbl(k), __fmul_rn(tb.pctbl(k), lai))) : tb.pctbl(k)), lufrac(k))); // L5765, crop: by leaf area")
DEPLETION = 0.5                         # the share of the plant-available water a plant uses at its full rate (fao56)
_WATER = tuple((f"tranf({level}) = __fmul_rn(__fdiv_rn(__fsub_rn(totliq, wilt), __fsub_rn(ref, wilt)), did); // L{line}",
                f"tranf({level}) = __fmul_rn(ruc_min<float>(1.f, __fdiv_rn(__fsub_rn(totliq, wilt), __fmul_rn("
                f"{1 - DEPLETION}f, __fsub_rn(ref, wilt)))), did); // L{line}, fao56: full rate down to half the water")
               for level, line in (("1", 5273), ("k", 5296)))


def form(named=None, numerics="fast") -> str:
    """The form: the caller's word, then the environment's, then ``leaf`` (the pinned source's in strict numerics)."""
    word = named or os.environ.get(FORM_ENV) or ("ruclsm" if numerics == "strict" else "leaf")
    if word not in FORMS:
        raise ValueError(f"{FORM_ENV} {word!r} is not one of {', '.join(FORMS)}")
    return word


def apply(source: str, word: str = "leaf") -> str:
    """The RUC source with the form ``word``: ``leaf`` scales the plant coefficient by the leaf area, ``crop`` that of
    crops and grassland alone, ``fao56`` is ``leaf`` at the full rate down to half the plant-available water, ``ruclsm``
    is the source as it is. Hex runs RUC with the land-use mosaic always, where L5765 sums the classes' coefficients."""
    edits = {"ruclsm": (), "leaf": ((_PINNED, _LEAF),), "crop": ((_MOSAIC, _CROPS),),
             "fao56": ((_PINNED, _LEAF), *_WATER)}[form(word)]
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError(f"RUC transpiration source changed: {before!r} found {source.count(before)} times")
        source = source.replace(before, after)
    return source
