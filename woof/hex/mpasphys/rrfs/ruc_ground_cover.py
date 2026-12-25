"""Plants insulate the soil from RUC's skin, as they do in woof (``GPUWM_RUC_GROUND_COVER``).

The pinned RUC joins the skin to the soil 1 cm down with the bare soil's conductivity, whatever grows on it: 30 to 100 W/m2/K.
On a calm clear night heat from the soil then holds the skin up, and the 2 m temperature stays warm. ECMWF's land surface
gives the skin over low vegetation a conductance of 10 W/m2/K to the soil and that vegetation a cover of 85 % (short grass in
tables 8.1 and 8.2 of the IFS documentation, Part IV, CY43R1; Viterbo and Beljaars 1995); Noah thins the same path with its
green cover. Here 85 % of grassland, crops and forest has that conductance in series with the soil's, 50 % of shrubs and tundra
(the same tables), and none of towns, deserts and other bare ground, water and ice; a cell of several classes takes their mean by
area, as RUC's emissivity and roughness do. The snow-covered part of a cell keeps the pinned path.

It stands in the first layer's diffusivity, so the skin, the soil and the ground heat flux see one number, with both forms of
``ruc_heat``. On by default in every suite that runs this RUC; ``WOOF_HEX_RUC_GROUND_COVER=0`` leaves it out, and strict
numerics and ``--noaa-settings`` do.
"""
from __future__ import annotations

import os
import re

FORMS = ("ruclsm", "plants")
FORM_ENV = "WOOF_HEX_RUC_GROUND_COVER"
_WORDS = {"0": "ruclsm", "1": "plants"}

#: What a class lacks of the 85 % that plants cover, by the numbers of the land use tables: MODIS (21 classes, water 17) with
#: shrubs 6 and 7, town 13, ice 15, bare 16, tundra 18 to 20; USGS (24 classes, water 16) with town 1, shrubs 8 and 9,
#: bare 19, tundra 20 to 23, ice 24.
#: THE BREAKAGE THIS PREVENTS: with 85 % on every cell that has some green, shrubs were 0.5 C colder than without plants and towns
#: and deserts, too cold already, 0.6 to 0.7 C (clear night of 21 May 2024, 1,931 airports).
_BARER = {"modis": {6: .35, 7: .35, 13: .85, 15: .85, 16: .85, 18: .35, 19: .35, 20: .85},
          "usgs": {1: .85, 8: .35, 9: .35, 19: .85, 20: .35, 21: .35, 22: .35, 23: .85, 24: .85}}


def _row(name: str, classes: int) -> str:
    return "{" + ", ".join(f"{_BARER[name].get(k, 0):g}f" if _BARER[name].get(k) else "0.f" for k in range(1, classes + 1)) + "}"


_MEMBER = " float plant_cover=0.f;    // the part of the cell whose soil lies under plants\n"
#: Behind land_soilvegin, which takes RUC's own means over the classes of a cell.
_CLASSES = f"""
    {{   // the plants, live or dead, that cover the ground of each land class
        const float modis[21] = {_row("modis", 21)};
        const float usgs[24] = {_row("usgs", 24)};
        float land = 0.f, barer = 0.f;
        for (k = 1; k <= nlcat; k += 1) {{
            if ((k == iswater) || ((iswater == 17) && (k == 21))) {{ continue; }}      // sea and lakes
            land = land + lufrac(k);
            barer = barer + lufrac(k) * (iswater == 16 ? (k <= 24 ? usgs[k - 1] : 0.f) : (k <= 21 ? modis[k - 1] : 0.f));
        }}
        arena.plant_cover = ruc_max<float>(0.f, .85f - barer / ruc_max<float>(land, 1.e-6f));
    }}"""
_COVERED = """
    {   // heat between the skin and the soil passes through the plants that cover the ground
        const float plants = 10.f, cover = vegfrac > .02f ? arena.plant_cover : 0.f;
        const float ground = thdif(1) * cap(1) / (zsmain(2) - zsmain(1));
        thdif(1) = thdif(1) * ((1.f - cover) + cover * plants / (plants + ground));
    }"""


def form(named=None, numerics="fast") -> str:
    """The form: the caller's word, then the environment's (``0`` or ``1``), then ``plants`` (the pinned source's in strict
    numerics)."""
    word = named or os.environ.get(FORM_ENV, "").strip()
    if not word:
        return "ruclsm" if numerics == "strict" else "plants"
    word = _WORDS.get(word, word)
    if word not in FORMS:
        raise ValueError(f"{FORM_ENV} {word!r} is not 0 or 1")
    return word


def apply(source: str) -> str:
    """``source`` with the plants between the skin and the soil of ``land_soil``, the step of ground without snow on it."""
    for pattern, text in ((r"^ int \*snowtemp_calls=nullptr;\n", _MEMBER), (r"^    land_soilvegin\([^\n]*\); // L864$", _CLASSES),
                          (r"^    land_soilprop\([^\n]*\); // L2379$", _COVERED)):
        source, count = re.subn(pattern, lambda found: found[0] + text, source, flags=re.M)
        if count != 1:
            raise ValueError(f"RUC ground cover source changed: {pattern} found {count} times")
    return source
