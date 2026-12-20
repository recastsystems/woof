"""gfs_v17 rows for the generated ``earth2-*`` sources (an Earth2Studio model's forecast started from ERA5).

The init these sources make (``woof.hex.init_sources.generate`` then ``decode_generated``) is one WPS intermediate
whose atmosphere is the model's forecast at the valid time and whose surface and soil are ERA5's own analysis at the
inference cycle (the row's ``generation.global_donor``: the keyless ARCO store, ``physical_analysis_surface_data``,
"source_cycle_analysis_broadcast"): skin temperature, land-sea mask, sea ice, sea-surface temperature, snow water,
terrain, 2 m humidity and the four HTESSEL soil layers (0-7, 7-28, 28-100, 100-289 cm), under the same WPS names as an
``era5`` init. The model's own 2 m temperature (``t2m`` -> TT) is the only surface field it adds.

So the start is the ERA5 row's (:mod:`woof.hex.gfs_v17_rows.era5`), every rule and substitute included, on the
generated init's file, with one difference: the fields ERA5's decode does not carry (ozone, snow density, skin
reservoir, soil texture) are read from the ARCO store at the hour the surface came from, the inference cycle
(``generation.hex_binding.inference_cycle`` of the init's receipt), not at the valid time, so the snow depth is the
snow water over the density of the same hour. Ozone is ERA5's at that hour too (the model makes none).

THE BREAKAGE THIS PREVENTS: through 0.7.12 every earth2-* source stopped a gfs_v17 run with "the gfs_v17 start has no
row for source earth2-...", so an AI-model start could not run GFS v17 physics at all. Named with
``--physics-suite gfs_v17`` it now runs (experimental); a plain run keeps the mesh's earlier default suite
(``woof.hex.global_door.global_default_suite``).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from woof.hex.gfs_v17_builder import Row
from woof.hex.gfs_v17_rows import era5

ROWS_FILE = Path(__file__).resolve().parents[1] / "earth2_init_rows.json"


def surface_hour(receipt: dict) -> datetime:
    """The hour the generated init's surface and soil are ERA5's analysis of: the inference cycle."""
    binding = ((receipt or {}).get("generation") or {}).get("hex_binding") or {}
    cycle = binding.get("inference_cycle")
    if not cycle:
        raise ValueError("gfs_v17 start from a generated earth2 source: the init's receipt names no inference cycle "
                         "(generation.hex_binding.inference_cycle), so the hour of its ERA5 surface is unknown")
    when = datetime.fromisoformat(str(cycle))
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def provide(ctx, *, fetch_extras=era5.fetch_arco_extras, soil_type=era5.arco_soil_type, remap=None, donor=None):
    hour = surface_hour(ctx.receipt)
    sf = era5.provide(ctx, fetch_extras=lambda _valid, names, out: fetch_extras(hour, names, out),
                      soil_type=lambda _valid: soil_type(hour), remap=remap, donor=donor)
    sf.notes = [note.replace("same hour", f"the surface's hour, {hour:%Y-%m-%d %HZ}") for note in sf.notes]
    sf.notes.insert(0, f"atmosphere: {ctx.source}'s forecast; surface and soil: ERA5's analysis of "
                       f"{hour:%Y-%m-%d %HZ}, the inference cycle (the generated init's own file)")
    return sf


def _generated_ids() -> tuple[str, ...]:
    """The generated sources whose init carries ERA5's surface from the ARCO store: the rows this file serves."""
    rows = json.loads(ROWS_FILE.read_text(encoding="utf-8"))["sources"]
    return tuple(row["id"] for row in rows
                 if (row.get("generation") or {}).get("ic_source") == "era5"
                 and ((row.get("generation") or {}).get("global_donor") or {}).get("provider") == "arco")


_ABOUT = ("{sid}: the model's atmosphere; surface and soil from the init's own file (ERA5's analysis at the inference "
          "cycle), ozone, snow density, canopy water and soil texture from the same ERA5 hour")

ROWS = {sid: Row(provide=provide, substitutes=dict(era5._SUBSTITUTES), soil_below="refuse", moisture_scaling="knots",
                 about=_ABOUT.format(sid=sid))
        for sid in _generated_ids()}
