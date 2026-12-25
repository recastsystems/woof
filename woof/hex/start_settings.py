"""What a start was made with, in a forecast's own log: soil step, snow depth, cloud and 2 m record, and who chose each."""
from __future__ import annotations

import json
from pathlib import Path


def _chosen(record, key="chosen_by"):
    who = record.get(key)
    return f" (chosen by {who})" if who else ""


def settings(init) -> list[str]:
    """One line for each setting, from the receipt beside the start."""
    path = Path(init)
    receipt = path.with_name(path.name + ".provenance.json")
    try:
        document = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["its soil, snow depth and cloud settings are not known: no receipt can be read beside it"]
    get = lambda name: document.get(name) if isinstance(document.get(name), dict) else {}
    lines = []
    soil, snow, cloud, two = (get(name) for name in ("source_soil", "snow_depth", "column_cloud", "start_two_metre"))
    species = get("first_guess_hydrometeors")
    if soil:
        moisture = soil.get("moisture") or soil.get("reason") or "not stated"
        step = f"; RUC soil step {soil['ruc_soil_step']}{_chosen(soil)}" if soil.get("ruc_soil_step") else ""
        lines.append(f"soil water from {soil.get('source_soil_model') or 'the source'}'s soils: {moisture}{step}")
    if snow:
        density = snow.get("mean_density_kg_m3")
        what = f"mean density {density:g} kg/m3" if density else snow.get("depth") or snow.get("reason") or "not stated"
        lines.append(f"snow depth {snow.get('choice', 'not stated')}{_chosen(snow)}: {what}")
    if (seen := get("observed_snow")).get("applied"):
        lines.append(f"snow on the ground from the US analysis of {seen.get('analysis_time')}, carried to the start: "
                     f"{seen.get('land_cells_covered', 0):,} land cells")
    frozen = get("frozen_soil")
    if frozen.get("choice") and frozen.get("chosen_by") != "default":
        lines.append(f"frozen soil {frozen['choice']}{_chosen(frozen)}: {frozen.get('cells', 0):,} of "
                     f"{frozen.get('land_cells', 0):,} land cells" if frozen["choice"] == "repaired"
                     else f"frozen soil as the source has it{_chosen(frozen)}")
    if species.get("applied"):
        lines.append(f"the source's cloud and precipitation in the start, level by level{_chosen(species)}: "
                     + ", ".join(species.get("first_guess_records") or ["records not stated"]))
    elif cloud:
        mean = (cloud.get("mean_column_cloud_g_m2") or {}).get("start")
        lines.append(f"the source's cloud {'in the start' + (f', {mean:g} g/m2 on average' if mean is not None else '')}"
                     if cloud.get("applied") else f"the source's cloud not in the start: {cloud.get('reason', 'not stated')}")
    if two:
        lines.append("2 m temperature for hour 0 kept" if two.get("kept")
                     else f"no 2 m temperature for hour 0: {two.get('reason', 'not stated')}")
    return lines or ["its receipt names no soil, snow depth or cloud setting"]


#: What the land of a mesh was made from, by the geography set the static's receipt names, and how NCAR's own static
#: files differ. THE BREAKAGE IT PREVENTS (0.7.13 and earlier): a mesh made here starts its deep soil about 2 C warmer
#: over land than NCAR's file (mean +1.9 K, 95 % of land cells -0.6 to +4.8 K, docs/rrfs-init.md) and takes its soil
#: types from another map, and only the hrrrv5 page said so.
LAND_SETS = {
    "soil types": {
        "texture_top": "SoilGrids (NCAR's static files use STATSGO and FAO, so soil types differ from them)",
        "soiltype_top_30s": "STATSGO and FAO, as NCAR's static files",
        "bnu_soiltype_top": "the BNU map, as NOAA's hrrrv5 static",
    },
    "deep soil temperature": {
        "soiltemp_era5_1deg": "ERA5's 1990-2019 mean (about 2 C warmer over land than NCAR's static files, which use "
                              "ISLSCP-I)",
        "soiltemp_1deg": "ISLSCP-I, as NCAR's static files",
    },
}


def land_settings(static_receipt) -> list[str]:
    """One line for the soil map and one for the deep soil temperature of a mesh made here, from its static's receipt;
    [] where no receipt names them (a published static)."""
    try:
        document = json.loads(Path(static_receipt).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return []
    rows = document.get("datasets")
    names = {Path(str(row.get("path", ""))).name for row in rows if isinstance(row, dict)} if isinstance(rows, list) else set()
    return [f"{what} from {words[name]}" for what, words in LAND_SETS.items() for name in words if name in names]


def print_settings(init, mesh=None) -> None:
    from . import mesh_rows
    for line in settings(init) + land_settings(mesh_rows.static_receipt_of(mesh)):
        print(f"START SETTING {line}", flush=True)
