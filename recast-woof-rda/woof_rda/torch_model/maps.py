"""Maps of a torch-4dvar run: background, analysis and increment at the window start of 500 hPa geopotential height,
850 hPa temperature and 2 m temperature, drawn through recast-woof's map path (``woof.render``'s figure and colour-bar
helpers; WOOF's Rust renderer, ``rw_wrfbatch``, reads WRF history files, not latitude-longitude fields). Coastlines
are the 0.5 contour of the model's land-sea mask when the run has one."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

G = 9.80665
FIELDS = {  # name: (title, unit, colour map, smallest increment colour range)
    "z500": ("500 hPa geopotential height", "m", "viridis", 10.0),
    "t850": ("850 hPa temperature", "deg C", "RdYlBu_r", 0.5),
    "t2m": ("2 m temperature", "deg C", "RdYlBu_r", 0.5),
}


def _read(path: Path) -> Dict[str, np.ndarray]:
    import netCDF4 as nc

    with nc.Dataset(str(path)) as ds:
        ds.set_auto_mask(False)
        lev = [float(x) for x in np.asarray(ds["level"][:])]
        out = {"lat": np.asarray(ds["lat"][:]), "lon": np.asarray(ds["lon"][:])}
        if "geopotential" in ds.variables and 500.0 in lev:
            out["z500"] = np.asarray(ds["geopotential"][lev.index(500.0)]) / G
        if "temperature" in ds.variables and 850.0 in lev:
            out["t850"] = np.asarray(ds["temperature"][lev.index(850.0)]) - 273.15
        if "2m_temperature" in ds.variables:
            out["t2m"] = np.asarray(ds["2m_temperature"][:]) - 273.15
        return out


def _obs_citations(inputs: Dict[str, Any]) -> List[str]:
    """The observation citations of a receipt; receipts written before ds337.0's was carried get it from the run's
    own observation folder (a prepBUFR source in its manifest)."""
    from .cli import DS337_CITATION, _obs_citations as from_manifest

    cites = list(inputs.get("obs_citations", []))
    if DS337_CITATION not in cites and inputs.get("obs"):
        cites = sorted(set(cites) | set(from_manifest(Path(inputs["obs"]))))
    return cites


def draw(run_dir: Path, out_dir: Path, *, dpi: int = 110) -> List[str]:
    import netCDF4 as nc
    from woof import render

    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
    model = rec.get("model", {})
    label = f"{str(model.get('name', 'model')).split('/')[-1]}" + (f" ({model['revision']})" if model.get("revision") else "")
    credit = model.get("credit") or ""
    inputs = rec.get("inputs", {})
    sources = [x for x in ([("start: " + inputs["frames_citation"]) if inputs.get("frames_citation") else ""]
                           + ["observations: " + c for c in _obs_citations(inputs)]) if x]
    valid = rec["window"]["start"]
    bg, an = _read(run_dir / "background.nc"), _read(run_dir / "analysis.nc")
    lat, lon = bg["lat"], bg["lon"]
    lsm: Optional[np.ndarray] = None
    if (run_dir / "static.nc").is_file():
        with nc.Dataset(str(run_dir / "static.nc")) as ds:
            if "land_sea_mask" in ds.variables:
                ds.set_auto_mask(False)
                lsm = np.asarray(ds["land_sea_mask"][:])
    LON, LAT = np.meshgrid(lon, lat)
    plt = render._pyplot()
    made = []
    for key, (title, unit, cmap, inc_floor) in FIELDS.items():
        if key not in bg:
            continue
        for kind, field in (("background", bg[key]), ("analysis", an[key]), ("increment", an[key] - bg[key])):
            fig, ax = render._figure(plt, LAT, LON)
            stats = ""
            if kind == "increment":
                lim = max(float(np.nanpercentile(np.abs(field), 99.9)), inc_floor)
                m = ax.pcolormesh(lon, lat, field, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
                stats = (f"; increment rms {float(np.sqrt(np.nanmean(field ** 2))):.3g} {unit}, "
                         f"largest {float(np.nanmax(np.abs(field))):.3g} {unit}")
            else:
                lo, hi = np.nanpercentile(np.concatenate([bg[key].ravel(), an[key].ravel()]), [0.5, 99.5])
                m = ax.pcolormesh(lon, lat, field, cmap=cmap, vmin=lo, vmax=hi, shading="nearest")
                if key == "z500":
                    ax.contour(lon, lat, field, levels=np.arange(4680, 6060, 60), colors="k", linewidths=0.4)
            if lsm is not None:
                ax.contour(lon, lat, lsm, levels=[0.5], colors="#333333", linewidths=0.5)
            ax.set_xlim(float(lon[0]), float(lon[-1]))
            ax.set_ylim(float(lat[0]), float(lat[-1]))
            png = out_dir / f"{key}_{kind}.png"
            render._finish(fig, ax, m, title=f"{title}, {kind} ({unit})", cbar_label=unit, out_png=png, dpi=dpi)
            # Footer: what the map is, the model's credit line and every source's citation, wrapped in full; the
            # figure grows by the footer's height so the map keeps its size.
            lines = [f"{label} 4D-Var (WOOF-RDA torch-4dvar), valid {valid}{stats}"]
            for text in [credit, *sources]:
                lines += textwrap.wrap(text, 170) if text else []
            w, h = fig.get_size_inches()
            top, extra = fig.subplotpars.top, 0.095 * len(lines) + 0.08
            fig.set_size_inches(w, h + extra)
            fig.subplots_adjust(bottom=(0.12 * h + extra) / (h + extra), top=1.0 - (1.0 - top) * h / (h + extra))
            fig.text(0.01, 0.006, "\n".join(lines), fontsize=5.5, color="#444444", va="bottom", linespacing=1.25)
            fig.savefig(png, dpi=dpi)
            plt.close(fig)
            made.append(str(png))
    return made
