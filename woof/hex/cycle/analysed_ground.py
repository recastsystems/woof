"""The ground of an analysis in a restarted forecast: its skin, soil and snow in the land state the checkpoint carries.

MPAS's cycling start reads its land from the analysis file with everything else (Registry.xml, stream ``da_state``:
skintemp, tslb, smois, sh2o, canwat, snow, snowh, snowc).  Here the restart took the air alone.  THE BREAKAGE THIS FIXES
(science check, 23 Dec 2026): an analysis may correct the skin and the top three soil layers with it; the
restarted forecast went on with its own ground and its receipt did not say so.  A change of 2 K in the file moved the 2 m
temperature by 0.22 K after 15 minutes when it was laid in, and by nothing as shipped.

Words are laid in where they differ from the forecast's own, so an analysis that leaves the ground alone leaves every
word of it.  Four soil layers take the change of soil temperature that a file on nine levels brings.  What a file does not
hold, or holds on other soil layers, goes on from the forecast, and the receipt names it.
"""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np

from .land_state import LAND_BY_NAME, LAND_FIELDS

#: The land memory every warm start must hold (land_state's table).
GROUND_FIELDS = tuple(field.name for field in LAND_FIELDS if field.required)
RULE = "skin, soil and snow from the analysis where they differ from the forecast's own"
#: Noah's four soil layers (m).  A background on RUC's nine levels holds them drawn between their centres
#: (jedi_contract.interim_soil_levels).
NOAH_LAYERS_M = ((0.0, 0.1), (0.1, 0.4), (0.4, 1.0), (1.0, 2.0))


def _layer_means(levels, layers):
    """[layers, levels]: the mean over each layer of a profile that is linear between ``levels``."""
    levels = np.asarray(levels, dtype=np.float64)
    rows = []
    for top, bottom in layers:
        at = np.array([top, *(z for z in levels if top < z < bottom), bottom])
        hats = np.stack([np.interp(at, levels, unit) for unit in np.eye(levels.size)])
        rows.append(((hats[:, 1:] + hats[:, :-1]) * np.diff(at)).sum(axis=1) / 2.0 / (bottom - top))
    return np.stack(rows)


def _four_layers(words, own):
    """``own`` (four layers) with the mean change of each layer that ``words`` (nine levels) brings.

    Compared on the nine levels as the background wrote them, so a column the analysis left alone keeps its words."""
    from .. import jedi_contract as contract
    change = words.astype(np.float64) - contract.interim_soil_levels(own)
    return (own + _layer_means(contract.RUC_NINE_LEVEL_DEPTHS_M, NOAH_LAYERS_M) @ change).astype(own.dtype)


class AnalysedGround:
    """The ground ``analysis`` holds at ``valid_time``; ``lay`` puts it into one carried array."""

    def __init__(self, analysis, valid_time):
        from .. import jedi_contract as contract
        path = Path(analysis)
        dataset = contract._rust_open(path)
        held = tuple(name for name in GROUND_FIELDS if name in dataset.variables)
        self.values = contract.read_contract_fields(
            path, held, time_index=contract.record_at(path, valid_time)) if held else {}
        for name, words in self.values.items():
            if not np.isfinite(words).all():
                raise contract.ContractRefusal(f"analysis field {name} carries non-finite values")
        self.kept = {name: "not in the analysis file" for name in GROUND_FIELDS if name not in held}
        self.changed, self.largest = {}, {}
        #: The lowest air's vapour of the analysis, read when a RUC land asks for it.
        self._air = (path, valid_time) if "qv" in dataset.variables else None
        self.vapour = dict(cells=set(), largest=0.0)

    @cached_property
    def lowest_vapour(self):
        if self._air is None:
            return None
        from .. import jedi_contract as contract
        path, valid_time = self._air
        return np.array(contract.read_contract_fields(path, ("qv",), time_index=contract.record_at(path, valid_time))["qv"][0])

    def absent(self, name):
        """This forecast's land has no such field."""
        self.kept.setdefault(name, "not in this land surface")

    def lay(self, name, carried, cells=None):
        """``carried`` (cells last, perhaps with a garbage column more) with the analysis's words where they differ;
        None when nothing changes.  ``cells``: the mesh cell of each column, for a rank's or a class's own array."""
        if name not in self.values:
            return None
        words = self.values[name]
        whole = words.shape[-1]
        words = words.reshape(-1, whole)
        if cells is not None:
            cells = np.asarray(cells, dtype=np.int64)
            words = words[:, cells]
        carried = np.asarray(carried)
        rows = carried.reshape(-1, carried.shape[-1])
        count = words.shape[1]
        own = rows[:, :count]
        if name == "tslb" and (words.shape[0], rows.shape[0]) == (9, 4):
            words = _four_layers(words, own)
        elif rows.shape[0] != words.shape[0]:
            self.kept[name] = f"{words.shape[0]} soil layers in the analysis file, {rows.shape[0]} in this land surface"
            return None
        moved = words != own
        here = moved.any(axis=0)
        flags = self.changed.setdefault(name, np.zeros(whole, bool))
        if not here.any():
            return None
        flags[np.flatnonzero(here) if cells is None else cells[here]] = True
        self.largest[name] = max(self.largest.get(name, 0.0), float(np.abs(words - own)[moved].max()))
        out = np.array(rows, order="C", copy=True)
        out[:, :count] = np.where(moved, words, own)
        return out.reshape(carried.shape)

    def skin_vapour(self, before, skin, wetness, cells=None):
        """RUC's vapour at the skin after the analysis changed the lowest air's vapour; None where nothing changes.

        ``before``: the lowest air's vapour the checkpoint carries (kg/kg), ``skin`` RUC's ``qvg`` and ``wetness`` its
        ``mavail``, on the same columns.  RUC's skin balance holds the vapour of the air between the ground and the lowest
        level.  THE BREAKAGE THIS FIXES (science check, 23 Dec 2026): the analysis had put its vapour there already, and
        with the skin's own as it was the ground paid the heat for it a second time.  2 g/kg more cooled the skin of dry
        west Texas by 1.7 C in the first step after the analysis, 0.25 C at 2 m; it was gone in 6 to 12 minutes.  Over dry
        ground the skin's vapour follows the air, over wet ground the skin's temperature sets it."""
        before, skin = np.asarray(before), np.asarray(skin)
        after = self.lowest_vapour
        if after is None:
            return None
        if cells is not None:
            after = after[np.asarray(cells, dtype=np.int64)]
        count = min(after.shape[-1], before.shape[-1], skin.shape[-1])
        change = after[:count] - before[..., :count].reshape(count)
        here = np.flatnonzero(change)
        if not here.size:
            return None
        out = np.array(skin, order="K", copy=True)
        row = out.reshape(-1, out.shape[-1])[0] if out.ndim > 1 else out
        follows = 1.0 - np.clip(np.asarray(wetness).reshape(-1)[here], 0.0, 1.0)
        moved = np.maximum(row[here] + follows * change[here], 0.0).astype(out.dtype)
        self.vapour["cells"].update((here if cells is None else np.asarray(cells)[here]).tolist())
        self.vapour["largest"] = max(self.vapour["largest"], float(np.abs(moved - row[here]).max()))
        row[here] = moved
        return out

    def receipt(self):
        """What was read and laid in, and what goes on from the forecast."""
        fields = {name: dict(cells_changed=int(flags.sum()), largest_change=self.largest.get(name, 0.0),
                             units=LAND_BY_NAME[name].units) for name, flags in self.changed.items()}
        receipt = dict(rule=RULE, read=fields, kept_from_the_forecast=dict(self.kept))
        if self.vapour["cells"]:
            receipt["skin_vapour"] = dict(rule="follows the lowest air's vapour by one less the ground's wetness (RUC)",
                                          cells_changed=len(self.vapour["cells"]), largest_change=self.vapour["largest"],
                                          units="kg kg-1")
        return receipt


def announce(receipt):
    """One line for the run's own output."""
    moved = [f"{name} at {row['cells_changed']:,} cells (up to {row['largest_change']:.3g} {row['units']})"
             for name, row in receipt["read"].items() if row["cells_changed"]]
    kept = sorted(receipt["kept_from_the_forecast"])
    print("woof hex: ground from the analysis: "
          + ("; ".join(moved) if moved else "the same as the forecast's own" if receipt["read"] else "none")
          + (f"; from the forecast: {', '.join(kept)}" if kept else ""), flush=True)


def lay_native_ground(native, layout, analysis, lowest_vapour=None):
    """The MPAS route: into the land pools a restart just filled from its checkpoint.

    ``lowest_vapour``: the checkpoint's own vapour in the lowest layer, for RUC's skin; None (exact mode) leaves it."""
    ground = AnalysedGround(analysis, layout.configs["config_start_time"])
    rows = {row["name"]: row for row in layout.fields}
    for name in GROUND_FIELDS:
        row = rows.get(name)
        if row is None:
            ground.absent(name)
            continue
        for level in range(1, row["nlevels"] + 1):
            laid = ground.lay(name, native.get_field(row["pool"], row["pool_name"], level=level))
            if laid is not None:
                native.put_field(row["pool"], row["pool_name"], np.asfortranarray(laid), level=level,
                                 nlevels=row["nlevels"])
    if lowest_vapour is not None and "qvg" in rows and "mavail" in rows:
        skin, wetness = (native.get_field(rows[name]["pool"], rows[name]["pool_name"], level=1)
                         for name in ("qvg", "mavail"))
        laid = ground.skin_vapour(lowest_vapour, skin, wetness)
        if laid is not None:
            native.put_field(rows["qvg"]["pool"], rows["qvg"]["pool_name"], np.asfortranarray(laid), level=1,
                             nlevels=rows["qvg"]["nlevels"])
    receipt = ground.receipt()
    announce(receipt)
    return receipt


def lay_backend_ground(backend_states, analysis, valid_time, lowest_vapour=()):
    """The other route: into the checkpointed land of each physics backend.

    ``backend_states``: (``restart_state()``, its columns' mesh cells or None for the whole mesh), one for a card, a rank
    or a rate class.  ``lowest_vapour``: the checkpoint's own vapour in the lowest layer of each, for RUC's skin.  GFS v17 keeps its land in its own host under its own names; it goes on from the forecast."""
    ground = AnalysedGround(analysis, valid_time)
    for index, (state, cells) in enumerate(backend_states):
        seam = state["seam"]
        arrays = seam["arrays"]
        if (seam.get("scalars") or {}).get("gfs_v17_host") is not None:
            ground.kept.update({name: "GFS v17 keeps its land in its own fields" for name in GROUND_FIELDS})
            continue
        for name in GROUND_FIELDS:
            key = next((f"fields/{source}" for source in LAND_BY_NAME[name].sources
                        if f"fields/{source}" in arrays), None)
            if key is None:
                ground.absent(name)
                continue
            laid = ground.lay(name, arrays[key], cells)
            if laid is not None:
                arrays[key] = laid
        if index < len(lowest_vapour) and "fields/qvg" in arrays and "fields/mavail" in arrays:
            laid = ground.skin_vapour(lowest_vapour[index], arrays["fields/qvg"], arrays["fields/mavail"], cells)
            if laid is not None:
                arrays["fields/qvg"] = laid
    receipt = ground.receipt()
    announce(receipt)
    return receipt
