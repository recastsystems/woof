"""What a moved nest holds in its columns: its own on the ground it kept, its parent's on the ground it reached.

WRF shifts every state array of a moving nest and fills the new cells from the parent
(share/mediation_nest_move.F: shift_domain_em, then med_interp_domain), the surface fields with
interp_mask_field, which takes water from water and land from land.  Until 3.0.20 WOOF-ArWen took a new cell's soil and
skin from the nearest old column of the nest, so a wet patch or a cloud's shadow on the old edge was drawn out
along the direction of travel at every move, up to 24 cells at a time; and it carried only the land state proper,
so every move set the RUC and MYNN state (turbulence energy, frozen soil, ground humidity) and the runoff and
radiation totals of the whole nest back to their values at a start.

Here every per-column field of the physics driver is carried on the kept ground.  On new ground a field comes from
the parent's cells of the same kind (land, sea, lake, land ice; sea ice apart from open water): the four around the
cell, or the nearest one on a coast.  The nest keeps its own terrain, land use and soil type there, so land
temperatures are moved to its height (WRF adjust_soil_temp_new, 6.5 K/km) and soil moisture keeps its wetness
between air-dry and saturation of the soil type (woof.ingest.soil_downscale).  What the parent does not hold comes
from the nearest old column, as before, or keeps the rebuilt driver's value.
"""
from __future__ import annotations

import numpy as np

#: The new ground's own description, rebuilt with the footprint and never carried.
STATICS = frozenset({
    "landmask", "lakemask", "xland", "isltyp", "ivgtyp", "lu_index", "lai", "vegfra", "shdmax", "shdmin", "shdavg",
    "snoalb", "albbck", "embck", "z0", "landusef", "landusef2", "mosaic_cat_index", "soilctop", "soilcbot",
    "lake_depth", "utype_urb2d", "frc_urb2d", "tmn", "albbcksol"})

#: On new ground the mean of the parent's same-kind cells around the cell.
SMOOTH = frozenset({
    # the land state every scheme shares (relocation_init.LAND_SURFACE_CONTINUATION_FIELDS)
    "tsk", "tslb", "smois", "sh2o", "smcrel", "canwat", "snow", "snowh", "snowc", "snotime", "xice", "xicem", "qsfc",
    "ust", "psfc", "t2", "q2", "th2", "u10", "v10", "sst", "sstsk", "tsk_save", "xice_save", "tmn", "tyr", "tyra",
    "tdly", "tlag",
    # RUC
    "soilt1", "tsnav", "qvg", "qcg", "qsg", "dew", "rhosnf", "precipfr", "sfcexc", "smfr3d",
    # what the surface layer hands the next step
    "hfx", "qfx", "lh", "grdflx", "pblh", "rmol", "mol", "zol", "flhc", "flqc", "chs", "chs2", "cqs2", "ch",
    # the sun and sky at the ground, until the radiation call on the nest's next step
    "glw", "gsw", "swdown", "swnorm", "coszen", "diffuse_frac",
    # totals since the start, as WRF's Registry interpolates them
    "snowfallac", "acrunoff", "sfcrunoff", "udrunoff", "acsnow", "acsnom", "sfcevp", "potevp",
    "achfx", "aclhf", "acgrdflx", *("ac" + band + way + top + sky for band in ("sw", "lw") for way in ("up", "dn")
                                   for top in ("t", "b") for sky in ("", "c")),
})

#: On new ground the mean of the parent's four columns, level by level.
LEVELS = frozenset({
    "qke", "tke_pbl", "tsq", "qsq", "cov", "el_pbl", "sh3d", "sm3d", "qc_bl", "qi_bl", "cldfra_bl", "exch_h",
    "exch_m", "tke_myj", "el_myj"})

#: On new ground the parent's nearest same-kind cell: categories, flags and level numbers.
NEAREST = frozenset({"kpbl", "keepfr3dflag", "regime"})

#: Land temperatures, moved to the new cell's height.
TEMPERATURES = frozenset({"tsk", "tslb", "soilt1", "tsnav", "t2", "tsk_save", "tmn"})

LAPSE = 0.0065
LAND, SEA, LAKE, ICE = range(4)

#: Parent cells searched around the nest for one of a cell's own kind.
REACH = 12


def ground_kind(static, attrs):
    """Land, sea, lake or land ice, from a grid's own land use."""
    category = np.rint(np.asarray(static["LU_INDEX"])).astype(np.int64)
    kind = np.full(category.shape, LAND, np.int8)
    for name, value in (("ISWATER", SEA), ("ISLAKE", LAKE), ("ISICE", ICE)):
        if int(attrs.get(name, -1)) > 0:
            kind[category == int(attrs[name])] = value
    mask = static.get("LANDMASK")
    if mask is not None:
        kind[(np.asarray(mask) < 0.5) & ((kind == LAND) | (kind == ICE))] = SEA
    return kind


def _module(value):
    if hasattr(value, "__cuda_array_interface__"):
        import cupy as cp
        return cp
    return np


def _host(value):
    return value.get() if hasattr(value, "__cuda_array_interface__") else np.asarray(value)


class ParentGround:
    """The parent's columns at the cells ``new`` (bool, ny x nx) of a nest at ``new_dc``'s placement."""

    def __init__(self, new_dc, parent_node, static, parent_static, attrs, *, terrain=None, new):
        from woof.core.nest_interp import mask_donor_index
        state = parent_node.state
        stream = getattr(state, "_streamed_domain", None)
        self.store = None if stream is None else stream.store
        self.fields = getattr(getattr(state, "physics", None), "fields", None) or {}
        self.shape = np.asarray(parent_static["LU_INDEX"]).shape
        self.new = np.nonzero(new)
        self.filled = []
        kind, theirs = ground_kind(static, attrs)[self.new], ground_kind(parent_static, attrs)
        ratio, (ny, nx) = int(new_dc.parent_grid_ratio), new.shape
        ci, dx = mask_donor_index(nx, ratio, int(new_dc.i_parent_start))
        cj, dy = mask_donor_index(ny, ratio, int(new_dc.j_parent_start))
        cj, dy, ci, dx = cj[self.new[0]], dy[self.new[0]], ci[self.new[1]], dx[self.new[1]]
        self.j = np.clip(np.stack((cj, cj, cj + 1, cj + 1)), 0, self.shape[0] - 1)
        self.i = np.clip(np.stack((ci, ci + 1, ci, ci + 1)), 0, self.shape[1] - 1)
        self.plain = np.stack(((1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx))
        self.around = self.j.copy(), self.i.copy()
        same = theirs[self.j, self.i] == kind
        frozen = self._held("xice")
        frozen = np.zeros(self.shape, bool) if frozen is None else _host(frozen) >= 0.5
        water = (kind == SEA) | (kind == LAKE)
        icy = frozen[self.j, self.i]
        weight = self.plain * same
        mostly = 2 * (weight * icy).sum(0) >= np.maximum(weight.sum(0), 1e-12)
        weight = weight * (~water | (icy == mostly))
        self.counts = {"cells": int(kind.size), "same_kind_around": 0, "same_kind_nearest": 0, "no_such_kind": 0}
        self._reach(kind, theirs, cj + dy, ci + dx, weight)
        total = weight.sum(0)
        self.valid = total > 0
        self.counts["same_kind_around"] = int(self.valid.sum()) - self.counts["same_kind_nearest"]
        self.counts["no_such_kind"] = int((~self.valid).sum())
        self.weight = weight / np.where(self.valid, total, 1.0)
        self._height(state, static, parent_static, terrain, kind)
        self._soil(static, parent_static, attrs, kind)

    def _held(self, name):
        """The parent's whole field, from its store when the parent itself is streamed."""
        if self.store is not None:
            value = self.store["fields/" + name] if "fields/" + name in self.store else None
        else:
            value = self.fields.get(name)
        return value if value is not None and tuple(value.shape[-2:]) == self.shape else None

    def _reach(self, kind, theirs, y, x, weight):
        """The nearest parent cell of its kind for a cell with none around it."""
        from woof.ingest.relocation_init import _nearest_donor
        lost = weight.sum(0) <= 0
        if not lost.any():
            return
        j0, j1 = max(int(y.min()) - REACH, 0), min(int(y.max()) + REACH + 2, self.shape[0])
        i0, i1 = max(int(x.min()) - REACH, 0), min(int(x.max()) + REACH + 2, self.shape[1])
        for value in np.unique(kind[lost]):
            donors = np.argwhere(theirs[j0:j1, i0:i1] == value)
            cells = np.flatnonzero(lost & (kind == value))
            if not len(donors):
                continue
            targets = np.stack((np.rint(y[cells]) - j0, np.rint(x[cells]) - i0), 1).astype(np.int64)
            picked = donors[np.asarray(_nearest_donor(targets, donors))]
            self.j[0, cells], self.i[0, cells] = picked[:, 0] + j0, picked[:, 1] + i0
            weight[:, cells] = 0.0
            weight[0, cells] = 1.0
            self.counts["same_kind_nearest"] += len(cells)

    def _at(self, value, j, i):
        """``value`` at parent cells (j, i), on the host, read on the card that holds it."""
        if not hasattr(value, "__cuda_array_interface__"):
            return np.asarray(value)[..., j, i]
        import cupy as cp
        with value.device:
            return value[..., cp.asarray(j), cp.asarray(i)].get()

    def _mean(self, value, columns=False):
        """The mean of ``value`` (..., parent ny, parent nx) over each cell's same-kind cells, or over the four columns
        around it whatever they stand on; float64."""
        (j, i), weight = (self.around, self.plain) if columns else ((self.j, self.i), self.weight)
        if not hasattr(value, "__cuda_array_interface__"):
            return (np.asarray(value)[..., j, i].astype(np.float64) * weight).sum(-2)
        import cupy as cp
        with value.device:
            return (value[..., cp.asarray(j), cp.asarray(i)].astype(cp.float64) * cp.asarray(weight)).sum(-2).get()

    def _height(self, state, static, parent_static, terrain, kind):
        ours = np.asarray(_host(terrain) if terrain is not None else static["HGT_M"], np.float64)[self.new]
        theirs = getattr(state, "ht", None)
        if theirs is None or tuple(theirs.shape) != self.shape:
            theirs = np.asarray(parent_static["HGT_M"])
        rise = ours - self._mean(theirs)
        land = (kind == LAND) | (kind == ICE)
        self.warmer = np.where(land & (np.abs(rise) <= 3000.0), -LAPSE * rise, 0.0)

    def _soil(self, static, parent_static, attrs, kind):
        """Soil moisture at the new cells on the nest's own soil types, and what it was on the parent's."""
        self.moisture = None
        value = self._held("smois")
        if value is None or "SCT_DOM" not in static or "SCT_DOM" not in parent_static:
            return
        from woof.core.noah import load_tables, pack_params
        from woof.ingest.soil_downscale import soil_texture_bounds
        params = pack_params(load_tables(mminlu=str(attrs["MMINLU"])))
        dry, full, known = soil_texture_bounds(np.asarray(parent_static["SCT_DOM"]), params)
        dry, full, known = (part[self.j, self.i] for part in (dry, full, known))
        our_dry, our_full, our_known = (part[self.new] for part in soil_texture_bounds(
            np.asarray(static["SCT_DOM"]), params))
        around = np.moveaxis(self._at(value, self.j, self.i), -2, 0).astype(np.float64)       # 4, layers, cells
        wetness = np.clip((around - dry[:, None]) / np.where(known, full - dry, 1.0)[:, None], 0.0, 1.0)
        plain = (around * self.weight[:, None]).sum(0)
        fits = (kind == LAND) & our_known & np.where(self.weight > 0, known, True).all(0)
        ours = np.where(fits, our_dry + (wetness * self.weight[:, None]).sum(0) * (our_full - our_dry), plain)
        self.moisture = ours, np.where(plain > 0, ours / np.where(plain > 0, plain, 1.0), 1.0)

    def holds(self, name, levels) -> bool:
        """Whether the parent has ``name``, with the same levels, among the fields new ground takes from it."""
        value = self._held(name) if name in SMOOTH or name in LEVELS or name in NEAREST else None
        return value is not None and tuple(value.shape[:-2]) == tuple(levels)

    def values(self, name, levels):
        """``name`` at the new cells, (levels..., cells), or None when the parent does not hold it."""
        if not self.holds(name, levels):
            return None
        value = self._held(name)
        if name in LEVELS:
            return self._mean(value, columns=True)
        if name in NEAREST:
            best, cells = self.weight.argmax(0), np.arange(self.weight.shape[1])
            return self._at(value, self.j[best, cells], self.i[best, cells])
        if name == "smois" and self.moisture is not None:
            return self.moisture[0]
        mean = self._mean(value)
        if name in TEMPERATURES:
            mean = mean + self.warmer
        if name in ("sh2o", "smfr3d") and self.moisture is not None and mean.shape == self.moisture[1].shape:
            mean = mean * self.moisture[1]
        return mean

    def reaches(self, name):
        """The new cells ``name`` can be had for: all of them for a level field, else those with a kind to take."""
        return np.ones_like(self.valid) if name in LEVELS else self.valid

    def fill(self, name, target) -> bool:
        """``name`` written into the new cells of ``target`` (..., ny, nx); False when the parent does not hold it."""
        got = self.values(name, target.shape[:-2])
        if got is None:
            return False
        use = self.reaches(name)
        xp = _module(target)
        target[..., xp.asarray(self.new[0][use]), xp.asarray(self.new[1][use])] = xp.asarray(
            got[..., use].astype(target.dtype))
        self.filled.append(name)
        return True

    def receipt(self) -> dict:
        return {**self.counts, "fields": sorted(set(self.filled)), "lapse_k_per_m": LAPSE,
                "soil_moisture_on_own_soil_type": self.moisture is not None}


def capture_columns(driver, shape, *, skip=(), store=None) -> dict:
    """Host copies of the driver's per-column fields that nothing else of a move carries."""
    out = {}
    for name, value in (getattr(driver, "fields", None) or {}).items():
        if name in STATICS or name in skip or getattr(value, "ndim", 0) < 2:
            continue
        if store is not None:
            if "fields/" + name not in store:
                continue
            value = store["fields/" + name]
        if tuple(value.shape[-2:]) == tuple(shape):
            out[name] = np.array(_host(value))
    return out


class MovedColumns:
    """The captured columns on the new footprint, each with the cells it is known for."""

    def __init__(self, columns, plan, fill, ground, new):
        """``fill``: the move's nearest-old-column plan, None when the footprints share nothing; ``ground``: the
        :class:`ParentGround`, None when the route has none; ``new``: the cells the nest did not hold before."""
        self.values, self.known = {}, {}
        for name, old in columns.items():
            window, moved, known = plan.window(old.shape), np.zeros_like(old), ~new
            if window is not None:
                (dst_j, src_j), (dst_i, src_i) = window
                moved[..., dst_j, dst_i] = old[..., src_j, src_i]
            if name in SMOOTH or name in LEVELS or name in NEAREST:
                if fill is not None:
                    known = np.ones_like(new)
                    if not (ground is not None and ground.holds(name, old.shape[:-2]) and ground.reaches(name).all()):
                        moved = np.asarray(fill.apply(moved))
                if ground is not None and ground.fill(name, moved):
                    known = known.copy()
                    reached = ground.reaches(name)
                    known[ground.new[0][reached], ground.new[1][reached]] = True
            if known.any():
                self.values[name], self.known[name] = moved, known

    def install(self, driver, window=(slice(None), slice(None))) -> None:
        """Onto the rebuilt driver, or onto the one slab ``window`` of it; unknown cells keep the driver's value."""
        fields = getattr(driver, "fields", None) or {}
        for name, value in self.values.items():
            target, value, known = fields.get(name), value[(..., *window)], self.known[name][window]
            if target is None or tuple(target.shape) != tuple(value.shape):
                continue
            xp = _module(target)
            value = xp.asarray(np.ascontiguousarray(value), dtype=target.dtype)
            target[...] = value if known.all() else xp.where(xp.asarray(known), value, target)


__all__ = ["LEVELS", "MovedColumns", "NEAREST", "ParentGround", "SMOOTH", "STATICS", "TEMPERATURES",
           "capture_columns", "ground_kind"]
