"""The lake analysis's ice, as the surface physics runs it.

A lake analysis gives a lake cell an ice fraction (GLSEA, ERA5-Land).  This
module decides which lake cells that fraction makes ice, and gives those cells
what real.exe gives an ice cell: the ice land use and soil category, XLAND and
LANDMASK 1, TMN 271.4 K and the 3 m ice column.  A lake cell the analysis calls
open gets the open-water categories and its water temperature instead, also
where the forcing had ice, because a dated lake analysis is the better source
on a lake.

Breakage it prevents: the fraction was written into XICE after the land, water
and ice categories were fixed, so a frozen lake ran as open water.  A 3 km
Great Lakes start of 2014-02-15 held 15,886 lake cells with SEAICE near 0.72,
XLAND 2, a 273.05 K skin and about 85 W m-2 of sensible heat.

The rules are WRF v4.7.1's ``share/module_soil_pre.F`` adjust_for_seaice_pre and
adjust_for_seaice_post (see licenses/LICENSE-WRF-public-domain.txt):

* the threshold is 0.5, or 0.02 under ``fractional_seaice = 1``;
* at or above it XICE becomes 1, or keeps the fraction under
  ``fractional_seaice = 1``; below it XICE is 0;
* an ice cell takes IVGTYP ISICE, ISLTYP 16, VEGFRA 0, SMOIS 1, SH2O 0 and TSLB
  linear in depth from TSK to TMN;
* a cell whose ice is gone has no snow (``phys/module_surface_driver.F``, the
  SST update's ice to water step).

With the lake model on (``sf_lake_physics = 1``) the lake columns hold the ice:
lakeini hands every frozen lake cell back to water, so only the cells the
analysis opened change category here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

#: adjust_for_seaice_post's TMN under ice, which is also the warmest ice its RUC
#: arm starts from.
ICE_BOTTOM_K = 271.4
#: The warmest an ice surface starts under every other land model.
ICE_MELTS_K = 273.15
#: LanduseInitialization fields that follow a cell's category.
_CATEGORY_FIELDS = ("landmask", "xland", "ivgtyp", "isltyp", "snowc", "mavail",
                    "z0", "znt", "albbck", "albedo", "embck", "emiss", "thc")
#: Those initialize_physics has already copied into the driver fields.
_PLACED_FIELDS = ("landmask", "xland", "ivgtyp", "isltyp", "mavail")
#: ISICE and ISWATER by land-use table, for a start with no land-use
#: initialization object.
_CATEGORIES = {"MODIFIED_IGBP_MODIS_NOAH": (15, 17), "USGS": (24, 16)}


def _host(value):
    return value.get() if hasattr(value, "__cuda_array_interface__") else np.asarray(value)


def ice_threshold(cfg) -> float:
    """real.exe's ice threshold for this run: 0.5, or 0.02 under fractional sea ice."""
    return 0.02 if int(getattr(cfg, "fractional_seaice", 0)) == 1 else 0.5


@dataclass
class LakeIce:
    """The lake cells whose surface the analysis decides, as device masks."""

    #: Lake cells that run as ice from the analysis (none with the lake model on).
    ice: object
    #: Ice cells whose soil column starts again as an ice column.
    frozen_columns: object
    #: Cells the input ran as ice and the analysis calls open water.
    opened_columns: object
    #: Cells whose land-use fields are read again.
    surface: object
    xp: object

    def reclassify(self, fields, landuse, *, landuse_dataset, landusef=None, soilctop=None):
        """The land use, and the category fractions, of the ice as bound.

        Returns ``(landuse, landusef, soilctop)`` and updates the category
        fields already placed in ``fields``.
        """
        xp = self.xp
        # The snow lay on the ice (module_surface_driver.F, ice to water).
        for name in ("snow", "snowh"):
            if fields.get(name) is not None:
                fields[name] = xp.where(self.opened_columns, xp.float32(0), fields[name])
        cells = _host(self.surface)
        if not cells.any():
            return landuse, landusef, soilctop
        if landuse is not None and landuse.with_sea_ice is not None:
            again = landuse.with_sea_ice(xice=_host(fields["xice"]), sea_ice_cells=None,
                                         snow=_host(fields["snow"]))
            merged = {}
            for name in _CATEGORY_FIELDS:
                old = getattr(landuse, name)
                if old is not None:
                    old = np.asarray(old)
                    merged[name] = np.where(cells, getattr(again, name), old).astype(old.dtype)
            landuse = replace(landuse, **merged)
        else:
            try:
                isice, iswater = _CATEGORIES[landuse_dataset]
            except KeyError:
                raise ValueError(
                    f"the lake analysis freezes lake cells, and land-use table {landuse_dataset!r} names "
                    "no ice category here: pass landuse= from woof.core.landuse.initialize_landuse, or "
                    'set lake_state_source = "forcing"') from None
            frozen = _host(self.ice)
            merged = {
                "landmask": np.where(frozen, 1.0, 0.0), "xland": np.where(frozen, 1.0, 2.0),
                "ivgtyp": np.where(frozen, isice, iswater), "isltyp": np.where(frozen, 16, 14)}
            merged = {name: np.where(cells, value, _host(fields[name]))
                      for name, value in merged.items()}
        for name in _PLACED_FIELDS:
            if name in merged:
                fields[name] = xp.ascontiguousarray(xp.asarray(merged[name], dtype=fields[name].dtype))
        vegetation = fields.get("vegfra")
        if vegetation is not None:
            fields["vegfra"] = xp.where(self.surface & self.ice, xp.float32(0), vegetation)
        use, soil = merged["ivgtyp"], merged["isltyp"]
        return landuse, _one_category(landusef, cells, use), _one_category(soilctop, cells, soil)

    def start_columns(self, fields, cfg):
        """TMN and the soil column under the ice, and the water column where it opened."""
        xp, scheme = self.xp, int(getattr(cfg, "sf_surface_physics", 0))
        tsk = fields["tsk"]
        bottom = xp.where(self.ice, xp.float32(ICE_BOTTOM_K), fields["tmn"])
        fields["tmn"] = xp.where(self.opened_columns, tsk, bottom)
        if scheme == 0:
            return
        # real.exe's slab column carries no soil water (init_soil_1_real).
        wet = xp.float32(0.0 if scheme == 1 else 1.0)
        columns = self.frozen_columns | self.opened_columns
        if not bool(columns.any()):
            return
        soil = xp.where(self.opened_columns, tsk, fields["tslb"])
        cells = _host(self.frozen_columns)
        if cells.any():
            skin = _host(tsk)[cells]
            soil = xp.array(soil, copy=True)
            soil[:, self.frozen_columns] = xp.asarray(
                _ice_column(scheme, skin, soil.shape[0]), dtype=soil.dtype)
        fields["tslb"] = xp.ascontiguousarray(soil)
        fields["smois"] = xp.ascontiguousarray(xp.where(columns, wet, fields["smois"]))
        fields["sh2o"] = xp.ascontiguousarray(xp.where(
            self.frozen_columns, xp.float32(0), xp.where(self.opened_columns, wet, fields["sh2o"])))


def _one_category(fractions, cells, category):
    """``fractions`` with each of ``cells`` wholly in its own category (LANDUSEF, SOILCTOP)."""
    if fractions is None:
        return None
    result = np.array(_host(fractions), dtype=np.float32, copy=True)
    rows = category[cells].astype(np.int64) - 1
    if rows.max() >= result.shape[0]:
        raise ValueError(
            f"the category fractions hold {result.shape[0]} categories and a lake cell the analysis "
            f"decides is category {int(rows.max()) + 1}; the land model would read a missing category")
    result[:, cells] = 0.0
    result[(rows, *np.nonzero(cells))] = 1.0
    return result


def _ice_column(scheme, skin, layers):
    """``(layers, cells)`` TSLB of an ice column under ``skin``, on the land model's own levels."""
    if scheme == 3:
        from woof.ingest.ruc_soil import fractional_sea_ice_post
        blank = np.zeros((layers, skin.size), np.float32)
        # ``skin`` is already the RUC arm's blend of ice and water, so it passes
        # through as the water part of a cell with no ice left to blend.
        return fractional_sea_ice_post(
            xice=np.zeros_like(skin), tsk=skin, sst=skin,
            deep_soil_temperature=np.full_like(skin, ICE_BOTTOM_K),
            soil_temperature=blank, soil_moisture=blank, liquid_moisture=blank,
            ice=np.ones(skin.shape, bool))[1]
    if scheme == 1:
        from woof.core.slab import initial_soil_temperature
        return initial_soil_temperature(
            skin[None], np.full_like(skin, ICE_BOTTOM_K)[None],
            np.ones((1, skin.size), bool), skin[None])[:, 0]
    if scheme == 7:
        # Its two layers start at the skin and at the lower boundary
        # (woof.ingest.ruc_soil.preprocess_px_soil).
        return np.stack((skin, np.full_like(skin, ICE_BOTTOM_K)))
    depth = (np.arange(layers, dtype=np.float64) + 0.5) * (3.0 / layers)
    return ((3.0 - depth)[:, None] * skin.astype(np.float64) + depth[:, None] * ICE_BOTTOM_K) / 3.0


def bind(fields, cfg, *, xp, mask, mapped, receipt, input_skin=None, carried=False):
    """Put the analysis's water temperature and ice into ``fields``; return the :class:`LakeIce`.

    ``mapped`` holds the analysis on the model grid, NaN where it has no value;
    a lake cell with no value keeps the input's own.  ``input_skin`` is the
    forcing's skin temperature before open water took the SST: it is the ice
    skin of a cell the input ran as water.  ``carried`` says the incoming land
    state is a running one (a moved nest, a downscaled child, a digital-filter
    pass): an ice cell of it keeps its own skin and column.

    ``None`` when the analysis leaves every cell's category, ice and soil column
    as the input had them.
    """
    f32 = xp.float32
    nothing = xp.zeros(mask.shape, dtype=bool)
    lake_model = int(getattr(cfg, "sf_lake_physics", 0)) == 1
    fractional = int(getattr(cfg, "fractional_seaice", 0)) == 1
    threshold = f32(ice_threshold(cfg))
    water, fraction = mapped.get("water_temperature"), mapped.get("ice_fraction")
    thickness, ice_skin = mapped.get("ice_thickness"), mapped.get("ice_temperature")
    skin, sea, had = (fields[name].copy() for name in ("tsk", "sst", "xice"))

    wet = nothing
    if water is not None:
        wet = mask & xp.isfinite(water) & (water >= 270.) & (water <= 330.)
        fields["sst"][wet] = water[wet]
        receipt["temperature_bound_cells"] = int(wet.sum().item())
    if fraction is None:
        # Temperature only: a cell the input runs as ice keeps its ice skin.
        if water is not None:
            warm = wet if lake_model else wet & ~(fields["xland"] < 1.5)
            fields["tsk"][warm] = water[warm]
        return None

    covered = mask & xp.isfinite(fraction) & (fraction >= 0) & (fraction <= 1)
    category_ice = mask & (fields["xland"] < 1.5)
    state_ice = category_ice | (mask & (had >= threshold))
    # lakeini freezes above the threshold, adjust_for_seaice_post at it.
    ice = covered & ((fraction > threshold) if lake_model else (fraction >= threshold))
    opened = covered & ~ice & state_ice
    runs_ice = ice if lake_model else xp.where(covered, ice, state_ice)

    warm = wet & ~runs_ice
    if water is not None:
        fields["tsk"][warm] = water[warm]
    # Opened by the analysis with no water temperature of its own: the input's
    # SST, or freezing water where that is still the ice skin.
    dry = opened & ~wet
    fields["tsk"][dry] = xp.maximum(sea, f32(ICE_MELTS_K))[dry]

    has_skin = nothing
    if ice_skin is not None:
        has_skin = covered & xp.isfinite(ice_skin) & (ice_skin <= 273.16) & (ice_skin >= 170)
    part = held = xp.ones_like(skin)
    if lake_model:
        # The lake columns start from these: the fraction, and the skin of the
        # columns that hold ice.
        icy = ice if thickness is None else ice | (covered & xp.isfinite(thickness) & (thickness > 0))
        seed = fields["tsk"] if water is None else xp.where(wet, water, fields["tsk"])
        if ice_skin is not None:
            seed = xp.where(has_skin, ice_skin, seed)
        fields["tsk"][icy] = xp.minimum(seed, f32(ICE_MELTS_K))[icy]
        for name in ("xice", "xicem"):
            fields[name][covered] = fraction[covered]
    else:
        if fractional:
            part = xp.where(ice, fraction, f32(1))
            held = xp.where(had > 0, had, f32(1))
        # A cell the input already runs as this ice keeps its skin.
        same = ice & state_ice & (held == part)
        surface_ice = skin
        if input_skin is not None:
            given = xp.broadcast_to(xp.asarray(input_skin, dtype=f32), mask.shape)
            surface_ice = xp.where(xp.isfinite(given) & (given >= 170) & (given <= 400),
                                   given, surface_ice)
        if ice_skin is not None:
            take = has_skin & ~(state_ice & carried)
            surface_ice = xp.where(take, ice_skin, surface_ice)
            same = same & ~take
        top = ICE_BOTTOM_K if int(getattr(cfg, "sf_surface_physics", 0)) == 3 else ICE_MELTS_K
        blend = (part * xp.minimum(surface_ice, f32(top)) + (1 - part) * fields["sst"]).astype(f32)
        kept = skin if carried or fractional else xp.minimum(skin, f32(ICE_MELTS_K))
        fields["tsk"][ice] = xp.where(same, kept, blend)[ice]
        for name in ("xice", "xicem"):
            fields[name][covered] = xp.where(ice, part, f32(0))[covered]
        # The lake cells the analysis does not reach, by the same rule.  A source's
        # preparation settled theirs; a downscaled child's are interpolated from
        # the parent, with fractions below the threshold on cells that run as water.
        beyond = mask & ~covered
        settled = xp.where(state_ice, had if fractional else f32(1), f32(0))
        for name in ("xice", "xicem"):
            fields[name][beyond] = settled[beyond]
        receipt["ice_run_cells"] = int(ice.sum().item())
        receipt["ice_threshold"] = float(threshold)
    icy = covered & (fraction > 0)
    receipt["ice_fraction_bound_cells"] = int(covered.sum().item())
    receipt["ice_below_threshold_cells"] = int((icy & ~ice).sum().item())
    receipt["input_ice_opened_cells"] = int(opened.sum().item())
    receipt["ice_thickness_unobserved_cells"] = int(
        (icy & (~xp.isfinite(thickness) if thickness is not None else True)).sum().item())
    if lake_model:
        if not bool(opened.any()):
            return None
        return LakeIce(ice=nothing, frozen_columns=nothing, opened_columns=opened,
                       surface=covered & ~ice & category_ice, xp=xp)
    if not bool((ice | opened).any()):
        return None
    started = ice & ~state_ice
    if not carried:
        started = started | (ice & (fields["tsk"] != skin))
    return LakeIce(ice=ice, frozen_columns=started, opened_columns=opened,
                   surface=(covered & (ice != category_ice)) | (ice & (held != part)), xp=xp)
