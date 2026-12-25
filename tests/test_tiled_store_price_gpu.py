"""The planner never prices a tiled run's host store under what it holds.

THE BREAKAGE THIS PREVENTS: ``[tiles]`` claims the store's bytes from
``autoplan.footprint_for`` and hands that claim to the store as its budget.
Through 3.0.18 every suite with a boundary layer and radiation had one price,
measured on one suite, so P3 with RUC and MYJ with Kain-Fritsch prepared
their whole start and then stopped with "store needs 1.18 GiB but budget_bytes
is 1.14 GiB".
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu

cp = pytest.importorskip("cupy")

from woof.physics_compat import (  # noqa: E402
    SINGLE_DOMAIN_PHYSICS_PROFILES, single_domain_runtime_switches)
from woof.physics_registry import physics_registry  # noqa: E402

NX, NY, NZ = 48, 40, 49

_BASE = dict(
    moist=True, mp_physics=8, km_opt=4, sf_sfclay_physics=91, bl_pbl_physics=1,
    bldt=0.0, sf_surface_physics=2, ra_sw_physics=4, ra_lw_physics=4,
    radt_minutes=12.0, cu_physics=0, cudt_minutes=5.0)
#: Pairings no shipped profile carries, each a namelist that runs tiled.
_PAIRINGS = {
    "P3 + MYNN + RUC + tied cumulus": dict(
        mp_physics=50, bl_pbl_physics=5, sf_sfclay_physics=5,
        sf_surface_physics=3, num_soil_layers=9, cu_physics=16,
        cudt_minutes=0.0),
    "MYJ + Kain-Fritsch": dict(
        bl_pbl_physics=2, sf_sfclay_physics=2, cu_physics=1),
    "MYJ + BMJ": dict(bl_pbl_physics=2, sf_sfclay_physics=2, cu_physics=2),
    "NSSL + Noah-MP + Grell-Freitas": dict(
        mp_physics=18, sf_surface_physics=4, cu_physics=3, cudt_minutes=0.0),
    "Thompson aerosol + MYNN + RUC": dict(
        mp_physics=28, bl_pbl_physics=5, sf_sfclay_physics=5,
        sf_surface_physics=3, num_soil_layers=9),
    # The boundary layers that keep TKE under their own name or on mass
    # levels, each with a CAM scheme that reads it on the faces.
    "K-epsilon + CAMMGMP": dict(bl_pbl_physics=17, mp_physics=11),
    "QNSE + CAMMGMP": dict(
        bl_pbl_physics=4, sf_sfclay_physics=4, mp_physics=11),
    "K-epsilon + UW shallow": dict(bl_pbl_physics=17, shcu_physics=2),
    "QNSE + UW shallow": dict(
        bl_pbl_physics=4, sf_sfclay_physics=4, shcu_physics=2),
    "GBM + UW shallow": dict(bl_pbl_physics=12, shcu_physics=2),
}
#: The monthly leaf area and albedo are met_em's; this start has neither.
_NO_MONTHLY_LAND = dict(usemonalb=False, rdlai2d=False)
#: Microphysics RTE-RRTMGP has no cloud coupling for; each is refused with it
#: by name and runs with legacy RRTMG.
_LEGACY_RADIATION_MICROPHYSICS = (13, 27, 30, 56, 95, 96)


def _option_cases():
    """One suite for each registry option no shipped profile selects.

    The option's own required settings go with it, and the first partner the
    registry lists for each component it must be paired with.
    """
    registry = physics_registry()
    components = registry["components"]
    shipped = {(kind, name) for profile in SINGLE_DOMAIN_PHYSICS_PROFILES
               for kind, name in
               registry["templates"][profile]["components"].items()}
    for kind, component in components.items():
        for name, option in component["options"].items():
            if (kind, name) in shipped or option["maturity"] == "planned":
                continue
            rules = option.get("constraints", {})
            switches = dict(_BASE)
            if (kind, name) == ("surface_layer", "off"):
                switches.update(bl_pbl_physics=0, sf_surface_physics=0)
            # A partner brings its own partners: MYJ its surface layer.
            pending = dict(rules.get("requires_components", {}))
            chosen = {kind}
            while pending:
                other, partners = pending.popitem()
                if other in chosen:
                    continue
                chosen.add(other)
                partner = components[other]["options"][partners[0]]
                switches.update(partner["selectors"])
                pending.update(partner.get("constraints", {}).get(
                    "requires_components", {}))
            switches.update(option["selectors"])
            if switches["mp_physics"] in _LEGACY_RADIATION_MICROPHYSICS:
                switches["ra_rrtmg_variant"] = "rrtmg_legacy"
            for key, values in rules.get("admitted_setting_values", {}).items():
                switches[key] = values[0]
            switches.update(rules.get("required_settings", {}))
            yield pytest.param(switches, id=f"{kind}: {name}")


def _cases():
    for profile in SINGLE_DOMAIN_PHYSICS_PROFILES:
        yield pytest.param(single_domain_runtime_switches(profile), id=profile)
    for name, switches in _PAIRINGS.items():
        yield pytest.param({**_BASE, **switches}, id=name)
    yield from _option_cases()


def _config(switches):
    from tilestream import harness

    # Real terrain on a real projection, as every forecast has: the base state
    # is 3-D and so is the store's copy of it.
    return harness.make_config(NX, NY, NZ, **{
        "ztop": 20000.0, **switches, **_NO_MONTHLY_LAND,
        **harness.GEOGRAPHY_OVERRIDES})


def _land_fractions(cfg):
    """Pleim-Xiu's category fractions: one land use and one soil a column."""
    if int(cfg.sf_surface_physics) != 7:
        return {}
    landusef = cp.zeros((21, NY, NX), dtype=cp.float32)
    soil = cp.zeros((16, NY, NX), dtype=cp.float32)
    landusef[9] = soil[5] = 1.0
    return dict(landusef=landusef, soilctop=soil, soilcbot=soil)


@pytest.mark.parametrize("switches", list(_cases()))
def test_the_store_price_covers_every_array_the_store_holds(switches, request):
    from woof.config import validate_run_config
    from tilestream import autoplan, driver, harness
    from tilestream import physics_inventory as physinv

    cfg = _config(switches)
    # Every suite priced here is one a configuration may select.
    validate_run_config(cfg)
    if int(cfg.mp_physics) == 29:
        from woof.core import rcon
        if not (rcon.table_root() / rcon.TABLE_FILENAME).is_file():
            pytest.skip("RCON's table is made by the user (docs/public/misc-wrf471.md) and is not on this machine")
    state, _ = harness.make_physics_state(
        cfg, geography=harness.make_geography(cfg), **_land_fractions(cfg))
    try:
        # Kain-Fritsch allocates its trigger memory on its first call.
        harness.run_steps(state, cfg, 1)
        held = {**physinv.streaming_inventory(state),
                **{f"geography/{name}": array for name, array
                   in driver.geography_inventory(state).items()}}
        real = sum(int(array.nbytes) for array in held.values())
    finally:
        del state
        cp.get_default_memory_pool().free_all_blocks()
    cells = NX * NY * NZ
    price = autoplan.footprint_for(cfg).store_bytes_per_cell * cells
    print(f"store: priced {price / cells:.1f}, holds {real / cells:.1f} B/cell "
          f"({len(held)} arrays) {request.node.callspec.id}")
    assert price >= real, (
        f"the plan claims {price / cells:.1f} B/cell of host store for this "
        f"suite and its store holds {real / cells:.1f}")
