"""Columns deeper than 256 levels (refusal audit rows 25 and 26, 3.0.18).

Before 3.0.18 any run deeper than 256 levels was refused: the dynamical
core's implicit w''-phi'' solve stopped at its top ``WPHI_MAX_LEV`` tier
(257), and Thompson's fallout (classic mp_physics 8 and aerosol-aware 28)
at its 256-level per-thread arrays.  Neither number was a property of the
numerics: each sizes per-thread storage.  The lift adds deeper tiers to
both ladders; at 256 levels or fewer every unit compiles exactly the string
it compiled before.  CPU only: the device halves (frames read off the
driver, bits through the deeper capacity, a deep column against the same
column at 256 levels) are tests/test_deep_columns_gpu.py.
"""
from __future__ import annotations

from datetime import datetime

import pytest

from woof.core import acoustic as ac
from woof.core import thompson_deep as td


# ---------------------------------------------------------------------------
# the dynamical core
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nz,tier", [
    (256, 257), (257, 385), (300, 385), (384, 385), (385, 513),
    (512, 513), (513, 769), (768, 769), (769, 1025), (1024, 1025)])
def test_the_acoustic_solve_admits_columns_deeper_than_256(nz, tier):
    assert ac.wphi_level_tier(nz) == tier
    assert ac.wphi_module_defines(nz) == (("WPHI_MAX_LEV", tier),)


def test_the_acoustic_ceiling_is_1024_and_still_named():
    assert ac.MAX_ACOUSTIC_LEVELS == 1024
    with pytest.raises(ValueError, match="exceeds the in-thread solve limit"):
        ac.wphi_level_tier(1025)


def test_a_300_level_acoustic_source_differs_only_by_its_tier_line():
    shipped = ac.wphi_kernel_source(128)
    deep = ac.wphi_kernel_source(300)
    assert "#define WPHI_MAX_LEV 385" in deep
    assert deep.replace("#define WPHI_MAX_LEV 385\n", "", 1) != deep
    # The shipped (nz <= 128) source carries no injected tier at all.
    assert "#define WPHI_MAX_LEV 385" not in shipped


def test_the_deepest_tier_prices_four_bytes_a_level():
    from woof.core import preflight as pf
    assert pf.ACOUSTIC_TIER_FRAME.frame_bytes(385) == 544 + 4 * 256
    assert pf.ACOUSTIC_TIER_FRAME.frame_bytes(1025) == 544 + 4 * 896


# ---------------------------------------------------------------------------
# Thompson fallout
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nz,cap", [
    (2, 256), (64, 256), (256, 256), (257, 384), (300, 384), (384, 384),
    (385, 512), (512, 512), (600, 768), (1024, 1024)])
def test_the_fallout_capacity_steps(nz, cap):
    assert td.capacity(nz) == cap
    expected = () if cap == 256 else ((td.CLASSIC_DEFINE, cap),)
    assert td.capacity_defines(td.CLASSIC_DEFINE, nz) == expected


def test_the_fallout_refuses_past_its_deepest_capacity_by_name():
    with pytest.raises(ValueError, match="per-thread arrays"):
        td.capacity(1025)


@pytest.mark.parametrize("unit,define", [
    ("thompson", td.CLASSIC_DEFINE),
    ("thompson_aerosol_sed", td.AEROSOL_DEFINE)])
def test_a_deep_capacity_moves_only_the_capacity_line(unit, define):
    """The loader drops the unit's own ``#define <capacity> 256`` and the
    caller's value stands; nothing else of the unit moves."""
    from woof.core.kernels import module_source, module_source_int_defines
    shipped = module_source(unit)
    deep = module_source_int_defines(unit, ((define, 512),))
    assert f"#define {define} 512" in deep
    assert f"#define {define} 256" not in deep
    assert shipped.count(f"#define {define} 256") == 1
    lifted = shipped.replace(f"#define {define} 256",
                             f"/* {define}: set by the caller */")
    assert deep.replace(f"#define {define} 512\n", "", 1) == lifted


@pytest.mark.parametrize("unit,define", [
    ("thompson", td.CLASSIC_DEFINE),
    ("thompson_aerosol_sed", td.AEROSOL_DEFINE)])
def test_deepen_raises_exactly_one_line(unit, define):
    from woof.core.kernels import module_source
    shipped = module_source(unit)
    deep = td.deepen(shipped, define, 768)
    assert deep.count(f"#define {define} 768") == 1
    assert deep.replace(f"#define {define} 768", f"#define {define} 256") == shipped
    with pytest.raises(ValueError, match="deep capacity"):
        td.deepen(shipped, define, 300)
    with pytest.raises(ValueError, match="expected one"):
        td.deepen("no capacity here", define, 512)


def test_the_launcher_bounds_are_the_contract_bounds():
    from woof import physics_vertical_contract as contract
    from woof.core import thompson, thompson_aerosol_sed
    assert thompson.VERTICAL_LEVEL_BOUNDS == contract.THOMPSON_VERTICAL_LEVEL_BOUNDS == (2, 1024)
    assert (thompson_aerosol_sed.VERTICAL_LEVEL_BOUNDS
            == contract.THOMPSON_AEROSOL_VERTICAL_LEVEL_BOUNDS == (2, 1024))
    assert contract.ACOUSTIC_VERTICAL_LEVEL_BOUNDS == (1, ac.MAX_ACOUSTIC_LEVELS)


# ---------------------------------------------------------------------------
# the front door: a 300-level 3 km configuration passes the preparation gate
# ---------------------------------------------------------------------------

def _selection(nz: int, **overrides):
    selected = {
        "nz": nz, "cu_physics": 0, "sf_surface_physics": 3, "mp_physics": 8,
        "bl_pbl_physics": 5, "ra_lw_physics": 4, "ra_sw_physics": 4,
        "sf_sfclay_physics": 5, "ra_rrtmg_variant": "rte-rrtmgp",
    }
    selected.update(overrides)
    return selected


@pytest.mark.parametrize("mp_physics,label", [
    (8, "Thompson microphysics"),
    (28, "Thompson aerosol-aware microphysics")])
@pytest.mark.parametrize("nz", [300, 512, 1024])
def test_a_deep_thompson_mynn_ruc_rrtmgp_column_passes_the_vertical_gate(
        mp_physics, label, nz):
    """The 3 km suite run at 300 levels in the lift's record (Thompson,
    MYNN, RUC, RTE+RRTMGP) passes the gate `woof check` runs."""
    from woof.physics_compat import validate_resolved_physics_vertical_levels
    receipt = validate_resolved_physics_vertical_levels(
        _selection(nz, mp_physics=mp_physics), p_top=5000.0)
    assert any(check["component"] == label for check in receipt["checks"])


def test_a_column_past_the_deepest_tier_is_still_refused_by_the_gate():
    from woof.physics_compat import (
        PhysicsVerticalPreflightError, validate_resolved_physics_vertical_levels)
    with pytest.raises(PhysicsVerticalPreflightError, match="nz <= 1024, got nz=1025"):
        validate_resolved_physics_vertical_levels(_selection(1025), p_top=5000.0)


# ---------------------------------------------------------------------------
# the memory gate prices the capacity a deep column compiles
# ---------------------------------------------------------------------------

def _experiment(nz: int, mp_physics: int):
    from woof.config import RunConfig
    from woof.experiment import experiment_from_run_config
    cfg = RunConfig(nx=8, ny=6, nz=nz, dx=3000.0, dy=3000.0, ztop=20000.0,
                    dt=10.0, run_seconds=10.0, mp_physics=mp_physics)
    return experiment_from_run_config(cfg, datetime(2026, 11, 18, 6))


@pytest.mark.parametrize("nz,frame", [(300, 16896), (512, 22528), (1024, 45056)])
def test_a_deep_classic_thompson_column_is_priced_at_its_capacity(nz, frame):
    from woof.core import preflight as pf
    frames = pf.kernel_local_frame_bytes(_experiment(nz, 8))
    assert frames["thompson"] == frame
    assert frames["acoustic"] == pf.ACOUSTIC_TIER_FRAME.frame_bytes(ac.wphi_level_tier(nz))


def test_a_256_level_thompson_column_prices_what_it_priced_before():
    from woof.core import preflight as pf
    assert pf.kernel_local_frame_bytes(_experiment(256, 8))["thompson"] == 11264
    assert pf.kernel_local_frame_bytes(_experiment(128, 8))["thompson"] == 11264
    assert pf.kernel_local_frame_bytes(_experiment(49, 8))["thompson"] == 2816


# ---------------------------------------------------------------------------
# generated column units: the workspace route above 256 levels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nz,cap", [(1, 64), (64, 64), (65, 128), (256, 256),
                                    (257, 288), (300, 320), (1024, 1024)])
def test_the_generated_unit_capacity_steps(nz, cap):
    from woof.core import column_workspace as cw
    assert cw.capacity(nz) == cap
    assert cw.uses_workspace(nz) == (cap > 256)
    with pytest.raises(ValueError, match="at most 1024"):
        cw.capacity(1025)


@pytest.mark.parametrize("unit", ["thompson_column", "udm", "rcon"])
def test_the_workspace_route_moves_every_column_array_and_nothing_else(unit):
    from woof.core import column_workspace as cw
    from woof.core.kernels import module_source_int_defines
    macro = cw.UNITS[unit]
    shipped = module_source_int_defines(unit, ((macro, 256),))
    deep = module_source_int_defines(unit, cw.unit_defines(unit, 300))
    assert "gpuwm_cws" not in shipped
    declared = shipped.count(f"{macro}]") + shipped.count(f"{macro}+1]")
    assert deep.count("gpuwm_cws(") - 1 >= declared > 0  # one use in the helper itself
    assert "gpuwm_cws_param" in deep and "gpuwm_col0+blockIdx.x" in deep
    # Outside the moved declarations, the entry kernel's two seams and the
    # helper, every line of the unit is the shipped line, in order.
    import difflib
    shipped_lines = shipped.splitlines()
    deep_lines = deep.splitlines()
    helper = deep_lines.index("__shared__ char* gpuwm_cws_shared;")
    helper_end = deep_lines.index("}", helper)
    deep_lines = deep_lines[:helper - 2] + deep_lines[helper_end + 1:]
    removed, added = [], []
    for line in difflib.unified_diff(shipped_lines, deep_lines, lineterm="", n=0):
        if line.startswith(("---", "+++", "@@")):
            continue
        (removed if line.startswith("-") else added).append(line[1:])
    assert removed and added
    def seam(line):
        return (macro in line or "blockIdx.x*blockDim.x+threadIdx.x" in line
                or line.rstrip().endswith((")", ") {")))
    assert [line for line in removed if not seam(line)] == []
    assert [line for line in added if "gpuwm_c" not in line
            and line != f"#define {cw.WORKSPACE_DEFINE} 1"
            and not line.startswith(f"#define {macro} ")] == []


def test_a_deep_generated_unit_is_priced_by_its_workspace():
    from woof.config import RunConfig
    from woof.core import column_workspace as cw
    from woof.core import preflight as pf
    from woof.experiment import experiment_from_run_config
    cfg = RunConfig(nx=200, ny=160, nz=300, dx=3000.0, dy=3000.0, ztop=20000.0,
                    dt=10.0, run_seconds=10.0, mp_physics=27)
    exp = experiment_from_run_config(cfg, datetime(2026, 11, 18, 6))
    assert pf.generated_column_workspace_bytes(exp) == cw.workspace_bytes("udm", 300, 32000) > 0
    assert pf.kernel_local_frame_bytes(exp)["udm"] == pf.GENERATED_WORKSPACE_FRAMES["udm"]
    shallow = experiment_from_run_config(
        RunConfig(nx=200, ny=160, nz=200, dx=3000.0, dy=3000.0, ztop=20000.0,
                  dt=10.0, run_seconds=10.0, mp_physics=27), datetime(2026, 11, 18, 6))
    assert pf.generated_column_workspace_bytes(shallow) == 0
    assert pf.kernel_local_frame_bytes(shallow)["udm"] == 38896 * 4


# ---------------------------------------------------------------------------
# a preparation an earlier release made still resolves
# ---------------------------------------------------------------------------

#: WOOF 1.2.9's registry document (tests/test_registry_physics_identity.py).
DOCUMENT_129 = "82bea593944c76b5851e932b1b8cd1d673f9d7f1f948f7bfa1423231de3efdfd"


@pytest.mark.parametrize("option_id", [
    "thompson-mp8", "thompson-aerosol-mp28", "thompson-graupel-hail-mp38",
    "udm-mp27", "rcon-mp29"])
def test_the_widened_option_is_the_old_option_with_only_its_ceiling_raised(option_id):
    """The 1.2.9 part of each widened option is this build's option with the
    maximum put back to 256: nothing else of it moved, so a preparation made
    under it computes what it did (physics_compat.vertical_bounds_were_widened)."""
    from woof import physics_registry as registry
    option = registry.physics_registry()["components"]["microphysics"]["options"][option_id]
    assert option["compatible_previous_vertical_level_bounds"] == [[2, 256]]
    bounds = option["consumers"]["vertical_level_bounds"]
    assert bounds["maximum"] == 1024
    prior = {**option, "consumers": {**option["consumers"],
                                     "vertical_level_bounds": {**bounds, "maximum": 256}}}
    if option_id == "rcon-mp29":
        # 8a077fd095 (3.0.20): the first run builds RCON's table from WRF's source, where 3.0.15 had the operator
        # supply it; the same size and SHA-256 either way (physics_compat.only_a_table_became_buildable).
        assert [row["regenerable"] for row in option["asset_requirements"]] == [True]
        prior["asset_requirements"] = [{**row, "regenerable": False} for row in option["asset_requirements"]]
    before = registry.recorded_registry_physics_parts({"registry_sha256": DOCUMENT_129})
    name = f"components.microphysics.options.{option_id}"
    assert before[name] == registry.canonical_sha256(registry.strip_registry_documentation(prior))
    assert before[name] != registry.registry_physics_parts()[name]


@pytest.mark.parametrize("prepared_by", ["3.0.15", "3.0.18"])
def test_an_rcon_preparation_an_earlier_release_made_still_resolves(prepared_by):
    """3.0.15 prepared RCON under the 256-level ceiling and a supplied table, 3.0.18 under 1,024 and a supplied
    table; 3.0.20 builds the same table itself.  Neither preparation is refused, and another change to the
    option still is."""
    from copy import deepcopy

    from woof import physics_registry as registry
    from woof.config import RunConfig
    from woof.physics_compat import physics_selection_differences, single_domain_physics_selection

    name = "components.microphysics.options.rcon-mp29"
    config = RunConfig(nx=1, ny=1, nz=50, dx=1.0, dy=1.0, ztop=1.0, dt=1.0, run_seconds=1.0,
                       moist=True, mp_physics=29)
    expected = single_domain_physics_selection(config)
    assert name in expected["registry_physics"]["parts"]
    option = registry.physics_registry()["components"]["microphysics"]["options"]["rcon-mp29"]
    supplied = {**option, "asset_requirements": [{**row, "regenerable": False}
                                                 for row in option["asset_requirements"]]}
    recorded = deepcopy(dict(expected))
    recorded["registry_physics"]["parts"][name] = (
        registry.recorded_registry_physics_parts({"registry_sha256": DOCUMENT_129})[name]
        if prepared_by == "3.0.15" else
        registry.canonical_sha256(registry.strip_registry_documentation(supplied)))
    assert recorded["registry_physics"]["parts"][name] != expected["registry_physics"]["parts"][name]
    assert physics_selection_differences(recorded, expected, settings=config) == []

    other = {**supplied, "asset_requirements": [{**row, "sha256": "0" * 64} for row in supplied["asset_requirements"]]}
    recorded["registry_physics"]["parts"][name] = registry.canonical_sha256(
        registry.strip_registry_documentation(other))
    assert physics_selection_differences(recorded, expected, settings=config) == [
        f"registry physics of {name} (changed)"]
