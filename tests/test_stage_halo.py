"""The split run's halo covers one RK stage when the ranks exchange between stages.

CPU-hermetic: radius arithmetic, the halo the ranked planner and admission
derive, and the configurations that keep the whole-step halo.  Whether the
narrower halo reproduces the one-card forecast byte for byte is
``tests/test_stage_exchange_gpu.py``'s question, on a card.

Breakages these catch:

* a stage radius that silently grows back to the whole step (the speed-up
  gone), or shrinks below the last stage's cone (a wrong forecast near seams);
* the planner, admission and the run disagreeing on the halo, so admission
  prices windows the run does not allocate;
* a configuration whose fields advance inside the step outside the stage
  seam list (chemistry, the fire grid) getting the narrow halo.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from woof.core.streaming import ranked_halo
from tilestream import harness, multigpu, stage_exchange


def _cfg(**overrides):
    return replace(multigpu.forced_config(128, 96), **{**UNLIMITED, **overrides})


#: The ordinary transport: the bare cone of one stage.
UNLIMITED = dict(moist_adv_opt=0, scalar_adv_opt=0)


@pytest.mark.parametrize("ns, stage, step", [(2, 5, 13), (4, 7, 16), (6, 9, 19),
                                             (8, 11, 22), (10, 13, 25)])
def test_stage_radius_is_the_last_stage_cone(ns, stage, step):
    cfg = _cfg(time_step_sound=ns)
    assert harness.stage_halo_radius(cfg) == stage == 3 + ns
    assert harness.halo_radius(cfg) == step


@pytest.mark.parametrize("moist, scalar, beyond", [
    (0, 0, 0), (3, 3, 0), (1, 1, 1), (2, 2, 1), (4, 4, 1), (3, 4, 1), (4, 3, 1)])
def test_a_limited_transport_reads_one_cell_beyond_the_last_stage(moist, scalar, beyond):
    """The limiter scales a face's flux by the content of the cell it leaves, so the first owned
    column beside a seam hangs on that cell's far face too."""
    cfg = _cfg(time_step_sound=8, moist_adv_opt=moist, scalar_adv_opt=scalar)
    assert harness.stage_halo_radius(cfg) == 3 + 8 + beyond
    assert harness.halo_radius(cfg) == 22
    # The updraft-helicity stencil reads winds, which no limiter touches: the wider of the two.
    from woof.core.uh_diag import UH_DIAGNOSTIC_HALO_CELLS
    assert harness.stage_halo_radius(replace(cfg, nwp_diagnostics=1)) == 3 + 8 + UH_DIAGNOSTIC_HALO_CELLS


def test_the_default_transport_is_a_limited_one():
    from woof.config import LIMITED_TRANSPORT, RunConfig
    fields = RunConfig.__dataclass_fields__
    assert {fields[name].default for name in ("moist_adv_opt", "scalar_adv_opt")} <= LIMITED_TRANSPORT


def test_stage_radius_pays_the_same_widening_consumers_as_the_step():
    base = _cfg(time_step_sound=4)
    uh = replace(base, nwp_diagnostics=1)
    from woof.core.uh_diag import UH_DIAGNOSTIC_HALO_CELLS
    assert harness.stage_halo_radius(uh) == 7 + UH_DIAGNOSTIC_HALO_CELLS
    kf = replace(base, cu_physics=1, kfeta_trigger=2)
    assert harness.stage_halo_radius(kf) == 9
    with pytest.raises(ValueError, match="even"):
        harness.stage_halo_radius(replace(base, time_step_sound=5))


def test_ranked_halo_is_one_stage_plus_seam_fiction():
    cfg = _cfg(time_step_sound=4, use_adaptive_time_step=False)
    assert cfg.specified
    fiction = int(cfg.spec_zone)
    assert ranked_halo(cfg) == 3 + 4 + fiction
    assert ranked_halo(cfg, stage_exchange=False) == harness.halo_radius(cfg) + fiction
    assert multigpu.forced_halo(cfg, stage_exchange=True) == 3 + 4 + fiction
    assert multigpu.forced_halo(cfg) == harness.halo_radius(cfg) + fiction
    assert stage_exchange.required_halo(cfg, stage_exchange=True) == 3 + 4 + fiction
    assert stage_exchange.required_halo(cfg, stage_exchange=False) == multigpu.forced_halo(cfg)


def test_ranked_halo_reserves_the_adaptive_acoustic_ceiling():
    """An adaptive run reserves the acoustic count of its largest step, map factor included."""
    from woof.core.adaptive_clock import acoustic_step_ceiling
    cfg = _cfg(dx=6000.0, dy=6000.0, dt=36.0, time_step_sound=4,
               use_adaptive_time_step=True, max_time_step=72, min_time_step=12,
               starting_time_step=36)
    for factor in (1.0, 1.2):
        ns = acoustic_step_ceiling(cfg, factor)
        assert ns > 4
        assert ranked_halo(cfg, max_map_factor=factor) == 3 + ns + 1
        assert ranked_halo(cfg, max_map_factor=factor, stage_exchange=False) == (
            10 + 3 * ns // 2 + 1)


@pytest.mark.parametrize("overrides, why", [
    (dict(ifire=2), "fire grid"),
    (dict(chem_sets="smoke"), "chemistry species"),
])
def test_fields_outside_the_stage_seam_keep_the_whole_step_halo(overrides, why):
    from types import SimpleNamespace
    cfg = _cfg(time_step_sound=4, use_adaptive_time_step=False)
    assert stage_exchange.refusal(cfg) is None
    probe = SimpleNamespace(**{**dict(chem_sets="", ifire=0), **overrides})
    reason = stage_exchange.refusal(probe)
    assert reason is not None and why in reason


def test_the_stage_seam_list_is_pinned_member_by_member():
    """stage_arrays on a state carrying every kind of member: the exact key set.  The breakage
    this prevents: a member dropped from the stage seam that the rank gate cannot see (its
    configuration runs emdiv = 0 and the subprocess's strict masses moved nothing there) but
    that changes a real forecast next to every seam: without acoustic_mudf 323 field-frames
    moved on the 3 km mp 8 suite, without the strict carried masses 256 on the HRRR route."""
    from types import SimpleNamespace
    fields = {name: object() for name in stage_exchange.DRY_STAGE_FIELDS}
    moist = {"qv": object(), "qc": object(), "qr": object(), "nr": object()}
    scratch = {"acoustic_mudf": object(), "wrf_exact_muts": object(),
               "acoustic_wrf_muts": object(), "smag_km": object()}
    state = SimpleNamespace(**fields, **moist, tke=object(), _scratch=scratch,
                            _scheme_base_fields=("qv", "qc", "qr", "nr"))
    got = stage_exchange.stage_arrays(state)
    assert set(got) == ({f"state/{name}" for name in stage_exchange.DRY_STAGE_FIELDS}
                        | {"state/qv", "state/qc", "state/qr", "state/nr", "state/tke",
                           "scratch/acoustic_mudf", "scratch/wrf_exact_muts",
                           "scratch/acoustic_wrf_muts"})
    assert stage_exchange.STAGE_SCRATCH == ("acoustic_mudf", "wrf_exact_muts",
                                            "acoustic_wrf_muts")
    assert got["scratch/acoustic_mudf"] is scratch["acoustic_mudf"]


@pytest.mark.parametrize("overrides", [dict(chem_sets="smoke"), dict(ifire=2, sr_x=4, sr_y=4)],
                         ids=["chem", "fire"])
def test_a_refused_configuration_is_priced_at_the_whole_step_halo(overrides):
    """ranked_halo(cfg) with its default stage flag follows refusal(): the planner, admission
    and heat reservation call it that way.  The breakage this prevents: a chemistry or fire run
    priced and planned at the stage halo while its ranks allocate the whole-step halo."""
    base = _cfg(time_step_sound=4, use_adaptive_time_step=False)
    try:
        cfg = replace(base, **overrides)
    except Exception as error:          # noqa: BLE001 - a configuration this grid refuses
        pytest.skip(f"{overrides}: {error}")
    assert stage_exchange.refusal(cfg) is not None
    assert ranked_halo(cfg) == ranked_halo(cfg, stage_exchange=False)
    assert ranked_halo(cfg) > ranked_halo(base)


def test_the_decision_prices_the_halo_its_road_allocates():
    """ranked_decision takes the stage flag: the sequential road (one thread, no stage seam)
    is decided at the whole-step halo it allocates, the threaded road at the stage halo."""
    from woof.core.devices import DeviceOptions
    from woof.core.streaming import ranked_decision
    cfg = _cfg(time_step_sound=4, use_adaptive_time_step=False)
    options = DeviceOptions(count=2, ids=(0, 0))
    assert ranked_decision(cfg, options).halo == ranked_halo(cfg)
    assert ranked_decision(cfg, options, stage_exchange=False).halo == (
        ranked_halo(cfg, stage_exchange=False))
    import inspect
    from tilestream import ranks_gate
    assert 'stage_exchange=(mode == "threads")' in inspect.getsource(ranks_gate.integrate)


def test_forced_plan_check_follows_the_stage_radius():
    cfg = _cfg(time_step_sound=4, use_adaptive_time_step=False)
    halo = multigpu.forced_halo(cfg, stage_exchange=True)
    specs = multigpu.plan_split(cfg.nx, cfg.ny, halo, gx=2, periodic=False)

    class _Zones:
        spec_zone = cfg.spec_zone
        relax_zone = cfg.relax_zone

    multigpu.validate_forced_plan(cfg, specs, halo, _Zones(), stage_exchange=True)
    with pytest.raises(multigpu.MultiGPUError, match="forced-decomposition radius"):
        multigpu.validate_forced_plan(cfg, specs, halo, _Zones())
    with pytest.raises(multigpu.MultiGPUError, match=r"dependency radius 7 \+ seam fiction 1"):
        multigpu.validate_forced_plan(cfg, specs, halo - 1, _Zones(), stage_exchange=True)
