"""Checkpoint routing and committed block state on the two full-step paths."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof.hex.drivers import fullstep_lts_forecast_v841 as forecast
from woof.hex.drivers import fullstep_lts_restart_v841 as restart
from woof.hex.mpasphys import features_v842, lts_v842, samehost_v842
from woof.hex.mpasphys.checkpoint_v842 import CheckpointRoute
from woof.hex.mpasphys.moving_v842 import MovingRoute


@pytest.mark.parametrize("resume", [False, True])
def test_native_split_stays_on_classes(monkeypatch, resume):
    args = NS(fullstep_local_timestep=True, fullstep_lts_mode="active", samehost_devices="0,1")
    route = CheckpointRoute(fixed_mesh=True, cli_restart=resume, checkpoint_seconds=(3600,))
    monkeypatch.setattr(lts_v842, "run_lts_classes", lambda *a, moving: ("classes", moving))
    monkeypatch.setattr(samehost_v842, "run_samehost_ranks", lambda *a, moving: ("fixed", moving))
    def dispatch(selected):
        return features_v842.run_native_dynamics(args, None, None, None, [], None, 0, 7200, 18, 400,
                                                None, moving=selected)
    assert dispatch(route) == ("classes", route)
    moving = MovingRoute()
    assert dispatch(moving) == ("fixed", moving)
    args.fullstep_local_timestep = False
    assert dispatch(route) == ("fixed", route)


def test_column_split_passes_seals_to_blocks(monkeypatch, tmp_path):
    from woof.hex import fullstep_lts_admission as admission, physics_backend_admission as backends
    monkeypatch.setattr(admission, "admit_mesh_rates", lambda *a, **k: (np.array([1, 2]), {}))
    monkeypatch.setattr(backends, "resolve_backend", lambda name: NS(batch_module="woof.core.mpas_column_batch"))
    monkeypatch.setattr(forecast, "_execute_multi", lambda *a, **k: k["cycling"])
    host = dict(config=NS(config_dt=18, config_number_of_sub_steps=6, config_scalar_advection=True),
                prepared=NS(mesh=None, state=None, saved_diagnostics=None, vertical=None),
                constructor_values=dict(radiation_seconds=1800))
    schedule = dict(capture_steps=[0, 400], steps=400)
    def run(**cycling):
        return forecast.execute_fullstep_lts(NS(proof=None), native_execute=None, policy={}, host=host,
            schedule=schedule, cache_root=tmp_path, output_root=tmp_path, arwen_checkout=None,
            source_receipt=None, authority_receipt=None, fingerprint_every=None, devices=(0, 1), cycling=cycling)
    assert run(checkpoint_steps=[200]) == {"checkpoint_steps": [200]}
    assert run(restart_from="seal.pkl") == {"restart_from": "seal.pkl"}
    with pytest.raises(ValueError, match="checkpoint at base step 199"):
        run(checkpoint_steps=[199])
    with pytest.raises(ValueError, match="analysis|DA"):
        run(da_analysis="file")


class DeviceArray(np.ndarray):
    def set(self, value):
        self[...] = value


def device_state():
    def arrays(names, base):
        return {name: np.array([base + n], dtype="f4").view(DeviceArray) for n, name in enumerate(names)}
    stream = NS(synchronize=lambda: None)
    cp = NS(ndarray=DeviceArray, asnumpy=lambda x: x.copy(),
            cuda=NS(Device=nullcontext, get_current_stream=lambda: stream))
    lanes = {d: NS(dirty=[(0, "state", 0)], **arrays((*restart._ACTIVE_ARRAYS, "G_s", "hold"), 10*d))
             for d in range(2)}
    blocks = [NS(gid=i, device=d, **arrays(restart._CLASS_SCALAR_ARRAYS, 30+i*10))
              for i, d in enumerate((0, 1, 0))]
    return NS(cp=cp, ntr=1, lanes=lanes, blocks=blocks, n_classes=2, tick=36, class_tick=[36, 36],
              start_seconds=0, registers_empty=lambda: True)


def test_native_block_interface_roundtrip(tmp_path):
    active = device_state()
    path = tmp_path / "interface.pkl"
    lts_v842.seal_interface(path, active, identity={"x": 1}, model_seconds=36, valid_time="test")
    seal = lts_v842.load_interface(path)
    active.tick = 0
    active.lanes[1].G_edge.fill(-1)
    active.lanes[0].hold.fill(-1)
    active.blocks[2].reserve.fill(-1)
    restart.restore_interface(active, seal, interface=True)
    assert active.lanes[1].G_edge.item() == 12
    assert active.lanes[0].hold.item() == 4
    assert active.blocks[2].reserve.item() == 50
    assert active.tick == 36 and active.class_tick == [36, 36]
    assert not any(lane.dirty for lane in active.lanes.values())
    active.blocks.pop()
    with pytest.raises(ValueError, match="block"):
        restart.restore_interface(active, seal, interface=True)


def test_column_block_checkpoint_requires_identical_owners():
    active = device_state()
    wall = dict(n_local_cells=2, n_local_edges=2, n_owned_cells=1, n_owned_edges=1)
    blocks, stacks, visits = [], [], []
    for block in active.blocks:
        gid = block.gid
        layout = NS(**wall, cell_l2g=[gid, (gid+1) % 3], edge_l2g=[gid, (gid+1) % 3])
        block.tables = NS(gid=gid, rank=block.device, device=block.device, layout=layout,
                          rate=2 if gid == 0 else 1, index=int(gid != 0))
        block.index, block.rate = block.tables.index, block.tables.rate
        blocks.append(block.tables)
        data = np.arange(3, dtype=np.float32) + gid
        state = NS(time_seconds=36, rho=data, rho_theta=data, rho_u=data, rho_w=data, scalars=data)
        saved = NS(**{key: data for key in restart._SAVED})
        driver = NS(cp=active.cp, atmosphere=NS(state=state, saved=saved))
        stacks.append(dict(driver=driver, backend=NS(restart_state=lambda i=gid: dict(owner=i))))
    active.plan = NS(classes=blocks[:2])
    active.bplan = NS(devices=(0, 1), blocks=blocks)
    def rank(gid, device):
        visits.append((gid, device))
        return nullcontext()
    rates = np.array([2, 1, 1])
    when = "2026-01-01_00:00:36"
    payload = restart.download_checkpoint(
        active=active, stacks=stacks, forcing=[None]*3, class_calls=[{"steps": 1}]*3,
        step=2, label="test", valid_time=when, base_dt=18., top=2, rates=rates,
        n_cells=3, n_edges=3, global_state={}, physics_scope=NS(rank=rank))
    assert visits == [(0, 0), (1, 1), (2, 0)]
    assert payload["classes"][2]["backend_state"]["owner"] == 2
    assert payload["classes"][2]["state"]["rho"].tolist() == [2., 3.]
    def validate():
        return restart.validate_checkpoint(
            payload, base_dt=18., top=2, rates=rates, plan=active.plan,
            n_cells=3, schedule=dict(steps=4, valid_times={2: when}), bplan=active.bplan)
    assert validate() == 2
    blocks[2].layout.cell_l2g.reverse()
    with pytest.raises(ValueError, match="block partition"):
        validate()
    blocks[2].layout.cell_l2g.reverse()
    payload["classes"][2]["state"]["time_seconds"] += 18
    with pytest.raises(ValueError, match="committed time"):
        validate()
    payload["clock"]["class_tick"][0] = 0
    with pytest.raises(ValueError, match="committed clock"):
        restart.restore_interface(active, payload, interface=True)


def test_bound_fixed_region_runs_native_lts(tmp_path):
    args = NS(lbc_dir=tmp_path, samehost_devices="0,1", fullstep_local_timestep=True, fullstep_lts_mode="active")
    layout = NS(dimensions=dict(nCells=12, nCellsSolve=10), configs=dict(config_apply_lbcs=True))
    route = CheckpointRoute(fixed_mesh=True, checkpoint_seconds=(3600,))
    assert lts_v842.admission_refusal(args, layout, NS(), route) is None
    assert lts_v842.admission_refusal(args, layout, NS(), None) is None
    assert "limited-area" in lts_v842.admission_refusal(args, layout, NS(), MovingRoute())
    args.lbc_dir = None
    assert "limited-area" in lts_v842.admission_refusal(args, layout, NS(), route)


def test_class_checkpoint_is_not_a_moving_boundary():
    route = CheckpointRoute(fixed_mesh=True, checkpoint_seconds=(3600,))
    hooks = lts_v842.ClassMoving(NS(), dict(route=route, control=None), [], NS(),
                                 board=NS(), rate=2, top=4, base_dt=18, alarm_phase=None)
    assert hooks.fixed_mesh


def test_restored_block_cost_counts_only_new_calls(tmp_path, monkeypatch):
    """Run one resumed macro through the block driver with CPU stand-ins for the two kernels."""
    import pickle
    import sys
    from woof.hex import (cuda_backend, cuda_fullstep_lts_multi, fullstep_lts_admission,
                         fullstep_lts_blocks, fullstep_lts_classes, tc_flux, uh_layers)
    from woof.hex.drivers import samehost_physics_scope_v841 as scope

    cp = device_state().cp
    cp.get_default_memory_pool = lambda: NS(total_bytes=lambda: 0)
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr(cuda_backend, "require_cuda", lambda **kw: None)
    monkeypatch.setattr(cuda_backend, "KernelCache", lambda **kw: None)
    monkeypatch.setattr(uh_layers, "attach_rank", lambda *a, **kw: None)
    resources = NS(rank=lambda *a: nullcontext(), receipt=dict)
    monkeypatch.setattr(scope, "scoped_physics_resources", lambda: nullcontext(resources))
    rates = np.array([2, 1])
    blocks = [NS(gid=i, rank=i, device=0, index=i, rate=r, step_length=r,
                 exchanger=NS(round_physics_candidate=None, round_phase_one=None),
                 layout=NS(_global_cells=2, n_owned_cells=1, n_local_cells=1,
                           n_owned_edges=2, cell_l2g=np.array([i]))) for i, r in enumerate(rates.tolist())]
    plan = NS(classes=blocks, receipt=dict)
    monkeypatch.setattr(fullstep_lts_admission, "metric_lengths", lambda mesh: (None,))
    monkeypatch.setattr(fullstep_lts_classes, "build_class_plan", lambda **kw: plan)
    monkeypatch.setattr(fullstep_lts_blocks, "blocks_per_class", lambda *a, **kw: (1, 1))
    monkeypatch.setattr(fullstep_lts_blocks, "build_block_plan", lambda *a, **kw: NS(blocks=blocks, receipt=dict))
    active = NS(blocks=blocks, planes_per_step=1, registers_empty=lambda: True, receipt=dict,
                totals=lambda: dict(dry_mass=1.), close=lambda: None, ranks=NS(call=lambda f: (f(0), f(1))))

    def advance(top):
        for block in blocks:
            for step in range(2, 2 + top, block.rate):
                block.step_start_tick = step
                active.stepper(block)

    active.advance_macro = advance
    monkeypatch.setattr(cuda_fullstep_lts_multi, "FullStepLtsMulti", lambda *a, **kw: active)
    seal = tmp_path / "checkpoint.pkl"
    entries = [dict(class_calls=dict(steps=2 // b.rate, radiation=0, radiation_times_seconds=[],
                                    surface_pbl=0, cumulus=0),
                    state={}, backend_state=b.gid, gf_dynamics_tendencies=None) for b in blocks]
    seal.write_bytes(pickle.dumps(dict(valid_time="2026-01-01_00:00:36", classes=entries)))
    monkeypatch.setattr(restart, "validate_checkpoint", lambda *a, **kw: 2)
    monkeypatch.setattr(restart, "class_restart_state", lambda state: (state, {}))
    monkeypatch.setattr(restart, "restore_interface", lambda *a, **kw: None)
    monkeypatch.setattr(forecast, "class_physics_host", lambda host, *a, **kw: host)
    monkeypatch.setattr(forecast, "class_composite_step", lambda **kw: (NS(surface_updates={}), None))
    monkeypatch.setattr(tc_flux, "final_receipt", lambda backend, steps: dict(steps=steps))
    backend = NS(_seam=NS(_driver=NS(tc_surface=True)), step_receipt=dict)
    driver = NS(horizontal=NS(ncells=1, nedges=2), cache=None)
    proof = NS(sha256_file=lambda p: "", gpu_memory_admission=lambda *a, **kw: {},
               _static_output_fields=lambda host: {}, _previous_surface_updates=lambda *a: {},
               _construct_device_stack=lambda **kw: dict(driver=driver, backend=backend, physics_geometry=None))
    runner = NS(proof=proof, _pin_for_run=lambda *a: {}, _backend_builder=lambda *a: None,
                step_health_gate=lambda *a: dict(vertical_velocity_abs_max=0.))
    mesh = NS(area_cell=np.ones(2), arrays=dict(cellsOnCell=[], nEdgesOnCell=[], cellsOnEdge=[], cellsOnVertex=[],
                                                latCell=[0., 1.], lonCell=[0., 1.], areaCell=np.ones(2)))
    host = dict(config=NS(config_dt=18), prepared=NS(mesh=mesh, vertical=NS(dzw=[1.])),
                constructor_values=dict(landmask=None), surface_accumulators=[], scalar_names=[])
    run = forecast._execute_multi(
        runner, policy={}, host=host, schedule=dict(steps=4, capture_steps=[], labels={}),
        cache_root=tmp_path, output_root=tmp_path, arwen_checkout=None, stop_on_refusal=False,
        required_free_bytes=1, rates=rates, rate_info={}, clock={}, devices=(0, 0),
        cycling=dict(restart_from=seal))
    assert run["jedi_contract"]["start_step"] == 2
    assert [b["steps"] for b in run["fullstep_lts"]["block_physics"]] == [2, 4]
    assert [b["receipt"]["steps"] for b in run["fullstep_lts"]["tc_flux_by_block"]] == [1, 2]


def test_regional_flux_carry_is_in_block_checkpoint():
    active = device_state()
    block = active.blocks[1]
    block.budget_mass = np.array([[3., 9.]]).view(DeviceArray)
    block.budget_theta = np.array([[30., 90.]]).view(DeviceArray)
    payload = dict(clock=dict(start_seconds=0., tick=36, class_tick=[36, 36]),
                   interface=restart.block_interface(active))
    block.budget_mass.fill(0.)
    block.budget_theta.fill(0.)
    restart.restore_interface(active, payload, interface=True)
    assert block.budget_mass.tolist() == [[3., 9.]]
    assert block.budget_theta.tolist() == [[30., 90.]]
    del payload["interface"]["blocks"][1]["budget_mass"]
    with pytest.raises(ValueError, match="incomplete"):
        restart.restore_interface(active, payload, interface=True)


def test_regional_flux_carry_is_restored_on_one_card():
    cp = device_state().cp
    names = (*restart._ACTIVE_ARRAYS, *restart._REGISTERS, "budget_mass", "budget_theta")
    active = NS(classes=[NS()], cp=cp, scalars=None,
                **{name: np.zeros(2).view(DeviceArray) for name in names})
    values = {name: np.full(2, 1.) for name in (*restart._ACTIVE_ARRAYS, "budget_mass", "budget_theta")}
    checkpoint = dict(clock=dict(start_seconds=0., tick=2, class_tick=[2]), interface=values, scalar_interface=None)
    restart.restore_interface(active, checkpoint, interface=True)
    assert active.budget_mass.tolist() == [1., 1.]
    assert active.budget_theta.tolist() == [1., 1.]


def test_regional_flux_is_captured_after_third_stage():
    from woof.hex.cuda_fullstep_lts_multi import FullStepLtsMulti

    launches = []
    def launch(name, count, args):
        if count:
            launches.append((name, count, args))

    empty = np.empty(0, dtype="i4")
    engine = NS(nlev=2, match_theta=False, acoustic_substeps=1, _publish_trajectory=lambda *a: None)
    lane = NS(run=launch, flux_record=None, reg_mass_fine=np.zeros((2, 1)), reg_theta_fine=None,
              reg_mass_coarse=np.zeros((2, 1)), reg_theta_coarse=None)
    driver = NS(_launch=lambda *a: None, _recover_candidate=lambda *a: (None, None, "flux"),
                atmosphere=NS(mesh=NS(dv_edge="length")))
    block = NS(lane=lane, driver=driver, fine_edge=empty, fine_cells=empty, fine_slot=empty,
               coarse_edge=empty, coarse_cells=empty, coarse_slot=empty, n_local_cells=3, n_local_edges=4,
               cell_stride=4, edge_stride=5,
               step_start_tick=0, step_length=1, split_seconds=6., exchanger=NS(split=0),
               budget_edge=np.array([1]), budget_cells=np.array([0, 1]), budget_slot=np.array([0]),
               budget_mass=np.zeros((2, 1)), budget_theta=np.zeros((2, 1)))
    FullStepLtsMulti._attach_capture(engine, block)
    for stage in (1, 2, 3):
        block.theta_flux3 = "theta"
        driver._recover_candidate(NS(rho_u="u"), NS(theta_m="theta_m"), None, stage, 1, None)
    assert len(launches) == 1
    name, count, args = launches[0]
    assert (name, count) == ("lts_capture", 2)
    assert args[2:4] == (4, 5)
    assert args[-2] is block.budget_mass and args[-1] is block.budget_theta
    assert args[10] == "flux"


@pytest.mark.parametrize("pad", [0, 1])
def test_padded_block_halo_work_excludes_extra_row_but_uses_device_pitch(pad):
    from woof.hex.cuda_fullstep_lts_multi import FullStepLtsMulti

    calls = []
    mail = np.empty((1, 1, 2, 4))
    lane = NS(run=lambda name, count, args: calls.append((name, count, args)), dirty=[],
              G_cell=mail, G_edge=mail, G_s=mail)
    b = NS(gid=2, lane=lane, n_local_cells=3, n_local_edges=5, n_owned_cells=2, n_owned_edges=3,
           halo_cell_mail=None, halo_edge_mail=None, halo_cell_class=None, halo_edge_class=None,
           pub_cell_local=np.array([1]), pub_cell_mail=None, cell_stride=3 + pad, edge_stride=5 + pad)
    engine = NS(nlev=2, ntr=1)
    FullStepLtsMulti._fill_perturbation(engine, b, NS(rho_pp=None, rtheta_pp=None, ru_p=None), None, None)
    FullStepLtsMulti._fill_scalars(engine, b, None, None, None)
    FullStepLtsMulti._publish_scalars(engine, b, None, 0)
    assert [(count, args[2]) for _, count, args in calls[:2]] == [(2, 3 + pad), (4, 5 + pad)]
    assert [(count, args[3]) for _, count, args in calls[2:]] == [(2, 3 + pad), (2, 3 + pad)]


@pytest.mark.parametrize("pad", [0, 1])
def test_padded_block_transport_reserve_and_velocity(pad):
    from woof.hex.cuda_fullstep_lts_multi import FullStepLtsMulti

    calls = {}
    lane = NS(run=lambda name, count, args: calls.update({name: args}), reg_mass_fine=None)
    atmosphere = NS(mesh=NS(dv_edge=None), state=NS(rho=None, rho_u=None, scalars=None),
                    saved=NS(normal_velocity=None))
    b = NS(lane=lane, driver=NS(atmosphere=atmosphere), index=0, n_local_cells=3, n_local_edges=5,
           cell_stride=3 + pad, edge_stride=5 + pad, n_cap_owned=1, cap_cell=None, cap_area=None,
           expect_mass_flux=True, packet_edge_list=np.array([0]), packet_slot=None, step_seconds=1.,
           vertical=(None,) * 6, reserve=None, content_start=None, air_start=None)
    engine = NS(nlev=2, ntr=1, n_classes=1, nslots=1)
    FullStepLtsMulti._on_split_flux(engine, b, (2, 5 + pad, None, None, np.empty((2, 5 + pad))))
    FullStepLtsMulti._on_low_order(engine, b, (1, 2, 3 + pad, 5 + pad, 7) + (None,) * 7)
    FullStepLtsMulti._reserve_set(engine, b)
    FullStepLtsMulti._edge_velocity(engine, b, np.array([0]), None)
    assert not b.expect_mass_flux and b.vertical is None
    assert calls["lts_accept_mass_flux"][2] == 5 + pad
    assert calls["lts_reserve_set"][3] == 3 + pad
    assert calls["lts_edge_velocity"][2:4] == (3 + pad, 5 + pad)
