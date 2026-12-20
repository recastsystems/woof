"""`woof check` and the pre-run gate admit a split tree at the cut its birth takes (fix/3018-split-cut-fits-parents).

THE BREAKAGE THIS PREVENTS (published 3.0.17, 18 Dec 2026): the 200 m Kentucky tree (2 March 2012;
d01 9 km, d02 3 km, d03 1 km resident, d04 200 m 1505 x 1135 x 118 born at 16Z and split on two cards) with
`[devices] count = 2, domains = [4]` and no `shares`.  On two 96 GB cards (94.4 GiB free each) a plain `woof run`
and `woof check` priced only the even cut, refused it ("card 0: REFUSED ... 113.06 GiB; needs 3 cards") and the
user hit a wall that only `--no-memory-gate` and hand-written shares got past; the run at shares 0.44/0.56 then
passed on the box.  Two things kept every two-card cut refused: the even cut was the only one priced, and the
resident grids were priced one by one (each with its own scratch arena and pool) although the tree runner builds
one arena for them all.  Fails on 3.0.17 (no fit_tree_cut).

The card figures below are the ones the ledger box recorded on 18 and 19 Dec 2026 (two 96 GB cards, fast
numerics): the gate's free memory, and the free memory at the d04 birth.
"""
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.core.devices import DeviceOptions

ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30
BUDGET = int(94.4 * GIB)
#: Free memory each card reported at admission and at the d04 birth.
AT_START = {0: 101451431936, 1: 101453529088}
AT_BIRTH = {0: int(76.55 * GIB), 1: int(94.48 * GIB)}
SCHEDULE = dict(forcing_intervals=5, forcing_interval_seconds=3600.0)
#: A 96 GB card's shader census, as the probe reports it.
PROFILE = {"name": "NVIDIA RTX PRO 6000", "multiprocessor_count": 188,
           "max_threads_per_multiprocessor": 1536, "default_stack_limit_bytes": 1024}

_TREE = """
[experiment]
name = "les200_kentucky_20120302"
start_time = 2012-03-02T12:00:00
run_seconds = 14580.0
feedback = 0
smooth_option = 0
blend_width = 5
spec_bdy_width = 5
restart_interval_s = 86400.0

[projection]
map_proj = "lambert"
ref_lat = 37.6732
ref_lon = -84.1135
truelat1 = 30.0
truelat2 = 60.0
stand_lon = -82.41

[shared]
nz = 118
ztop = 20600.0
p_top = 5000.0
hybrid_opt = 2
etac = 0.2
base_temp = 290.0
time_step_sound = 4
emdiv = 0.01
hypsometric_opt = 2
h_sca_adv_order = 5
smdiv = 0.1
moist_adv_opt = 1
w_damping = 1
damp_opt = 3
zdamp = 5000.0
dampcoef = 0.2
khdif = 0.0
kvdif = 0.0
spec_zone = 1
relax_zone = 4
bldt = 0.0
moist = true
moist_cq = true
top_lid = true
epssm = 0.5
mp_physics = 8
ra_physics = 0
ra_lw_physics = 4
ra_sw_physics = 4
wrf_rrtmg_compatibility = "wrf-rrtmg-4-4-to-rte-rrtmgp-v2"
ra_rrtmg_variant = "rte-rrtmgp"
sf_sfclay_physics = 91
sf_surface_physics = 2
num_soil_layers = 4
bl_pbl_physics = 1
km_opt = 4
diff_6th_opt = 2
diff_6th_slopeopt = 1
terrain_opt = 1
map_proj = 1
nwp_diagnostics = 1
gsd_diagnostics = 1

[[domain]]
grid_id = 1
parent_id = 0
i_parent_start = 1
j_parent_start = 1
parent_grid_ratio = 1
parent_time_step_ratio = 1
nx = 201
ny = 181
time_step = 45
dx = 9000.0
specified = true
nested = false
history_interval_s = 3600.0
radt = 9.0
cu_physics = 1
cudt_minutes = 6.0
diff_6th_factor = 0.12

[[domain]]
grid_id = 2
parent_id = 1
i_parent_start = 51
j_parent_start = 46
parent_grid_ratio = 3
parent_time_step_ratio = 3
nx = 303
ny = 273
specified = false
nested = true
history_interval_s = 3600.0
radt = 5.0
cu_physics = 0
diff_6th_factor = 0.1

[[domain]]
grid_id = 3
parent_id = 2
i_parent_start = 85
j_parent_start = 82
parent_grid_ratio = 3
parent_time_step_ratio = 3
nx = 405
ny = 333
specified = false
nested = true
history_interval_s = 900.0
radt = 5.0
cu_physics = 0
diff_6th_factor = 0.1
output = { preset = "severe" }

[[domain]]
grid_id = 4
parent_id = 3
i_parent_start = 53
j_parent_start = 54
parent_grid_ratio = 5
parent_time_step_ratio = 5
nx = 1505
ny = 1135
specified = false
nested = true
spawn = { trigger = "time", at_s = 14400.0 }
history_interval_s = 90.0
radt = 5.0
cu_physics = 0
diff_6th_factor = 0.1
km_opt = 2
bl_pbl_physics = 0
c_k = 0.15
mix_isotropic = 1
mix_upper_bound = 0.1
isfflx = 1
inflow_perturbation = true
inflow_perturbation_seed = 20120302
inflow_perturbation_amplitude_scale = 1.0
inflow_perturbation_faces = "inflow"

[devices]
count = 2
ids = [0, 1]
domains = [4]
"""


@pytest.fixture(autouse=True)
def _a_gpuwm_process(monkeypatch):
    """Every WOOF-ArWen door enters the fast defaults, whose work planes are priced."""
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    from woof.experiment import load_experiment
    path = tmp_path_factory.mktemp("les200") / "les200_two_cards.toml"
    path.write_text(_TREE)
    return load_experiment(path)


def test_the_200m_tree_on_two_96gb_cards_is_admitted_at_the_weighted_cut(tree):
    from woof.core.devices_memory import devices_gate, estimate_devices_tree, fit_tree_cut
    budgets = {0: BUDGET, 1: BUDGET}
    pricing = dict(vram_gib=95.6)
    even = estimate_devices_tree(tree, **pricing)
    assert even["split_grid_ids"] == [4]
    rows = {row["card"]: row for row in even["cards"]}
    # d01-d03 are priced as the one tree the runner builds on card 0, not grid by grid.
    assert rows[0]["resident_tree_shared_credit_bytes"] > 10 * GIB
    # The even cut still does not fit beside the parents ...
    gate = devices_gate(even, budgets=budgets)
    assert gate["refuse"] and "card 0: REFUSED" in gate["verdict"]
    # ... so the tree is cut by the memory left on each card and admitted there.
    cut, fitted = fit_tree_cut(tree, even, budgets, **pricing)
    assert cut is not tree and cut.devices.shares is not None
    assert cut.devices.shares[0] < cut.devices.shares[1]
    assert (cut.devices.count, cut.devices.ids, cut.devices.domains) == (2, (0, 1), (4,))
    assert fitted["options"]["shares"] == list(cut.devices.shares)
    assert fitted["fitted_cut"]["shares"] == list(cut.devices.shares)
    gate = devices_gate(fitted, budgets=budgets)
    assert not gate["refuse"], gate["verdict"]
    assert [row["admission"] for row in gate["devices"]["cards"]] == ["ADMITTED", "ADMITTED"]
    assert "cut by the memory left on each card: shares = " in gate["verdict"]
    priced = {row["card"]: row for row in fitted["cards"]}
    assert all(priced[card]["total_bytes"] <= BUDGET for card in (0, 1))
    assert priced[0]["grids"][4] < rows[0]["grids"][4] < priced[1]["grids"][4]


def test_given_shares_a_fitting_cut_and_unmeasured_cards_are_kept():
    from woof.core.devices_memory import fit_tree_cut
    options = DeviceOptions(count=2, ids=(0, 1), domains=(4,))
    estimate = {"split_grid_ids": [4], "grids": [{"grid_id": 4, "road": "split", "grid": [1, 2]}],
                "cards": [{"card": 0, "total_bytes": 90 * GIB, "grids": {1: 20 * GIB, 4: 70 * GIB}},
                          {"card": 1, "total_bytes": 70 * GIB, "grids": {4: 70 * GIB}}]}
    exp = SimpleNamespace(devices=options)
    assert fit_tree_cut(exp, estimate, {0: 96 * GIB, 1: 96 * GIB}) == (exp, estimate)
    assert fit_tree_cut(exp, estimate, None) == (exp, estimate)
    assert fit_tree_cut(exp, estimate, {0: 80 * GIB}) == (exp, estimate)
    given = SimpleNamespace(devices=replace(options, shares=(50.0, 50.0)))
    assert fit_tree_cut(given, estimate, {0: 80 * GIB, 1: 96 * GIB}) == (given, estimate)


class _Cards:
    """A stand-in CUDA runtime: two cards with the given free memory, one selected at a time."""

    def __init__(self, free, monkeypatch, *, multiprocessors=188):
        import woof.ingest.ranked_spawn as ranked_spawn  # before the stand-in: these modules read cupy at import
        import woof.prepared_domain_tree_forecast  # noqa: F401
        from woof.core import device_probe, preflight
        self.free, self.current = dict(free), 0
        cards = self

        class Device:
            def __init__(self, dev): self.dev = int(dev)
            def __enter__(self): self.was, cards.current = cards.current, self.dev
            def __exit__(self, *args): cards.current = self.was
        runtime = SimpleNamespace(
            is_hip=False, getDeviceCount=lambda: len(self.free),
            memGetInfo=lambda: (self.free[self.current], 102 * GIB),
            getDeviceProperties=lambda dev: {
                "name": PROFILE["name"].encode(), "multiProcessorCount": multiprocessors,
                "maxThreadsPerMultiProcessor": PROFILE["max_threads_per_multiprocessor"]},
            deviceGetLimit=lambda _: PROFILE["default_stack_limit_bytes"])
        monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
            cuda=SimpleNamespace(Device=Device, runtime=runtime)))
        monkeypatch.setattr(device_probe, "cuda_device_identity", lambda dev: None)
        monkeypatch.setattr(preflight, "host_available_bytes", lambda: 512 * GIB)
        monkeypatch.delenv("WOOF_NO_MEMORY_GATE", raising=False)
        monkeypatch.setattr(ranked_spawn, "card_free_bytes", lambda: self.free[self.current])

    def probe(self, multiprocessors=188):
        return {"visible_count": len(self.free), "cards": {
            str(dev): {"free_bytes": free, "total_bytes": 102 * GIB,
                       "profile": {**PROFILE, "multiprocessor_count": multiprocessors}}
            for dev, free in self.free.items()}}


def _admit(tree, source=None):
    from woof.prepared_domain_tree_forecast import _admit_devices_tree
    return _admit_devices_tree(tree, (4,), source=source, **SCHEDULE)


def _d04(admission):
    return next(row for row in admission["grids"] if row["grid_id"] == 4)


def _birth(tree, admission, options=None):
    from woof.ingest.ranked_spawn import fit_birth_cut
    from woof.prepared_domain_tree_forecast import _admitted_devices, _birth_repricer
    options = _admitted_devices(tree.devices, admission) if options is None else options
    return fit_birth_cut(tree.domains[-1].run, 4, options, _d04(admission),
                         _birth_repricer(tree, (4,), 4, source=None, **SCHEDULE))


@pytest.mark.parametrize("multiprocessors", [60, 188])
def test_the_go_gate_and_the_run_take_the_same_cut(tree, tmp_path, monkeypatch, multiprocessors):
    """One tree, one pair of cards: the `woof go` gate and the run's own admission.

    Before, the run priced every card on the 170-SM reference profile and the gate on the card's own."""
    from woof import go_cli
    from woof.core import devices
    with monkeypatch.context() as running:
        cards = _Cards(AT_START, running, multiprocessors=multiprocessors)
        admission = _admit(tree)
    assert not admission["refused"]
    path = tmp_path / "les200.toml"
    path.write_text(_TREE)
    monkeypatch.setattr(devices, "probe_devices", lambda: cards.probe(multiprocessors))
    monkeypatch.setattr("woof.core.preflight.host_available_bytes", lambda: 512 * GIB)
    monkeypatch.setattr("woof.core.preflight.config_forcing_schedule", lambda *_, **__: (3600.0, 5))
    gate = go_cli.memory_gate({"config": path})
    assert not gate["refuse"], gate["verdict"]
    _same_cut(gate, admission)


def _same_cut(gate, admission):
    assert gate["devices"]["options"]["shares"] == admission["fitted_shares"]
    assert gate["devices"]["fitted_cut"]["shares"] == admission["fitted_shares"]
    assert {str(row["card"]): row["total_bytes"] for row in gate["devices"]["cards"]} == admission["card_bytes"]
    assert all(row["admission"] == "ADMITTED" for row in gate["devices"]["cards"])


def test_gpuwm_check_prints_the_cut_the_run_takes(tree, tmp_path, monkeypatch, capsys):
    from woof import cli
    from woof.core import preflight
    budget = {0: BUDGET, 1: BUDGET}
    with monkeypatch.context() as running:
        _Cards(budget, running)
        admission = _admit(tree)
    path = tmp_path / "les200.toml"
    path.write_text(_TREE)
    monkeypatch.setattr(preflight, "host_available_bytes", lambda: 512 * GIB)
    monkeypatch.setattr(preflight, "config_forcing_schedule", lambda *_, **__: (3600.0, 5))
    capsys.readouterr()
    args = ["check", str(path), "--budget-gib", "94.4", "--vram-gib", "95.6", "--json"]
    code = preflight.check_main(cli.build_parser().parse_args(args))
    report = json.loads(capsys.readouterr().out)
    assert code == 0, report["verdict"]
    _same_cut(report, admission)


def _as_the_box_ran(tree):
    """d04 at the six acoustic substeps the run gave it for its 0.75 terrain slope."""
    return replace(tree, domains=tuple(replace(dc, run=replace(dc.run, time_step_sound=6)) if dc.grid_id == 4 else dc
                                       for dc in tree.domains))


def price_the_box_runs(path):
    """The even price and the fitted cut of the recorded case, as a fast process makes them (see below)."""
    from woof.core.devices_memory import estimate_devices_tree, fit_tree_cut
    from woof.experiment import load_experiment
    exp = _as_the_box_ran(load_experiment(path))
    pricing = dict(forcing_intervals=6, forcing_interval_seconds=3600.0, source=None)
    even = estimate_devices_tree(exp, split_ids=(4,), **pricing)
    cut, fitted = fit_tree_cut(exp, even, AT_START, **pricing)
    return {"even": [card["total_bytes"] for card in _d04(even)["cards"]],
            "resident": [row["total_bytes"] for row in even["grids"] if row["road"] == "resident"],
            "shares": list(cut.devices.shares),
            "fitted": [card["total_bytes"] for card in _d04(fitted)["cards"]],
            "cards": [card["total_bytes"] for card in fitted["cards"]]}


def test_the_box_receipts_are_reproduced_to_the_byte(tree, tmp_path):
    """Three recorded runs on two 96 GB cards, 1505 x 1135 x 118, priced here as their receipts priced them.

    strict2: shares given, strict numerics.  even2d: no shares, gate overridden, 80.24 / 80.21 GiB against
    76.55 / 94.48 free at the birth, born at 45/55.  even2e: no shares, gate on, admitted and born at 43/57."""
    pytest.importorskip("cupy", reason="GPUWM_FWD_SPEED=1 prices YSU's reused planes from woof.core.physics")
    from woof.core.devices import fit_split_cut
    from woof.core.devices_memory import estimate_devices_tree
    given = _as_the_box_ran(replace(tree, devices=replace(tree.devices, shares=(0.44, 0.56))))
    strict2 = estimate_devices_tree(given, split_ids=(4,), forcing_intervals=6, forcing_interval_seconds=3600.0)
    assert [card["total_bytes"] for card in _d04(strict2)["cards"]] == [75819645812, 93999181744]
    assert [row["total_bytes"] for row in strict2["grids"][:3]] == [10909439644, 14753396002, 20037328719]
    # The other two ran fast numerics, which a process fixes once: their prices come from a process of their own.
    path = tmp_path / "les200.toml"
    path.write_text(_TREE)
    code = ("import json, sys; import test_split_tree_admits_fitted_cut as t; "
            "print(json.dumps(t.price_the_box_runs(sys.argv[1])))")
    env = {**os.environ, "GPUWM_NUMERICS": "fast", "WOOF_FAST_DEFAULTS": "1", "GPUWM_FWD_SPEED": "1",
           "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "tests")])}
    done = subprocess.run([sys.executable, "-c", code, str(path)], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    priced = json.loads(done.stdout.strip().splitlines()[-1])
    assert priced == {"even": [86156094312, 86129159644], "resident": [11124201053, 15241696185, 20833452997],
                      "shares": [43.0, 57.0], "fitted": [75366731112, 96918522844],
                      "cards": [98967373260, 96918522844]}
    need = dict(enumerate(priced["even"]))
    assert fit_split_cut(tree.devices, need_bytes=need, free_bytes=AT_BIRTH, grid=(1, 2)).shares == (45.0, 55.0)
    # A price is an upper bound: the three parents held 17.93 GiB live at the birth.
    assert priced["cards"][0] - priced["fitted"][0] > AT_START[0] - AT_BIRTH[0]


def test_the_run_admits_the_cut_and_the_birth_takes_it(tree, monkeypatch, capsys):
    """A plain `woof run`: the gate fits the cut, the birth on the recorded free memory keeps it."""
    cards = _Cards(AT_START, monkeypatch)
    admission = _admit(tree)
    shares = admission["fitted_shares"]
    assert shares[0] < shares[1] and _d04(admission)["shares"] == shares
    assert f"with shares {shares}" in capsys.readouterr().out
    cards.free = dict(AT_BIRTH)
    options, row = _birth(tree, admission)
    assert list(options.shares) == shares and row is _d04(admission)
    assert "birth at the admitted cut" in capsys.readouterr().out


def test_a_birth_admitted_at_the_even_cut_is_cut_again_when_the_parents_left_too_little(tree, monkeypatch, capsys):
    """The recorded refusal: the gate overridden, 76.55 GiB left on card 0 where the even cut needs more."""
    from woof.core.devices_memory import birth_need_bytes, estimate_devices_tree
    cards = _Cards(AT_BIRTH, monkeypatch)
    admission = estimate_devices_tree(tree, split_ids=(4,), source=None, **SCHEDULE)
    # The recorded row: 80.24 and 80.21 GiB.
    for card, gib in zip(_d04(admission)["cards"], (80.24, 80.21)):
        card["total_bytes"] = int(gib * GIB)
    assert birth_need_bytes(_d04(admission))[0] > cards.free[0]
    options, row = _birth(tree, admission, tree.devices)
    assert options.shares == (45.0, 55.0) and row["shares"] == [45.0, 55.0]
    assert all(size <= cards.free[card] for card, size in birth_need_bytes(row).items())
    assert "the even cut needs" in capsys.readouterr().out


def test_an_admitted_tree_is_not_refused_at_its_birth(tree, monkeypatch):
    """The gate charges one CUDA context and kernel backing per card; so does the birth.

    Before, the birth asked for the nest's own on top of the one the parents hold: a tree admitted with less than
    that to spare was refused hours in.  Here the parents use every byte they were priced at."""
    from woof.core.devices_memory import birth_need_bytes
    tight = None
    for free in range(int(88.0 * GIB), int(95.0 * GIB), GIB // 8):
        cards = _Cards({0: free, 1: free}, monkeypatch)
        monkeypatch.setenv("WOOF_NO_MEMORY_GATE", "1")
        admission = _admit(tree)
        if not admission["refused"]:
            tight = free
            break
    assert tight is not None, "no card size in the range admits the tree"
    parents = admission["card_bytes"]["0"] - birth_need_bytes(_d04(admission))[0]
    assert parents > 0
    cards.free = {0: tight - parents, 1: tight}
    need = birth_need_bytes(_d04(admission))
    assert _d04(admission)["cards"][0]["total_bytes"] > need[0]         # the shared floor
    assert "held_floor_bytes" not in _d04(admission)["cards"][1]        # nothing lives there yet
    options, row = _birth(tree, admission)
    assert list(options.shares) == admission["fitted_shares"] and row is _d04(admission)
    assert all(need[card] <= cards.free[card] for card in need)


def test_given_shares_and_a_fitting_even_cut_leave_the_birth_and_the_receipt_alone(tree, monkeypatch):
    cards = _Cards(AT_START, monkeypatch)
    given = replace(tree, devices=replace(tree.devices, shares=(44.0, 56.0)))
    admission = _admit(given)
    assert "fitted_shares" not in admission and "shares" not in _d04(admission)
    cards.free = {0: GIB, 1: GIB}                                      # even a birth that cannot fit
    options, row = _birth(given, admission)
    assert options is given.devices and row is _d04(admission)
    cards.free = {0: 200 * GIB, 1: 200 * GIB}
    admission = _admit(tree)
    assert "fitted_shares" not in admission and "shares" not in _d04(admission)
    options, row = _birth(tree, admission)
    assert options.shares is None and options == tree.devices and row is _d04(admission)


def test_both_routes_hand_the_stepper_the_cut_the_slabs_were_built_at():
    from woof.prepared_domain_tree_forecast import _admitted_devices, _birth_devices
    options = DeviceOptions(count=2, ids=(0, 1), domains=(4,))
    admission = {"fitted_shares": [43.0, 57.0]}
    admitted = _admitted_devices(options, admission)
    assert admitted.shares == (43.0, 57.0) and _admitted_devices(options, None) is options
    assert _birth_devices(SimpleNamespace(devices=admitted), 4, admitted, admission) is admitted
    assert "birth_cuts" not in admission
    born = replace(options, shares=(45.0, 55.0))
    assert _birth_devices(SimpleNamespace(devices=born), 4, admitted, admission) is born
    assert admission["birth_cuts"]["d04"]["shares"] == [45.0, 55.0]
    assert _birth_devices(SimpleNamespace(), 4, options, None) is options


def test_one_shares_list_never_cuts_a_grid_that_is_split_both_ways():
    from woof.core.devices_memory import fit_tree_cut
    options = DeviceOptions(count=4, ids=(0, 1, 2, 3), domains=(3, 4))
    estimate = {"split_grid_ids": [3, 4],
                "grids": [{"grid_id": 3, "road": "split", "grid": [1, 4]},
                          {"grid_id": 4, "road": "split", "grid": [2, 2]}],
                "cards": [{"card": card, "total_bytes": 70 * GIB, "grids": {3: 20 * GIB, 4: 50 * GIB}}
                          for card in range(4)]}
    exp = SimpleNamespace(devices=options)
    assert fit_tree_cut(exp, estimate, {0: 60 * GIB, 1: 96 * GIB, 2: 96 * GIB, 3: 96 * GIB}) == (exp, estimate)


def test_the_advice_for_a_refused_cut_prices_the_default_one(tree, monkeypatch):
    """Named shares that do not fit: the same two cards hold the default cut."""
    from woof.core.devices_memory import devices_fit_advice
    given = replace(tree, devices=replace(tree.devices, shares=(60.0, 40.0)))
    measured = {"cards": {dev: {"free_bytes": free, "total_bytes": free} for dev, free in AT_START.items()}}
    advice = devices_fit_advice(given, budgets=AT_START, measured=measured, prepared=True, source=None, **SCHEDULE)
    assert advice.startswith("needs 2 cards with ")
    assert advice.endswith("set [devices] count = 2 and remove grid, ids and shares")
