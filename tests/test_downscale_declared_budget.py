"""A card budget declared at ``woof downscale`` governs the run, not only the review.

The failure this pins (child-edge working size, 12 Dec 2026): a 735x696x49
child run as ``woof downscale ... --vram-gib 16`` with ``[tiles] mode =
"on"`` on an exclusive 48 GB L40S was reviewed against the declared 16 GiB
card, then planned by the runner against the whole card it found
(``budget_bytes`` 43,482,674,626) and reserved 20,068,238,336 B at launch.
The declaration sized the review and nothing else.  Both doors now judge
on the declared figure, bounded by the card itself; a run that declares
nothing reads the card exactly as before.
"""

from argparse import Namespace
from datetime import datetime, timedelta

import pytest

from woof import downscale_pricing
from woof.cli import main as cli_main
from woof.domain_wizard import CARD_VRAM_GIB, card_assumed_free_gib
from test_downscale_cli import _child_door
from test_downscale_pricing import _Sentinel, _runnable_child, _stub_cupy
from test_offline_child import _history

GIB = 1024 ** 3
#: The card in front of the run: the L40S's free figure in that run.
_WHOLE_CARD_BYTES = 47_263_776_768


def _whole_card():
    from tilestream.autoplan import Machine

    return Machine(vram_bytes=_WHOLE_CARD_BYTES, host_bytes=128 * GIB,
                   name="NVIDIA L40S", host_source="explicit")


def _decide(tmp_path, monkeypatch, declared_vram_gib, *, tiles_mode="auto"):
    """Drive the child runner to its [tiles] decision; return what it judged on."""
    import woof.offline_child_run as child_run
    from tilestream import autoplan

    _stub_cupy(monkeypatch)
    seen = []
    real_price = downscale_pricing.price_child

    def price(cfg, options, **kwargs):
        pricing = real_price(cfg, options, **kwargs)
        seen.append((kwargs, pricing))
        return pricing

    def interpolate(*args, **kwargs):
        raise _Sentinel()

    monkeypatch.setattr(autoplan.Machine, "detect",
                        classmethod(lambda cls, **kwargs: _whole_card()))
    monkeypatch.setattr(downscale_pricing, "price_child", price)
    monkeypatch.setattr(child_run, "interpolate_parent_initial_state",
                        interpolate)
    tmp_path.mkdir(parents=True, exist_ok=True)
    start = datetime(1974, 4, 3, 12)
    for index in range(3):
        _history(tmp_path / f"wrfout_d03_1974-04-03_{12 + index:02d}_00_00",
                 start + timedelta(hours=index), ny=18, nx=20)
    namelist = tmp_path / "namelist.input"
    namelist.write_text("&physics\n mp_physics = 8,\n/\n", encoding="utf-8")
    args = Namespace(
        parent_history=sorted(tmp_path.glob("wrfout_d03_*")),
        parent_restart=None, parent_namelist=namelist, parent_domain_id=3,
        child_config=_runnable_child(tmp_path, tiles_mode=tiles_mode),
        parent_grid_ratio=1, i_parent_start=4, j_parent_start=4,
        max_boundary_interval_seconds=3600.0, accepted_parent_cadence=True,
        child_surface_from=None, preprocess_backend="cpu",
        child_terrain="parent", health_interval_seconds=60.0,
        outdir=tmp_path / "child-run")
    if declared_vram_gib is not None:
        args.declared_vram_gib = declared_vram_gib
    with pytest.raises(_Sentinel):
        child_run._run(args, child_run._ChildProgress())
    assert len(seen) == 1
    return seen[0]


def test_the_runner_decides_on_the_declared_card_not_the_whole_one(
        tmp_path, monkeypatch):
    kwargs, pricing = _decide(tmp_path / "declared", monkeypatch, 16.0)
    declared = int(card_assumed_free_gib(16.0) * GIB)
    # The figure the review priced a declared 16 GiB card on (16,149,077,032
    # B in the child-edge plan), not the 47 GB the card presented.
    assert kwargs["machine"].vram_bytes == declared
    assert kwargs["basis"] == downscale_pricing.DECLARED_BASIS
    entry = pricing.plan_entry()
    assert entry["basis"] == downscale_pricing.DECLARED_BASIS
    assert entry["machine_free_bytes"] == declared
    assert "16 GiB" in entry["machine"] and "NVIDIA L40S" in entry["machine"]
    # Whatever the decision charged, it charged inside the declaration.
    assert pricing.budget_bytes is not None
    assert pricing.budget_bytes <= declared


def test_a_run_that_declares_nothing_reads_the_card_as_before(
        tmp_path, monkeypatch):
    kwargs, pricing = _decide(tmp_path / "plain", monkeypatch, None)
    assert kwargs["machine"].vram_bytes == _WHOLE_CARD_BYTES
    assert kwargs["machine"].name == "NVIDIA L40S"
    assert kwargs["basis"] == downscale_pricing.MEASURED_BASIS
    assert pricing.plan_entry()["machine_free_bytes"] == _WHOLE_CARD_BYTES


def test_a_declaration_larger_than_the_card_leaves_the_card_binding():
    card = downscale_pricing.ColdCard(machine=_whole_card(), profile=None)
    bounded, basis = downscale_pricing.declared_card(card, 80.0)
    assert bounded is card
    assert basis == downscale_pricing.MEASURED_BASIS


def test_a_child_the_declared_card_cannot_hold_is_refused_with_the_number(
        tmp_path, monkeypatch):
    """1 GiB declared presents 0.25 GiB: no CUDA context fits, refused by name."""
    from woof.offline_child import OfflineChildContractError

    with pytest.raises(OfflineChildContractError) as refused:
        _decide(tmp_path / "small", monkeypatch, 1.0, tiles_mode="auto")
    words = str(refused.value)
    assert "declared card is assumed to present 0.25 GiB free" in words
    assert "--vram-gib" in words


def test_the_door_hands_the_runner_only_a_capacity_the_user_declared(
        tmp_path, monkeypatch, capsys):
    import woof.offline_child_run as offline_child_run

    captured = []
    monkeypatch.setattr(offline_child_run, "run",
                        lambda namespace: captured.append(namespace)
                        or {"result": "PASS"})
    # What is handed on is the capacity, so the child draws no pictures: a
    # machine without the Rust renderer refused the door before the hand-off.
    door = _child_door(tmp_path)[:-2] + ["--render-products", "none"]
    assert cli_main(door + ["--out", str(tmp_path / "plain")]) == 0
    assert cli_main(door + ["--out", str(tmp_path / "gib"),
                            "--vram-gib", "16"]) == 0
    assert cli_main(door + ["--out", str(tmp_path / "tier"),
                            "--card", "12gb"]) == 0
    capsys.readouterr()
    # Naming no card is no declaration: the runner reads the card.
    assert captured[0].declared_vram_gib is None
    assert captured[1].declared_vram_gib == 16.0
    assert captured[2].declared_vram_gib == float(CARD_VRAM_GIB["12gb"])
