"""A run resumed on the default global physics takes the cards that wrote its checkpoint. The door picked the count
afresh, so a run stopped on two cards was refused on a machine with four, in words about its partition."""
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import forecast_door as fd, restart_ranks
from woof.hex.drivers import samehost_forecast_v841 as samehost, samehost_restart_v841 as restart
from woof.hex.drivers.run_cuda_v841_forecast import CHECKPOINT_SCHEMA

GIB = 1 << 30


def _ranks(path, count, *, old=False):
    """A checkpoint as the ranks write it, with arrays larger than what the door reads of it."""
    entries = [{"state": {"time_seconds": 3600.0, "rho": np.zeros((55, 4096), np.float32)}} for _ in range(count)]
    restart.write(path, entries=entries, expected={"grid_sha256": "a"}, step=10, dt=360.0,
                  schedule={"valid_times": {10: "2026-12-19_13:00:00"}})
    if old:   # before 0.7.15: no count ahead of the arrays
        payload = pickle.loads(path.read_bytes())
        del payload["rank_count"]
        path.write_bytes(pickle.dumps(payload, protocol=5))
    return path


def _one(path):
    path.write_bytes(pickle.dumps({"schema": CHECKPOINT_SCHEMA, "step": 10, "state": np.zeros(9)}, protocol=5))
    return path


@pytest.mark.parametrize("count", [1, 2, 8])
@pytest.mark.parametrize("old", [False, True])
def test_the_count_is_read_from_the_file(tmp_path, monkeypatch, count, old):
    path = _ranks(tmp_path / "ck.pkl", count, old=old)
    if not old:
        monkeypatch.setattr(pickle, "load", lambda *a, **k: pytest.fail("the whole checkpoint was read for its count"))
    assert restart_ranks.written_on(path) == count
    assert restart_ranks.written_on(_one(tmp_path / "one.pkl")) == 0
    (tmp_path / "other.pkl").write_bytes(pickle.dumps({"schema": "gpuwm-hex.fullstep-lts-checkpoint/v1"}, protocol=5))
    assert restart_ranks.written_on(tmp_path / "other.pkl") is None
    (tmp_path / "junk").write_bytes(b"CDF\x05 not a pickle")
    assert restart_ranks.written_on(tmp_path / "junk") is None


@pytest.fixture
def four_cards(monkeypatch):
    monkeypatch.setattr(samehost, "visible_card_memory", lambda: (32 * GIB,) * 4)
    monkeypatch.setattr(samehost, "card_free_memory",
                        lambda n: {0: (8 * GIB, 32 * GIB), 1: (31 * GIB, 32 * GIB), 2: (31 * GIB, 32 * GIB), 3: (30 * GIB, 32 * GIB)})


def test_a_plain_resume_takes_the_count_that_wrote_it_on_free_cards(tmp_path, four_cards):
    path = _ranks(tmp_path / "ck.pkl", 2)
    policy, devices = samehost.resumed_cards(SimpleNamespace(restart_from=path))
    assert policy["selected_cards"] == 2 and devices == (1, 2)      # card 0 is somebody else's
    assert samehost.resumed_cards(SimpleNamespace(restart_from=None)) is None
    assert samehost.resumed_cards(SimpleNamespace(restart_from=tmp_path / "missing.pkl")) is None
    with pytest.raises(ValueError, match="written on 8 cards and this run has 4"):
        samehost.resumed_cards(SimpleNamespace(restart_from=_ranks(tmp_path / "eight.pkl", 8)))


def test_a_one_card_checkpoint_stays_on_one_card_whatever_the_machine_has(tmp_path, monkeypatch):
    monkeypatch.setattr(samehost, "visible_card_memory", lambda: pytest.fail("asked for a card census"))
    request = SimpleNamespace(cells=655_362)
    assert samehost.automatic_options(SimpleNamespace(samehost_devices=None, restart_from=_one(tmp_path / "one.pkl")),
                                      request) is None


def test_another_count_is_refused_up_front_with_the_command(tmp_path):
    path = _ranks(tmp_path / "ck.pkl", 2)
    fd._checkpoint_count(SimpleNamespace(restart_from=path, samehost_devices="0,1"))
    with pytest.raises(ValueError, match="written on 2 cards and this run has 4.*--samehost-devices 0,1"):
        fd._checkpoint_count(SimpleNamespace(restart_from=path, samehost_devices="0,1,2,3"))
    with pytest.raises(ValueError, match="written on 1 card and this run has 2.*leave --samehost-devices"):
        fd._checkpoint_count(SimpleNamespace(restart_from=_one(tmp_path / "one.pkl"), samehost_devices="0,1"))
    with pytest.raises(ValueError, match="written on 2 cards and this run has 3"):   # the driver's own check, first
        restart.validate({"schema": restart.SCHEMA, "ranks": [{}, {}], "identity": {"part_sha256": "x"}},
                         expected={"part_sha256": "y"}, schedule={"steps": 20}, rank_count=3)
