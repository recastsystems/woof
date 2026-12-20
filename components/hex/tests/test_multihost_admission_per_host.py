"""ArWen-route admission on several hosts prices each lead card with the ranks that sit on it (woof hex 0.7.6 priced
host 0's card 0 and host 1's card 0 as one card: gfs_v17 15 km L127 on 16 cards refused at 124,250 MiB of 97,249)."""
from types import SimpleNamespace

from woof.hex import multihost
from woof.hex.drivers import samehost_forecast_v841 as driver


def _session(text):
    return SimpleNamespace(hosts=multihost.parse_hosts(text))


def test_single_host_is_untouched(monkeypatch):
    monkeypatch.setattr(multihost, "current", lambda: None)
    monkeypatch.delenv(multihost.ENV_HOSTS, raising=False)
    assert driver._lead_host_card_of_rank({"devices": tuple(range(8))}) is None


def test_two_hosts_price_one_rank_per_lead_card(monkeypatch):
    monkeypatch.setattr(multihost, "current", lambda: _session("boxA:0-7,boxB:0-7"))
    cards = driver._lead_host_card_of_rank({"devices": tuple(range(8)) * 2})
    assert sorted(cards) == list(range(8))
    assert sorted(cards.values()) == list(range(8))   # each lead card one rank, never ranks 0 and 8 together


def test_planned_ranks_follow_the_plan_not_rank_order(monkeypatch):
    monkeypatch.setattr(multihost, "current", lambda: _session("boxA:0-1,boxB:0-1"))
    plan = SimpleNamespace(card_of_rank=(0, 0, 1, 1), local_ranks=lambda host: [1, 2] if host == 0 else [0, 3])
    monkeypatch.setattr(multihost, "plan_ranks", lambda specs, tables: plan)
    cards = driver._lead_host_card_of_rank({"devices": (0, 1, 0, 1), "tables": [object()] * 4})
    assert cards == {1: 0, 2: 1}


def test_host_list_from_the_environment(monkeypatch):
    monkeypatch.setattr(multihost, "current", lambda: None)
    monkeypatch.setenv(multihost.ENV_HOSTS, "boxA:0-3,boxB:0-3")
    assert driver._lead_host_card_of_rank({"devices": tuple(range(4)) * 2}) == {0: 0, 1: 1, 2: 2, 3: 3}
