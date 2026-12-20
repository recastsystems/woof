"""Ensemble member downloads share the box's fetch sockets evenly (recipe_door._DownloadAdmission).

Breakage it prevents (a recorded run, ICON-EU time-lagged x7, 26 Nov 2026): downloads started 5 s apart
sized their file pools from the sockets free at that instant less the reserve, so five of the seven members fetched
their 879 DWD objects one at a time; 1,754 s of preparation where one member fetches in 68-155 s.
"""
import threading

from woof import fetch_connections
from woof.ensemble.recipe_door import _DownloadAdmission, _MemberStages


def test_seven_downloads_get_even_shares_of_the_budget():
    door = _DownloadAdmission(cap=30, expected=7, free_slots=lambda: 30)
    shares = [door.acquire(member) for member in range(7)]
    assert shares == [3, 3, 3, 3, 4, 4, 4] and door.assigned == 24 and not door._admissible()


def test_a_large_set_starts_in_member_order_as_shares_free():
    door = _DownloadAdmission(cap=30, expected=36, free_slots=lambda: 30)
    shares = [door.acquire(member) for member in range(12)]
    assert shares == [2] * 12 and not door._admissible()
    got = {}
    waiter = threading.Thread(target=lambda: got.setdefault("share", door.acquire(12)))
    waiter.start()
    waiter.join(0.2)
    assert waiter.is_alive()
    door.release(share=shares[0])
    waiter.join(5)
    assert got == {"share": 2}


def test_a_lone_download_keeps_the_whole_budget():
    assert _DownloadAdmission(cap=30, expected=1).acquire(0) == 24


def test_process_share_answers_the_assigned_share_only_inside_a_download(monkeypatch):
    monkeypatch.setattr(fetch_connections, "free_slots", lambda: 3)
    assert fetch_connections.process_share() == 1
    token = fetch_connections.ASSIGNED_SHARE.set(4)
    try:
        assert fetch_connections.process_share() == 4
    finally:
        fetch_connections.ASSIGNED_SHARE.reset(token)
    assert fetch_connections.process_share() == 1


def test_a_leaders_fetch_stage_carries_its_share_and_gives_it_back(tmp_path):
    door = _DownloadAdmission(cap=30, expected=7, free_slots=lambda: 30)

    class Slots:
        def __enter__(self):
            return self

        def acquire(self, order=None):
            # The door's admission takes a slot in member order (start-first).
            return self.__enter__()

        def __exit__(self, *exc):
            return False

    stages = _MemberStages(admission=Slots(), downloads=door, order=0, leader=True, folder=tmp_path,
                           fetched=threading.Event())
    stages("stage_started", {"stage": "fetch"})
    assert fetch_connections.ASSIGNED_SHARE.get() == 3 and door.assigned == 3
    stages("stage_started", {"stage": "prepare"})
    assert fetch_connections.ASSIGNED_SHARE.get() is None and door.assigned == 0
    assert stages.timings["download_assigned_slots"] == 3
    stages.close()
