"""The physics sources' round may leave its fence to its first reader (GPUWM_HEX_FAST_B_OVERLAP): it is placed once,
before any later round, in a replayed sub-cycle too, and what waits for it follows it."""
from types import SimpleNamespace

import pytest

from woof.hex import cuda_listed_columns_v841 as inside
from woof.hex import cuda_subcycle_graphs as graphs
from woof.hex.partition_samehost_v841 import SameHostHaloExchanger


def _exchanger():
    link = SimpleNamespace(said=[])
    link.exchange = lambda rank, tag, fields, **extra: link.said.append(tag)
    own = SameHostHaloExchanger.__new__(SameHostHaloExchanger)
    own.__dict__.update(link=link, tables=SimpleNamespace(rank=0), _step=0, _expected=("A", "P"), _observed=[],
                        stats={letter: dict(rounds=0, bytes_sent=0, bytes_received=0, seconds=0.0) for letter in "AP"})
    return own


def test_the_fence_comes_once_and_before_the_next_round():
    own = _exchanger()
    own.finish_open_round()                     # none open: nothing
    own.open_round = []
    own.open_round.append(lambda: own.link.said.append("fence"))
    own.open_round.append(lambda: own.link.said.append("staged"))
    own._round("A", [])
    own.finish_open_round()
    own._round("P", [])
    assert own.link.said == ["fence", "staged", "0:0:A", "0:1:P"] and own.open_round is None


class _Stream:
    def __init__(self, said):
        self.said = said

    def begin_capture(self):
        self.said.append("begin")

    def end_capture(self):
        self.said.append("end")
        return SimpleNamespace(launch=lambda stream=None: self.said.append("replay"))


def test_a_replayed_subcycle_places_the_fence_between_its_graphs():
    own, said = _exchanger(), []
    unmade = graphs._RoundRecorder(own)
    unmade.finish_open_round()                  # the preparing passes place no fence
    recorder = graphs._RoundRecorder(own, _Stream(said))
    recorder.begin()
    recorder.finish_open_round()
    segments = recorder.segments(SimpleNamespace(halo_exchanger_v841=own), recorder.end())
    assert said == ["begin", "end", "begin", "end"]
    del said[:]
    own.open_round = [lambda: said.append("fence"), lambda: said.append("staged")]
    segments.launch()
    segments.launch()                           # the next sub-step has no round open
    assert said == ["replay", "fence", "staged", "replay", "replay", "replay"]


def test_the_recorder_of_a_capture_stands_for_the_ranks_exchanger(monkeypatch):
    from woof.hex.partition_process_transport_v841 import ProcessHaloTransport
    own = _exchanger()
    assert not inside.admitted(own) and not inside.admitted(graphs._RoundRecorder(own))
    own.link = ProcessHaloTransport.__new__(ProcessHaloTransport)
    assert inside.admitted(own) and inside.admitted(graphs._RoundRecorder(own))
