"""WOOF_HEX_HALO_HOT_STAGING: a packet crosses a link in pieces through one small ring, whole and in order."""

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import partition_process_transport_v841 as transport


class _Stream:
    """A card's queue: operations run in order, a wait holds the queue until its flag is there."""

    def __init__(self, words):
        self.words, self.todo, self.ptr = words, [], 0

    def step(self) -> bool:
        if not self.todo:
            return False
        kind, *rest = self.todo[0]
        if kind == "wait" and self.words.get(rest[0], 0) < rest[1]:
            return False
        if kind == "write":
            self.words[rest[0]] = rest[1]
        elif kind == "copy":
            target, start, source, begin, length = rest
            target[start:start + length] = source[begin:begin + length]
        self.todo.pop(0)
        return True


@pytest.mark.parametrize("ahead", ["sender", "receiver", "together"])
def test_packets_of_every_size_arrive_whole_whichever_end_runs_ahead(ahead):
    words = {}
    out, into = _Stream(words), _Stream(words)
    memory = np.zeros(8 * transport._RING_SLOTS, np.uint8)
    seed = np.random.default_rng(3)
    packets = [seed.integers(1, 255, n, np.uint8) for n in (5, 8, 9, 77, 1, 32, 200)]
    landed = [np.zeros(len(p), np.uint8) for p in packets]
    driver = SimpleNamespace(wait_geq=lambda s, flag, n: s.todo.append(("wait", flag, n)),
                             write_value=lambda s, flag, n: s.todo.append(("write", flag, n)))
    for packet, target in zip(packets, landed):
        # Addresses are plain offsets here; the copy call tells host from card by its direction.
        def send(host, source, length, kind, stream, packet=packet):
            out.todo.append(("copy", memory, host, packet, source, length))

        def take(target_at, host, length, kind, stream, target=target):
            into.todo.append(("copy", target, target_at, memory, host, length))

        runtime = lambda copy: SimpleNamespace(memcpyAsync=copy, memcpyDeviceToHost=2, memcpyHostToDevice=1)
        if packet is packets[0]:
            sender, receiver = (transport._HotRing(SimpleNamespace(address=0), 8) for _ in range(2))
        sender.send(driver, runtime(send), out, 0, len(packet), "ready", "taken")
        receiver.receive(driver, runtime(take), into, 0, len(packet), "ready", "taken")
    order = {"sender": (out, into), "receiver": (into, out), "together": (out, into)}[ahead]
    while out.todo or into.todo:
        moved = False
        for stream in order:
            while stream.step():
                moved = True
                if ahead == "together":
                    break
        assert moved, "both ends wait: the ring is stuck"
    for packet, target in zip(packets, landed):
        assert np.array_equal(packet, target)
    assert sender.count == receiver.count == sum(-(-len(p) // 8) for p in packets)


def test_the_ring_is_off_by_default(monkeypatch):
    monkeypatch.delenv("WOOF_HEX_HALO_HOT_STAGING", raising=False)
    assert transport.hot_staging() == transport.ProcessHaloTransport._hot == 0
    for word, slot in (("1", 1 << 20), ("on", 1 << 20), ("512", 512 << 10), ("off", 0)):
        monkeypatch.setenv("WOOF_HEX_HALO_HOT_STAGING", word)
        assert transport.hot_staging() == slot
    monkeypatch.setenv("WOOF_HEX_HALO_HOT_STAGING", "3")
    with pytest.raises(ValueError, match="slot size"):
        transport.hot_staging()


def test_the_ring_words_lie_between_the_flag_words_and_the_round_records():
    assert transport._FLAG_SPACING * 8 <= min(transport._ROUND_RECORD_OFFSET)
