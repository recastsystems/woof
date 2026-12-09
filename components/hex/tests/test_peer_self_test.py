"""Exercise peer-check ordering when the default stream is still busy."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import peer_self_test


@pytest.mark.parametrize("copy_data", [True, False])
def test_peer_check_orders_destination_reset_before_copy(monkeypatch, copy_data):
    default_stream = []
    copy_stream = []
    current_stream = default_stream

    class Buffer:
        def __init__(self, values):
            self.values = values
            self.data = SimpleNamespace(ptr=self)

        def __ne__(self, other):
            for operation in default_stream:
                operation()
            return self.values != other.values

    @contextmanager
    def use_copy_stream():
        nonlocal current_stream
        current_stream = copy_stream
        try:
            yield
        finally:
            current_stream = default_stream

    def stream(*, non_blocking):
        assert non_blocking
        scope = use_copy_stream()
        scope.ptr = copy_stream
        return scope

    def zeros(words, dtype):
        result = Buffer(np.full(words, 99, dtype=dtype))
        current_stream.append(lambda: result.values.fill(0))
        return result

    def copy(destination, _dst, source, _src, _bytes, queue):
        if copy_data:
            queue.append(lambda: np.copyto(destination.values, source.values))

    def record_event(scope):
        for operation in scope.ptr:
            operation()

    def device(_number):
        scope = nullcontext()
        scope.synchronize = lambda: None
        return scope

    cuda = SimpleNamespace(
        Device=device,
        Stream=stream,
        Event=lambda **_: SimpleNamespace(done=True, record=record_event),
        runtime=SimpleNamespace(memcpyPeerAsync=copy),
    )
    xp = SimpleNamespace(cuda=cuda, zeros=zeros, uint32=np.uint32)
    monkeypatch.setattr(peer_self_test, "_pattern",
                        lambda _xp, words: Buffer(np.arange(1, words + 1, dtype=np.uint32)))

    result = peer_self_test.check_pair(xp, 0, 1, words=16)
    assert result["wrong_words"] == (0 if copy_data else 16)
    assert result["verdict"] == ("passed" if copy_data else "wrong_data")
