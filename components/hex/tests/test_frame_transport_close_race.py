"""A sender closing its data link records no failure when the return reader sees EAGAIN during the close.

THE BREAKAGE THIS PREVENTS: DataSender.close sets a send timeout on the socket the return reader is blocked on;
the descriptor turns non-blocking and the waiting recv can return EAGAIN. Under load the receipt then read
'shared data link failed (BlockingIOError: [Errno 11] ...)' after a clean teardown. The same error while the
link is open is still a failure."""
from __future__ import annotations

import threading

import pytest

from woof.hex import frame_transport as ft


def _reader_state(closing: bool) -> ft.DataSender:
    sender = object.__new__(ft.DataSender)
    sender.sock = object()
    sender.pool = None
    sender.rank = 2
    sender._condition = threading.Condition()
    sender._peer_closed = False
    sender._closing = closing
    sender.failure = None
    return sender


@pytest.mark.parametrize('error', [BlockingIOError(11, 'Resource temporarily unavailable'), InterruptedError(4, 'Interrupted')])
def test_eagain_during_close_is_the_teardown_not_a_failure(monkeypatch, error):
    def raise_error(sock, with_fds=False):
        raise error
    monkeypatch.setattr(ft, '_recv_message', raise_error)
    closing = _reader_state(closing=True)
    closing._read_returns()
    assert closing._peer_closed is True and closing.failure is None
    open_link = _reader_state(closing=False)
    open_link._read_returns()
    assert open_link.failure is not None and 'shared data link failed' in open_link.failure
