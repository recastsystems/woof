"""Each ensemble member's preparation steps reach that member's stream only.

The trigger of the 3.0.16 head race (2026-12-17): ``runplan._preparation_relay`` installed a process-wide sink,
so every member's preparation steps went to every member's event stream
(its ``prepare-events.jsonl``) and to every member's head watch.  The
member preparations are child programs whose output drain threads read,
and those threads carried no context, so the steps had no owner.  A relay
now hears the steps said where it is active; a step said where no relay is
active still reaches every relay.

CPU-only, no device.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace


def test_each_preparation_relay_hears_its_own_preparation_only():
    """The trigger: the process-wide relay put every member's steps on every member's stream."""

    from woof import runplan
    from woof.progress import prep_progress, prep_stage

    class Events:
        def __init__(self):
            self.labels = []

        def emit(self, event, **fields):
            self.labels.append(fields["preparation"]["label"])

    observers = {name: SimpleNamespace(events=Events()) for name in ("member-0", "member-1")}
    installed, said, ownerless = (threading.Barrier(3) for _ in range(3))

    def member(name):
        with runplan._preparation_relay(observers[name]):
            installed.wait()
            with prep_stage("prepared_head", label=name, stderr=False):
                pass
            said.wait()
            ownerless.wait()

    threads = [threading.Thread(target=member, args=(name,)) for name in observers]
    for thread in threads:
        thread.start()
    installed.wait()
    said.wait()
    # A step said where no relay is carried (this thread) still reaches both.
    prep_progress("root_boundaries", label="no relay", done=1, count=2)
    ownerless.wait()
    for thread in threads:
        thread.join()
    assert observers["member-0"].events.labels == ["member-0", "member-0", "no relay"]
    assert observers["member-1"].events.labels == ["member-1", "member-1", "no relay"]

    outer, inner = SimpleNamespace(events=Events()), SimpleNamespace(events=Events())
    with runplan._preparation_relay(outer):
        with runplan._preparation_relay(inner):
            prep_progress("root_boundaries", label="nested", done=1, count=2)
    assert outer.events.labels == inner.events.labels == ["nested"]


def test_a_member_childs_steps_reach_only_that_members_relay():
    """The real path: each member's route is a child program whose steps a drain thread reads.

    In the failing run's shape the head events came from those drain
    threads, which carried no context, so every member's watch heard them.
    """

    import io
    import json
    import sys

    from woof import command_output, runplan
    from woof.prep_progress import step_record
    from woof.progress import PREP_EVENT_PREFIX, PREP_EVENT_SCHEMA, relay_prep_record

    class Steps(io.TextIOBase):
        """What woof.prep_output does with a preparer program's step lines."""

        def __init__(self):
            self.pending = ""

        def write(self, text):
            self.pending += text
            while "\n" in self.pending:
                line, self.pending = self.pending.split("\n", 1)
                record = step_record(line)
                if record is not None:
                    relay_prep_record(record)
            return len(text)

        def flush(self):
            pass

    class Events:
        def __init__(self):
            self.labels = []

        def emit(self, event, **fields):
            self.labels.append(fields["preparation"]["label"])

    observers = {name: SimpleNamespace(events=Events()) for name in ("member-0", "member-1")}
    installed, said = threading.Barrier(2), threading.Barrier(2)
    failures = []

    def member(name):
        line = PREP_EVENT_PREFIX + json.dumps({
            "schema": PREP_EVENT_SCHEMA, "stage": "prepared_head",
            "label": name, "event": "finished"})
        try:
            with runplan._preparation_relay(observers[name]):
                installed.wait()
                done = command_output.run_streamed(
                    [sys.executable, "-c", f"import sys; print({line!r}, file=sys.stderr)"],
                    Steps(), Steps())
                assert done.returncode == 0
                said.wait()
        except BaseException as error:  # noqa: BLE001 - raised below
            failures.append(error)

    threads = [threading.Thread(target=member, args=(name,)) for name in observers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures, failures
    assert observers["member-0"].events.labels == ["member-0"]
    assert observers["member-1"].events.labels == ["member-1"]
