"""A stop the node is still confirming is never given up by the client first."""
import json

from woof import remote_cli as rc
from woof import remote_worker as rw


def test_the_client_waits_out_the_nodes_stop_confirmation(monkeypatch, capsys):
    """The node answers a stop once the job's processes are proven gone, and
    says nothing while it waits, up to its own bound; the client's deadline
    measures that silence.  A deadline shorter than the node's bound plus a
    slow SSH and interpreter start would report a stop the node was still
    finishing as a node that said nothing.  No keepalive is asked for: a node
    that predates it refuses the field, and stopping a job must keep working
    against such a node."""
    from woof.cli import build_parser
    options = build_parser().parse_args([
        "remote", "stop", "--host", "node", "--python", "/opt/python",
        "--workspace", "/work", "--job", "20261217T000000-0123456789abcdef", "--json"])
    monkeypatch.setattr(rc, "ssh_command", lambda options, **kwargs: ["ssh-fixture"])
    seen = []
    monkeypatch.setattr(rc, "_transport", lambda command, request, **kwargs: seen.append(
        (request, kwargs)) or rc.result(request["action"], job={"state": "stopped"}))
    assert rc.remote_main(options) == 0
    assert json.loads(capsys.readouterr().out)["job"]["state"] == "stopped"
    request, kwargs = seen[0]
    assert request["action"] == "stop" and "keepalive" not in request
    assert kwargs["timeout"] == rc.STOP_SECONDS
    assert rc.STOP_SECONDS >= rw.STOP_CONFIRM_SECONDS + 60
    # The node's bound leaves the ladder's own rungs several times over.
    assert rw.STOP_CONFIRM_SECONDS >= 5 * sum(seconds for _, seconds in rw.STOP_LADDER)


def test_a_watcher_waits_for_a_finishing_wrapper_as_long_as_the_stop_door():
    """The background-map and native-plot watchers wait on the same ladder the
    stop door waits on, after the runner has exited; a shorter wait took a
    wrapper still finishing it on a loaded node for one that never settles."""
    from woof import remote_artifacts as ra
    assert ra.COMPLETION_SECONDS >= rw.STOP_CONFIRM_SECONDS
