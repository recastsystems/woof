"""A stage the system killed says whether memory ran out and what to lower."""

import signal
import subprocess
import sys

import pytest

from woof import go_cli, killed_stage
from woof.runplan import StageExitError

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux counts the kills")


def _group(tmp_path, count, *, name="run.scope"):
    group = tmp_path / "cgroup" / name
    group.mkdir(parents=True, exist_ok=True)
    (group / "memory.events").write_text(f"low 0\nhigh 0\nmax 9\noom 2\noom_kill {count}\n")
    return {"root": tmp_path / "cgroup", "membership": f"0::/{name}\n",
            "vmstat": tmp_path / "vmstat"}


def test_the_count_is_the_runs_own_group_and_else_the_computers(tmp_path):
    where = _group(tmp_path, 3)
    where["vmstat"].write_text("oom_kill 41\n")
    assert killed_stage.oom_kills(**where) == 3
    (tmp_path / "cgroup" / "run.scope" / "memory.events").unlink()
    assert killed_stage.oom_kills(**where) == 41
    where["vmstat"].unlink()
    assert killed_stage.oom_kills(**where) is None


def test_a_version_one_group_is_read(tmp_path):
    group = tmp_path / "memory" / "job"
    group.mkdir(parents=True)
    (group / "memory.oom_control").write_text("oom_kill_disable 0\nunder_oom 0\noom_kill 5\n")
    assert killed_stage.oom_kills(root=tmp_path, membership="4:memory:/job\n",
                                  vmstat=tmp_path / "none") == 5


@linux
@pytest.mark.parametrize("stage, says", [
    ("prepare", "WOOF_PREP_FORCING_WORKERS=1"), ("render", "--products"),
    ("forecast", "smaller"), ("the forecast", "smaller"), ("fetch", "close other programs")])
def test_a_kill_for_want_of_memory_names_the_setting(monkeypatch, stage, says):
    monkeypatch.setattr(killed_stage, "oom_kills", lambda: 8)
    monkeypatch.setattr(killed_stage, "_largest_child_bytes", lambda: 41 << 30)
    monkeypatch.setattr(killed_stage, "_memory_ceiling_bytes", lambda: 62 << 30)
    words = killed_stage.killed_words(stage, -9, before=7)
    assert words.startswith(f"The computer ran out of memory during {stage}")
    assert "held 41.0 GiB of the 62.0 GiB" in words and says in words


@linux
def test_a_kill_that_was_not_memory_does_not_say_it_was(monkeypatch):
    monkeypatch.setattr(killed_stage, "oom_kills", lambda: 7)
    words = killed_stage.killed_words("prepare", -9, before=7)
    assert "ran out" not in words and "Something else on this computer ended prepare" in words


def test_windows_running_out_of_memory_is_named():
    assert "ran out of memory" in killed_stage.killed_words("prepare", 3221225495)
    assert "ran out of memory" in killed_stage.killed_words("prepare", -1073741801)


@pytest.mark.parametrize("code", [0, 1, 2, 130, -2, -15])
def test_no_other_end_gets_these_words(code):
    assert killed_stage.killed_words("prepare", code, before=0) is None


@linux
def test_a_killed_stage_of_go_says_it_on_the_terminal_and_in_the_failure(monkeypatch, capsys):
    counts = iter([4, 5])
    monkeypatch.setattr(go_cli, "oom_kills", lambda: next(counts))
    monkeypatch.setattr(killed_stage, "oom_kills", lambda: next(counts))
    child = [sys.executable, "-c",
             "import os, signal; print('decoding', flush=True); os.kill(os.getpid(), signal.SIGKILL)"]
    with pytest.raises(go_cli.GoStageFailed) as failed:
        go_cli._run_stage("prepare", child, explain=False)
    said = capsys.readouterr().out
    assert "FAILED  prepare (exit -9)" in said
    assert "The computer ran out of memory during prepare" in said and "Next: make the domain" in said
    assert "ran out of memory during prepare" in failed.value.diagnostic


@linux
def test_the_run_plans_failure_carries_the_words(monkeypatch):
    monkeypatch.setattr(killed_stage, "_AT_START", 4)
    monkeypatch.setattr(killed_stage, "oom_kills", lambda: 5)
    said = str(StageExitError("forecast", -signal.SIGKILL))
    assert said.startswith("forecast stopped by SIGKILL. The computer ran out of memory")
    assert str(StageExitError("forecast", 2)) == "forecast failed (exit 2)."


@linux
def test_the_kernels_own_kill_is_read(tmp_path):
    """A real kill for want of memory, in a scope of its own, where this account may make one."""

    probe = ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=200M",
             "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue", sys.executable, "-c"]
    try:
        if subprocess.run([*probe, "pass"], capture_output=True, timeout=60).returncode:
            pytest.skip("no user scope with a memory limit on this computer")
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("no systemd-run on this computer")
    script = (
        "import subprocess, sys\n"
        "from woof.killed_stage import killed_words, oom_kills\n"
        "before = oom_kills()\n"
        "code = subprocess.run([sys.executable, '-c', 'x = bytearray(900 << 20)']).returncode\n"
        "print(killed_words('prepare', code, before=before))\n")
    ran = subprocess.run([*probe, script], capture_output=True, text=True, timeout=120)
    assert "The computer ran out of memory during prepare" in ran.stdout, ran.stdout + ran.stderr
    assert "of the 0.2 GiB it may use" in ran.stdout
