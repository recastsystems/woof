"""A G3 stage's fdmany jobs are dealt to concurrent reference processes, each job exactly once.

The cost this removes: each fdmany process is one launch-bound host thread
with the card mostly idle, and storm48-real's five G3 stages took 510 of its
788 s warm on an RTX PRO 6000.  Breakage these tests prevent: a dealing that
dropped or repeated a direction would leave a direction without its rows (the
gate reads every job's output file) or run it twice; a count that ignored the
card's free memory or the jobs at hand would start processes that cannot fit
or have nothing to do; a count of 0 from the environment would run nothing.
"""
import json

import pytest

from woof.ad.regional import gates


def test_the_environment_sets_the_count_and_the_jobs_cap_it():
    assert gates.fd_processes(10, {gates.FD_PROCESSES_ENV: "3"}) == 3
    assert gates.fd_processes(2, {gates.FD_PROCESSES_ENV: "8"}) == 2
    assert gates.fd_processes(5, {gates.FD_PROCESSES_ENV: "1"}) == 1


@pytest.mark.parametrize("raw", ["0", "-2"])
def test_a_count_below_one_is_refused_by_name(raw):
    with pytest.raises(ValueError, match=gates.FD_PROCESSES_ENV):
        gates.fd_processes(5, {gates.FD_PROCESSES_ENV: raw})


def test_unset_the_count_follows_cores_card_memory_and_jobs():
    per = gates.FD_PROCESS_CARD_BYTES
    assert gates.fd_processes(20, {}, free_card_bytes=96 * 2 ** 30, cores=24) == gates.FD_PROCESSES_MAX
    assert gates.fd_processes(20, {}, free_card_bytes=96 * 2 ** 30, cores=2) == 2
    assert gates.fd_processes(20, {}, free_card_bytes=3 * per, cores=24) == 3
    assert gates.fd_processes(3, {}, free_card_bytes=96 * 2 ** 30, cores=24) == 3
    # no card answer, or too little free memory for one: one process, as before
    assert gates.fd_processes(20, {}, free_card_bytes=0, cores=24) == 1


def _manifest(tmp_path, n):
    jobs = [{"dirs": f"d{i}.npz", "grads": f"g{i}.npz", "out": f"o{i}.json", "masks": f"m{i}.npz"} for i in range(n)]
    man = tmp_path / "fd_all_1.json"
    man.write_text(json.dumps({"case": "storm48-real", "steps": 1, "sizes": [1.0, 0.1], "jobs": jobs,
                               "limiter_columns": True}), encoding="utf-8")
    return man, jobs


def test_one_process_runs_the_stage_manifest_itself(tmp_path):
    man, jobs = _manifest(tmp_path, 7)
    assert gates._fd_shards(man, jobs, 1) == [man]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fd_all_1.json"]


@pytest.mark.parametrize("n,k", [(37, 4), (7, 3), (4, 4)])
def test_every_job_is_dealt_exactly_once_and_the_rest_is_the_stage_manifest(tmp_path, n, k):
    man, jobs = _manifest(tmp_path, n)
    whole = json.loads(man.read_text(encoding="utf-8"))
    parts = gates._fd_shards(man, jobs, k)
    assert len(parts) == k
    dealt = []
    for p in parts:
        assert p.parent == man.parent and p.name.startswith("fd_all_1_part")
        q = json.loads(p.read_text(encoding="utf-8"))
        assert q["jobs"], p
        assert {key: v for key, v in q.items() if key != "jobs"} == {key: v for key, v in whole.items() if key != "jobs"}
        dealt.extend(j["out"] for j in q["jobs"])
    assert sorted(dealt) == sorted(j["out"] for j in jobs)
    assert len(dealt) == len(set(dealt))
    # the stage manifest is kept as written
    assert json.loads(man.read_text(encoding="utf-8")) == whole
