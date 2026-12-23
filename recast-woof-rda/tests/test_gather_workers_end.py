"""The worker processes of `build-obs` end with the program that started them. A gather that crashed, was killed or was
stopped left every worker behind for ever (one holding the queue, the others waiting for it, one writing its result to
nobody), and a machine that gathers every hour filled up with them."""
import os
import signal
import subprocess
import sys
import time

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counts the processes of a session in /proc")

GATHER = r"""
import datetime as dt, multiprocessing, os, signal, sys, time
from pathlib import Path
from woof_rda.obs import build_cycle_obs as bco

end, start, out = sys.argv[1:4]
if start != "default":
    multiprocessing.set_start_method(start)
if hasattr(bco, "s3_list_all"):           # one volume a radar, none of them fetched
    bco.s3_list_all = lambda sess, bucket, prefix: [prefix + prefix.split("/")[3] + prefix[:10].replace("/", "") + "_171000_V06"]
bco.download_url = lambda sess, url, dest, *a, **k: dest
real = bco.cf.ProcessPoolExecutor

def pool(*args, **kw):
    ex = real(*args, **kw)
    for job in [ex.submit(time.sleep, 0.2) for _ in range(12)]:
        job.result()
    print("WORKERS", len(ex._processes), flush=True)
    ex.submit(time.sleep, 600)              # one worker is busy, one hands over a large result, the others wait
    ex.submit(bytes, 80_000_000)
    time.sleep(0.05)
    os.abort() if end == "crashed" else os.kill(os.getpid(), signal.SIGKILL if end == "killed" else signal.SIGTERM)
    time.sleep(60)

bco.cf.ProcessPoolExecutor = pool
bco.build_archive_cycle_obs(dt.datetime(2026, 8, 20, 17, 15, tzinfo=dt.timezone.utc), (-84.7, -78.5, 26.7, 31.7), Path(out), window_min=15,
                            cadence_min=15, use_hrrr_bg=False, workers_cpu=4)
"""


def _session(sid):
    """The live processes of a session."""
    found = []
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            state, _, _, session = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[:4]
        except OSError:
            continue
        if int(session) == sid and state != "Z":
            found.append(int(p))
    return found


@pytest.mark.parametrize("end,start", [("killed", "default"), ("stopped", "default"), ("crashed", "default"), ("killed", "forkserver"),
                                       ("killed", "spawn")])
def test_no_worker_outlives_the_gather(tmp_path, end, start):
    log = tmp_path / "gather.log"
    with open(log, "w") as f:
        run = subprocess.Popen([sys.executable, "-c", GATHER, end, start, str(tmp_path / "obs")], stdout=f, stderr=f, start_new_session=True)
    try:
        code = run.wait(timeout=120)
        assert "WORKERS 4" in log.read_text(), log.read_text()[-2000:]
        assert code == -{"killed": signal.SIGKILL, "stopped": signal.SIGTERM, "crashed": signal.SIGABRT}[end], log.read_text()[-2000:]
        until = time.monotonic() + 15
        while _session(run.pid) and time.monotonic() < until:
            time.sleep(0.1)
        assert _session(run.pid) == []
    finally:
        if _session(run.pid):
            os.killpg(run.pid, signal.SIGKILL)
