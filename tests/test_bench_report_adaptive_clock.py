"""`woof bench report` reads model hours from the step records, so an adaptive-clock run is timed right.

THE BREAKAGE THIS PREVENTS (11 Dec 2026, a 3 -> 1 km HRRR-suite area on the adaptive clock, RTX 5090, gpuwm 3.0.14):
the root's first step is 15 s and its mean step 23.5 s; the report counted 3600/15 steps an hour and told 52.9 s per
forecast hour where hour 2 took 33.6 s of wall, and `--hours 2-2` refused ("the run's step records end at forecast
hour 1"). On a fixed clock nothing changes. Fails on gpuwm 3.0.14.
"""
import json

from woof.bench_report import report


def _run(tmp_path, steps):
    run = tmp_path / "run"
    (run / "chain" / "run").mkdir(parents=True)
    lines = [{"event": "run_start", "emitted_unix_ms": 0}]
    for i, (model_seconds, wall_ms) in enumerate(steps, start=1):
        lines.append({"event": "step", "domain": 1, "step": i, "model_seconds": model_seconds,
                      "emitted_unix_ms": wall_ms, "dt": 0})
    (run / "chain" / "run" / "progress.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return run


def _adaptive():
    # First step 15 s, then 25 s steps landing on each hour (3600 = 15 + 25 x 143 + 10, the last step shortened to
    # land on it); one second of wall per step.
    out, t, ms = [], 0.0, 0
    for hour in (1, 2):
        while t < hour * 3600 - 1e-9:
            dt = 15.0 if t == 0 else min(25.0, hour * 3600 - t)
            t += dt
            ms += 1000
            out.append((t, ms))
    return out


def test_adaptive_clock_hours_come_from_the_records(tmp_path):
    steps = _adaptive()
    run = _run(tmp_path, steps)
    hour1 = sum(1 for s, _ in steps if s <= 3600)
    hour2 = len(steps) - hour1
    doc = report(run, hours=(2, 2))
    assert doc["per_hour"] == [{"hour": 2, "wall_s": float(hour2)}]
    assert doc["s_per_fh"] == float(hour2)
    half = report(run)
    a = steps[len(steps) // 2]
    z = steps[-1]
    assert half["s_per_fh"] == round((z[1] - a[1]) / 1000 / ((z[0] - a[0]) / 3600), 3)


def test_fixed_clock_is_unchanged(tmp_path):
    steps = [(15.0 * i, 1000 * i) for i in range(1, 481)]  # 2 h at 15 s, a second a step
    run = _run(tmp_path, steps)
    assert report(run, hours=(2, 2))["s_per_fh"] == 240.0
    assert report(run)["s_per_fh"] == 240.0
