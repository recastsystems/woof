"""A split run exchanging between RK stages reproduces the one-card run byte for byte.

The ranks of a threaded split run refresh their stage-advanced fields across
the seams between RK stages (tilestream.stage_exchange), so the halo covers
one stage (``3 + ns``, the limiter's cell and the seam fiction) instead of the whole step, and
the post-step seam leaves out the carriers tilestream.seam_carriers names.
Every test drives the rank gate (tilestream.ranks_gate.integrate): ranks on
one card against the resident one-card run, every carrier of the store, the
scalars and the canonical digest compared bit for bit, across a live change
of ``dt`` and ``time_step_sound``.  All of them run with the gate's 25 m/s
wind: on the gate's quiescent state a halo too narrow for the step stays
bit-exact for longer than these runs (measured: the control below did not
fire without the wind), so a calm run would prove nothing about the seam.

Breakages these catch:

* a field a stage hands the next one missing from the stage seam, or a
  stage seam queued on the wrong stream or out of order -- the narrow halo
  then lets stale cells reach owned ones (the control test shows the gate
  sees it: with the stage seam emptied the same run differs);
* a pruned carrier that some step does read in the halo;
* the balanced cut of four ranks owning a column twice or never;
* a rank failing inside its step leaving the others waiting at a stage seam
  forever, or the failure reported as the barrier the others were released
  from instead of the real one; a later step after such a failure hanging;
* the sequential road (one thread, no stage seam) given the narrow halo;
* in strict numerics, a new carrier difference beside the base's one known
  history-only difference, and WRF's carried stage masses dropped from the
  stage seam (a fail-first control).

The emdiv rung runs MUDF across the stage seam, but this gate cannot see it
left out: emdiv 0.01 to 0.1 over 12 to 30 steps, both rungs, winds of 25 and
40 m/s, gave no difference without it (on the real 3 km mp 8 suite 323
field-frames moved).  tests/test_stage_halo.py pins the stage seam's member
list instead.

Not covered here: the stream ordering of the stage seam (the next stage
waiting on its own packs and on every unpack).  On one card the copy and
compute streams overlap too little for a missing wait to show; that order is
held by the code (``StageExchange._issue``) and by the 8-card run.

Configurations the rungs below do not reach and no one has shown at home:
cumulus with a stage seam, a sea-ice or ocean model on the
seam, ``rk_ord = 2``, IEVA, ``WOOF_ACOUSTIC_GRAPH`` and open or periodic
boundaries on ranks.  The stage radius ``3 + ns`` had zero measured slack on
the real 3 km mp 8 suite at ``ns = 8`` (one cell narrower changed values).
"""
from dataclasses import replace
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.gpu

# Every test steps ranks on a card through the rank gate.
cupy = pytest.importorskip("cupy")


WIND = 25.0
#: Steps every run takes.  An emptied stage seam (the control) reaches owned cells within 24 steps, not within 12.
STEPS = 24


def _stage_halo(cfg):
    from woof.core.streaming import ranked_halo
    return ranked_halo(cfg)


@pytest.mark.parametrize("rung", ["lean", "mynn"])
def test_two_ranks_with_a_stage_seam_equal_one_card(rung):
    from tilestream.ranks_gate import config, integrate
    cfg = config(nx=96, ny=80, nz=12, rung=rung)
    result = integrate(cfg, grid=(1, 2), mode="threads", nsteps=STEPS, wind=WIND)
    devices = result["devices"]
    assert devices["halo"] == _stage_halo(cfg)
    from woof.core.streaming import ranked_halo
    assert devices["halo"] < ranked_halo(cfg, stage_exchange=False)
    stage = devices["stage_seam"]
    assert stage["exchanges"] == 2 * STEPS, stage
    assert devices["seam_carriers"] > 0 and devices["seam_carriers_left_out"] > 0, devices
    assert {"state/u", "state/v", "state/w", "state/thp", "state/php", "state/mup",
            "state/qv"} <= set(stage["fields"])


def test_four_ranks_on_a_balanced_cut_equal_one_card():
    from tilestream.ranks_gate import config, integrate
    cfg = config(nx=96, ny=80, nz=12)
    result = integrate(cfg, grid=(1, 4), mode="threads", nsteps=STEPS, wind=WIND)
    windows = [shape[1] for shape in result["devices"]["rank_shapes"]]
    assert max(windows) - min(windows) <= 1, windows


def test_two_ranks_with_the_emdiv_filter_equal_one_card():
    """emdiv = 0.01: the acoustic loop of each stage leaves MUDF for the next, and the stage
    seam carries it."""
    from tilestream.ranks_gate import config, integrate
    cfg = replace(config(nx=96, ny=80, nz=12), emdiv=0.01)
    result = integrate(cfg, grid=(1, 2), mode="threads", nsteps=STEPS, wind=WIND)
    assert "scratch/acoustic_mudf" in result["devices"]["stage_seam"]["fields"]


def test_emptied_stage_seam_is_seen_by_the_gate(monkeypatch):
    """Fail-first control: the narrow halo without its stage seam must not pass.

    Stale halo cells then reach owned ones: the gate finds the carriers
    different, or a scheme's own health check refuses the unphysical values
    first (negative cloud water, seen on this gate).
    """
    from tilestream import stage_exchange
    from tilestream.ranks import RankedRunError
    from tilestream.ranks_gate import config, integrate

    def issue_nothing(self):
        self.exchanges += 1

    monkeypatch.setattr(stage_exchange.StageExchange, "_issue", issue_nothing)
    with pytest.raises((AssertionError, RankedRunError),
                       match="differ from resident|must be finite"):
        integrate(config(nx=96, ny=80, nz=12), grid=(1, 2), mode="threads",
                  nsteps=STEPS, change_live=False, wind=WIND)


def test_a_failing_rank_releases_the_stage_seam_and_the_next_step_runs(monkeypatch):
    from woof.core import dycore, streaming
    from woof.core.devices import DeviceOptions
    from tilestream import stage_exchange
    from tilestream.ranks import RankedRunError
    from tilestream.ranks_gate import config, fixture, make_ranked
    cfg = config(96, 80, 12)
    state, bundle = fixture(cfg)
    options = DeviceOptions(count=2, ids=(0, 0))
    streamed = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options),
                           options, None, "threads")
    run = streamed.tiled_run
    original = stage_exchange.StageExchange.exchange
    fail = {"left": 1}

    def exchange(self, rank):
        if rank == 1 and fail["left"]:
            fail["left"] -= 1
            raise ValueError("injected stage failure on rank 1")
        return original(self, rank)

    monkeypatch.setattr(stage_exchange.StageExchange, "exchange", exchange)
    try:
        run.store                # the last good state, exposed for the next sweep
        with pytest.raises(RankedRunError, match="injected stage failure on rank 1"):
            run.sweep(1)
        run.sync_all()
        before = run._stage.exchanges
        run._exposed = True      # the failed step half-ran: start again from the store
        run.sweep(1)             # re-armed: neither rank waits on the broken seam
        run.sync_all()
        assert run._stage.exchanges == before + 2
    finally:
        run.close()
        dycore.reset_wrf_cfl_recording()
    del state


def test_the_sequential_road_keeps_the_whole_step_halo():
    from woof.core import streaming
    from woof.core.devices import DeviceOptions
    from tilestream.ranks_gate import config, fixture, make_ranked
    cfg = config(96, 80, 12)
    state, bundle = fixture(cfg)
    del state
    options = DeviceOptions(count=2, ids=(0, 0))
    streamed = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options),
                           options, None, "sequential")
    run = streamed.tiled_run
    try:
        assert run._stage is None
        assert run.halo == streaming.ranked_halo(cfg, stage_exchange=False)
    finally:
        run.close()


_STRICT = """
import contextlib, io, json
from tilestream.ranks_gate import config, integrate
from woof.core import dycore
assert dycore.WRF_EXACT

def gate(mode):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            integrate(config(nx=96, ny=80, nz=12), grid=(1, 2), mode=mode, nsteps=STEPS, wind=25.0)
        except AssertionError:
            pass
    rows = [json.loads(line) for line in out.getvalue().splitlines() if line.startswith('{"config"')]
    assert len(rows) == 1, out.getvalue()[-2000:]
    r = rows[0]
    return dict(halo=r["devices"]["halo"], stage=(r["devices"].get("stage_seam") or {}).get("exchanges"),
                state_differing=sorted(r["state_differing"]), scalar_equal=r["scalar_equal"],
                digest_equal=r["resident_digest"] == r["ranked_digest"])

print("STRICT_STAGE " + json.dumps(dict(threads=gate("threads"), sequential=gate("sequential"))))
"""


_STRICT_NO_MASSES = """
import contextlib, io, json
from tilestream import stage_exchange
from tilestream.ranks import RankedRunError
from tilestream.ranks_gate import config, integrate
from woof.core import dycore
assert dycore.WRF_EXACT
stage_exchange.STAGE_SCRATCH = ("acoustic_mudf",)
out = io.StringIO()
caught = None
with contextlib.redirect_stdout(out):
    try:
        integrate(config(nx=96, ny=80, nz=12), grid=(1, 2), mode="threads", nsteps=STEPS,
                  wind=25.0, change_live=False)
    except (AssertionError, RankedRunError) as error:
        caught = str(error)[:300]
rows = [json.loads(line) for line in out.getvalue().splitlines() if line.startswith('{"config"')]
r = rows[-1] if rows else {}
print("STRICT_NO_MASSES " + json.dumps(dict(
    caught=caught, state_differing=sorted(r.get("state_differing") or []),
    digest_equal=(r.get("resident_digest") == r.get("ranked_digest")) if r else None)))
"""


@pytest.mark.parametrize("rung", [dict(cu_physics=1), dict(rk_ord=2), dict(zadvect_implicit=1)],
                         ids=["kain_fritsch", "rk2", "ieva"])
def test_two_ranks_with_a_stage_seam_equal_one_card_on_more_configurations(rung):
    """Rungs the two suites do not reach: cumulus with the stage seam, two RK stages (one
    stage exchange per step) and IEVA's implicit vertical advection."""
    from tilestream.ranks_gate import config, integrate
    try:
        cfg = replace(config(nx=96, ny=80, nz=12), **rung)
    except Exception as error:          # noqa: BLE001 - a combination the gate grid refuses
        pytest.skip(f"{rung}: {error}")
    result = integrate(cfg, grid=(1, 2), mode="threads", nsteps=STEPS, wind=WIND)
    stages = int(getattr(cfg, "rk_ord", 3))
    assert result["devices"]["stage_seam"]["exchanges"] == (stages - 1) * STEPS


@pytest.mark.parametrize("variant", ["wrf_471", "wrf_legacy"])
def test_two_ranks_with_a_stage_seam_equal_one_card_with_the_conservative_rows(variant, monkeypatch):
    """Fast numerics' implicit-advection rows (ieva.flux_form), which this strict battery would not
    reach: their column-mass estimate reads the window's frame row differently."""
    from woof.core import ieva
    from tilestream.ranks_gate import config, integrate
    monkeypatch.setattr(ieva, "_FLUX_FORM", True)
    cfg = replace(config(nx=96, ny=80, nz=12), zadvect_implicit=1, zadvect_implicit_variant=variant)
    result = integrate(cfg, grid=(1, 2), mode="threads", nsteps=STEPS, wind=WIND)
    assert result["devices"]["stage_seam"]["exchanges"] == (int(getattr(cfg, "rk_ord", 3)) - 1) * STEPS


def test_strict_carried_masses_left_off_the_stage_seam_are_seen():
    """Fail-first control for the strict stage seam: without WRF's carried stage masses the
    split run must differ from the one-card run (256 field-frames moved on the real 3 km HRRR
    route)."""
    import json
    env = dict(os.environ, GPUWM_WRF_EXACT="1")
    proc = subprocess.run([sys.executable, "-c", _STRICT_NO_MASSES.replace("STEPS", str(STEPS))], env=env,
                          capture_output=True, text=True, timeout=1800)
    if "lacks the strict scalar ASIN contract" in proc.stderr:
        pytest.skip("no strict scalar contract in this checkout's static-fields bridge")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    line = [row for row in proc.stdout.splitlines() if row.startswith("STRICT_NO_MASSES ")]
    assert line, proc.stdout[-3000:]
    got = json.loads(line[-1][len("STRICT_NO_MASSES "):])
    moved = (got["caught"] is not None or got["digest_equal"] is False
             or [n for n in got["state_differing"] if n != "scratch/wrf_history_t"])
    assert moved, got


def test_strict_numerics_stage_seam_adds_no_difference_to_the_whole_step_halo():
    """GPUWM_WRF_EXACT=1 is read at import, so this runs in its own process.

    Two ranks with the stage seam and the narrow halo (threads) against two
    ranks with the whole-step halo and no stage seam (sequential), each
    compared with the resident run by the rank gate.  The stage seam must add
    no carrier difference, must keep the scalars and the canonical digest
    equal, and must run in strict numerics.  The comparison is against the
    whole-step road rather than an empty list because a strict split run of
    the base already differs from the resident run in one history-only
    carrier (scratch/wrf_history_t, the history temperature the ranked
    post-step hook writes); that defect is outside the stage seam, and once it
    is fixed both lists are empty and this test still holds.
    """
    import json
    env = dict(os.environ, GPUWM_WRF_EXACT="1")
    proc = subprocess.run([sys.executable, "-c", _STRICT.replace("STEPS", str(STEPS))], env=env,
                          capture_output=True, text=True, timeout=1800)
    if "lacks the strict scalar ASIN contract" in proc.stderr:
        pytest.skip("this checkout's static-fields bridge has no strict scalar contract, so "
                    "strict numerics cannot build the gate's state here "
                    "(cargo build --release -p static-fields, or WOOF_STATIC_BRIDGE)")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    line = [row for row in proc.stdout.splitlines() if row.startswith("STRICT_STAGE ")]
    assert line, proc.stdout[-3000:]
    got = json.loads(line[-1][len("STRICT_STAGE "):])
    threads, sequential = got["threads"], got["sequential"]
    assert threads["stage"] and threads["stage"] > 0, got
    assert sequential["stage"] is None, got
    assert threads["halo"] < sequential["halo"], got
    assert threads["state_differing"] == sequential["state_differing"], got
    # Both roads share the pruned post-step seam, so a strict pruning defect common to both
    # would pass the line above: the list is also held to the base's one known difference
    # (or none, once the split-identity work clears it).
    assert threads["state_differing"] in ([], ["scratch/wrf_history_t"]), got
    assert threads["scalar_equal"] and threads["digest_equal"], got
