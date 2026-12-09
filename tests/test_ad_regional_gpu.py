"""The regional adjoint's gates on a card, through its front door: small, and at the release-cut size.

Breakage this prevents: a change to the engine's seams or launch observer, the
recorder, a seam or kernel adjoint handler, the generated kernels, the
checkpoint driver or the regional engine itself that makes the recorded
forward differ from the engine run with nothing attached (G1), a gradient wrong
against finite differences of that engine (G3, a "fail"), a kernel adjoint not
the transpose of its tangent-linear (G2), a gradient that does not repeat or a
zero seed that gives non-zero (G4), or a checkpointed gradient that differs
from the recording of the whole window.

Each test runs ``woof adjoint-test CASE`` in its own process: the recorder
must attach before the process loads its first kernel.  With
WOOF_AD_REFERENCE_PYTHON set to an interpreter holding the released wheel,
G1 is also checked against it and the finite differences come from it.
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest

from conftest import requires_gpu


def _door(tmp_path, *args, verdict_must_pass=True, env=None):
    receipt = tmp_path / "receipt.json"
    cmd = [sys.executable, "-m", "woof", "adjoint-test", *args, "--json", str(receipt),
           "--workdir", str(tmp_path / "work")]
    ref = os.environ.get("WOOF_AD_REFERENCE_PYTHON")
    if ref:
        cmd += ["--reference-python", ref]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, env=env)
    print(proc.stdout[-6000:])
    out = os.environ.get("WOOF_AD_REGIONAL_RECEIPT")
    if out and receipt.exists():
        tmp_out = f"{out}.{os.getpid()}.tmp"
        with open(tmp_out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(receipt.read_text(encoding="utf-8"))
        os.replace(tmp_out, out)
    if verdict_must_pass:
        assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    else:   # exit 1 is the verdict (it reads G3 too); anything else is a crash
        assert proc.returncode in (0, 1) and receipt.exists(), proc.stdout[-4000:] + proc.stderr[-4000:]
    return json.loads(receipt.read_text(encoding="utf-8"))


@requires_gpu
def test_regional_gates_small(tmp_path):
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    r = _door(tmp_path, "storm32", "--steps", "1,2", "--directions", "white-dyn")
    for win in r["windows"].values():
        assert all(v["bytes_differing"] == 0 for v in win["g1"].values())
        assert win["g4"]["repeat"]["holds"] and win["g4"]["zero_seed"]["holds"]
        # a result scoped out by name (several steps, grid-scale direction, the 6th-order
        # filter limiter; docs/adjoint.md) is reported but is not part of the verdict
        assert all(v["outcome"] != "fail" or v.get("scoped_out") for v in win["g3"].values())
    assert r["windows"]["2"]["checkpoints"]["2"]["bytes_differing"] == 0


def _clean_rows_hold(g3c, min_judged_dynamics=0):
    """Over one step, per direction, switching columns set aside: no direction fails except one refused by
    name, every row counts its switching columns, and at least ``min_judged_dynamics`` directions that
    perturb a dynamics field are judged (pass), not only not failed."""
    for d, v in g3c.items():
        assert len(v["switching_columns_by_size"]) == len(v["all_sizes"]), d
        assert v["outcome"] in ("pass", "fail", "not judged"), (d, v["outcome"])
        assert v["outcome"] != "fail" or v.get("refused_by_name"), (d, v["ratios"], v["reason"])
    dyn = {"u", "v", "w", "thp", "mup", "php"}
    judged = [d for d, v in g3c.items() if v["outcome"] == "pass" and dyn & set(v["perturbed"])]
    assert len(judged) >= min_judged_dynamics, (judged, {d: v["reason"] for d, v in g3c.items()})


@requires_gpu
def test_regional_gates_release_size(tmp_path):
    """The release rule on storm32: one step judged per direction and per field on the columns that never
    switch (counted, set aside), six steps for G1, G4 and the checkpoints."""
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    r = _door(tmp_path, "storm32", "--steps", "1,6",
              "--directions", "white-all,white-dyn,smooth-dyn,white-qv,white-hyd,white-land,fields")
    assert r["passed"]
    _clean_rows_hold(r["windows"]["1"]["g3_clean"])
    assert r["windows"]["6"]["checkpoints"]["3"]["bytes_differing"] == 0
    assert r["windows"]["6"]["checkpoints"]["6"]["bytes_differing"] == 0


REAL_CASES = ("storm48", "storm48calm")


def _real_cases_root(tmp_path):
    """The folder holding the real cases' WRF-input folders: WOOF_AD_REAL_CASES, else made through the door.

    Making them fetches the HRRR files of 18Z 21 May 2024 (NOAA's public archive) and needs the WPS
    geography (GPUWM_WPS_GEOG); with neither the test fails and says what to set.
    """
    root = os.environ.get("WOOF_AD_REAL_CASES")
    if root and all(os.path.isdir(os.path.join(root, c)) for c in REAL_CASES):
        return root
    geog = os.environ.get("GPUWM_WPS_GEOG")
    assert geog, ("the real-domain gate needs the storm48 and storm48calm WRF-input folders: set "
                  "WOOF_AD_REAL_CASES to a folder holding them, or GPUWM_WPS_GEOG to the WPS geography so the "
                  "test makes them (tools/ad/regional/make_real_case.py)")
    tool = os.path.join(os.path.dirname(__file__), os.pardir, "tools", "ad", "regional", "make_real_case.py")
    for c in REAL_CASES:
        subprocess.run([sys.executable, tool, c, str(tmp_path / "real"), "--geog-root", geog],
                       check=True, timeout=3600)
    return str(tmp_path / "real")


@requires_gpu
def test_regional_gates_radiation_every_step_and_filter_off(tmp_path):
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    r = _door(tmp_path, "storm32-radstep", "--steps", "6", "--directions", "white-dyn", "--no-kernel-g2")
    assert r["passed"]
    r = _door(tmp_path, "storm32-diff6off", "--steps", "6", "--directions", "white-dyn", "--no-kernel-g2")
    assert r["passed"]


@requires_gpu
def test_regional_g1_in_the_numerics_a_user_gets(tmp_path):
    """G1 of ``woof adjoint-test storm32-radstep --steps 6`` in fast numerics with its 3.0.13 defaults, as a user
    runs it (the battery names strict numerics in tests/conftest.py, which keeps the fast defaults off).

    Breakage this prevents: the reference process of the forward ('forward' mode) attached nothing and took the
    fast defaults while the recorded forward, and the finite-difference reference ('fd' mode, which attaches a
    launch observer), kept the ordinary kernels: G1 ended about 335,000 bytes differing and the PyTorch door's
    verdict was FAIL on the 3.0.13 candidate.  Needs no PyTorch, so the box run of record runs it.
    """
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    from woof.core import regional_speed
    env = {k: v for k, v in os.environ.items()
           if k not in (*regional_speed.FAST_DEFAULT_ENVS, regional_speed.FAST_DEFAULTS_ENV, "GPUWM_WRF_EXACT")}
    env["GPUWM_NUMERICS"] = "fast"
    r = _door(tmp_path, "storm32-radstep", "--steps", "6", "--directions", "white-dyn", "--no-kernel-g2",
              verdict_must_pass=False, env=env)
    for n, win in r["windows"].items():
        assert all(v["bytes_differing"] == 0 for v in win["g1"].values()), (n, win["g1"])


@requires_gpu
def test_regional_gates_map_factors(tmp_path):
    """storm32 on a map projection: the map-factor kernels a real regional domain runs.

    Breakage this prevents: every other case here has map factor 1, which never
    launches advance_mu_th_msf or advance_w_phi_msf; a real (projected) domain
    launches them on every acoustic substep.

    The finite-difference verdict (G3) is the release-size test's, as on the
    unprojected box; here: the recorded forward byte for byte the engine's (G1),
    every kernel's tangent-linear against its adjoint (G2, the map-factor
    kernels among them), repeat and zero seed (G4), and the checkpointed
    gradient equal to the stored one.
    """
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    r = _door(tmp_path, "storm32-msf", "--steps", "1,2", "--directions", "white-dyn", verdict_must_pass=False)
    for win in r["windows"].values():
        assert all(v["bytes_differing"] == 0 for v in win["g1"].values())
        assert win["g4"]["repeat"]["holds"] and win["g4"]["zero_seed"]["holds"]
    assert r["windows"]["2"]["checkpoints"]["2"]["bytes_differing"] == 0
    assert all(v.get("holds") is not False for v in r["kernels"].values())
    for name in ("advance_mu_th_msf", "advance_w_phi_msf"):
        assert r["kernels"][name]["holds"], r["kernels"][name]


@requires_gpu
def test_regional_checkpoint_radiation_after_step0():
    """Checkpointed gradient matches uncheckpointed byte for byte when radiation runs mid-window."""
    import cupy  # noqa: F401
    code = (
        "import numpy as np; "
        "from woof.ad import regional; "
        "from woof.ad.regional import cases as C, session; "
        "regional.attach(); "
        "st0, cfg = C.build_case('storm32-diff6off', spinup=37); "
        "snap = C.snapshot(st0); "
        "assert C._root(snap.physics.radiation_tendencies.rqv).size == C._root(snap.physics.radiation_tendencies.ru).size; "
        "rng = np.random.default_rng(21); "
        "seeds = {'thp': rng.standard_normal(st0.thp.shape) / (float(np.std(st0.thp.get())) * st0.thp.size)}; "
        "g_full = session.Adjoint(C.snapshot(snap), cfg, held_radiation='allow').gradient(6, seeds); "
        "g_ckpt = session.Adjoint(C.snapshot(snap), cfg, held_radiation='allow').gradient(6, seeds, slots=3); "
        "diffs = {f: int(np.count_nonzero(g_full[f].get().view(np.uint8) != g_ckpt[f].get().view(np.uint8))) for f in g_full}; "
        "assert all(v == 0 for v in diffs.values()), diffs"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]


@requires_gpu
def test_spilled_tape_swept_temporaries_and_host_slots_give_the_same_bytes():
    """Spilled recorded inputs, swept temporaries and host-memory checkpoint slots change no byte.

    Breakage this prevents: a 400 x 400 x 49 radiation step ran a 96 GB card out
    of memory while recording (every launch input copy was kept on the card);
    the copies now go to host memory once no later launch can share them and
    come back one launch at a time; temporaries the engine dropped are swept from
    the recorder (by buffer id) and their gradients released; slots live in host
    memory.  A copy read back with another layout, a copy spilled while a later
    launch still shared it, a swept buffer whose gradient went to a newer array
    at the same address, or a slot read back wrong would change the gradient;
    this compares the gradient with all of them off (the earlier code path) to
    the byte, over a window that crosses a radiation call, recorded and at 2 slots.
    """
    import cupy  # noqa: F401
    code = textwrap.dedent("""
        import os, sys, json
        import numpy as np
        from woof.ad import regional
        from woof.ad.regional import cases as C, session
        rec = regional.attach()
        st0, cfg = C.build_case('storm32-diff6off', spinup=37)
        snap = C.snapshot(st0)
        rng = np.random.default_rng(21)
        seeds = {f: rng.standard_normal(session.get_field(st0, f).shape) for f in ('u', 'thp', 'qv', 'php')}
        def run(spill, host_slots, slots):
            os.environ['WOOF_AD_REGIONAL_SLOTS_ON_HOST'] = '1' if host_slots else '0'
            rec.spill = spill
            rec.sweep_dead = rec.free_taken = spill
            rec.tape_card_budget = 0
            ad = session.Adjoint(C.snapshot(snap), cfg, held_radiation='allow')
            g = ad.gradient(6, seeds, slots=slots)
            return {f: v.get() for f, v in g.items()}, ad.info
        base, _ = run(False, False, None)
        spilled, info = run(True, False, None)
        assert info['tape_spilled_bytes'] > 0 and info['swept_roots'] > 0, info
        ck_dev, _ = run(False, False, 2)
        ck_host, _ = run(True, True, 2)
        out = {}
        for name, g in (('spilled', spilled), ('ckpt_device', ck_dev), ('ckpt_host', ck_host)):
            out[name] = sum(int(np.count_nonzero(base[f].view(np.uint8) != g[f].view(np.uint8))) for f in base)
        print(json.dumps(out))
        assert all(v == 0 for v in out.values()), out
    """)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1200)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]


@requires_gpu
def test_a_window_holding_radiation_is_refused_by_name():
    """storm32's window starts on a radiation call: 2 steps hold its heating, and the window runs with one line.

    Graupel is not refused: a seed on qg runs and the gradient with respect
    to qg is reported (the storm200 graupel ratio was the float32 engine's
    rounding, docs/adjoint.md).

    The name is the one woof/ad/regional/PROVEN.json records.  Until
    a53c0d1fdc such a window was refused; since then it runs and says once per
    process, on stderr, what was measured over it (+3 % / -4.5 % on one card,
    0.996 / 1.002 on another; docs/adjoint.md "Held radiation").  One step on
    the call, and radiation every step, run with no line.
    """
    import cupy  # noqa: F401
    code = textwrap.dedent("""
        import numpy as np
        from woof.ad import regional
        from woof.ad.regional import cases as C, session
        from woof.ad.regional.suite import RefusedOption
        regional.attach()
        st0, cfg = C.build_case("storm32")
        snap = C.snapshot(st0)
        seeds = {"thp": np.ones(st0.thp.shape) / st0.thp.size}
        a = session.Adjoint(C.snapshot(snap), cfg)
        g = a.gradient(1, seeds)
        assert a.info["radiation_called"] == [True], a.info
        assert "qg" in g and "refused_responses" not in a.info, (sorted(g), a.info)
        g = session.Adjoint(C.snapshot(snap), cfg).gradient(1, {"qg": seeds["thp"]})
        assert "qg" in g and bool((g["qg"] != 0).any())
        # Since a53c0d1fdc a window that calls radiation and then holds it runs, with one line on stderr
        # per process (suite.note_held_radiation; docs/adjoint.md, 'Held radiation').
        for slots in (None, 2):
            a = session.Adjoint(C.snapshot(snap), cfg)
            g = a.gradient(3, seeds, slots=slots)
            assert a.info["held_radiation_steps"] == [1, 2], a.info
            assert "qg" in g, sorted(g)
        st1, cfg1 = C.build_case("storm32-radstep")
        a = session.Adjoint(st1, cfg1)
        a.gradient(3, seeds)
        assert a.info["radiation_called"] == [True] * 3 and a.info["held_radiation_steps"] == [], a.info
    """)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1200)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    assert proc.stderr.count("holds that heating from its step 2") == 1, proc.stderr[-4000:]


@pytest.fixture(scope="module")
def real_cases_root(tmp_path_factory):
    """The real cases' WRF-input folder, found or made once for both cases."""
    return _real_cases_root(tmp_path_factory.mktemp("ad-real"))


# One test per case, each under its own bound.  THE BREAKAGE THIS PREVENTS: both cases ran in one test under
# the GPU leg's single 1,500 s pytest bound; on a loaded host the pair passed its own verdict (1,236 s) and
# then ran past the bound, so the leg went red on a test that had passed.  Each bound is twice the slowest
# wall time measured for the case (_REAL_CASE_SECONDS): storm48-real 1,288 s from an empty kernel cache with one
# reference process per G3 stage (RTX PRO 6000, 24 cores, 8 Dec 2026); storm48calm-real 430 s there with four
# processes and its kernels compiled, its cold time unmeasured, so it takes storm48-real's.
_REAL_CASE_SECONDS = {"storm48-real": 1290, "storm48calm-real": 1290}


@requires_gpu
@pytest.mark.parametrize("case,need", [
    pytest.param("storm48-real", 0, id="storm48-real",
                 marks=pytest.mark.timeout(2 * _REAL_CASE_SECONDS["storm48-real"])),
    pytest.param("storm48calm-real", 2, id="storm48calm-real",
                 marks=pytest.mark.timeout(2 * _REAL_CASE_SECONDS["storm48calm-real"])),
])
def test_regional_gates_real_domain_one_step(case, need, real_cases_root, tmp_path, monkeypatch):
    """The release rule on real 3 km states: storm48-real (the most convective mixed 48 x 48 x 49 window of
    the HRRR-started Iowa storm case) and storm48calm-real (its calmest window), Lambert, through the
    WRF-input door, after 1 h of the engine's own spin-up.

    Breakage this prevents: a derivative term wrong on a real map-projected state that the idealised box
    never exercises; per direction and field, with the columns where the engine switches branch counted
    and set aside, a steady wrong fraction fails unless the adjoint refuses that field by name.  On the
    calm box the dynamics must be judged, not only not failed.
    """
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    monkeypatch.setenv("WOOF_AD_REAL_CASES", real_cases_root)
    (tmp_path / case).mkdir(exist_ok=True)
    r = _door(tmp_path / case, case, "--steps", "1", "--directions", "white-all,white-dyn,smooth-dyn,fields",
              verdict_must_pass=False)
    win = r["windows"]["1"]
    assert all(v["bytes_differing"] == 0 for v in win["g1"].values()), case
    assert win["g4"]["repeat"]["holds"] and win["g4"]["zero_seed"]["holds"], case
    assert all(v.get("holds") is not False for v in r["kernels"].values()), case
    _clean_rows_hold(win["g3_clean"], min_judged_dynamics=need)
    assert r["passed"], case
