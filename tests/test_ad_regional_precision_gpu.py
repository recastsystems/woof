"""The regional adjoint in single precision, on a card, through its front door.

Breakage this prevents: a kernel whose single-precision adjoint is not the
derivative (a cancellation single precision cannot carry, a product outside
its range), a window whose single gradient is not the double one, a forecast
that the choice of the derivative's arithmetic changes, a double gradient that
it changes, or a single run that holds as much of the card as the double.
"""
import json
import os
import subprocess
import sys
import textwrap

from conftest import requires_gpu

CASE = os.environ.get("WOOF_AD_PRECISION_CASE", "storm32")


@requires_gpu
def test_the_gates_hold_in_single_precision(tmp_path):
    """Every gate of ``woof adjoint-test`` on the single-precision derivative, one step and two."""
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    from woof.ad.regional import precision
    receipt = tmp_path / "receipt.json"
    proc = subprocess.run([sys.executable, "-m", "woof", "adjoint-test", CASE, "--steps", "1,2", "--directions",
                           "white-dyn", "--ad-grad-prec", "f32", "--json", str(receipt), "--workdir",
                           str(tmp_path / "work")], capture_output=True, text=True, timeout=7200)
    print(proc.stdout[-6000:])
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    r = json.loads(receipt.read_text(encoding="utf-8"))
    assert r["precision"] == "f32"
    for n, win in r["windows"].items():
        assert all(v["bytes_differing"] == 0 for v in win["g1"].values()), n      # the forecast is untouched
        assert win["g4"]["repeat"]["holds"] and win["g4"]["zero_seed"]["holds"], n
        # Within 1e-2 of the double gradient, or of twice what the start's own last digits move that gradient by in at
        # least two of five starts: one cell of this case stands where the surface layer turns stable.
        assert win["single_window"]["finite"] and win["single_window"]["holds"], win["single_window"]
        assert set(win["double_launches"]) <= set(precision.DOUBLE_ONLY), win["double_launches"]
    # a kernel the table keeps in double ran there, by name, inside a single-precision window
    assert r["windows"]["1"]["double_launches"].get("thompson_final_phase_cleanup_with_columns", 0) > 0
    assert r["windows"]["2"]["checkpoints"]["2"]["bytes_differing"] == 0
    rows = r["kernels"]
    judged = {k: v for k, v in rows.items() if v["holds"] is not None}
    assert len(judged) >= 70, sorted(judged)
    assert all(v["holds"] for v in judged.values()), {k: v for k, v in judged.items() if not v["holds"]}
    single = {k: v["against_double"] for k, v in judged.items() if v["arithmetic"] == "f32"}
    assert set(judged) - set(single) == set(judged) & set(precision.DOUBLE_ONLY)
    # within 1e-3 of the double adjoint, or of what a few units in the last place of the inputs move that adjoint by
    assert all(v["holds"] for v in single.values()), single
    # (rain evaporation: 5.0e-3 off, where 4 units in the last place of the temperature move the double adjoint by 5.6e-2)
    assert {k for k, v in single.items() if v["resolution"]} <= {
        "ysu_column", "sfclay_column", "thompson_rain_evaporation_with_density_history_and_presence"}, single
    differences = r["kernel_differences"]
    assert not [k for k, v in differences.items() if v["outcome"] == "fail"], differences
    assert sum(v["outcome"] == "pass" for v in differences.values()) >= 40, differences


@requires_gpu
def test_the_choice_changes_neither_the_forecast_nor_the_double_gradient(tmp_path):
    """One process: the double gradient with WOOF_AD_GRAD_PREC=f64, with "f64" and after a single run are the same bytes;
    the forecast each recorded is the same bytes; the single gradient is close, finite and float64 to the caller."""
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    out = tmp_path / "out.json"
    code = textwrap.dedent(f"""
        import json
        import numpy as np, cupy as cp
        from woof.ad.regional import cases, gates, precision, session
        rec = session.attach()
        state, cfg = cases.build_case({CASE!r})
        fields = session.state_fields(state)
        seeds = {{"thp": np.full(state.thp.shape, 1.0 / state.thp.size)}}
        def run(**kw):
            cp.get_default_memory_pool().free_all_blocks()
            adj = session.Adjoint(cases.snapshot(state), cfg, **kw)
            g = {{f: v.get() for f, v in adj.gradient(1, seeds).items()}}
            return adj, g, {{f: session.get_field(adj.state, f).get() for f in fields}}
        a, ga, ea = run()
        s, gs, es = run(precision="f32")
        b, gb, eb = run(precision="f64")
        same = lambda x, y: all(np.array_equal(np.ascontiguousarray(x[f]).view(np.uint8),
                                               np.ascontiguousarray(y[f]).view(np.uint8)) for f in x)
        # thp's own weight times a constant: in single the seed is scaled by a power of two and scaled back
        t = session.Adjoint(cases.snapshot(state), cfg, precision="f32").gradient(
            1, {{"thp": seeds["thp"] * 2.0 ** -60}})
        json.dump(dict(precision=[a.info["precision"], s.info["precision"], b.info["precision"]],
                       double_same=same(ga, gb), forecast_same=same(ea, es) and same(ea, eb),
                       dtypes=sorted({{str(v.dtype) for v in gs.values()}}),
                       window=gates._single_window(gs, state, cfg, 1, seeds, lambda st, c: session.Adjoint(st, c, precision="f64")),
                       scaled=all(np.array_equal(t[f].get() * 2.0 ** 60, gs[f]) for f in gs)), open({str(out)!r}, "w"))
        """)
    env = {**os.environ, "WOOF_AD_GRAD_PREC": "f64"}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=3600, env=env)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["precision"] == ["f64", "f32", "f64"]
    assert r["double_same"] and r["forecast_same"]
    assert r["dtypes"] == ["float64"]
    print("window", json.dumps(r["window"]))
    assert r["window"]["finite"] and r["window"]["holds"], r["window"]
    assert r["scaled"], "a measure 2**60 smaller must give the same gradient 2**60 smaller, to the bit"
