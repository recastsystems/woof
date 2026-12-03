# SPDX-License-Identifier: Apache-2.0
"""A recording runs on the route whose kernels have derivatives, says which, and refuses a plan with a kernel kind that
has none when it is sealed (no card).

THE BREAKAGE (2026-11-18): a 12 km plan recorded with the 0.6.0 recorder sealed and replayed exactly and then
failed the release's own check (whole-state dot 0.228 over 15 minutes; the gradient promised 0.71 to 0.77 of the real
change): the forecast ran cupy_getitem_mask (the transport's density check, a float gather with no derivative), and a
recording through --init on the 12 km row also ran the four-kernel regional column solve, which has no derivative
rows. Nothing said so until a window ran.
"""
from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from woof.hex import ad_doors as d
from woof.hex.ad.record import chain, coverage, env, route


def _plan(path: Path, kinds: dict[str, int]) -> Path:
    ops = [{"kind": "kernel", "function": k} for k, n in kinds.items() for _ in range(n)]
    path.write_text(json.dumps({"blocks": {"step_01": ops + [{"kind": "synchronization"}]}}))
    return path


def test_the_default_route_is_the_derivative_forms():
    assert route.default() == "derivative"
    words = route.words("derivative")
    # the plain forms the door table already asked for, and the two a 12 km --init recording lacked
    for knob, value in {"WOOF_HEX_PAIR_ADD": "plain", "WOOF_HEX_OZONE_MONTHS": "all", "WOOF_HEX_EDGE_HOIST": "0",
                        "WOOF_HEX_MYNNEDMF_LANES": "16", "WOOF_HEX_REGIONAL_ACOUSTIC_SPLIT": "0",
                        "WOOF_HEX_MEMBER_MEMORY": "single", "WOOF_HEX_MEM_ACOUSTIC": "0"}.items():
        assert words[knob] == value
    assert route.words("forecast") == {}
    assert set(route.table()["routes"]["derivative"]["why"]) == set(words)


def test_the_route_words_win_in_every_forecast_of_the_recording(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_REGIONAL_ACOUSTIC_SPLIT", "1")
    monkeypatch.setattr(env, "runtime_env", lambda card: {"CUDA_VISIBLE_DEVICES": str(card), **__import__("os").environ})
    o = types.SimpleNamespace(work=tmp_path, compile_workers=2, xdg=None, lam=None, route="derivative")
    assert chain._base_env(o, "0")["WOOF_HEX_REGIONAL_ACOUSTIC_SPLIT"] == "0"
    o.route = "forecast"
    assert chain._base_env(o, "0")["WOOF_HEX_REGIONAL_ACOUSTIC_SPLIT"] == "1"


def test_the_recorder_command_takes_the_route():
    out = subprocess.run([sys.executable, "-m", "woof.hex.ad.record", "record", "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "--route" in out.stdout and "derivative" in out.stdout


def test_the_door_hands_its_route_to_the_recorder(tmp_path, monkeypatch):
    row = dict(d.load_table()["rows"]["hrrrv5-any"], mesh="x1.40962", dt_s=450)
    for name in ("grid.nc", "oro.nc", "init.nc"):
        (tmp_path / name).write_bytes(b"x")
    seen = {}

    def run(argv, stdout=None, stderr=None, env=None, **kw):
        seen["argv"] = argv
        return types.SimpleNamespace(returncode=7)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.delenv(d.RECORDER_ENV, raising=False)
    monkeypatch.setattr(d, "resolve_runner", lambda named: tmp_path / "ad-binder")
    for asked, want in ((None, "derivative"), ("forecast", "forecast")):
        args = types.SimpleNamespace(grid=str(tmp_path / "grid.nc"), oro=str(tmp_path / "oro.nc"), steps=None,
                                     out=str(tmp_path / f"out-{want}"), init=str(tmp_path / "init.nc"), card="0",
                                     cards=None, runner=None, record_route=asked)
        with pytest.raises(d.AdDoorError, match="recording from"):
            d.record_plan(args, tmp_path, row)
        at = seen["argv"].index("--route")
        assert seen["argv"][at + 1] == want


def test_a_kind_with_no_derivative_is_named(tmp_path):
    plan = _plan(tmp_path / "plan.json", {"acoustic_coefficients_v841": 3, "cupy_getitem_mask": 15,
                                          "acoustic_column_sweep_regional_v841": 2,
                                          "cupy_isfinite__float32_bool": 15, "cupy_maximum__int32_int32_int32": 15,
                                          "cupy_copy__bool_bool": 30, "upper_cam_f32": 4, "upper_rayleigh_f32": 4,
                                          "ntiedtke_cuascn": 1, "tempo_warp_steps": 1, "validate_density_v841": 1})
    result = coverage.check(plan)
    assert result["missing"] == {"cupy_getitem_mask": 15, "acoustic_column_sweep_regional_v841": 2}
    assert result["by"]["checked"] >= 1 and result["by"]["no-float-word"] >= 3 and result["by"]["rule"] == 2
    assert any(x.startswith("ntiedtke_cuascn (hrrrv5-q12") for x in result["held_by_name"])
    words = coverage.refusal(result)
    assert "cupy_getitem_mask (15 launches)" in words and "nothing was sealed" in words


def test_the_example_plans_table_holds_neither_defect_kind():
    doc = json.loads(coverage.KINDS_FILE.read_text())
    assert len(doc["plans"]) == 3 and len(doc["kinds"]) > 200
    for kind in ("cupy_getitem_mask", "acoustic_column_pre_regional_v841", "acoustic_column_sweep_regional_v841"):
        assert kind not in doc["kinds"]
    assert "acoustic_column_solve_regional_v841" in doc["kinds"] and "validate_density_v841" in doc["kinds"]


def test_float_results_are_not_taken_for_bool_or_integer():
    # kinds no example plan runs, so the name rule alone decides
    for kind in ("cupy_greater__float64_float64_bool", "cupy_copy__int16_int64", "cupy_bitwise_or__uint8_uint8_uint8",
                 "cupy_copy__float64_float32x", "cupy_subtract__float64_float64_float64", "cupy_getitem_mask"):
        assert kind not in coverage.checked_kinds()
    assert coverage.why_covered("cupy_greater__float64_float64_bool") == "no-float-word"
    assert coverage.why_covered("cupy_copy__int16_int64") == "no-float-word"
    assert coverage.why_covered("cupy_bitwise_or__uint8_uint8_uint8") == "no-float-word"
    assert coverage.why_covered("cupy_subtract__float64_float64_float64") is None
    assert coverage.why_covered("cupy_getitem_mask") is None


def test_the_seventy_two_step_cap_is_gone():
    root = Path(chain.__file__).parent
    assert "step<=72" not in (root / "native" / "driver_trace_cupti_held.c").read_text()
    assert "digest_step <= 72" not in (root / "tools" / "catalog_v10.py").read_text()
    assert "max_steps > 72" not in (root / "tools" / "make_partial_plan.py").read_text()


def _launch(kind: str, addresses: list) -> dict:
    """A kernel launch whose pointer arguments name these (allocation, offset) addresses, after two scalar words."""
    args = [{"kind": "bytes", "bytes_hex": "3b000000"}, {"kind": "bytes", "bytes_hex": "83220000"}]
    args += [{"kind": "device", "target": {"allocation": a, "offset": o}} for a, o in addresses]
    return {"kind": "kernel", "function": kind, "arguments": args}


def test_a_kind_run_on_its_own_input_is_refused(tmp_path):
    # THE BREAKAGE (2026-11-18): with the dycore's short array lifetimes recover_edges_f32 wrote flux_u
    # (argument 7) over its input ru_avg_p (argument 5); its reverse rule adds into b_ru_avg_p and then clears
    # b_flux_u, so on one address the input's share was lost: whole-state dot 0.239 after one step at 12 km.
    alias = [_launch("recover_edges_f32", [(49, 0), (425, 6604), (391, 0), (398, 27), (391, 0)])]
    apart = [_launch("recover_edges_f32", [(49, 0), (425, 6604), (391, 0), (398, 27), (367, 0)])]
    # a pair the example plans themselves run (theta_edge_flux_f32's arguments 6 and 7) is not refused
    known = [_launch("theta_edge_flux_f32", [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 0)])]
    for ops, refused in ((alias, True), (apart, False), (known, False)):
        plan = tmp_path / "plan.json"
        plan.write_text(json.dumps({"blocks": {"step_01": ops, "step_02": ops}}))
        result = coverage.check(plan)
        assert coverage.refuses(result) is refused
    plan.write_text(json.dumps({"blocks": {"step_01": alias, "step_02": alias}}))
    result = coverage.check(plan)
    assert result["missing"] == {} and result["aliased"] == {"recover_edges_f32": {"pairs": [[4, 6]], "launches": 2}}
    words = coverage.refusal(result)
    assert "recover_edges_f32 (arguments 4/6 at one address, 2 launches)" in words and "nothing was sealed" in words


def test_the_example_plans_never_run_the_recover_kinds_on_their_own_inputs():
    doc = json.loads(coverage.KINDS_FILE.read_text())
    for kind in ("recover_cells_f32", "recover_edges_f32", "recover_interfaces_f32"):
        assert kind in doc["kinds"] and "aliased_args" not in doc["kinds"][kind]
    assert doc["kinds"]["theta_edge_flux_f32"]["aliased_args"] == [[6, 7], [8, 9]]


def test_the_derivative_route_keeps_the_earlier_dycore_lifetimes():
    from woof.hex.cuda_acoustic_v841 import short_lifetimes_enabled
    assert route.words("derivative")["WOOF_HEX_MEM_ACOUSTIC"] == "0"
    assert "recover_edges_f32" in route.table()["routes"]["derivative"]["why"]["WOOF_HEX_MEM_ACOUSTIC"]
    old = __import__("os").environ.pop("WOOF_HEX_MEM_ACOUSTIC", None)
    try:
        assert short_lifetimes_enabled()   # the forecast's own default is unchanged
        __import__("os").environ["WOOF_HEX_MEM_ACOUSTIC"] = "0"
        assert not short_lifetimes_enabled()
    finally:
        __import__("os").environ.pop("WOOF_HEX_MEM_ACOUSTIC", None)
        if old is not None:
            __import__("os").environ["WOOF_HEX_MEM_ACOUSTIC"] = old


def test_four_fast_table_cupy_kinds_are_covered_by_rules(tmp_path):
    four = {
        "cupy_absolute__float32_float32": 1,
        "cupy_copy__float64_float32": 1,
        "cupy_copysign__float_float32_float32": 1,
        "cupy_where__bool_float32_float32_float32": 1,
    }
    res = coverage.check(_plan(tmp_path / "plan.json", four))
    assert not coverage.refuses(res), f"unexpected refusal: {res}"
    assert res["missing"] == {}
    assert set(res["rule_kinds"]) == set(four)


def test_a_rank_thread_recording_covers_the_selected_damping_by_the_rank_row(tmp_path, monkeypatch):
    """A rank-thread recording (WOOF_HEX_RECORD_RANKS=N, N >= 2) runs divergence damping as two selected passes on
    every rank; its rank plans replay with the owner-reduced row the split door adds, so it seals. A one-card
    recording that ran the kind is still refused by name.

    THE BREAKAGE THIS PREVENTS: every rank-thread recording was refused at sealing for
    divergence_damping_selected_f32, so --record-ranks N could make no rank plan."""
    plan = _plan(tmp_path / "plan.json", {"divergence_damping_selected_f32": 24, "halo_copy_bytes": 2,
                                          "acoustic_coefficients_v841": 3, "validate_density_v841": 1})
    for one_card in (None, "", "1"):
        if one_card is None:
            monkeypatch.delenv("WOOF_HEX_RECORD_RANKS", raising=False)
        else:
            monkeypatch.setenv("WOOF_HEX_RECORD_RANKS", one_card)
        assert chain.record_ranks() == 1
        result = coverage.check(plan)
        assert result["missing"] == {"divergence_damping_selected_f32": 24} and coverage.refuses(result)
        assert "divergence_damping_selected_f32 (24 launches)" in coverage.refusal(result)
    for ranks in ("2", "8"):
        monkeypatch.setenv("WOOF_HEX_RECORD_RANKS", ranks)
        assert chain.record_ranks() == int(ranks)
        result = coverage.check(plan)
        assert result["missing"] == {} and not coverage.refuses(result), result
        assert result["by"]["rank-row"] == 1 and coverage.why_covered("divergence_damping_selected_f32") == "rank-row"
    # the split door replays rank plans with the owner-reduced row: every rank split (made rows included) names it
    splits = {k: v for k, v in d.load_table()["rank_splits"].items() if isinstance(v, dict) and "doors" in v}
    assert "made" in splits and all(v["ownerreduce"]["selected"] for v in splits.values())


#: kernels the 0.7.0 speed fold made the forecast's own defaults (output words unchanged), none in the derivative
#: table, and the word whose 0 gives the form every example plan was recorded in
SPEED_FOLD_FORMS = {
    "acoustic_ru_chunk_v841": "WOOF_HEX_ACOUSTIC_RU_CHUNK",
    "transport_vertical_flux_hoist": "WOOF_HEX_VERTICAL_FLUX_HOIST",
    "acoustic_damp_and_ru_chunk_v841": "WOOF_HEX_FUSED_DAMP_RU",
    "acoustic_damp_and_ru_regional_v841": "WOOF_HEX_FUSED_DAMP_RU",
    "acoustic_column_solve_fused_regional_v841": "WOOF_HEX_FUSED_COL_SOLVE",
    "transport_edge_values_regional_hoist_v841": "WOOF_HEX_REGIONAL_TRANSPORT_HOIST",
    "transport_standard_finish_regional_hoist_v841": "WOOF_HEX_REGIONAL_TRANSPORT_HOIST",
}


def test_the_derivative_routes_record_the_forms_the_speed_fold_replaced():
    # The defect (0.7.0 candidate, 2026-11-30): a 120 km 2-rank hrrrv5 recording on the derivative route was refused at
    # sealing for acoustic_ru_chunk_v841 (48 launches) and transport_vertical_flux_hoist (16), which the fold made
    # unconditional; the route's words reached neither, nor the fold's three switches.
    kinds = json.loads((env.DATA / "derivative-kinds.v1.json").read_text())["kinds"]
    for name in ("derivative", "hrrrv5-rules"):
        words = route.words(name)
        assert set(route.table()["routes"][name]["why"]) == set(words)
        for kind, word in SPEED_FOLD_FORMS.items():
            assert kind not in kinds
            assert words.get(word) == "0", (name, kind, word)
    assert route.words("forecast") == {}


def test_the_two_re_tilings_take_their_ruled_kernel_at_zero_and_keep_the_default(monkeypatch):
    from woof.hex import cuda_acoustic_v841 as acoustic, cuda_transport_v841 as transport
    kinds = json.loads((env.DATA / "derivative-kinds.v1.json").read_text())["kinds"]
    for word in ("WOOF_HEX_VERTICAL_FLUX_HOIST", "WOOF_HEX_ACOUSTIC_RU_CHUNK"):
        monkeypatch.delenv(word, raising=False)
    assert transport.vertical_flux_form(59, 40962) == ("transport_vertical_flux_hoist", 60 * 40962)
    assert acoustic.ru_chunk_enabled()
    for word, value in route.words("derivative").items():
        monkeypatch.setenv(word, value)
    kernel, threads = transport.vertical_flux_form(59, 40962)
    assert (kernel, threads) == ("transport_vertical_flux", 40962) and kernel in kinds
    assert not acoustic.ru_chunk_enabled() and "acoustic_ru_v841" in kinds
    # both global launch sites of the vertical flux take the form from the one switch
    import inspect
    source = inspect.getsource(transport)
    assert source.count("*vertical_flux_form(nlev, ncells)") == 2
    assert source.count('"transport_vertical_flux_hoist",\n        (nlev + 1) * ncells') == 0
