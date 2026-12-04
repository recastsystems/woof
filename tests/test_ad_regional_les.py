"""The regional adjoint's large-eddy configuration (experimental): suite, stabiliser options, case rows.

Breakage this prevents: (1) an LES configuration with an option the LES handlers do not cover (a boundary
layer scheme, radiation, diff_opt=1, open or specified boundaries) running with part of its derivative
missing; (2) a stabiliser switched on by default, or a misspelt option silently read as "exact", which would
hand out an approximate gradient as the exact one; (3) the spectral low-pass losing its symmetry (it is its
own transpose only because its weights are real and even); (4) the case table and the docs naming
different LES cases.
"""
import dataclasses

import numpy as np
import pytest

from woof.ad.regional import cases, les
from woof.ad.regional.suite import RefusedOption


def _cfg(name="les-smag-kessler", **kw):
    c = cases.case_config(cases.CASES[name])
    return dataclasses.replace(c, **kw) if kw else c


@pytest.mark.parametrize("name", [n for n in cases.CASES if n.startswith("les")])
def test_every_les_case_is_inside_the_les_suite(name):
    cfg = _cfg(name)
    assert les.is_les(cfg)
    les.check_les_config(cfg)


@pytest.mark.parametrize("option, value", [("bl_pbl_physics", 1), ("diff_opt", 1), ("mp_physics", 6),
                                           ("isfflx", 1), ("specified", True), ("cu_physics", 1)])
def test_an_option_outside_the_les_suite_is_refused_by_name(option, value):
    with pytest.raises(RefusedOption, match=option):
        les.check_les_config(dataclasses.replace(_cfg(), **{option: value}))


def test_open_boundaries_are_refused():
    with pytest.raises(RefusedOption, match="open lateral boundaries"):
        les.check_les_config(dataclasses.replace(_cfg(), open_x=True))


def test_the_stabilisers_are_off_by_default_and_name_themselves_when_on():
    off = les.Stabilisers.from_options()
    assert off == les.Stabilisers() and off.approximate() == {}
    assert not off.kernel_wrapped and not off.step_filtered
    on = les.Stabilisers.from_options(sgs_k="held", eddy_viscosity=4, filter6=2.0, lowpass=0.08, damping=60)
    assert on.approximate() == {"sgs_k": "held", "eddy_viscosity": 4.0, "filter6": 2.0, "lowpass": 0.08,
                                "damping": 60.0}
    assert on.kernel_wrapped and on.step_filtered


@pytest.mark.parametrize("kw", [dict(sgs_k="frozen"), dict(eddy_viscosity=0.5), dict(filter6="yes"),
                                dict(lowpass=-1.0), dict(damping=True)])
def test_a_bad_stabiliser_value_is_refused(kw):
    with pytest.raises(ValueError):
        les.Stabilisers.from_options(**kw)


@pytest.mark.parametrize("ny, nx", [(48, 48), (48, 49), (16, 32)])
def test_the_low_pass_is_symmetric(ny, nx):
    w = les.lowpass_weights(ny, nx, 0.08)
    assert np.all(w > 0) and np.all(w <= 1.0) and w[0, 0] == 1.0
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((ny, nx)), rng.standard_normal((ny, nx))

    def F(a):
        return np.fft.irfft2(np.fft.rfft2(a) * w, s=(ny, nx))
    lhs, rhs = float(np.sum(F(x) * y)), float(np.sum(x * F(y)))
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs))


def test_the_les_family_tables_agree():
    from woof.ad.regional.families.les import handlers as h
    assert set(h.HANDLERS) == set(h.JVP_HANDLERS) == set(h.OUT_INDICES)
    assert set(h.COLOR_SPECS) | {"kessler_column", "advance_uv"} == set(h.HANDLERS)
    for k, (strides, nodes) in h.COLOR_SPECS.items():
        assert len(strides) == 3 and nodes > 0


def test_tke_direction_is_relative_and_set_field_updates_in_place():
    import types
    from woof.ad.regional import gates, session
    x0 = {"tke": np.array([[[0.0, 1e-30, 0.2]]], dtype=np.float32)}
    dx, _ = gates._directions(x0, ("tke",), ("tke",), "white")
    assert dx["tke"][0, 0, 0] == 0.0
    assert abs(dx["tke"][0, 0, 1]) <= 0.1 * 1e-30
    assert abs(dx["tke"][0, 0, 2]) > 0.0
    buf = np.zeros((1, 1, 3), dtype=np.float32)
    st = types.SimpleNamespace(tke=buf)
    session.set_field(st, "tke", np.array([[[1.0, 2.0, 3.0]]], dtype=np.float32))
    assert st.tke is buf
    assert np.allclose(buf, [[[1.0, 2.0, 3.0]]])


def test_adjoint_defaults_allow_tke_and_cloud_water():
    import inspect
    from woof.ad.regional import session
    sig = inspect.signature(session.Adjoint.__init__)
    assert sig.parameters["tke"].default == "allow"
    assert sig.parameters["cloud_water"].default == "allow"


def test_advance_uv_fast_handler_refuses_spec_zone_and_wrf_exact():
    import pytest
    from woof.ad.regional.families.les import handlers as h
    from woof.ad.regional.suite import RefusedOption

    bwd = h.make_bwd_advance_uv()
    # Non-zero spec_zone (arg 31) is refused by name
    args_sz = [0] * 36
    args_sz[31] = 4
    with pytest.raises(RefusedOption, match="spec_zone"):
        bwd({}, tuple(args_sz), {}, {})
    # GPUWM_WRF_EXACT 43-arg launch is refused by name
    args_exact = [0] * 43
    with pytest.raises(RefusedOption, match="GPUWM_WRF_EXACT"):
        bwd({}, tuple(args_exact), {}, {})


def test_union_uv_branch_does_not_zero_tape_per_pass():
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1] / "woof" / "ad" / "regional" / "families" / "les" / "handlers.py").read_text(encoding="utf-8")
    assert "adj[:n * max_nodes].fill(0)" not in src


def test_kessler_column_chunk_injection_and_tape_budget():
    from woof.ad.regional.families.les import handlers as h
    src = (h.GEN_DIR / "kessler_ad.cu").read_text(encoding="utf-8")
    chunked = h._inject_column_chunk(src, "kessler_column")
    assert "int _ad_col_offset, int _ad_col_count" in chunked
    assert "int col = _ad_col_offset + _ad_loc;" in chunked
    # Tape per pass must fit well under 1 GB (32 B node + 8 B adj = 40 B/node)
    tape_bytes = h.KESSLER_COLS_PER_PASS * h.KESSLER_MAX_NODES * 40
    assert tape_bytes <= 1024 ** 3


def test_fast_ad_has_no_restrict_on_inout_views():
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1] / "woof" / "ad" / "regional" / "families" / "les" / "fast_ad.cu").read_text(encoding="utf-8")
    assert "__restrict__" not in src
    assert "atomicAdd" not in src


def test_the_docs_name_the_les_cases():
    import pathlib
    doc = (pathlib.Path(__file__).resolve().parents[1] / "docs" / "adjoint.md").read_text(encoding="utf-8")
    for name in ("les-smag-kessler", "les-tke-kessler", "les-smag-thompson", "les-tke-thompson"):
        assert name in doc, name


# -- folded into 3.0.8 beside graupel (allowed), regularisation and the held switches -------------------------
#
# Breakage these prevent: (5) an LES gradient handed out on a card architecture its derivative kernels were never
# checked on (the same generated source has been right on sm_120 and wrong on sm_89); (6) the LES kernel
# stabilisers replacing the held switches' handlers, or the reverse, so one option silently drops the other;
# (7) the LES refusals leaking into the regional suite (a refused field or an info key on a non-LES gradient).

def _les_and_regional():
    return _cfg("les-smag-kessler"), cases.case_config(cases.CASES["storm32"])


def test_the_les_family_names_where_it_was_proven_and_refuses_elsewhere(monkeypatch):
    from woof.ad import kernels
    from woof.ad.regional import proven, session
    # the record says where it was proven (PROVEN.json, with the CUDA majors); the mechanism is judged here
    # against a record that names sm_120 under CUDA 13 only
    assert "les" in proven.SEPARATELY_PROVEN and isinstance(proven.proven_on("les"), tuple)
    monkeypatch.setattr(proven, "proven_on", lambda fam: ("sm_120",) if fam == "les" else ())
    monkeypatch.setattr(proven, "proven_with", lambda fam, arch: (13,) if (fam, arch) == ("les", "sm_120") else None)
    monkeypatch.setattr(proven, "nvrtc_major", lambda: 13)
    les_cfg, reg_cfg = _les_and_regional()
    assert session.families_for(les_cfg) == ("les",) and session.families_for(reg_cfg) == ()

    def no_card():
        raise AssertionError("a configuration with no declared family must not ask the card")
    monkeypatch.setattr(kernels, "card_arch", no_card)
    assert session.require_proven_families(reg_cfg) is None
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_89")
    monkeypatch.setattr(kernels, "_UNCHECKED_WARNED", False)
    assert session.require_proven_families(les_cfg) == "sm_89"        # runs and warns since 3.0.10
    assert session.require_proven_families(les_cfg, allow_unproven_arch=True) == "sm_89"
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_120")
    assert session.require_proven_families(les_cfg) == "sm_120"
    # a CUDA major its gates did not pass under on this architecture is refused by name as well
    monkeypatch.setattr(proven, "nvrtc_major", lambda: 12)
    with pytest.raises(kernels.UnprovenArchitecture, match=r"large-eddy.*CUDA 13.*CUDA 12"):
        session.require_proven_families(les_cfg)
    assert session.require_proven_families(les_cfg, allow_unproven_arch=True) == "sm_120"


def test_the_doors_build_the_case_on_an_unchecked_architecture(monkeypatch):
    """3.0.9 refused the case before building it; since 3.0.10 the door goes on to build it."""
    from woof.ad import kernels
    from woof.ad.regional import cases as C, door, gates, proven, session
    monkeypatch.setattr(proven, "proven_on", lambda fam: ("sm_120",) if fam == "les" else ())
    monkeypatch.setattr(proven, "proven_with", lambda fam, arch: None)
    # The door attaches the recorder before it builds the case. The real attach() refuses a process that has already
    # loaded kernels (any earlier GPU test in the same pytest process) and, in a fresh one, would leave a recorder
    # attached for every later test; this test is about the architecture check, so attach is recorded, not run.
    attached = []
    monkeypatch.setattr(session, "attach", lambda **k: attached.append(k))

    class Built(Exception):
        pass

    def built(*a, **k):
        raise Built()
    monkeypatch.setattr(C, "build_case", built)
    monkeypatch.setattr(gates, "_adjoint_test", built)
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_89")
    with pytest.raises(Built):
        door.sensitivity("les48-smag-thompson", 1, "w")
    assert attached == [{"allow_unproven_arch": False}]
    with pytest.raises(Built):
        gates.adjoint_test("les48-smag-kessler", (1,))
    with pytest.raises(ValueError, match="no large-eddy stabiliser"):
        door.sensitivity("les48-smag-thompson", 1, "w", sgs_k_scale=2)


def test_the_cli_carries_the_architecture_override_to_both_doors():
    import argparse
    from woof.ad import cli
    p = argparse.ArgumentParser()
    cli.register_cli(p.add_subparsers())
    a = p.parse_args(["sensitivity", "les-smag-kessler", "--steps", "1", "--measure", "w", "--allow-unproven-arch",
                      "--held", "microphysics", "--sgs-k", "held", "--diff6-limiter-width", "2"])
    assert a.allow_unproven_arch and a.held == "microphysics" and a.sgs_k == "held"
    assert p.parse_args(["adjoint-test", "les-tke-kessler", "--allow-unproven-arch"]).allow_unproven_arch


def test_the_les_refusals_apply_only_where_asked():
    from woof.ad.regional.suite import RefusedOption
    with pytest.raises(RefusedOption, match="TKE carrier"):
        les.refuse_les_seeds({"tke": 1}, tke="refuse", cloud_water="allow")
    with pytest.raises(RefusedOption, match="cloud water"):
        les.refuse_les_seeds({"qc": 1}, tke="allow", cloud_water="refuse")
    les.refuse_les_seeds({"qc": 1, "qg": 1, "tke": 1}, tke="allow", cloud_water="allow")
    les.refuse_les_seeds({"qg": 1, "u": 1}, tke="refuse", cloud_water="refuse")     # graupel is never refused
    g = {"u": 1, "qc": 2, "qg": 3, "tke": 4}
    assert les.les_responses(g, tke="refuse", cloud_water="refuse") == {"qc": les.CLOUD_WATER_REASON,
                                                                        "tke": les.TKE_REASON}
    assert sorted(g) == ["qg", "u"]
    g = {f: 0 for f in ("u", "qc", "qg")}            # a regional gradient: nothing left out
    assert les.les_responses(g, tke="refuse", cloud_water="allow") == {} and sorted(g) == ["qc", "qg", "u"]


def _bare_adjoint(stabilisers, overrides):
    import types
    from woof.ad.regional import session
    a = object.__new__(session.Adjoint)
    a.rec = types.SimpleNamespace(handlers={}, held_prefixes=(), state_roots=set(), hold_radiation_calls=False,
                                  held_block=0)
    a.stabilisers, a._overrides, a._held_prefixes, a.held = stabilisers, overrides, (), ()
    return a


def test_the_kernel_stabilisers_wrap_the_held_handlers_and_both_undo():
    from woof.ad.regional.families.les import handlers as h
    eddy = sorted(h.EDDY_VISCOSITY_ARGUMENT)[0]

    def held_fn(*a):
        return None

    def own(*a):
        return None
    base = {eddy: own, "pd_renorm_apply": own}
    # all off: the recorder's own table, the same object
    a = _bare_adjoint(les.Stabilisers(), {})
    a.rec.handlers = base
    a._arm(None)
    assert a.rec.handlers is base
    a._disarm()
    assert a.rec.handlers is base
    # held switches and a kernel stabiliser together: the override is in, the LES kernel wrapped, both undone
    a = _bare_adjoint(les.Stabilisers.from_options(eddy_viscosity=4), {"pd_renorm_apply": held_fn})
    a.rec.handlers = base
    a._arm(None)
    armed = a.rec.handlers
    assert armed["pd_renorm_apply"] is held_fn
    assert armed[eddy] is not own and callable(armed[eddy])
    a._disarm()
    assert a.rec.handlers is base and base[eddy] is own and base["pd_renorm_apply"] is own
    # a stabiliser wraps a held override of the same kernel rather than replacing it
    a = _bare_adjoint(les.Stabilisers.from_options(sgs_k="held"), {eddy: held_fn})
    a.rec.handlers = base
    wrapped = a._stabilised({**base, eddy: held_fn})[eddy]
    assert wrapped is not held_fn and wrapped is not own


def test_a_failed_direction_with_limiter_flips_at_every_size_is_not_judgeable():
    from woof.ad import gates as G
    from woof.ad.regional import gates
    sizes = [10.0 ** (-k / 2.0) for k in range(9)]
    jp = [1.0 + 0.92 * e for e in sizes]
    jm = [1.0 - 0.92 * e for e in sizes]
    sw = [{"plus": {"diff6_limiter": 3000}, "minus": {"diff6_limiter": 2900}} for _ in sizes]
    res = G.taylor_test(1.0, jp, jm, sizes, 1.0, floor=1e-12, switches=sw)
    assert res.outcome == "fail"
    assert gates._limiter_kink(res, sw).outcome == "not-judgeable"
    sw[4] = {"plus": {}, "minus": {}}
    res = G.taylor_test(1.0, jp, jm, sizes, 1.0, floor=1e-12, switches=sw)
    assert gates._limiter_kink(res, sw).outcome == "fail"


def test_the_reference_counts_limiter_flips_only_where_the_engine_can_be_watched():
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1] / "woof" / "ad" / "regional" / "reference.py").read_text(
        encoding="utf-8")
    assert "class LimiterFlips" in src and "diff6_limiter" in src
    assert "dflux_x_p0 * (FX(0) - FX(-1)) <= 0.0f" in (pathlib.Path(__file__).resolve().parents[1] / "woof" / "core"
                                                       / "kernels" / "diff6.cu").read_text(encoding="utf-8")


def test_the_one_step_rule_does_not_judge_a_failure_the_limiter_makes_on_a_large_eddy_case():
    # Breakage it prevents: faces of the monotonic 6th-order filter sitting exactly on the limiter's switch in the
    # storm's uniform air open under any perturbation, at every size; the central difference then carries their
    # flux and the adjoint (the filter as it acts at the window start) does not, so the one-step rule read a
    # steady -5.5 % on les48-smag-kessler's thp on clean columns (and passed with the filter off in the window).
    from woof.ad.regional import gates
    from woof.ad.regional.reference import flip_columns
    assert gates.limiter_switches(_cfg("les48-smag-kessler"))
    assert not gates.limiter_switches(_cfg("les48-smag-kessler", diff_6th_opt=0))
    # the regional cases run the same filter, and the rule counts its flips there too (test_ad_regional_suite)
    assert gates.limiter_switches(cases.case_config(cases.CASES["storm32"]))
    fail = {"outcome": "fail", "reason": "steady -5.5%", "resolved": [False, True, True, True, False]}
    assert gates.clean_limiter_kink(fail, [0, 40, 12, 3, 0])["outcome"] == "not judged"
    assert gates.clean_limiter_kink(fail, [9, 40, 0, 3, 9])["outcome"] == "fail"    # a resolved size free of flips
    passed = {**fail, "outcome": "pass"}
    assert gates.clean_limiter_kink(passed, [1, 1, 1, 1, 1])["outcome"] == "pass"
    ny, nx = 4, 5
    fx = np.zeros((2, ny, nx + 1), dtype=bool)
    fy = np.zeros((2, ny + 1, nx), dtype=bool)
    fx[1, 2, 0] = True        # x face at i = 0 of row 2: columns 4 (periodic) and 0
    fy[0, 4, 3] = True        # y face at j = 4 (the alias row) of column 3: rows 3 and 0
    m = flip_columns(fx, fy, np.zeros((ny, nx), dtype=bool))
    assert sorted(zip(*np.nonzero(m))) == [(0, 3), (2, 0), (2, 4), (3, 3)]


def test_rain_water_with_kessler_is_refused_by_name_as_seed_and_response(monkeypatch):
    # Breakage it prevents: a rain-water gradient handed out with Kessler while one step of it reads a steady 2 to 5 %
    # off finite differences on clean columns (les.RAIN_WATER_REASON); the rest of the Kessler configuration runs,
    # the door refuses a qr measure before the 400-step spin-up is built, and the gates measure it (rain_water="allow").
    import inspect
    from woof.ad.regional import cases as C, door, gates, session
    from woof.ad.regional.suite import RefusedOption
    with pytest.raises(RefusedOption, match=r"rain water.*Kessler"):
        les.refuse_les_seeds({"qr": 1}, rain_water="refuse")
    les.refuse_les_seeds({"qr": 1, "u": 1}, rain_water="allow")
    les.refuse_les_seeds({"u": 1, "thp": 1}, rain_water="refuse")
    g = {"u": 1, "qr": 2}
    assert les.les_responses(g, tke="allow", rain_water="refuse") == {"qr": les.RAIN_WATER_REASON} and sorted(g) == ["u"]
    assert inspect.signature(session.Adjoint).parameters["rain_water"].default == "refuse"
    assert 'rain_water="allow"' in inspect.getsource(gates._adj)
    # the one-step gate names the Kessler qr row refused by name, as the regional REFUSED_BY_NAME rows are
    assert "les.RAIN_WATER_REASON" in inspect.getsource(gates._g3_clean)
    # only Kessler's large-eddy rows apply it (the session sets rain_water to "allow" elsewhere)
    assert "int(getattr(cfg, \"mp_physics\", 0)) == 1" in inspect.getsource(session.Adjoint.__init__)

    def built(*a, **k):
        raise AssertionError("the case was built before rain water was refused")
    monkeypatch.setattr(C, "build_case", built)
    with pytest.raises(RefusedOption, match="rain water"):
        door.sensitivity("les48-tke-kessler", 1, "qr")

def test_les_responses_are_weighted_by_the_stored_total_field():
    import types
    from woof.ad.regional import gates

    class _A:
        def __init__(self, a):
            self.a = np.asarray(a, dtype=np.float32)

        def get(self):
            return self.a

    thp = np.zeros((3, 2, 2)) + np.array([0.0, 0.1, -0.1])[:, None, None]
    st = types.SimpleNamespace(thp=_A(thp), thb=_A([300.0, 320.0, 340.0]))
    sp = gates.total_spread(st, ("thp",))
    assert abs(sp["thp"] - np.std(np.array([300.0, 320.1, 339.9])[:, None, None] + 0 * thp)) < 1e-3
    x0 = {"thp": thp.astype(np.float32)}
    _, dy = gates._directions(x0, ("thp",), ("thp",), "white", spread=sp)
    _, dy0 = gates._directions(x0, ("thp",), ("thp",), "white")
    assert np.allclose(dy["thp"] * sp["thp"], dy0["thp"] * float(np.std(thp)))


def test_a_kernel_left_out_on_an_architecture_refuses_only_the_closure_that_launches_it(monkeypatch):
    # Breakage it prevents: an LES gradient on an RTX 4090 (sm_89) through wrf_tke_km, whose tangent-linear and
    # adjoint disagreed there beyond rounding, while the 3-D Smagorinsky closure that never launches it is refused
    # for nothing. PROVEN.json's kernels_not_proven names the kernel per architecture.
    from woof.ad import kernels
    from woof.ad.regional import proven, session
    monkeypatch.setattr(proven, "proven_on", lambda fam: ("sm_89", "sm_120") if fam == "les" else ())
    monkeypatch.setattr(proven, "proven_with", lambda fam, arch: None)
    monkeypatch.setattr(proven, "kernels_not_proven",
                        lambda fam, arch: {"wrf_tke_km": "its dot test is 28 to 55 roundings off"} if arch == "sm_89"
                        else {})
    assert les.kernels_for(_cfg("les48-tke-thompson")) == ("wrf_tke_km", "wrf_tke_rhs")
    assert les.kernels_for(_cfg("les48-smag-thompson")) == ("wrf_smag3d_km",)
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_89")
    with pytest.raises(kernels.UnprovenArchitecture, match=r"km_opt=2 launches wrf_tke_km.*sm_89.*28 to 55"):
        session.require_proven_families(_cfg("les48-tke-thompson"))
    assert session.require_proven_families(_cfg("les48-smag-thompson")) == "sm_89"
    assert session.require_proven_families(_cfg("les48-tke-thompson"), allow_unproven_arch=True) == "sm_89"
    monkeypatch.setattr(kernels, "card_arch", lambda: "sm_120")
    assert session.require_proven_families(_cfg("les48-tke-thompson")) == "sm_120"


def test_a_checkpointed_window_that_cannot_fit_is_refused_before_it_runs_naming_the_slots_that_fit():
    # Breakage it prevents: a long large-eddy window that runs for minutes and then stops out of card memory (a
    # 600-step window with 40 slots ran out twice on a 16 GB card); the refusal names how many slots fit.
    from woof.ad.regional.suite import RefusedOption
    gib = 2 ** 30
    cells, state = 128 * 128 * 50, 356 * 2 ** 20          # les-*: 128 x 128 x 50, one state about 356 MiB
    fixed = les.checkpoint_memory(cells, state, 0, 70, False)["card_fixed"]
    assert 10 * gib < fixed < 11 * gib                      # the measured 10.0 to 10.5 GiB of one recorded step
    # slots on the card (WOOF_AD_REGIONAL_SLOTS_ON_HOST=0): 40 do not fit a 16 GB card; the message names what does
    fit = les.slots_that_fit(cells, state, 70, True, 16 * gib, 0)
    assert 0 < fit < 40
    with pytest.raises(RefusedOption, match=rf"40 slots.*At most {fit} slots fit"):
        les.refuse_checkpoint_memory(cells, state, 40, 70, True, 16 * gib, 64 * gib)
    les.refuse_checkpoint_memory(cells, state, fit, 70, True, 16 * gib, 64 * gib)
    # slots on the host (the default): the card need does not grow with them, the host's does
    assert les.checkpoint_memory(cells, state, 40, 70, False)["card"] == fixed
    les.refuse_checkpoint_memory(cells, state, 40, 70, False, 16 * gib, 64 * gib)
    with pytest.raises(RefusedOption, match=r"in host memory.*At most 5 slots fit"):
        les.refuse_checkpoint_memory(cells, state, 40, 70, False, 16 * gib, 2 * gib)
    # a domain whose one recorded step does not fit: no slot count helps
    with pytest.raises(RefusedOption, match="No slot count fits"):
        les.refuse_checkpoint_memory(512 * 512 * 50, state, 2, 70, False, 16 * gib, 64 * gib)


def test_the_large_eddy_derivative_modules_compile_without_contraction_in_fast_mode(monkeypatch):
    # Breakage it prevents: wrf_tke_km's tangent-linear and adjoint 28 to 55 float64 roundings apart on an RTX 4090
    # with multiply-adds contracted (0.5 to 0.9 without); fast mode drops --fmad=false at the compile boundary unless
    # the unit carries the marker, and the forecast's own kernels never carry it.
    from woof import numerics
    from woof.ad.regional.families.les import handlers as h
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    opts = h._options("smag2d")
    assert "--fmad=false" in opts and "-DGPUWM_AD_NO_CONTRACTION=1" in opts
    assert "--fmad=false" in numerics.effective_options(opts)
    assert "--fmad=false" not in numerics.effective_options(("--fmad=false", "-std=c++17"))


@pytest.mark.parametrize("name", ["les-smag-thompson", "storm32-radstep"])
def test_a_built_in_case_stages_its_physics_tables_before_its_first_step(monkeypatch, name):
    """A fresh wheel has no Thompson tables: a built-in case must ask for them (first-use staging, as
    `woof run`) before it steps, not end in a FileNotFoundError traceback inside site-packages."""
    pytest.importorskip("cupy")
    import woof.tables as tables

    class Asked(Exception):
        pass

    seen = []

    def ask(cfg, fetch=True):
        seen.append(int(cfg.mp_physics))
        raise Asked

    monkeypatch.setattr(tables, "_ensure_for_load", ask)
    with pytest.raises(Asked):
        cases.build_case(name)
    assert seen == [8]


@pytest.mark.parametrize("stem", ["acoustic", "kessler", "smag2d"])
def test_each_les_derivative_unit_passes_nvrtc_one_fmad_flag(stem):
    """NVRTC 12.8 (recast-woof[gpu-cu12,regional-torch-cu12]) refuses a repeated option: the forward module's own --fmad=false
    beside the one the derivative units add stopped `woof sensitivity les-smag-thompson` there with
    "--fmad (-fmad) defined more than once" (3.0.8); NVRTC 12.9 and 13 took the pair."""
    from woof.ad.regional.families.les.handlers import _options
    for real in ("double", "float"):
        flags = [option for option in _options(stem, real) if option.lstrip("-").split("=", 1)[0] == "fmad"]
        assert flags == ["--fmad=false"], (stem, real, flags)
