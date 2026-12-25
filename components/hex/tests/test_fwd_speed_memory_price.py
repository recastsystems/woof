"""Fast mode is priced at its measured memory (0.7.4 fix: one 96 GB card was admitted for a 3 km regional hrrrv5 run
in fast mode, priced as default numerics, and ran out of memory)."""
import os

import pytest

from woof.hex.device_admission import (CardProfile, FWD_SPEED_MEMORY_ELSEWHERE, FWD_SPEED_MEMORY_ROWS,
                                      ROUTE_RUN_MARGIN, apply_fwd_speed_memory,
                                      fwd_speed_memory_factor)
from woof.hex.mpasphys.memory_admission import rank_requirements

PRO6000 = CardProfile(name="RTX PRO 6000", multiprocessors=188, max_threads_per_sm=1536)


@pytest.fixture
def plain_run(monkeypatch):
    """A plain run's state: the suite itself runs strict, which takes no fast price."""
    from woof.hex import numerics

    monkeypatch.setattr(numerics, "_mode", "fast")
    for name in [name for name in os.environ if name.endswith("NUMERICS") or "FAST" in name or "FWD_SPEED" in name]:
        monkeypatch.delenv(name)
    return monkeypatch


def test_factor_only_with_the_switch_and_a_row():
    assert fwd_speed_memory_factor("mpas", "hrrrv5", "limited-area", {}) == (1.0, None)
    assert fwd_speed_memory_factor("mpas", "hrrrv5", "limited-area", {"GPUWM_FWD_SPEED": "0"}) == (1.0, None)
    factor, row = fwd_speed_memory_factor("mpas", "hrrrv5", "limited-area", {"GPUWM_FWD_SPEED": "1"})
    assert factor == 1.135 and row is FWD_SPEED_MEMORY_ROWS[0] and row.fixed_mib == 1700.0
    # No measured row on the MPAS suite route: the one measured price. Such a run was admitted at default numerics'
    # price, then ran out part way (0.7.4 to 0.7.13). The other route is priced from whole runs in its own state.
    on = {"GPUWM_FWD_SPEED": "1"}
    for suite, configuration in (("rrfs_convection_permitting", "limited-area"), ("mesoscale_reference", "limited-area"),
                                 ("rrfs_mesoscale_reference", "global")):
        assert fwd_speed_memory_factor("mpas", suite, configuration, on) == (1.135, FWD_SPEED_MEMORY_ELSEWHERE)
        assert fwd_speed_memory_factor("mpas", suite, configuration, {}) == (1.0, None)
    assert fwd_speed_memory_factor("arwen", "gfs_v17", "global", on) == (1.0, None)


def test_the_plans_count_cards_with_the_fast_memory(monkeypatch):
    from woof.hex import numerics
    from woof.hex.mpasphys.rank_ledger import cards_needed

    monkeypatch.setattr(numerics, "_mode", "fast")       # the suite itself runs strict, which takes no fast price
    monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
    monkeypatch.setenv("WOOF_HEX_FAST_DEFAULT", "0")
    free = 24_076 * 2**20
    plain = cards_needed(163_842, 55, "rrfs_mesoscale_reference", free)
    assert plain["cards"] == 1
    monkeypatch.delenv("WOOF_HEX_FAST_DEFAULT")
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    fast = cards_needed(163_842, 55, "rrfs_mesoscale_reference", free)
    assert fast["cards"] == 2
    assert fast["by_cards"][0]["required_bytes"] == apply_fwd_speed_memory(
        plain["by_cards"][0]["required_bytes"], 1.135, FWD_SPEED_MEMORY_ELSEWHERE)


def one_card(cells, suite, free_mib, levels=59):
    from woof.hex.mpasphys.rank_ledger import cards_needed

    row = cards_needed(cells, levels, suite, int(free_mib * 2**20), max_cards=1, regional=True)["by_cards"][0]
    return row["fits"], row.get("work_areas", "full"), row["required_bytes"] / 2**20


def test_the_card_decides_the_work_areas_in_every_price(plain_run):
    """Full work areas where the run fits with them, small ones where it does not, and a refusal only where the small
    form does not fit either.

    THE BREAKAGE THIS PREVENTS (0.7.15's candidate): a 16 GB card was refused a 59,327-cell region that runs on it."""
    fits, areas, full = one_card(59_327, "hrrrv5", 24_000)
    assert (fits, areas) == (True, "full")
    fits, areas, small = one_card(59_327, "hrrrv5", full - 1)
    assert (fits, areas) == (True, "small") and full - small > 3_000
    assert one_card(59_327, "hrrrv5", small - 1)[:2] == (False, "small")
    plain_run.setenv("WOOF_HEX_FAST_SMALL_WORK", "0")                          # named: the card decides nothing
    assert one_card(59_327, "hrrrv5", full - 1)[:2] == (False, "full")
    plain_run.setenv("WOOF_HEX_FAST_SMALL_WORK", "1")
    assert one_card(59_327, "hrrrv5", 24_000)[2] == small


def test_a_measured_region_is_admitted_on_the_card_that_ran_it(plain_run):
    """The plan's price of a 324 km, 3 km region, on cards that ran it or that hold what it held."""
    from woof.hex import mesh_point

    def verdict(card, suite, cells=59_327):
        return mesh_point.device_verdict(cells, mesh_point.resolve_card(card), suite=suite)

    assert verdict("24gb", "hrrrv5")["fits"] and "work_areas" not in verdict("24gb", "hrrrv5")
    assert verdict("24gb", "hrrrv5")["levels"] == 59
    sixteen = verdict("16gb", "hrrrv5")
    assert sixteen["fits"] and sixteen["work_areas"] == "small"
    assert verdict("16gb", "convection_permitting")["fits"]
    assert mesh_point.device_verdict(59_327, mesh_point.resolve_card("12gb"), suite="convection_permitting",
                                     profile=None)["work_areas"] == "small"      # the suite as it stands
    twelve = verdict("12gb", "hrrrv5")
    assert not twelve["fits"] and 40_000 < twelve["cells_that_fit"] < 59_327
    for card in ("8gib-48sm", "12gib-80sm"):                          # the keys a plan's own document carries
        assert mesh_point.resolve_card(card)["admission_card"] == card


def test_a_run_is_priced_with_what_it_lays_over_its_suite():
    """THE BREAKAGE THIS PREVENTS (0.7.15's candidate): a plain 3 km region runs aerosol-aware Thompson over
    ``convection_permitting``. It held 15,386 MiB at 59,327 cells and was asked for 13,416, the price of the suite alone."""
    from argparse import Namespace

    from woof.hex.device_admission import ANY_PROFILE
    from woof.hex.mpasphys.memory_admission import run_profile

    on, whole = {"GPUWM_FWD_SPEED": "1"}, {}
    for profile in (None, "hrrr-like-aerosol", ANY_PROFILE, "hrrr-like", "other"):
        whole[profile] = fwd_speed_memory_factor("mpas", "convection_permitting", "limited-area", on, profile)[1]
    assert whole[None].held_mib(59_327) == 14_704 and whole["hrrr-like-aerosol"].held_mib(59_327) >= 15_386
    assert whole[ANY_PROFILE] is whole["hrrr-like-aerosol"]                     # not known: the larger of the two
    assert not whole["hrrr-like"].runs and not whole["other"].small().runs      # no such run was measured: the line
    # Both gates read it off the run itself.
    assert run_profile(Namespace(physics_profile="hrrr-like-aerosol")) == "hrrr-like-aerosol"
    assert run_profile(Namespace(physics_suite="convection_permitting")) is None
    assert run_profile(Namespace(physics_namelist="deck.nml")) == "other"


def test_a_moving_region_is_priced_from_runs_in_rate_classes(plain_run):
    """THE BREAKAGE THIS PREVENTS (0.7.15's candidate): a moving hrrrv5 region steps its cells in rate classes, each with
    arrays and a halo of its own, and was priced off the fixed step: 28,915 MiB for 111,362 cells that held 29,930 and
    55,718 for 290,562 that held 65,524 and stopped in their second step with the arrays held to 56 GB."""
    from argparse import Namespace

    from woof.hex.mpasphys.memory_admission import run_profile

    moving = dict(physics_suite="hrrrv5", fullstep_local_timestep=True, fullstep_lts_mode="active")
    asked = lambda cells, **words: rank_requirements(       # noqa: E731
        (cells,), (0,), (PRO6000,), 59, single_context=True, suite="hrrrv5", qualified=False,
        environ={"GPUWM_FWD_SPEED": "1", **words}, profile=run_profile(Namespace(**moving)))[0] / 2**20
    for cells, held, small in ((35_778, 14_180, 13_331), (54_194, 18_288, 16_153), (111_362, 29_930, 21_497), (290_562, 65_524, 0)):
        assert asked(cells) >= 1.09 * held
        assert 1.09 * small <= asked(cells, WOOF_HEX_FAST_SMALL_WORK="1") < asked(cells)
    # A 16 GB card takes the smallest region and a 24 GB one the 111,362 cells, with small work areas.
    assert asked(35_778, WOOF_HEX_FAST_SMALL_WORK="1") < 15_610
    assert asked(111_362, WOOF_HEX_FAST_SMALL_WORK="1") < 24_000
    assert run_profile(Namespace(physics_suite="hrrrv5")) is None
    for laid_over in (dict(physics_namelist="deck.nml"), dict(local_timestep=True), dict(fullstep_lts_mode=None)):
        assert run_profile(Namespace(**{**moving, **laid_over})) == "other"


def test_a_plain_globe_keeps_its_own_price_beside_the_moving_runs(plain_run):
    """THE BREAKAGE THIS PREVENTS (0.7.15's candidate): a caller that names no profile took the moving runs' row, and the
    30 km hrrrv5 globe, which held 30,244 MiB on a 32 GB card, was refused there. The plan of a run in rate classes, whose
    door names no profile either, takes that row: it asked 60,211 MiB where the forecast door asks 72,076."""
    from woof.hex import card_fit, mesh_point
    from woof.hex.mpasphys.rank_ledger import cards_needed

    globe = cards_needed(163_842, 59, "hrrrv5", 31_643 * 2**20, max_cards=1, regional=False)["by_cards"][0]
    assert globe["fits"] and globe["required_bytes"] / 2**20 == pytest.approx(29_334, abs=1)
    coarse = cards_needed(40_962, 59, "hrrrv5", 15_610 * 2**20, max_cards=1, regional=False)["by_cards"][0]
    assert coarse["fits"] and coarse["required_bytes"] / 2**20 == pytest.approx(11_965, abs=1)
    plan = lambda cells, card, **step: card_fit.predict(      # noqa: E731
        cells, card=mesh_point.resolve_card(card), levels=59, dt_seconds=18.0, hours=3.0, suite="hrrrv5", route="mpas",
        **step)["required_free_mib"]
    assert plan(290_562, "rtx-pro-6000", fullstep_lts="active") == pytest.approx(72_076, abs=1)
    assert plan(163_842, "rtx-pro-6000") == pytest.approx(1.1 * (26_989 + 3_600), abs=1)


def test_a_globe_is_priced_from_its_measured_runs(plain_run):
    """The coarser globe never asks for more than the finer one, and a 24 GB card takes the 60 km storm physics."""
    from woof.hex import card_fit, mesh_point

    def asked(card, suite, cells, dt):
        rows = card_fit.by_card_count(cells, card=mesh_point.resolve_card(card), levels=55, dt_seconds=dt, hours=1.0,
                                      suite=suite)["by_cards"]
        return next(row for row in rows if row["cards"] == 1)

    for suite in ("convection_permitting", "mesoscale_reference"):
        coarse, middle, fine = (asked("24gb", suite, *shape)["required_free_mib"]
                                for shape in ((10_242, 1200.0), (40_962, 720.0), (163_842, 360.0)))
        assert coarse <= middle < fine
    assert asked("24gb", "convection_permitting", 163_842, 360.0)["fits"]
    assert not asked("16gb", "convection_permitting", 163_842, 360.0)["fits"]


def test_a_refusal_names_the_largest_region_that_fits():
    """THE BREAKAGE THIS PREVENTS (0.7.15's candidate): the refusal gave a number of cells, which no option takes.
    The built regions of 120, 200 and 324 km hold 10,739, 25,456 and 59,327 cells."""
    from woof.hex import mesh_point

    for radius, cells in ((120, 10_739), (200, 25_456), (324, 59_327)):
        found = mesh_point.largest_point_region((41.5, -94.5), fine_dx_m=3000.0, background_km=96.0, cells=cells)
        assert abs(found["radius_km"] - radius) <= 1 and found["cells"] <= cells
        assert f"--radius-km {found['radius_km']}" in mesh_point.largest_region_words(found)
    assert mesh_point.largest_point_region((41.5, -94.5), fine_dx_m=3000.0, background_km=96.0, cells=100) is None


def test_one_line_says_which_work_areas_a_run_took(monkeypatch, capsys):
    from woof.hex import fast_memory

    monkeypatch.setattr(fast_memory, "_SAID", [])
    monkeypatch.delenv("WOOF_HEX_FAST_SMALL_WORK", raising=False)
    fast_memory.say(fast_memory.full_words(19_967 * 2**20, 31_000 * 2**20))
    fast_memory.say("a second gate")
    assert capsys.readouterr().err == ("woof hex: work areas: full, because the run asks 19,967 MiB free on a card with "
                                       "them and 31,000 MiB is free\n")
    assert "small, because full ones ask 19,967 MiB" in fast_memory.small_words(19_967 * 2**20, 2**30, 2**34)
    monkeypatch.setenv("WOOF_HEX_FAST_SMALL_WORK", "1")
    assert "as WOOF_HEX_FAST_SMALL_WORK=1 says" in fast_memory.full_words(1, 1)


def test_full_work_areas_with_narrow_radiation_come_before_small_ones(plain_run, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (0.7.15): a 1.25 km region of 108,724 cells was priced at 29,529 MiB, the highest use on a
    card with memory to spare, and took small work areas on a 32 GB card: .183 s a step for .160. With full ones and
    radiation batches of 1,024 columns it held 25,926 MiB there."""
    from woof.hex import card_fit, device_admission as memory, fast_memory

    card = memory.KNOWN_CARDS["32gib-170sm"]
    plain_run.delenv("WOOF_HEX_RADIATION_WIDE", raising=False)
    plain_run.setenv("GPUWM_FWD_SPEED", "1")
    row = fwd_speed_memory_factor("mpas", "hrrrv5", "limited-area", None, None)[1].for_card(card)
    wide, narrow, small = (form.held_mib(108_724) for form in fast_memory.forms(row))
    assert wide > 29_500 and 25_925 <= narrow < 25_930 and small < narrow
    env = {"GPUWM_FWD_SPEED": "1"}
    assert fast_memory.give_back(env, row) and env == {"GPUWM_FWD_SPEED": "1", "WOOF_HEX_RADIATION_WIDE": "0"}
    taken = fwd_speed_memory_factor("mpas", "hrrrv5", "limited-area", env, None)[1].for_card(card)
    assert taken.held_mib(108_724) == narrow and taken.work_areas == "full, narrow radiation"
    assert fast_memory.give_back(env, taken) and env == {"GPUWM_FWD_SPEED": "1", "WOOF_HEX_FAST_SMALL_WORK": "1"}
    assert not fast_memory.give_back(env, taken)
    # A width the user named stays, and a suite without such a run goes to small work areas at once.
    named = {"GPUWM_FWD_SPEED": "1", "WOOF_HEX_RADIATION_WIDE": "1"}
    assert fast_memory.give_back(named, row) and named["WOOF_HEX_RADIATION_WIDE"] == "1" and "WOOF_HEX_FAST_SMALL_WORK" in named
    other = {"GPUWM_FWD_SPEED": "1"}
    assert fast_memory.give_back(other, FWD_SPEED_MEMORY_ELSEWHERE) and "WOOF_HEX_RADIATION_WIDE" not in other
    # The plan says what the door does: full areas on an idle 32 GB card, small ones where less is free.
    assert one_card(108_724, "hrrrv5", 31_604)[:2] == (True, "full")
    assert one_card(108_724, "hrrrv5", 27_000)[:2] == (True, "small")
    assert "value for value" in fast_memory.narrow_words(32_482 * 2**20, 28_519 * 2**20, 31_604 * 2**20)


def test_the_door_takes_full_work_areas_with_narrow_radiation(tmp_path, monkeypatch, capsys):
    from argparse import Namespace

    from netCDF4 import Dataset

    from woof.hex import device_admission as memory, fast_memory, forecast_door as door

    init = tmp_path / "init.nc"
    with Dataset(init, "w") as dataset:
        dataset.createDimension("nCells", 108_724)
        dataset.createDimension("nVertLevels", 59)
    monkeypatch.setattr(door, "read_card_profile", lambda: memory.KNOWN_CARDS["32gib-170sm"])
    monkeypatch.setattr(fast_memory, "_SAID", [])
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")

    def run(free_mib):
        for name in ("WOOF_HEX_FAST_SMALL_WORK", "WOOF_HEX_RADIATION_WIDE"):
            monkeypatch.setenv(name, "")                            # put back after the test
            monkeypatch.delenv(name)
        monkeypatch.setattr(door, "measure_device_memory", lambda: (int(free_mib * 2**20), 32_607 * 2**20))
        verdict = door.admit_native_device(Namespace(init=init, out=tmp_path / "forecast", mesh="region", lbc_dir=tmp_path),
                                           Namespace(suite="hrrrv5"))
        return verdict, os.environ.get("WOOF_HEX_FAST_SMALL_WORK"), os.environ.get("WOOF_HEX_RADIATION_WIDE")

    verdict, small, wide = run(31_604)
    assert verdict.admitted and (small, wide) == (None, "0")
    assert "work areas: full, with radiation batches of 1,024 columns" in capsys.readouterr().err
    verdict, small, wide = run(27_000)
    assert verdict.admitted and (small, wide) == ("1", None if 27_000 * 2**20 >= verdict.required_bytes + 2_364 * 2**20 else "0")
    verdict, small, wide = run(40_000)
    assert verdict.admitted and small is None


def test_only_work_memory_is_given_back():
    from woof.hex.fast_memory import give_back

    chosen = {"WOOF_HEX_FAST_DEFAULT": "1", "GPUWM_FWD_SPEED": "1"}
    assert give_back(chosen) and chosen == {"WOOF_HEX_FAST_DEFAULT": "1", "GPUWM_FWD_SPEED": "1",
                                            "WOOF_HEX_FAST_SMALL_WORK": "1"}
    for named in (chosen, {}, {"GPUWM_FWD_SPEED": "0"}, {"GPUWM_FWD_SPEED": "1", "WOOF_HEX_FAST_SMALL_WORK": "0"}):
        before = dict(named)
        assert not give_back(named) and named == before


def test_the_measured_price_covers_its_runs():
    # One rank of several is priced over default numerics: r300 (51,660 cells) 17,825 against 14,510 MiB, and r1100
    # (552,920 cells) 86,213 against 74,561, both on one 96 GB card.
    row = FWD_SPEED_MEMORY_ROWS[0]
    for fast_peak, default_peak in ((17_825, 14_510), (86_213, 74_561)):
        priced = apply_fwd_speed_memory(default_peak * 2**20, row.factor, row, run_margin=0.0) / 2**20
        assert priced >= fast_peak, (priced, fast_peak)
    # with the run margin the fixed part carries it too
    assert apply_fwd_speed_memory(2**30, row.factor, row) > apply_fwd_speed_memory(2**30, row.factor, row, run_margin=0.0)
    assert ROUTE_RUN_MARGIN > 0
    # One run alone on its card is priced from its own measured peaks, at the measured sizes and between them.
    assert [row.held_mib(cells) for cells in (5_000, 10_739, 51_666)] == [7_072, 7_072, 15_298 + 3_600]
    assert row.held_mib(10_739) < row.held_mib(30_000) < row.held_mib(59_327) < row.held_mib(100_000)
    card = row.for_card(CardProfile(name="32 GB", multiprocessors=170, max_threads_per_sm=1536))
    assert card.held_mib(59_327) >= 18_152 and abs(card.small().held_mib(59_327) - 13_984) < 2
    assert row.held_mib(59_327, 66) > row.held_mib(59_327, 59) == row.held_mib(59_327, 55)


def test_rank_gate_scales_every_card(monkeypatch):
    def need(**env):
        for key in ("GPUWM_FWD_SPEED",):
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        basis = {}
        out = rank_requirements([140_000, 140_000], [0, 1], {0: PRO6000, 1: PRO6000}, 59, basis=basis,
                                configuration="limited-area", suite="hrrrv5", qualified=False)
        return out, basis

    default, _ = need()
    fast, basis = need(GPUWM_FWD_SPEED="1")
    row = FWD_SPEED_MEMORY_ROWS[0]
    for device in (0, 1):
        assert fast[device] >= default[device] * row.factor + row.fixed_mib * 2**20 - 1
        assert basis[device]["fwd_speed_memory"] == {"priced_from": "default numerics", "factor": row.factor,
                                                     "fixed_mib": row.fixed_mib, "work_areas": "full"}
    other, _ = need(GPUWM_FWD_SPEED="0")
    assert other == default


def test_one_card_regional_fast_run_is_refused_on_96_gb(monkeypatch):
    # 558,999 cells x 59 levels peaked 85,056 MiB with default numerics; fast mode at its measured factor does not fit.
    assert 85_056 * 2**20 * 1.451 > 97_887 * 2**20


def test_the_work_area_is_priced_by_the_card():
    """The fused boundary-layer column's work area follows the card's processor count, and so does its price.

    THE BREAKAGE THIS PREVENTS (0.7.6 to 0.7.13): a 51,660-cell region held 17,488 MiB in fast mode on every card, the
    area of the largest one included, and no longer fitted the 16 GB card its 14,510 MiB had fitted."""
    from woof.hex.mpasphys.rrfs.mynn_fast_v611 import work_area_bytes
    row = FWD_SPEED_MEMORY_ROWS[0]
    assert work_area_bytes(78_434, 188) / 2**20 <= 3_600.0 == row.area_mib
    assert row.for_card(PRO6000) == row and row.for_card(None) == row
    small = row.for_card(CardProfile(name="RTX 5080", multiprocessors=84, max_threads_per_sm=1536))
    assert abs((row.fixed_mib - small.fixed_mib) - (3_600.0 - 3_600.0 * 84 / 188)) < 1e-6
    price = lambda r: apply_fwd_speed_memory(14_510 * 2**20, r.factor, r, run_margin=0.0) / 2**20
    assert price(small) < 16_376 < price(row)


def test_a_card_short_of_the_work_memory_keeps_binary32(tmp_path, monkeypatch, capsys):
    """The door gives the work memory back, never the arithmetic: the run on the smaller card is the same run."""
    import os
    from argparse import Namespace

    import pytest
    from netCDF4 import Dataset

    from woof.hex import device_admission as memory, forecast_door as door

    init = tmp_path / "init.nc"
    with Dataset(init, "w") as dataset:
        dataset.createDimension("nCells", 51_660)
        dataset.createDimension("nVertLevels", 59)
    card = memory.KNOWN_CARDS["24gib-128sm"]
    monkeypatch.setattr(door, "read_card_profile", lambda: card)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setenv("WOOF_HEX_FAST_DEFAULT", "1")
    from woof.hex import fast_memory

    monkeypatch.setattr(fast_memory, "_SAID", [])
    arguments = Namespace(init=init, out=tmp_path / "forecast", mesh="region", lbc_dir=tmp_path)

    def run(free_mib):
        monkeypatch.setattr(door, "measure_device_memory", lambda: (int(free_mib * 2**20), 24_564 * 2**20))
        return door.admit_native_device(Namespace(**vars(arguments)), Namespace(suite="hrrrv5"))

    monkeypatch.delenv("WOOF_HEX_FAST_SMALL_WORK", raising=False)
    whole = run(23_000).required_bytes / 2**20
    assert "WOOF_HEX_FAST_SMALL_WORK" not in os.environ
    assert run(whole - 200).admitted and os.environ["WOOF_HEX_FAST_SMALL_WORK"] == "1"
    assert os.environ["GPUWM_FWD_SPEED"] == "1" and os.environ["WOOF_HEX_FAST_DEFAULT"] == "1"
    assert "work areas: small, because full ones ask" in capsys.readouterr().err
    monkeypatch.delenv("WOOF_HEX_FAST_SMALL_WORK")
    with pytest.raises(Exception):
        run(8_000)
    assert os.environ["GPUWM_FWD_SPEED"] == "1"


#: Highest use of the whole process (nvidia-smi, every 0.4 s), one run alone on a 96 GB card, 0.7.15's candidates.
HIGHEST = (("hrrrv5", "limited-area", None, 10_740, 59, 7_072), ("hrrrv5", "limited-area", None, 20_359, 59, 9_718),
           ("hrrrv5", "limited-area", None, 31_251, 59, 13_542), ("hrrrv5", "limited-area", None, 51_666, 59, 18_898),
           ("hrrrv5", "limited-area", None, 112_067, 59, 28_470), ("hrrrv5", "global", None, 40_962, 59, 14_978),
           ("convection_permitting", "limited-area", None, 10_752, 55, 5_116),
           ("convection_permitting", "limited-area", None, 20_359, 55, 7_018),
           ("convection_permitting", "limited-area", None, 31_254, 55, 11_102),
           ("convection_permitting", "limited-area", None, 59_334, 55, 14_704),
           ("convection_permitting", "limited-area", "hrrr-like-aerosol", 10_761, 55, 5_698),
           ("convection_permitting", "limited-area", "hrrr-like-aerosol", 59_334, 55, 13_436),
           ("convection_permitting", "global", None, 163_842, 55, 22_430),
           ("mesoscale_reference", "global", None, 40_962, 55, 9_154))


@pytest.mark.parametrize("suite,configuration,profile,cells,levels,peak", HIGHEST)
def test_the_price_is_no_lower_than_the_highest_use_measured(suite, configuration, profile, cells, levels, peak):
    """THE BREAKAGE THIS PREVENTS (0.7.15's candidate): prices came from runs on a 32 GB card. With more memory free the
    same runs held up to 29 % more than was asked for (11,102 MiB for 8,590), which counts beside other work on the card."""
    row = fwd_speed_memory_factor("mpas", suite, configuration, {"GPUWM_FWD_SPEED": "1"}, profile)[1]
    assert row.held_mib(cells, levels) >= peak - 5
    assert apply_fwd_speed_memory(0, row.factor, row) >= 0 and ROUTE_RUN_MARGIN == 0.10


def test_the_small_price_covers_the_run_that_was_held_to_it():
    row = fwd_speed_memory_factor("mpas", "hrrrv5", "limited-area", {"GPUWM_FWD_SPEED": "1"}, None)[1].small()
    assert row.held_mib(112_067) >= 22_930 and row.held_mib(120_470) >= 22_914
