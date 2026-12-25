"""Departures from WRF that a strict WRF process (GPUWM_WRF_EXACT=1) turned off and strict numerics did not.

GPUWM_NUMERICS=strict computes what wrf.exe computes for the same namelist, fed the run's own wrfinput and
wrfbdy.  A fast-numerics departure that only ``woof.wrf_exact.ENABLED`` switched off ran in every strict run.
"""
from types import SimpleNamespace as NS


def test_strict_numerics_hands_thompson_the_cumulus_rain_as_wrf_does(monkeypatch):
    """wrf.exe hands Thompson the cumulus scheme's rain (RQRCUTEN) with no number; the seeding
    (woof.core.microphysics.seed_cumulus_rain_number) is the fast numerics' own.  Breakage this prevents: a
    strict run with a cumulus scheme and Thompson seeded a rain number wrf.exe never makes."""
    from woof import numerics, wrf_exact
    from woof.core import microphysics

    class Probe:
        touched = False

        @property
        def physics(self):
            Probe.touched = True
            return NS(cu_rates={})

    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    cfg = NS(mp_physics=8, cu_physics=1)
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    assert microphysics.seed_cumulus_rain_number(Probe(), cfg, 15.0) is False
    assert not Probe.touched, "strict numerics never reaches the seeding"
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    assert microphysics.seed_cumulus_rain_number(Probe(), cfg, 15.0) is False     # no rates: nothing to seed
    assert Probe.touched, "the fast numerics reach the seeding"


def test_strict_numerics_applies_new_tiedtke_unbounded_as_wrf_does(monkeypatch):
    """WRF v4.6.1's cu_ntiedtke (cu_physics = 16) applies its rates unbounded; the donor bound
    (woof.core.ntiedtke.bound_donor_depletion) is the fast numerics' own.  Breakage this prevents: a strict
    run scaled New Tiedtke's column rates where wrf.exe does not."""
    from woof import numerics, wrf_exact
    from woof.core import ntiedtke
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    assert not ntiedtke.donor_bound_active()
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    assert ntiedtke.donor_bound_active()
