"""The nest term of the forecast envelope, against resident trees measured
whole on one card (:data:`woof.core.preflight.NEST_RESIDUE_BATTERY`).

The 200 m LES tree of 2 March 2012 was priced 189.21 GiB and refused on a
183,359 MiB card; it ran resident there with the gate off and held
171,599 MiB.  The per-nest term charged 5% of the whole estimate once per
nest, so one large child was counted three times.  These tests price every
measured tree through the real estimator and hold the envelope inside a
stated band above its measured peak: never under it, and never more than
:data:`ENVELOPE_BAND_OVER` over it.
"""

import math
from pathlib import Path

import pytest

import woof.core.preflight as pf

GIB = 2**30
DATA = Path(__file__).parent / "data" / "nest_residue"

#: The stated band: the envelope may sit at most this far above a measured
#: tree's peak.  Under it is never allowed.
ENVELOPE_BAND_OVER = 0.10


def _priced(row, *, as_measured=False):
    """The row's estimate on this build, and its peak on this build.

    Every row was measured on 3.0.8 or 3.0.9, which held one array per
    zero-only component of an LES run's inactive PBL and cumulus stacks.
    3.0.10 keeps each stack on one backing (f618c5a6f3), and 3.0.20 the
    cumulus stack of every domain with no convection scheme, so the run would
    now hold those bytes less: the peak compared is the measured one less
    what the estimator itself prices with and without the shared backing.
    Those builds also held every forcing interval of the root's edges, where
    this one holds one.  ``as_measured`` returns the estimate as the measured
    build priced it (one backing per component, every interval) and the peak
    as measured.
    """
    from unittest import mock

    from woof.core import physics_inventory

    label, card, config, (name, sms, threads), intervals, interval_s, \
        peak, how = row
    exp = pf._load_experiment_any(DATA / config)
    profile = pf.DeviceLocalMemoryProfile(
        name=name, multiprocessor_count=sms,
        max_threads_per_multiprocessor=threads)

    def estimate():
        return pf.estimate_experiment(
            exp, forcing_intervals=intervals,
            forcing_interval_seconds=interval_s, profile=profile)

    with mock.patch.object(physics_inventory,
                           "inactive_les_tendency_components",
                           lambda cfg: ()), \
            mock.patch.object(physics_inventory,
                              "held_zero_cumulus_components",
                              lambda cfg: ("ru", "rv") if cfg.cu_physics == 1 else ()), \
            mock.patch.object(pf, "CARD_FORCING_INTERVALS", intervals):
        measured_build = estimate()
    if as_measured:
        return measured_build, int(peak)
    shared = estimate()
    freed = measured_build.alloc_estimate_bytes - shared.alloc_estimate_bytes
    assert freed >= 0, (label, freed)
    return shared, int(peak) - freed


@pytest.mark.parametrize("row", pf.NEST_RESIDUE_BATTERY,
                         ids=[row[2] for row in pf.NEST_RESIDUE_BATTERY])
def test_every_measured_tree_sits_inside_the_band(row):
    """Never under the measured peak, at most the band over it."""
    estimate, peak = _priced(row)
    envelope = estimate.peak_envelope_bytes
    assert envelope >= peak, (row[0], envelope / GIB, peak / GIB)
    assert envelope <= peak * (1 + ENVELOPE_BAND_OVER), (
        row[0], envelope / GIB, peak / GIB)


def test_the_stated_ratio_covers_every_row():
    """NEST_RESIDUE_RATIO_MEASURED is the worst row, not a guess."""
    worst = 0.0
    for row in pf.NEST_RESIDUE_BATTERY:
        estimate, peak = _priced(row)
        pooled = estimate.alloc_estimate_bytes - estimate.held_exact_bytes
        residue = (peak - estimate.alloc_estimate_bytes
                   - estimate.envelope_intercept_bytes
                   - pf.ENVELOPE_UNMODELLED_BYTES)
        share = estimate.other_domains_share
        if share > 0:
            worst = max(worst, residue / (share * pooled))
    assert worst <= pf.NEST_RESIDUE_RATIO_MEASURED
    assert pf.ENVELOPE_NEST_RESIDUE_FRACTION == round(
        pf.NEST_RESIDUE_RATIO_MEASURED + pf.ENVELOPE_NEST_RESIDUE_SAFETY, 2)


def test_the_les_tree_fits_the_card_it_ran_on():
    """The run that was refused: its card's whole-process budget was
    177.23 GiB (free 177.73 less the 0.50 other-process margin)."""
    row = pf.NEST_RESIDUE_BATTERY[0]
    estimate, peak = _priced(row)
    budget = int(177.73 * GIB) - pf.EXTERNAL_MARGIN_BYTES
    assert estimate.peak_envelope_bytes <= budget
    assert "nest residue" in estimate.peak_envelope_terms()
    # The breakdown the run's own check printed, term for term, priced as
    # the build it ran on held the tendency stacks.
    measured_build, _ = _priced(row, as_measured=True)
    assert measured_build.peak_envelope_bytes <= budget
    assert round(measured_build.alloc_estimate_bytes / GIB, 2) == 159.40
    assert round(measured_build.envelope_intercept_bytes / GIB, 2) == 5.40
    assert round(measured_build.other_domains_share, 3) == 0.127


def test_a_tree_of_equal_domains_keeps_the_per_nest_term():
    """Where the domains are alike the old term is the smaller one, so the
    trees it was measured on are priced exactly as before."""
    pooled = 8 * GIB
    for domains in (2, 3, 4):
        share = (domains - 1) / domains
        old = math.ceil(pf.ENVELOPE_PER_NEST_FRACTION * (domains - 1) * pooled)
        assert pf.nest_envelope_term_bytes(
            pooled_bytes=pooled, domains=domains,
            other_domains_share=share) <= old
    assert pf.nest_envelope_term_bytes(
        pooled_bytes=pooled, domains=2, other_domains_share=0.5) == math.ceil(
            pf.ENVELOPE_PER_NEST_FRACTION * pooled)


def test_one_domain_and_unknown_shares_are_unchanged():
    pooled = 8 * GIB
    assert pf.nest_envelope_term_bytes(
        pooled_bytes=pooled, domains=1, other_domains_share=0.0) == 0
    assert pf.nest_envelope_term_bytes(
        pooled_bytes=pooled, domains=3) == math.ceil(
            pf.ENVELOPE_PER_NEST_FRACTION * 2 * pooled)
    assert pf.machine_peak_envelope_bytes(
        alloc_estimate_bytes=pooled, non_pool_bytes=GIB, domains=1) == (
            pooled + GIB + pf.ENVELOPE_UNMODELLED_BYTES)


def test_a_child_dominated_tree_is_charged_on_its_small_domains():
    """One big child, small parents: the old term charged the child once
    per nest; the residue charges the parents' share."""
    pooled = 100 * GIB
    old = math.ceil(pf.ENVELOPE_PER_NEST_FRACTION * 3 * pooled)
    new = pf.nest_envelope_term_bytes(pooled_bytes=pooled, domains=4,
                                      other_domains_share=0.13)
    assert new == math.ceil(pf.ENVELOPE_NEST_RESIDUE_FRACTION * 0.13 * pooled)
    assert new < old / 5


def _run_check(argv):
    import argparse
    from unittest.mock import patch

    from woof.doctor import Check

    parser = argparse.ArgumentParser(prog="woof")
    sub = parser.add_subparsers(dest="command", required=True)
    pf.register_cli(sub)
    args = parser.parse_args(argv)
    args.explain = False
    with patch("woof.doctor._cuda_headers_check", return_value=Check(
            "CUDA kernel headers", "verified", "fixture kernels ready")):
        return args.func(args)


def test_a_refusal_says_what_fits(capsys):
    """Over budget, the check names the card a resident run needs and what
    [tiles] mode = "auto" needs here, each with its numbers."""
    config = DATA / "les200_kentucky_20120302.toml"
    _run_check(["check", str(config), "--free-gib", "150",
                "--vram-gib", "178.34"])
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines()
             if line.startswith("What fits: ")]
    assert len(lines) == 2, out
    assert "resident, the whole tree needs" in lines[0]
    assert "a card with at least" in lines[0]
    assert "this one has 150.00 GiB free" in lines[0]
    assert 'tiled here, with [tiles] mode = "auto": it needs' in lines[1]
    assert "fits this card's 149.50 GiB budget" in lines[1]
    assert "d04 streams" in lines[1]


def test_a_fitting_check_prints_no_what_fits_line(capsys):
    config = DATA / "les200_kentucky_20120302.toml"
    _run_check(["check", str(config), "--free-gib", "177.73",
                "--vram-gib", "178.34"])
    out = capsys.readouterr().out
    assert "What fits" not in out
    assert "GPU fit estimate: fits with" in out


def test_the_old_per_nest_term_was_outside_the_band():
    """The defect, kept as a control: the old term put the LES tree more
    than the band above what its card held (189.21 against 167.58 GiB)."""
    estimate, peak = _priced(pf.NEST_RESIDUE_BATTERY[0], as_measured=True)
    pooled = estimate.alloc_estimate_bytes - estimate.held_exact_bytes
    old = (estimate.alloc_estimate_bytes + estimate.envelope_intercept_bytes
           + pf.ENVELOPE_UNMODELLED_BYTES
           + math.ceil(pf.ENVELOPE_PER_NEST_FRACTION
                       * (len(estimate.domains) - 1) * pooled))
    assert old > peak * (1 + ENVELOPE_BAND_OVER)
    assert round(old / GIB, 2) == 189.21


def test_the_table_spans_sizes():
    """The calibration is not one run: trees of several sizes and shares."""
    shares = sorted(round(_priced(row)[0].other_domains_share, 2)
                    for row in pf.NEST_RESIDUE_BATTERY)
    assert len(shares) >= 3
    assert shares[0] < 0.15 and shares[-1] > 0.25
