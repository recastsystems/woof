"""The ensemble-product failure modes, each pinned by the probe that found it.

Two silent ones (a NaN counted as a non-exceedance, and PMM moving
missingness onto the strongest feature), one loud one (a radius wider than
the domain), and one policy hole (``--accept-status`` admitting bytes
rather than members).  Every test here fails on the code as it stood.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from woof import render_layout
from woof.da import enprod
from woof.ensemble import wrfout_inventory

_THRESHOLD = 40.0


# ------------------------------------------------------------ E-01 NMEP NaN


def test_a_nan_member_is_not_counted_as_a_non_exceedance():
    """The probe: one member, ``[10, NaN, 0]``, threshold 5.

    ``NaN > 5`` is ``False``, so the invalid member was scored a MISS
    against the full ensemble denominator -- probability understated at
    every point the bad member could reach.
    """

    stack = np.array([[[10.0, np.nan, 0.0]]])
    got = enprod.exceedance_probability(stack, 5.0, radius_cells=0.0)
    assert got[0, 0] == 1.0
    assert np.isnan(got[0, 1]), "no finite member here, so no probability"
    assert got[0, 2] == 0.0


def test_probability_does_not_fall_when_the_radius_grows_over_a_nan():
    """The probe's headline: 1 at radius 0 became 0 at radius 1.

    ``np.maximum`` propagated the NaN across the neighbourhood and the
    comparison turned every affected point into a miss, so the advertised
    structural monotonicity broke on exactly the data that most needed it.
    """

    stack = np.array([[[10.0, np.nan, 0.0]]])
    zero = enprod.exceedance_probability(stack, 5.0, radius_cells=0.0)
    one = enprod.exceedance_probability(stack, 5.0, radius_cells=1.0)
    assert_array_equal(zero[:, [0, 2]], np.array([[1.0, 0.0]]))
    assert_array_equal(one[:, [0, 2]], np.array([[1.0, 0.0]]))
    # The point whose only member has no forecast there stays blank at
    # every radius: the voting roster is a property of the point.
    assert np.isnan(zero[0, 1]) and np.isnan(one[0, 1])


def test_monotonicity_is_exact_over_a_stack_that_is_partly_missing():
    """The empty cells are the point's own at every radius, so the promise
    is exact."""

    rng = np.random.default_rng(20260730)
    stack = rng.normal(30.0, 15.0, (6, 12, 15))
    stack[2, 4:7, 5:9] = np.nan
    stack[5, 0, :] = np.nan
    stack[:, 11, 14] = np.nan
    previous = enprod.exceedance_probability(stack, _THRESHOLD,
                                             radius_cells=0.0)
    blank = np.isnan(previous)
    assert_array_equal(blank, ~np.isfinite(stack).all(axis=0))
    assert blank.sum() == 12 + 15 + 1
    for radius in (0.5, 1.0, 2.0, 3.5, 6.0):
        current = enprod.exceedance_probability(stack, _THRESHOLD,
                                                radius_cells=radius)
        assert_array_equal(np.isnan(current), blank), radius
        defined = ~blank
        assert np.all(current[defined] >= previous[defined]), radius
        previous = current


def test_the_refuse_policy_names_the_members_and_draws_nothing():
    stack = np.zeros((3, 2, 2))
    stack[1, 0, 0] = np.nan
    stack[2, 1, 1] = np.inf
    with pytest.raises(enprod.EnsembleRefusal) as excinfo:
        enprod.exceedance_probability(stack, 1.0, nan_policy="refuse",
                                      member_numbers=[7, 8, 9])
    message = str(excinfo.value)
    assert "member 8: 1 point(s)" in message
    assert "member 9: 1 point(s)" in message
    assert "member 7" not in message


def test_every_plane_is_the_ensemble_runs_own_on_the_same_members():
    """THE BREAKAGE THIS PREVENTS (23 Dec 2026, the two map makers on one
    ensemble): where a member had no value this one averaged and counted the
    others, so a chance of 100 percent could rest on one member of ten; ten
    members on the limit had a chance of 0 here and 100 there; and equal
    means took their pooled values in map order.
    """
    from types import SimpleNamespace

    from woof.ensemble.batch_products import FieldProducts, apply_member_weights

    rng = np.random.default_rng(20261223)
    stack = rng.gamma(1.0, 9.0, (10, 24, 31)).astype(np.float32)
    stack[:, :, 20:] = np.where(stack[:, :, 20:] > 9.0, np.float32(25.4), 0.0)
    # No echo as the cloud schemes write it: 0 (NSSL), -35 or -99 dBZ.
    stack[:, 14:, :8] = np.where(stack[:, 14:, :8] < 16.0, np.float32(-35.0), stack[:, 14:, :8])
    stack[0][stack[0] < 0.0], stack[1][stack[1] < 0.0] = 0.0, -99.0
    stack[4, 3:6, 2:9] = np.nan
    stack[1:, 10, 10] = np.inf
    request = FieldProducts("refl", "dBZ", thresholds=(5.0, 25.4))
    plane = np.zeros((24, 31), np.float32)
    run = {name: plane.copy() for name in ("refl:mean", "refl:spread", "refl:pmm")}
    run["refl:probability"] = np.zeros((2, 24, 31), np.float32)
    # The run's reduction in its processor form, every member weighing the same.
    with np.errstate(invalid="ignore"):
        apply_member_weights(SimpleNamespace(_xp=np, members=10, requests=(request,), fields={"refl": stack}, outputs=run),
                             [1.0] * 10)
    empty = ~np.isfinite(stack).all(axis=0)
    counted = enprod.counted_values("refl", stack)
    ours = {"refl:mean": enprod.ensemble_mean(counted), "refl:spread": enprod.ensemble_spread(counted),
            "refl:pmm": enprod.probability_matched_mean(counted)}
    for name, drawn in ours.items():
        np.testing.assert_array_equal(np.isnan(run[name]), empty)
        np.testing.assert_allclose(drawn, run[name], rtol=5e-6, atol=2e-6, err_msg=name)
    assert_array_equal(np.isnan(enprod.ensemble_max(stack)), empty)
    for at, limit in enumerate(request.thresholds):
        np.testing.assert_allclose(enprod.exceedance_probability(stack, limit),
                                   run["refl:probability"][at], rtol=1e-6)


# ----------------------------------------------- NEW-01 infinity under mask

#: The probe that found it: two ordinary members and one infinite one at
#: a single point.  ``mask`` counts the infinity as missing -- the
#: coverage stamp says so -- and every reduction must agree with that
#: stamp.  ``np.nansum`` ignores NaN and PROPAGATES infinity, so mean and
#: spread both came back ``+Inf`` and PMM came back NaN at a point where
#: two finite members existed.
_INF_STACK = np.array([[[1.0]], [[2.0]], [[np.inf]]])


def test_the_coverage_report_counts_an_infinity_as_missing():
    report = enprod.missingness_report(_INF_STACK, member_numbers=[4, 5, 6])
    assert report["nonfinite_values"] == 1
    assert report["min_finite_members"] == 2
    assert report["members_affected"] == [6]
    assert report["fully_missing_points"] == 0
    assert "MASKED" in enprod.coverage_caption(report)


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_every_non_finite_value_is_masked_the_same_way(bad):
    """One policy, whichever flavour of non-finite arrives.

    Keyed on the kind of non-finite value because that is exactly the
    dimension the bug lived on: NaN was excluded and infinity was not,
    from the same array, under the same stated policy.
    """
    stack = np.array([[[1.0, 1.0]], [[2.0, 2.0]], [[bad, 3.0]]])
    for plane in (enprod.ensemble_mean(stack), enprod.ensemble_max(stack),
                  enprod.ensemble_spread(stack),
                  enprod.probability_matched_mean(stack),
                  enprod.exceedance_probability(stack, 1.5)):
        assert np.isnan(plane[0, 0]) and np.isfinite(plane[0, 1])


def test_an_infinity_still_refuses_under_the_refuse_policy():
    stack = np.array([[[1.0]], [[np.inf]]])
    with pytest.raises(enprod.EnsembleRefusal, match="member 5: 1 point"):
        enprod.ensemble_mean(stack, nan_policy="refuse",
                             member_numbers=[4, 5])


def test_a_point_where_only_infinities_live_stays_blank():
    stack = np.array([[[1.0, np.inf]], [[2.0, -np.inf]]])
    mean = enprod.ensemble_mean(stack)
    assert mean[0, 0] == pytest.approx(1.5)
    assert np.isnan(mean[0, 1]), "no finite member here, so nothing to say"
    assert np.isnan(enprod.probability_matched_mean(stack)[0, 1])
    assert np.isnan(enprod.exceedance_probability(stack, 0.0)[0, 1])


def test_a_panel_drawn_over_an_infinity_is_finite_and_says_so(tmp_path):
    """The rendered artifact, not only the array.

    A mean panel whose colour limits come from an infinite field either
    fails to draw or draws a single flat colour; either way the stamp on
    it would claim two-thirds coverage of something that is not there.
    """

    pytest.importorskip("matplotlib")

    rng = np.random.default_rng(20260730)
    stack = rng.normal(30.0, 10.0, (3, 6, 7))
    stack[2, 3, 4] = np.inf
    report = enprod.missingness_report(stack, member_numbers=[0, 1, 2])
    assert report["nonfinite_values"] == 1
    caption = enprod.coverage_caption(report)
    assert caption is not None

    lat = np.tile(np.linspace(38.0, 40.0, 6)[:, None], (1, 7))
    lon = np.tile(np.linspace(-98.0, -95.0, 7)[None, :], (6, 1))
    context = enprod.ensemble_plot_context(
        "d02", 3000.0, "1970-01-01_18:00:00", "src", 3, notes=(caption,))
    plt = enprod._pyplot()
    for product, render in (("mean", enprod.render_mean),
                            ("spread", enprod.render_spread),
                            ("pmm", enprod.render_pmm)):
        out_png = tmp_path / f"{product}.png"
        render(stack, enprod.FIELDS["refl"], lat=lat, lon=lon, plt=plt,
               context=context, out_png=out_png, dpi=60)
        assert out_png.is_file() and out_png.stat().st_size > 0
    for plane in (enprod.ensemble_mean(stack), enprod.ensemble_spread(stack),
                  enprod.probability_matched_mean(stack)):
        assert np.isnan(plane[3, 4]) and np.isfinite(plane).sum() == 41


# ------------------------------------------------------------- E-02 PMM NaN


def test_pmm_leaves_missingness_where_it_is():
    """The probe: the panel's strongest feature was replaced by the NaN.

    Reversing the pooled sort put NaNs at the front; the stable descending
    sort of the mean put its NaN ranks at the back; so ``out[order] =
    picked`` assigned the pooled NaN to the HIGHEST finite mean point.
    """

    members = np.array([[[100.0, 1.0, np.nan]],
                        [[90.0, 2.0, 0.0]]])
    got = enprod.probability_matched_mean(members)
    assert got[0, 0] == 100.0, (
        "the strongest mean point must carry the pooled maximum; it used "
        "to be handed the pooled NaN")
    assert np.isnan(got[0, 2]), "one member of two has no value there"
    # The pooled draw is over the points both members hold: 100, 90, 2, 1.
    assert got[0, 1] == 2.0


def test_pmm_leaves_a_fully_missing_point_blank():
    members = np.array([[[100.0, 1.0, np.nan]],
                        [[90.0, 2.0, np.nan]]])
    got = enprod.probability_matched_mean(members)
    assert np.isnan(got[0, 2]), "no finite member here, so no intensity"
    assert got[0, 0] == 100.0
    assert np.isfinite(got[0, 1])


def test_pmm_is_ebert_exactly_when_nothing_is_missing():
    """The masked path must reduce to the every-M-th stride."""

    rng = np.random.default_rng(4)
    stack = rng.gamma(2.0, 8.0, (6, 9, 11))
    n_members = stack.shape[0]
    pooled = np.sort(stack.reshape(-1))[::-1]
    picked = pooled[::n_members][:stack[0].size]
    order = np.argsort(-stack.mean(axis=0).reshape(-1), kind="stable")
    reference = np.empty(stack[0].size)
    reference[order] = picked
    assert_array_equal(enprod.probability_matched_mean(stack, tie_rule="flat-index"),
                       reference.reshape(stack.shape[1:]))
    # A declared equal roster must keep the current product arithmetic.
    from woof.ensemble.batch_products import probability_matched_mean
    words = stack.astype(np.float32)
    mean = words.mean(axis=0)
    baseline = probability_matched_mean(words, mean, np)
    equal = probability_matched_mean(words, mean, np, [1/6]*6)
    assert_array_equal(equal.view(np.uint32), baseline.view(np.uint32))
    # The maps' form is Ebert's held between the weakest and the strongest member of each cell, NOAA's HREF rule.
    ebert = enprod.probability_matched_mean(words, tie_rule="flat-index").astype(np.float32)
    assert (ebert > words.max(axis=0)).any()
    assert_array_equal(equal, np.clip(ebert, words.min(axis=0), words.max(axis=0)))
    assert_array_equal(equal, enprod.probability_matched_mean(words).astype(np.float32))


def test_pmm_pools_only_finite_values():
    stack = np.array([[[5.0, 4.0, np.nan]],
                      [[3.0, 2.0, 1.0]]])
    got = enprod.probability_matched_mean(stack)
    finite = got[np.isfinite(got)]
    assert set(finite) <= {5.0, 4.0, 3.0, 2.0, 1.0}
    assert finite.max() == 5.0, "the pooled maximum is retained"
    assert np.isnan(got[0, 2]) and finite.size == 2


# ------------------------------------------------------- E-05 PMM tie rule


def test_the_flat_index_tie_rule_is_named_and_pinned():
    """A four-cell plateau gets [3, 2, 1, 0]: deterministic, and an artifact.

    Ebert prescribes no tie policy, and this one keeps the defining
    property -- the output's value distribution IS the pooled members' one.
    It is pinned so it cannot change quietly, and reported so a reader can
    see how much of a panel is plateau.
    """

    stack = np.array([[[3.0, 2.0], [1.0, 0.0]],
                      [[0.0, 1.0], [2.0, 3.0]]])
    assert_array_equal(stack.mean(axis=0), np.full((2, 2), 1.5))
    got = enprod.probability_matched_mean(stack, tie_rule="flat-index")
    assert_array_equal(got, np.array([[3.0, 2.0], [1.0, 0.0]]))
    report = enprod.pmm_tie_report(stack)
    assert report["tied_points"] == 4
    assert report["largest_tie_group"] == 4
    assert report["tied_fraction"] == 1.0


def test_the_average_tie_rule_removes_the_artificial_gradient():
    stack = np.array([[[3.0, 2.0], [1.0, 0.0]],
                      [[0.0, 1.0], [2.0, 3.0]]])
    got = enprod.probability_matched_mean(stack, tie_rule="average")
    assert_array_equal(got, np.full((2, 2), 1.5))
    assert_array_equal(enprod.probability_matched_mean(stack), got)


def test_an_unknown_tie_rule_is_refused():
    with pytest.raises(ValueError, match="unknown pmm tie rule"):
        enprod.probability_matched_mean(np.zeros((2, 2, 2)),
                                        tie_rule="whatever")


# -------------------------------------------------- E-04 radius past domain


def test_a_radius_wider_than_the_domain_clips_instead_of_crashing():
    """The probe: radius 4 on a (members, 3, 5) stack raised a broadcast
    error, because the source and destination slices had different empty
    shapes."""

    stack = np.zeros((2, 3, 5))
    stack[0, 1, 2] = 100.0
    got = enprod.exceedance_probability(stack, 50.0, radius_cells=4.0)
    # A domain-spanning radius sees the one hit from every point.
    assert_array_equal(got, np.full((3, 5), 0.5))
    # And still monotone through the crossing radius.
    previous = enprod.exceedance_probability(stack, 50.0, radius_cells=0.0)
    for radius in (1.0, 2.0, 3.0, 3.1, 4.0, 9.0, 40.0):
        current = enprod.exceedance_probability(stack, 50.0,
                                                radius_cells=radius)
        assert np.all(current >= previous), radius
        previous = current


def test_the_footprint_saturates_at_the_whole_domain():
    footprint = enprod.neighborhood_footprint((3, 5), 40.0)
    assert np.all(footprint == 15)


# ----------------------------------------------------- E-03 status override


_STAMPS = ("1970-01-01_18:00:00", "1970-01-01_19:00:00")


def _write_manifest(root, records, *, status="COMPLETE"):
    (root / enprod.MANIFEST_FILENAME).write_text(json.dumps({
        "schema": enprod.MANIFEST_SCHEMA,
        "status": status,
        "n_members": len(records),
        "members": records,
    }, indent=2), encoding="utf-8")


def _write_member_file(root, number, *, name="wrfout_d02_1970-01-01_18-00-00",
                       body=b"member bytes"):
    """A file under the member directory, standing in for a wrfout.

    Deliberately not a real wrfout: what
    :func:`enprod.verify_override_inventory` does with the file is hash
    it and compare its size, and a 200 kB netCDF here would test netCDF4
    rather than the binding.  The frames it is supposed to carry come
    from the indexer, which these tests supply directly.
    """
    directory = root / f"member_{number:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(body)
    return path


def _inventory_entry(path, root, number, *, stamps=_STAMPS[:1]):
    """The manifest inventory entry the writer would have recorded."""
    return {
        "contract": wrfout_inventory.WRFOUT_INVENTORY_CONTRACT,
        "path": wrfout_inventory.canonical_relative_path(
            path, root / f"member_{number:03d}"),
        "domain": wrfout_inventory.domain_token(path),
        "frames": [{"index": index, "valid_time": stamp}
                   for index, stamp in enumerate(stamps)],
        "size_bytes": path.stat().st_size,
        "sha256": wrfout_inventory.file_sha256(path),
    }


def _member_record(number, *, status="DONE", inventory=None,
                   wrfout_count="from-inventory"):
    record = {"index": number, "member_dir": f"member_{number:03d}",
              "status": status}
    if inventory is not None:
        record[wrfout_inventory.WRFOUT_INVENTORY_KEY] = inventory
    if wrfout_count == "from-inventory":
        wrfout_count = None if inventory is None else len(inventory)
    if wrfout_count is not None:
        record["wrfout_count"] = wrfout_count
    return record


def _bound_ensemble(root, *, failed_body=b"member bytes",
                    declared_body=None, status="FAILED"):
    """Two members, member 1 FAILED, both with declared inventories.

    ``declared_body`` is what the manifest's inventory was computed over;
    ``failed_body`` is what is actually on disk for member 1.  Passing
    two different values is the stale-bytes probe.
    """
    records = []
    for number in range(2):
        body = failed_body if number == 1 else b"member zero bytes"
        path = _write_member_file(root, number, body=body)
        if number == 1 and declared_body is not None:
            # Compute the declared inventory over the bytes the writer
            # saw, then put the stale bytes back on disk.
            path.write_bytes(declared_body)
            entry = _inventory_entry(path, root, number)
            path.write_bytes(body)
        else:
            entry = _inventory_entry(path, root, number)
        records.append(_member_record(
            number, status="FAILED" if number == 1 else "DONE",
            inventory=[entry]))
    _write_manifest(root, records, status=status)
    manifest = enprod.load_manifest(root, accept_status=("DONE", "FAILED"))
    indexed = [
        _FakeFrames(member,
                    {_STAMPS[0]: (root / member.directory.name
                                  / "wrfout_d02_1970-01-01_18-00-00", 0)})
        for member in manifest.members]
    return manifest, indexed


def test_an_overridden_member_is_flagged_as_an_override(tmp_path):
    for number in range(2):
        (tmp_path / f"member_{number:03d}").mkdir(parents=True)
    _write_manifest(tmp_path, [_member_record(0),
                               _member_record(1, status="FAILED")],
                    status="FAILED")
    manifest = enprod.load_manifest(tmp_path,
                                    accept_status=("DONE", "FAILED"))
    assert [m.number for m in manifest.overridden] == [1]
    assert manifest.status == "FAILED"
    assert manifest.members[1].overridden is True
    assert manifest.members[0].overridden is False


def test_a_same_count_stale_replacement_is_refused(tmp_path):
    """THE probe that reopened E-03, promoted to a permanent test.

    One declared file, one file present: the count check the first fix
    installed passed, and ``verify_override_inventory`` reported
    ``overridden=true, verified=[1], unverifiable=[]`` over arbitrary
    stale bytes.  The bytes are what the inventory binds now, so the same
    substitution is a refusal that names the member, the file, and both
    hashes.
    """

    manifest, indexed = _bound_ensemble(
        tmp_path, declared_body=b"the bytes the run wrote",
        failed_body=b"stale bytes from an earlier attempt")
    with pytest.raises(enprod.EnsembleRefusal) as excinfo:
        enprod.verify_override_inventory(manifest, indexed)
    message = str(excinfo.value)
    assert "member 1" in message
    assert "not the same bytes" in message
    assert "wrfout_d02" in message


def test_a_stale_replacement_of_the_same_length_is_still_refused(tmp_path):
    """Same count AND same size: only the hash can tell these apart."""

    manifest, indexed = _bound_ensemble(
        tmp_path, declared_body=b"AAAAAAAAAAAAAAAA",
        failed_body=b"BBBBBBBBBBBBBBBB")
    with pytest.raises(enprod.EnsembleRefusal, match="not the same bytes"):
        enprod.verify_override_inventory(manifest, indexed)


def test_an_admitted_member_with_a_matching_inventory_is_stamped(tmp_path):
    manifest, indexed = _bound_ensemble(tmp_path)
    report = enprod.verify_override_inventory(manifest, indexed)
    assert report["overridden"] is True
    assert report["verified"] == [1]
    assert report["contract"] == wrfout_inventory.WRFOUT_INVENTORY_CONTRACT
    assert report["detail"][0]["bound_frames"] == 1
    caption = enprod.override_caption(report)
    assert "ROSTER OVERRIDE" in caption
    assert "1:FAILED" in caption
    assert "1 frame(s) bound" in caption
    assert "sha256" in caption
    assert "ensemble status FAILED" in caption
    # And the caption reaches the panel.
    context = enprod.ensemble_plot_context(
        "d02", 3000.0, "1970-01-01_18:00:00", "src", 2,
        notes=(None, caption))
    assert caption in context.splitlines()


def test_a_member_with_no_declared_inventory_is_refused_not_admitted(
        tmp_path):
    """"Unverifiable" used to be a state that still rendered.

    A FAILED member the writer never finished declares no inventory.  The
    previous behaviour admitted it, stamped "inventory unverifiable" on
    the panel, and put its bytes into the mean -- which is exactly the
    unverified-bytes outcome the whole check exists to prevent.
    """

    for number in range(2):
        _write_member_file(tmp_path, number)
    _write_manifest(tmp_path, [
        _member_record(0),
        {"index": 1, "member_dir": "member_001", "status": "FAILED",
         "error": {"type": "RuntimeError", "message": "device fell over"}},
    ], status="FAILED")
    manifest = enprod.load_manifest(tmp_path,
                                    accept_status=("DONE", "FAILED"))
    indexed = [
        _FakeFrames(member, {_STAMPS[0]: (
            tmp_path / member.directory.name
            / "wrfout_d02_1970-01-01_18-00-00", 0)})
        for member in manifest.members]
    with pytest.raises(enprod.EnsembleRefusal) as excinfo:
        enprod.verify_override_inventory(manifest, indexed)
    message = str(excinfo.value)
    assert "member 1" in message
    assert "declares no" in message
    assert wrfout_inventory.WRFOUT_INVENTORY_KEY in message


def test_an_explicitly_empty_inventory_cannot_verify_vacuously(tmp_path):
    """RV4-02: zero checked files and frames is no verification evidence.

    This is the exact shape that re-verification #4 found: the inventory is
    present but explicitly empty, its declared count is zero, and the
    indexer supplied no ``MemberFrames`` for the overridden member.  Every
    old loop was empty, so the member appeared in ``verified`` with zero
    bound frames.
    """

    for number in range(2):
        (tmp_path / f"member_{number:03d}").mkdir(parents=True)
    _write_manifest(tmp_path, [
        _member_record(0),
        _member_record(1, status="FAILED", inventory=[],
                       wrfout_count=0),
    ], status="FAILED")
    manifest = enprod.load_manifest(
        tmp_path, accept_status=("DONE", "FAILED"))

    with pytest.raises(enprod.EnsembleRefusal) as excinfo:
        enprod.verify_override_inventory(manifest, [])
    message = str(excinfo.value)
    assert "member 1" in message
    assert "bound 0 file(s) and 0 frame(s)" in message
    assert "no evidence" in message


def test_an_undeclared_extra_wrfout_is_refused(tmp_path):
    """The stale run's OTHER shape: a file the writer never declared.

    ``index_member_frames`` globs ``wrfout*`` recursively, so a leftover
    file from an earlier attempt supplies real frames at real valid
    times.  Binding the indexed frames to the declared inventory is what
    keeps it out; a count would have grown to match it.
    """

    manifest, indexed = _bound_ensemble(tmp_path)
    extra = _write_member_file(tmp_path, 1,
                               name="wrfout_d02_1970-01-01_19-00-00",
                               body=b"an earlier attempt")
    indexed[1].frames[_STAMPS[1]] = (extra, 0)
    with pytest.raises(enprod.EnsembleRefusal,
                       match="does not.*declare"):
        enprod.verify_override_inventory(manifest, indexed)


def test_a_frame_at_the_wrong_index_is_refused(tmp_path):
    """The inventory binds (valid time -> frame), not just the file."""

    manifest, indexed = _bound_ensemble(tmp_path)
    path, _ = indexed[1].frames[_STAMPS[0]]
    indexed[1].frames[_STAMPS[0]] = (path, 3)
    with pytest.raises(enprod.EnsembleRefusal, match="at frame 3"):
        enprod.verify_override_inventory(manifest, indexed)


@pytest.mark.parametrize("escape", [
    "../member_000/wrfout_d02_1970-01-01_18-00-00",
    "/etc/passwd",
    "\\\\server\\share\\wrfout",
])
def test_an_inventory_path_that_leaves_the_member_directory_is_refused(
        tmp_path, escape):
    """The inventory names THIS member's files, relative, and nothing else.

    ``WindowsPath('/x').is_absolute()`` is False, so a leading separator
    has to be tested on its own; without that a manifest could point the
    verifier at a file outside the ensemble entirely and have it hash
    that instead.
    """

    manifest, indexed = _bound_ensemble(tmp_path)
    document = json.loads(
        (tmp_path / enprod.MANIFEST_FILENAME).read_text(encoding="utf-8"))
    document["members"][1][
        wrfout_inventory.WRFOUT_INVENTORY_KEY][0]["path"] = escape
    (tmp_path / enprod.MANIFEST_FILENAME).write_text(
        json.dumps(document, indent=2), encoding="utf-8")
    manifest = enprod.load_manifest(tmp_path,
                                    accept_status=("DONE", "FAILED"))
    with pytest.raises(enprod.EnsembleRefusal, match="not a relative path"):
        enprod.verify_override_inventory(manifest, indexed)


def test_a_missing_declared_file_is_refused(tmp_path):
    manifest, indexed = _bound_ensemble(tmp_path)
    (tmp_path / "member_001" / "wrfout_d02_1970-01-01_18-00-00").unlink()
    indexed[1].frames.clear()
    with pytest.raises(enprod.EnsembleRefusal, match="not present"):
        enprod.verify_override_inventory(manifest, indexed)


def test_a_count_that_disagrees_with_the_inventory_warns(tmp_path,
                                                         capsys):
    """Warn-not-block: the per-file sha256 binding is the identity
    proof; the redundant scalar's drift is named and the binding
    continues to decide."""

    manifest, indexed = _bound_ensemble(tmp_path)
    document = json.loads(
        (tmp_path / enprod.MANIFEST_FILENAME).read_text(encoding="utf-8"))
    document["members"][1]["wrfout_count"] = 3
    (tmp_path / enprod.MANIFEST_FILENAME).write_text(
        json.dumps(document, indent=2), encoding="utf-8")
    manifest = enprod.load_manifest(tmp_path,
                                    accept_status=("DONE", "FAILED"))
    report = enprod.verify_override_inventory(manifest, indexed)
    err = capsys.readouterr().err
    assert "warning:" in err and "wrfout_count=3" in err
    assert report["overridden"] is True


def test_a_default_roster_carries_no_override_stamp(tmp_path):
    for number in range(2):
        (tmp_path / f"member_{number:03d}").mkdir(parents=True)
    _write_manifest(tmp_path, [_member_record(0), _member_record(1)])
    manifest = enprod.load_manifest(tmp_path)
    report = enprod.verify_override_inventory(manifest, [])
    assert report == {"overridden": False}
    assert enprod.override_caption(report) is None


class _FakeFrames:
    """Just enough of ``MemberFrames`` for the inventory check."""

    def __init__(self, member, frames):
        self.member = member
        self.frames = dict(frames)


# ------------------------------------------------------------- end to end


def _fixture_with_failed_member(tmp_path, *, drop_inventory=False,
                                stale=False):
    """A real fixture ensemble with member 1 marked FAILED.

    The manifest is the one ``write_synthetic_ensemble`` writes, which
    records the frame inventory through the SAME
    ``woof.ensemble.wrfout_inventory.member_inventory`` the engine calls
    when a real member finishes -- so this exercises the contract the
    writer lane produces, not a shape invented here.
    """
    root = tmp_path / "ens"
    enprod.write_synthetic_ensemble(root, n_members=3)
    path = root / enprod.MANIFEST_FILENAME
    document = json.loads(path.read_text(encoding="utf-8"))
    document["status"] = "FAILED"
    document["members"][1]["status"] = "FAILED"
    document["members"][1]["error"] = {"type": "RuntimeError",
                                       "message": "device fell over"}
    if drop_inventory:
        document["members"][1].pop(wrfout_inventory.WRFOUT_INVENTORY_KEY,
                                   None)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    if stale:
        # Append to the member's wrfout: still one file, still readable,
        # different bytes.  This is the stale-replacement case in the
        # shape an operator actually meets it.
        declared = document["members"][1][
            wrfout_inventory.WRFOUT_INVENTORY_KEY][0]
        target = root / "member_001" / declared["path"]
        with open(target, "ab") as stream:
            stream.write(b"\0" * 64)
    return root


def test_a_failed_member_with_stale_bytes_renders_nothing(tmp_path):
    """The end-to-end probe: --accept-status used to admit stale bytes.

    Default is still fail-closed; the override binds the admitted
    member's files to the manifest's sha256 inventory BEFORE anything is
    drawn, so a stale or partial run refuses instead of quietly entering
    the mean.  The count check this replaced could not see it: one file
    was declared and one file was there.
    """

    pytest.importorskip("netCDF4")
    pytest.importorskip("wrf")
    pytest.importorskip("matplotlib")

    root = _fixture_with_failed_member(tmp_path, stale=True)
    outdir = tmp_path / "out"
    with pytest.raises(enprod.EnsembleRefusal, match="not the same bytes"):
        enprod.run_suite(root, fields=("refl",), products=("mean",),
                         thresholds=(40.0,), radii=(0.0,), domain=None,
                         timeidx=0, outdir=outdir, dpi=60,
                         accept_status=("DONE", "FAILED"))
    assert not render_layout.iter_rendered(outdir) if outdir.exists() else True


def test_a_failed_member_with_no_inventory_renders_nothing(tmp_path):
    pytest.importorskip("netCDF4")
    pytest.importorskip("wrf")
    pytest.importorskip("matplotlib")

    root = _fixture_with_failed_member(tmp_path, drop_inventory=True)
    outdir = tmp_path / "out"
    with pytest.raises(enprod.EnsembleRefusal, match="declares no"):
        enprod.run_suite(root, fields=("refl",), products=("mean",),
                         thresholds=(40.0,), radii=(0.0,), domain=None,
                         timeidx=0, outdir=outdir, dpi=60,
                         accept_status=("DONE", "FAILED"))
    assert not render_layout.iter_rendered(outdir) if outdir.exists() else True


def test_a_failed_member_that_is_admitted_is_stamped_on_the_panel(tmp_path):
    pytest.importorskip("netCDF4")
    pytest.importorskip("wrf")
    pytest.importorskip("matplotlib")

    root = _fixture_with_failed_member(tmp_path)
    provenance: dict = {}
    written, failures = enprod.run_suite(
        root, fields=("refl",), products=("mean",), thresholds=(40.0,),
        radii=(0.0,), domain=None, timeidx=0, outdir=tmp_path / "out",
        dpi=60, accept_status=("DONE", "FAILED"), provenance=provenance)
    assert written and not failures
    override = provenance["roster_override"]
    assert override["overridden"] is True
    assert override["members"] == [1]
    assert override["verified"] == [1]
    assert override["ensemble_status"] == "FAILED"
    # Both frames of the fixture's wrfout are bound, not merely the file.
    assert override["detail"][0]["bound_frames"] == 2
    assert "ROSTER OVERRIDE" in enprod.override_caption(override)


def test_the_default_roster_skips_a_failed_member_with_a_warning(
        tmp_path, capsys):
    pytest.importorskip("netCDF4")
    pytest.importorskip("wrf")
    pytest.importorskip("matplotlib")

    root = _fixture_with_failed_member(tmp_path)
    written, failures = enprod.run_suite(
        root, fields=("refl",), products=("mean",),
        thresholds=(40.0,), radii=(0.0,), domain=None,
        timeidx=0, outdir=tmp_path / "out", dpi=60)
    err = capsys.readouterr().err
    assert written and not failures
    assert "warning:" in err and "'FAILED'" in err
    assert "--accept-status" in err


def test_the_suite_stamps_coverage_and_records_it(tmp_path):
    pytest.importorskip("netCDF4")
    pytest.importorskip("wrf")
    pytest.importorskip("matplotlib")

    root = tmp_path / "ens"
    enprod.write_synthetic_ensemble(root, n_members=3)
    provenance: dict = {}
    written, failures = enprod.run_suite(
        root, fields=("refl",), products=("mean", "prob"), thresholds=(40.0,),
        radii=(0.0,), domain=None, timeidx=0, outdir=tmp_path / "out",
        dpi=60, provenance=provenance)
    assert written and not failures
    assert provenance["nan_policy"] == "mask"
    assert provenance["pmm_tie_rule"] == "average"
    assert provenance["roster_override"] == {"overridden": False}
    report = next(iter(provenance["missingness"].values()))["refl"]
    assert report["nonfinite_values"] == 0
    assert report["coverage"] == 1.0


# ------------------------------------------------------ hours, limits, matched mean

_HOURS = ("2026-12-22_22:00:00", "2026-12-22_23:00:00", "2026-12-23_00:00:00")


def _three_members(root, *, lacking=()):
    """Three members of three hours; ``lacking`` holds the (member, hour index) pairs that were not written."""
    import netCDF4

    rows = []
    for number in range(3):
        folder = root / f"member_{number:03d}"
        folder.mkdir(parents=True)
        for at, stamp in enumerate(_HOURS):
            if (number, at) in lacking:
                continue
            with netCDF4.Dataset(folder / f"wrfout_d01_{stamp.replace(':', '-')}", "w") as data:
                data.createDimension("Time", None)
                data.createDimension("DateStrLen", 19)
                data.createVariable("Times", "S1", ("Time", "DateStrLen"))[0] = np.array(list(stamp), "S1")
                data.DX = data.DY = 3000.0
        rows.append({"member": number, "dir": folder.name, "status": "DONE"})
    (root / enprod.MANIFEST_FILENAME).write_text(json.dumps(
        {"schema": enprod.MANIFEST_SCHEMA, "n_members": 3, "members": rows}), encoding="utf-8")
    return root


def _drawn(monkeypatch, root, out, *argv):
    """``(exit code, [(file, day folder, what the engine was asked for it)])`` with a stand-in for the engine."""
    from pathlib import Path

    from woof import cli, rustwx_lanes

    fields = {name: {"title": name, "units": "mm", "unit_slug": "mm", "default_threshold": limits[0],
                     "default_thresholds": limits}
              for name, limits in (("refl", (40.0,)), ("precip", (25.0,)), ("wspd10", (25.0,)),
                                   ("snow_10to1_total", (25.4, 50.8, 101.6, 152.4, 203.2, 304.8)))}

    def engine(engine, manifest, *, store_root, out_dir, field, products, threshold, neighborhood_km, frames,
               members=None, **kwargs):
        used = {}
        for row in json.loads(Path(manifest).read_text(encoding="utf-8"))["members"]:
            series = sorted((Path(manifest).parent / row["dir"]).glob("wrfout*"))
            used[row["member"]] = series[frames or 0].name[11:]
        for number, path in (members or {}).items():
            assert frames == 0, "one time in the file"
            used[number] = Path(path).name[11:]
        written = []
        for product in products.split(","):
            panel = Path(out_dir) / f"arwen_ens_{product}_{field}_{threshold:g}_{neighborhood_km:g}.png"
            panel.write_text(json.dumps([field, product, threshold, neighborhood_km, sorted(set(used.values()))]))
            written.append((product, panel))
        return [panel for _, panel in written], [], [], {"rendered": written}

    monkeypatch.setattr(rustwx_lanes, "list_ensemble_fields", lambda engine: fields)
    monkeypatch.setattr(rustwx_lanes, "find_ensemble_bin", lambda: Path("rw_ensbatch"))
    monkeypatch.setattr(rustwx_lanes, "probe_ensemble_bin", lambda path: (True, "ok"))
    monkeypatch.setattr(rustwx_lanes, "run_ensemble_renderer", engine)
    code = cli.main(["enprod", str(root), "--out", str(out), "--engine", "rust", *argv])
    return code, [(path.name, path.parent.name, json.loads(path.read_text(encoding="utf-8")))
                  for path in sorted(render_layout.iter_rendered(out))]


def test_every_hour_the_members_share_is_drawn_under_its_own_time(tmp_path, monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS (23 Dec 2026): 'all' drew the first hour and said nothing; hours sent one by one to one
    folder overwrote each other within a day; and an hour of the 23rd was filed under the 22nd."""
    code, maps = _drawn(monkeypatch, _three_members(tmp_path / "ens"), tmp_path / "png", "--field", "precip",
                        "--products", "mean")
    names = [stamp.replace(":", "-") for stamp in _HOURS]
    assert code == 0
    assert [(name, day, asked[4]) for name, day, asked in maps] == [
        (f"precip-ens-mean_d01-3km_{stamp}.png", stamp[:10], [stamp]) for stamp in names]
    for at in "012":
        code, maps = _drawn(monkeypatch, tmp_path / "ens", tmp_path / "one", "--field", "precip", "--products", "mean",
                            "--timeidx", at)
        assert code == 0
    assert [asked[4] for _, _, asked in maps] == [[stamp] for stamp in names]
    code, _ = _drawn(monkeypatch, tmp_path / "ens", tmp_path / "none", "--field", "precip", "--products", "mean",
                     "--timeidx", "3")
    assert code == 2 and "share 3 valid time(s)" in capsys.readouterr().err


def test_a_member_an_hour_short_never_mixes_two_hours(tmp_path, monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS (23 Dec 2026): with the second hour of member 1 missing, two members at 23Z and one at
    00Z were averaged and nothing was said."""
    root = _three_members(tmp_path / "ens", lacking={(1, 1)})
    code, maps = _drawn(monkeypatch, root, tmp_path / "png", "--field", "precip", "--products", "mean")
    assert code == 0
    assert [asked[4] for _, _, asked in maps] == [["2026-12-22_22-00-00"], ["2026-12-23_00-00-00"]]
    assert "2026-12-22_23:00:00, which not every member has" in " ".join(capsys.readouterr().err.split())


def test_a_map_is_drawn_once_and_the_matched_mean_of_echo_and_rain_only(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (23 Dec 2026): a snow amount with six limits drew its mean, spread, largest value and
    matched mean six times; and ten members of 12.7 to 13.5 m/s gave a "matched mean" wind of 21.8 m/s."""
    root = _three_members(tmp_path / "ens", lacking={(m, h) for m in range(3) for h in (1, 2)})
    code, maps = _drawn(monkeypatch, root, tmp_path / "png", "--field", "snow_10to1_total,refl,wspd10,precip",
                        "--neighborhood-km", "0,40")
    asked = [tuple(row[:4]) for _, _, row in maps]
    assert code == 0 and len(asked) == len(set(asked))
    snow = [row for row in asked if row[0] == "snow_10to1_total"]
    assert sorted(row[1] for row in snow) == ["max", "mean"] + ["paintball"] * 6 + ["prob"] * 12 + ["spread"]
    assert {row[0] for row in asked if row[1] == "pmm"} == {"refl", "precip"}
    code, maps = _drawn(monkeypatch, root, tmp_path / "named", "--field", "wspd10", "--products", "pmm")
    assert code == 0 and [row[1] for _, _, row in maps] == ["pmm"]
