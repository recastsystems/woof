"""The member words of the doors (woof.hex.member_spec): grammar, order, refusals, lags."""
from __future__ import annotations

import pytest

from woof.hex.init_sources import InitSourceRefusal
from woof.hex.member_spec import (MemberRef, MemberSpecRefusal, parse_member_spec, parse_one_member,
                                 published_words, with_lags)

# The start row's members block as the contract (PLAN 2.5) declares it: NOAA's m001..m005, no control.
REFS = {"id": "rrfs-ens", "aliases": ["refs", "refs-member", "rrfsens"],
        "members": {"perturbed": {"first": 1, "last": 5, "tag": "m{member:03d}"}}}
GEFS = {"id": "gefs", "aliases": ["gefs-member"],
        "members": {"control": {"number": 0, "tag": "gec00"},
                    "perturbed": {"first": 1, "last": 30, "tag": "gep{member:02d}"}}}
TABLE = {"sources": [
    {"id": "gfs", "aliases": ["gfs-0p25"]},
    {"id": "rrfs", "aliases": ["rrfs-v1"], "coverage": "limited_area"},
    {"id": "hrrr", "aliases": ["hrrr-conus", "ncep-hrrr"], "coverage": "limited_area"},
    {"id": "hafs-a", "status": "refused", "refusal": "no"},
    REFS, GEFS,
]}


def keys(refs):
    return [ref.key for ref in refs]


def test_member_tokens_all_spell_the_same_member():
    for token in ("m3", "m003", "3", "003", " M3 ", "M003"):
        assert parse_one_member(token, REFS) == 3
    assert parse_one_member(3, REFS) == 3
    assert parse_one_member(0, GEFS) == 0          # GEFS ints keep working: 0 is the control
    assert parse_one_member("gep07", GEFS) == 7    # the row's own tag
    assert parse_one_member("gec00", GEFS) == 0


def test_one_member_outside_the_row_is_refused_in_words():
    with pytest.raises(MemberSpecRefusal, match=r"^--member 'm006' is not a member of rrfs-ens "
                                                r"\(published: m001\.\.m005, no control\)$"):
        parse_one_member("m006", REFS)
    with pytest.raises(MemberSpecRefusal, match="published: m001..m005, no control"):
        parse_one_member(0, REFS)
    with pytest.raises(MemberSpecRefusal, match=r"published: gep01\.\.gep30, control gec00"):
        parse_one_member("31", GEFS)
    assert issubclass(MemberSpecRefusal, InitSourceRefusal)


def test_a_row_with_no_members_takes_the_number_as_written():
    # the door's member_rows then says the member would be ignored, in its own words
    assert parse_one_member("m2", {"id": "rrfs"}) == 2


def test_spec_keeps_order_and_expands_all_and_ranges():
    refs = parse_member_spec("m3, 1-2, rrfs, HRRR", REFS, TABLE)
    assert keys(refs) == ["m003", "m001", "m002", "rrfs", "hrrr"]
    assert refs[0] == MemberRef(row="rrfs-ens", number=3, tag="m003", lag_hours=0)
    assert refs[3] == MemberRef(row="rrfs", number=None, tag="rrfs")
    assert keys(parse_member_spec("all,rrfs,hrrr", REFS, TABLE)) == ["m001", "m002", "m003", "m004", "m005",
                                                                     "rrfs", "hrrr"]
    assert keys(parse_member_spec("m1-m3", REFS, TABLE)) == ["m001", "m002", "m003"]
    assert keys(parse_member_spec("rrfs-v1,ncep-hrrr", REFS, TABLE)) == ["rrfs", "hrrr"]   # aliases resolve


def test_all_on_a_row_with_a_control_puts_the_control_first():
    refs = parse_member_spec("all", GEFS, TABLE)
    assert len(refs) == 31 and refs[0].key == "gec00" and refs[1].key == "gep01" and refs[-1].key == "gep30"


def test_exact_refusal_sentences():
    with pytest.raises(MemberSpecRefusal) as caught:
        parse_member_spec("m1,m7", REFS, TABLE)
    assert str(caught.value) == ("--members 'm1,m7': 'm7' is not a member of rrfs-ens "
                                 "(published: m001..m005, no control)")
    with pytest.raises(MemberSpecRefusal) as caught:
        parse_member_spec("m3,all", REFS, TABLE)
    assert str(caught.value) == "--members 'm3,all' names m003 twice"
    with pytest.raises(MemberSpecRefusal) as caught:
        parse_member_spec("rrfs,rrfs-v1", REFS, TABLE)
    assert str(caught.value) == "--members 'rrfs,rrfs-v1' names rrfs twice"
    with pytest.raises(MemberSpecRefusal) as caught:
        parse_member_spec("m5-m2", REFS, TABLE)
    assert str(caught.value) == "--members 'm5-m2': range 'm5-m2' runs backwards"
    with pytest.raises(MemberSpecRefusal) as caught:
        parse_member_spec("m1,ecmwf", REFS, TABLE)
    assert str(caught.value) == ("--members 'm1,ecmwf': 'ecmwf' is neither a member of rrfs-ens nor a "
                                 "deterministic start whose map holds this region")


def test_a_range_past_the_published_members_is_refused_at_its_end():
    with pytest.raises(MemberSpecRefusal, match="'m6' is not a member of rrfs-ens"):
        parse_member_spec("m4-m6", REFS, TABLE)


def test_ensembles_refused_rows_and_the_start_row_are_not_deterministic_members():
    for word in ("gefs", "hafs-a", "refs", "rrfs-ens", ""):
        with pytest.raises(MemberSpecRefusal, match="is neither a member of rrfs-ens"):
            parse_member_spec(f"m1,{word}", REFS, TABLE)


def test_with_lags_is_lag_major_and_keys_carry_the_lag():
    refs = with_lags(parse_member_spec("m1,m2,rrfs", REFS, TABLE), [0, 6])
    assert keys(refs) == ["m001", "m002", "rrfs", "m001-l06", "m002-l06", "rrfs-l06"]
    assert refs[3].lag_hours == 6 and refs[3].number == 1
    assert MemberRef(row="hrrr", number=None, tag="hrrr", lag_hours=12).key == "hrrr-l12"
    with pytest.raises(MemberSpecRefusal):
        with_lags(refs[:1], [-6])


def test_published_words_come_from_the_members_block():
    assert published_words(REFS) == "published: m001..m005, no control"
    assert published_words(GEFS) == "published: gep01..gep30, control gec00"


def test_region_admits_only_rows_whose_map_holds_it():
    pytest.importorskip("woof.source_coverage")
    from woof.hex.init_sources import load_table

    table = load_table()
    rrfs = next(row for row in table["sources"] if row["id"] == "rrfs")
    start = {**REFS, "coverage_window": rrfs["coverage_window"]}
    inside = (41.5, -75.0, 300.0)
    assert keys(parse_member_spec("m1,rrfs", start, table, region=inside)) == ["m001", "rrfs"]
    with pytest.raises(MemberSpecRefusal, match="'rrfs' is neither a member of rrfs-ens"):
        parse_member_spec("m1,rrfs", start, table, region=(52.0, 10.0, 200.0))   # Germany: off RRFS's map


def test_an_unnumbered_tag_is_written_and_read_with_its_number():
    """THE BREAKAGE (2026-12-07): aifs-ens refusals read "published: pf..pf, control
    cf", and pf3 / pf03 were refused."""
    from woof.hex.init_sources import load_table, resolve_source
    from woof.hex.member_spec import MemberSpecRefusal, parse_one_member, published_words

    aifs = resolve_source(load_table(), "aifs-ens")
    assert published_words(aifs) == "published: pf1..pf50, control cf"
    assert parse_one_member("pf3", aifs) == parse_one_member("PF03", aifs) == parse_one_member("3", aifs) == 3
    assert parse_one_member("cf", aifs) == 0
    with pytest.raises(MemberSpecRefusal, match=r"published: pf1\.\.pf50, control cf"):
        parse_one_member("pf51", aifs)
    refs = resolve_source(load_table(), "rrfs-ens", coverage="limited_area")
    assert published_words(refs) == "published: m001..m005, no control"


# -- members generated from a deterministic row's one start ----------------------------------------------------------
HRRR = {"id": "hrrr", "aliases": ["hrrr-conus", "ncep-hrrr"], "coverage": "limited_area"}


def test_a_deterministic_row_takes_numbers_as_generated_members_when_the_door_generates():
    refs = parse_member_spec("1-3, m5, mem008", HRRR, TABLE, generated=True)
    assert keys(refs) == ["mem001", "mem002", "mem003", "mem005", "mem008"]
    assert [ref.generated for ref in refs] == [1, 2, 3, 5, 8] and {ref.number for ref in refs} == {None}
    assert {ref.row for ref in refs} == {"hrrr"}
    assert keys(with_lags(refs[:2], [0, 6])) == ["mem001", "mem002", "mem001-l06", "mem002-l06"]
    # Other deterministic starts, and the start row's own unnumbered member, still join by name.
    assert keys(parse_member_spec("hrrr,1-2,rrfs", HRRR, TABLE, generated=True)) == ["hrrr", "mem001", "mem002", "rrfs"]


def test_generated_members_need_a_number_and_a_door_that_generates():
    with pytest.raises(MemberSpecRefusal, match="names no number of members; give how many to generate from it"):
        parse_member_spec("all", HRRR, TABLE, generated=True)
    with pytest.raises(MemberSpecRefusal, match="runs backwards"):
        parse_member_spec("8-1", HRRR, TABLE, generated=True)
    with pytest.raises(MemberSpecRefusal, match="names mem002 twice"):
        parse_member_spec("1-2,2", HRRR, TABLE, generated=True)
    with pytest.raises(MemberSpecRefusal, match="it declares no members"):
        parse_member_spec("1-3", HRRR, TABLE)
    # A row with members of its own reads numbers as those members either way.
    assert keys(parse_member_spec("1-2", REFS, TABLE, generated=True)) == ["m001", "m002"]


def test_an_ensemble_that_tags_every_perturbed_member_alike_keeps_its_numbers():
    """THE BREAKAGE THIS PREVENTS (0.7.15): AIFS ENS names all fifty perturbed members "pf", so ``--members 0-3`` was
    refused with "names pf twice" and no region or zoom globe could run that ensemble."""
    from woof.hex.init_sources import load_table
    table = load_table()
    row = next(row for row in table["sources"] if ((row.get("members") or {}).get("perturbed") or {}).get("tag") == "pf")
    refs = parse_member_spec("0-3", row, table)
    assert [ref.number for ref in refs] == [0, 1, 2, 3]
    assert len({ref.key for ref in refs}) == 4 and refs[0].tag == "cf"
    assert [ref.number for ref in parse_member_spec(",".join(ref.tag for ref in refs), row, table)] == [0, 1, 2, 3]
