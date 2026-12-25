"""``woof fetch-geog --help`` states the sizes the fetch itself stages.

3.0.13's help said, for ``--datasets wrf``, "skip the rest of the default
set, about 5.4 GiB unpacked": the part left out, which read as the size of
the selection.  ``woof fetch-geog --datasets wrf`` staged 27.7 GB in 211 s
on a home node (paper-bench pre-flight, 8 Dec 2026).  The help now states
each selection's own size through :func:`size_phrase` over the selection
:func:`parse_datasets` gives the fetch, so the two cannot drift; the user
pages that quote the same figures are held to the same table here.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pytest

from woof import geog_assets
from woof.geog_assets import (
    GEOG_CONSUMER_WRF, MANDATORY_BUNDLE_BYTES, archive_for, parse_children, parse_datasets,
    part_sizes, size_phrase,
)

REPO = Path(__file__).resolve().parents[1]

#: Measured 8 Dec 2026 on a home node, no credentials: archive bytes are
#: the mirror's x-linked-size (Hugging Face) or NCAR's Content-Length from
#: a HEAD request; unpacked bytes are the sum of member sizes from
#: streaming each mirror archive through ``tar -tv`` (nothing written).
MEASURED_ARCHIVE_BYTES = {
    "topo_gmted2010_30s": 182721518,
    "modis_landuse_20class_30s_with_lakes": 32532921,
    "greenfrac_fpar_modis": 990624380,
    "lai_modis_10m": 2604794,
    "albedo_modis": 77919797,
    "maxsnowalb_modis": 4446019,
    "soilgrids": 864090244,
    "modis_landuse_20class_30s": 32334661,
    "landuse_30s": 20988479,
    "orogwd3_10m": 14957055,
    "orogwd_10m": 3332672,
    "varsso_10m": 783440,
    "lake_depth": 2425674,
}
MEASURED_EXTRACTED_BYTES = {
    "topo_gmted2010_30s": 1884949355,
    "modis_landuse_20class_30s_with_lakes": 933120358,
    "lai_modis_10m": 30863207,
    "albedo_modis": 628316651,
    "maxsnowalb_modis": 52359972,
}
MEASURED_BUNDLE_BYTES = 2772782816

#: ``woof fetch-geog --datasets wrf --root R`` on a development machine from the mirror,
#: then ``du -sm R``: 27.7 GB.  Disk use counts whole blocks over some
#: thousands of tiles, so the table's byte sum is held to it within 5 %.
MEASURED_WRF_STAGED_BYTES = 27.7e9
WRF_STAGED_TOLERANCE = 0.05


def _fetch_geog_parser() -> tuple[argparse.ArgumentParser, str]:
    top = argparse.ArgumentParser(prog="woof")
    subparsers = top.add_subparsers(dest="command")
    parser = geog_assets.register_cli(subparsers)
    summary = next(action.help for action in subparsers._choices_actions
                   if action.dest == "fetch-geog")
    return parser, summary


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def test_help_states_the_wrf_selection_size_the_fetch_stages():
    parser, _ = _fetch_geog_parser()
    datasets_help = next(a.help for a in parser._actions
                         if "--datasets" in a.option_strings)
    wrf = parse_datasets(GEOG_CONSUMER_WRF)
    # What `--datasets wrf` stages: of soilgrids, the two folders the WRF door reads.
    staged = size_phrase(wrf, consumers=(GEOG_CONSUMER_WRF,))
    assert f"only those {len(wrf)} ({staged})" in datasets_help
    defaults = parse_datasets("default")
    left_out = tuple(n for n in defaults if n not in wrf)
    assert size_phrase(left_out) in datasets_help
    # The phrase's numbers are the table's sums over the same rows and folders.
    compressed, unpacked = (float(x) for x in re.findall(r"~([\d.]+) GB", staged))
    children = parse_children(GEOG_CONSUMER_WRF)
    assert compressed == round(sum(part_sizes(n, children.get(n))[0] for n in wrf) / 1e9, 1)
    assert unpacked == round(sum(part_sizes(n, children.get(n))[1] for n in wrf) / 1e9)


def test_help_summary_states_the_default_size_from_the_table():
    _, summary = _fetch_geog_parser()
    defaults = parse_datasets("default")
    assert f"the {len(defaults)} default" in summary
    assert size_phrase(defaults) in summary


def test_help_carries_no_binary_unit_beside_the_decimal_ones():
    parser, summary = _fetch_geog_parser()
    text = summary + " " + " ".join(a.help or "" for a in parser._actions)
    assert "GiB" not in text
    assert f"({MANDATORY_BUNDLE_BYTES / 1e9:.1f} GB)" in text


@pytest.mark.parametrize("dataset", sorted(MEASURED_ARCHIVE_BYTES))
def test_table_archive_bytes_equal_the_measured_download(dataset):
    assert archive_for(dataset).archive_bytes == MEASURED_ARCHIVE_BYTES[dataset]


@pytest.mark.parametrize("dataset", sorted(MEASURED_EXTRACTED_BYTES))
def test_table_unpacked_bytes_equal_the_measured_members(dataset):
    assert archive_for(dataset).extracted_bytes == MEASURED_EXTRACTED_BYTES[dataset]


def test_bundle_bytes_equal_the_measured_download():
    assert MANDATORY_BUNDLE_BYTES == MEASURED_BUNDLE_BYTES


def test_wrf_table_total_is_the_staged_tree_within_tolerance():
    total = sum(archive_for(n).extracted_bytes
                for n in parse_datasets(GEOG_CONSUMER_WRF))
    assert abs(total - MEASURED_WRF_STAGED_BYTES) <= \
        WRF_STAGED_TOLERANCE * MEASURED_WRF_STAGED_BYTES, total


def _figures(datasets, **consumers) -> tuple[str, str]:
    compressed, unpacked = re.findall(r"~([\d.]+) GB", size_phrase(datasets, **consumers))
    return compressed, unpacked


def _doc_phrases():
    d_c, d_u = _figures(parse_datasets("default"))
    w_c, w_u = _figures(parse_datasets(GEOG_CONSUMER_WRF), consumers=(GEOG_CONSUMER_WRF,))
    wrf = parse_datasets(GEOG_CONSUMER_WRF)
    left = tuple(n for n in parse_datasets("default") if n not in wrf)
    _, l_u = _figures(left)
    return [
        ("docs/public/FIRST-LIGHT.md",
         f"(~{d_c} GB one-time download, ~{d_u} GB unpacked;", 1),
        ("docs/public/FIRST-LIGHT.md",
         f"the whole world: ~{d_c} GB down, ~{d_u} GB unpacked", 2),
        ("docs/public/WITHOUT-A-GPU.md",
         f"woof fetch-geog # ~{d_c} GB down, ~{d_u} GB unpacked", 1),
        ("docs/public/DOWNSCALE.md",
         f"`woof fetch-geog` stages the fourteen default datasets "
         f"(~{d_u} GB unpacked)", 1),
        ("docs/public/DATA.md",
         f"~{d_c} GB download, ~{d_u} GB unpacked for the default set", 1),
        ("docs/public/DATA.md",
         f"(~{w_c} GB download, ~{w_u} GB unpacked) and leaves out the other "
         f"six default datasets (~{l_u} GB unpacked)", 1),
        ("docs/public/DATA.md",
         f"~{d_c} GB download, ~{d_u} GB unpacked; `--datasets wrf` stages "
         f"~{w_c} GB download, ~{w_u} GB unpacked and leaves out the other "
         f"six default datasets (~{l_u} GB unpacked)", 1),
        ("docs/public/SETUP.md",
         f"about {d_c} GB to download and {d_u} GB unpacked", 1),
        # (Recast WOOF) WOOF's README quotes the wrf datasets' sizes once, in its own sentence
        ("README.md", f"about {w_c} GB, about {w_u} GB unpacked", 1),
    ]


def test_fourteen_and_six_are_the_table_counts():
    wrf = parse_datasets(GEOG_CONSUMER_WRF)
    defaults = parse_datasets("default")
    assert len(defaults) == 14
    assert len(defaults) - len(wrf) == 6


@pytest.mark.parametrize("path, phrase, count", _doc_phrases())
def test_user_pages_quote_the_table_sizes(path, phrase, count):
    text = _flat((REPO / path).read_text(encoding="utf-8"))
    assert text.count(_flat(phrase)) == count, (path, phrase)


def test_list_total_carries_the_help_figures_in_gb(tmp_path, capsys):
    """``--list`` sums the same rows in GiB and states the GB figure beside it."""
    from woof.cli import main
    wrf = parse_datasets(GEOG_CONSUMER_WRF)
    assert main(["fetch-geog", "--datasets", GEOG_CONSUMER_WRF, "--list",
                 "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    children = parse_children(GEOG_CONSUMER_WRF)
    archive = sum(part_sizes(n, children.get(n))[0] for n in wrf)
    extracted = sum(part_sizes(n, children.get(n))[1] for n in wrf)
    assert (f"total {archive / 1024 ** 3:.2f} GiB download ({archive / 1e9:.2f} GB), "
            f"~{extracted / 1024 ** 3:.1f} GiB unpacked ({extracted / 1e9:.1f} GB)") in out
