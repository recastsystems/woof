"""A product an init reuses (or finds staged) records the addresses its plan names (0.7.4)."""

from pathlib import Path

from woof.hex import init_sources


def _plan(name):
    return init_sources.ProductPlan(role="primary", transport="https", filename=name,
                                    url="https://example.invalid/gfs.t00z.pgrb2.0p25.f000",
                                    index_url="https://example.invalid/gfs.t00z.pgrb2.0p25.f000.idx")


def test_a_reused_product_keeps_the_index_its_plan_names(tmp_path):
    name = "gfs.t00z.pgrb2.0p25.f000"
    (tmp_path / name).write_bytes(b"GRIB already here")
    entry, = init_sources.acquire([_plan(name)], tmp_path, cycle=None)
    assert entry["reused"] is True
    assert entry["url"] == "https://example.invalid/gfs.t00z.pgrb2.0p25.f000"
    assert entry["index_url"] == "https://example.invalid/gfs.t00z.pgrb2.0p25.f000.idx"


def test_a_staged_product_keeps_the_index_its_plan_names(tmp_path):
    name = "gfs.t00z.pgrb2.0p25.f000"
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / name).write_bytes(b"GRIB staged")
    entry, = init_sources.acquire([_plan(name)], tmp_path / "dest", cycle=None, staged=[staged])
    assert entry["staged_from"] == str((staged / name).resolve())
    assert entry["index_url"] == "https://example.invalid/gfs.t00z.pgrb2.0p25.f000.idx"
