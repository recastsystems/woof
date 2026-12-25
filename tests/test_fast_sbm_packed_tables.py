"""Packaged forecast tables reproduce the pinned Fortran initialiser."""
from pathlib import Path
import hashlib,json
import numpy as np
import pytest
from tools.fast_sbm_host import host as H, replay as RP

ROOT=H.REPO_ROOT
DATA=ROOT/"woof/data/fast_sbm"

@pytest.mark.skipif(not H.GLIBC_LIBM,reason=H.NOT_GLIBC_REASON)
@pytest.mark.parametrize("precision,build",(("float32","o32"),("float64","o64")))
def test_packed_tables_match_fortran(precision,build):
    h=RP.host_for(build,H.flags_corrected())
    with np.load(DATA/f"tables-{precision}.npz") as data:
        for name,a in zip(H.TABLE_ORDER,h._tables):
            assert np.array_equal(data[name],a),name
        for name,a in h.derived().items():
            assert np.array_equal(data[name],a),name


#: Sources edited after the tables were packed, with their present digest.  The manifest is itself a published table file
#: (woof/data/physics_tables.v1.json), so it keeps the digest it was packed with.  Packed again from these sources
#: (22 Dec 2026), all 43 arrays of both precisions come out byte for byte: only a forecast's collisions changed.
SINCE = {"woof/core/kernels/fast_sbm_coll.cuh": "25bd6fb8721722cab1b2b08a6706e8725e80ab3b14c86a4095e0466a43b2526a"}


def test_packed_provenance_matches_source():
    manifest=json.loads((DATA/"packed-manifest.json").read_text())
    for name,sha in manifest["source_files"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==SINCE.get(name,sha),name
    for name,sha in manifest["outputs"].items():
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==sha,name
