"""The live-tape kernels pair with the turbo overlay's satmedmf.cu and with the 3.0.8 candidate's earlier one: the
generated units do not read the forward unit, so only that file has a second admitted digest. Fails before the fix:
an engine with the earlier forward unit was refused."""
import hashlib
import json


def _engine(tmp_path, forward_text, column_text=None):
    from woof.hex.ad.livetape import generate as g, kernels as k
    man = k.manifest()
    kdir = tmp_path / "kernels"
    kdir.mkdir()
    real = g.engine_kernel_dir() if False else None
    for name in man["engine_sources_sha256"]:
        (kdir / name).write_text("x", encoding="utf-8")
    (kdir / g.FORWARD_UNIT).write_text(forward_text, encoding="utf-8")
    if column_text is not None:
        (kdir / g.COLUMN_SOURCE).write_text(column_text, encoding="utf-8")
    return kdir


def test_only_the_forward_unit_has_a_second_admitted_digest(tmp_path, monkeypatch):
    from woof.hex.ad.livetape import generate as g, kernels as k
    other = "the earlier forward unit\n"
    digest = hashlib.sha256(other.encode()).hexdigest()
    monkeypatch.setitem(g.FORWARD_UNIT_ALSO, digest, "test")
    kdir = _engine(tmp_path, other)
    monkeypatch.setattr(g, "engine_kernel_dir", lambda: kdir)
    bad = k.engine_mismatch()
    assert g.FORWARD_UNIT not in bad            # admitted by its second digest
    assert g.COLUMN_SOURCE in bad               # every other source still must match MANIFEST.json
    (kdir / g.FORWARD_UNIT).write_text("an unknown forward unit\n", encoding="utf-8")
    assert g.FORWARD_UNIT in k.engine_mismatch()


def test_no_generated_unit_reads_the_forward_unit():
    from woof.hex.ad.livetape import kernels as k, generate as g
    for unit in k.manifest()["units"].values():
        assert g.FORWARD_UNIT not in unit["engine_sources"]
    assert set(g.FORWARD_UNIT_ALSO) and all(len(d) == 64 for d in g.FORWARD_UNIT_ALSO)
    assert k.manifest()["engine_sources_sha256"][g.FORWARD_UNIT] not in g.FORWARD_UNIT_ALSO
