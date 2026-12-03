# SPDX-License-Identifier: Apache-2.0
"""The TEMPO twin of tempo_profile "gfs_v17" (woof.ad.tempo_gfs) is pinned to the forward it was derived from.

Breakage these prevent: an edit of the engine's TEMPO v3.2.5 column (kernels/tempo325, glibc_flt64.cuh) that the
twin has not been regenerated and re-proven for would give a tangent-linear and adjoint of a different forward.
CPU only (no card): the generator reads the headers and writes the active copy.
"""
import hashlib
import json
from pathlib import Path

from woof.ad.tempo_gfs import generate as g


def test_forward_sources_match_the_pins():
    g.check_pins()


def test_pins_cover_every_forward_file():
    pins = json.loads((g.HERE / "PINS.json").read_text())
    assert set(pins["forward"]) == set(g.FORWARD_FILES)


def test_house_tape_is_the_hex_copy_byte_for_byte():
    pins = json.loads((g.HERE / "PINS.json").read_text())
    assert hashlib.sha256((g.HERE / "adreal.cuh").read_bytes()).hexdigest() == pins["adreal_hex_sha256"]


def test_generator_output_is_pinned():
    src, man = g.generate()
    pins = json.loads((g.HERE / "PINS.json").read_text())
    assert man["output_sha256"] == pins["output_sha256"], (
        "the generated twin source changed: re-run tools/ad_tempo_gfs/prove.py, then re-pin")
    assert man["regularized"] is False and man["held_precip"] is False
    assert "namespace adt {" in src and man["type_rewrites"] > 500
    assert "AdHoldScope _ad_hold;" not in src


def test_regularized_generator_output_is_pinned():
    src_r, man_r = g.generate(regularized=True)
    src_h, man_h = g.generate(held_precip=True)
    pins = json.loads((g.HERE / "PINS.json").read_text())
    assert src_r == src_h
    assert man_r["output_sha256"] == pins["output_regularized_sha256"], (
        "the generated regularized twin source changed: re-run proofs, then re-pin")
    assert man_r["regularized"] is True and man_r["held_precip"] is True
    assert set(man_r["held_functions_applied"]) == set(g.HELD_PRECIP_FUNCTIONS)
    assert "AdHoldScope _ad_hold;" in src_r


def test_a_changed_forward_is_refused(tmp_path):
    d = tmp_path / "tempo325"
    d.mkdir()
    src = g.kernel_dir()
    for name in g.FORWARD_FILES:
        p = d / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((src / name).read_bytes())
    p = d / "tempo_column.cuh"
    p.write_text(p.read_text() + "\n// edited\n")
    try:
        g.check_pins(d)
    except RuntimeError as e:
        assert "tempo_column.cuh" in str(e)
    else:
        raise AssertionError("an edited forward header was not refused")


def test_forecast_does_not_import_the_twin():
    root = Path(g.__file__).resolve().parents[2]
    for p in (root / "woof" / "core").glob("*.py"):
        assert "tempo_gfs" not in p.read_text(errors="ignore"), p
