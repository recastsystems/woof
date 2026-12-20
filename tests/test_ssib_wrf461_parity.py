"""SSiB (sf_surface_physics=8) against the WRF v4.6.1 column oracle.

The fixture is the gfortran build of the byte-unmodified
phys/module_sf_ssib.F driven through WRF's own CASE (SSIBSCHEME) driver arm
(tools/ssib_wrf461_oracle).  Strict arithmetic (GPUWM_WRF_EXACT=1) must
reproduce every carried state word at every step of every column bit for
bit; the default arm is graded against stated, measured tolerances.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from woof.core import ssib
from woof.core.fp32_ulp import monotone_fp32_key

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "data" / "oracles" / "ssib" / "ssib-wrf461-columns.npz"
KERNEL = ROOT / "woof" / "core" / "kernels" / "ssib.cu"


def _fixture():
    z = np.load(FIXTURE)
    meta = json.loads(bytes(z["meta"]).decode())
    return bytes(z["columns"]), bytes(z["out_ref"]), meta


def _enum(text: str, first: str) -> list[str]:
    body = re.search(r"enum\s*\{\s*(" + first + r".*?)\};", text, re.S).group(1)
    names = []
    for tok in body.replace("\n", " ").split(","):
        tok = tok.split("//")[0].strip()
        if not tok:
            continue
        names.append(tok.split("=")[0].strip())
    return names


def test_kernel_enums_are_the_python_layout():
    text = KERNEL.read_text(encoding="utf-8")
    c = _enum(text, "C_XLAND")
    f = _enum(text, "F_RAINNCV")
    s = _enum(text, "S_SMOIS1")
    assert c[:-1] == ["C_" + n.upper() for n in ssib.STATIC]
    assert c[-1] == "NC_SSIB"
    assert f[:-1] == ["F_" + n.upper() for n in ssib.FORCING]
    assert f[-1] == "NF_SSIB"
    head = [n for n in ssib.STATE if not n[:-1] in ssib.SNOW_LAYER_VARS]
    assert s[:len(head)] == ["S_" + n.upper() for n in head]
    assert s[len(head)] == "S_LAYER1"
    assert len(ssib.STATE) == len(head) + 48


def test_kernel_table_offsets_follow_the_table_file():
    text = KERNEL.read_text(encoding="utf-8")
    offsets = {m.group(1): int(m.group(2)) for m in
               re.finditer(r"#define T_(\w+)\s+(\d+)", text)}
    doc = json.loads(ssib.TABLE_PATH.read_text())
    at = 0
    for name in doc["layout"]:
        key = {"td_depth": "TDDEPTH"}.get(name, name.upper())
        assert offsets[key] == at, name
        at += len(doc["tables"][name]["f32_hex"])
    assert at == ssib.NTAB == int(re.search(r"#define NTAB_SSIB\s+(\d+)", text).group(1))


def test_table_file_is_pinned():
    digest = hashlib.sha256(ssib.TABLE_PATH.read_bytes()).hexdigest()
    assert digest == ssib.SSIB_TABLE_SHA256
    assert ssib.load_tables().size == ssib.NTAB


def test_one_bit_in_one_table_value_is_refused(tmp_path):
    doc = json.loads(ssib.TABLE_PATH.read_text())
    word = int(doc["tables"]["poros0"]["f32_hex"][6], 16) ^ 1
    doc["tables"]["poros0"]["f32_hex"][6] = f"{word:08x}"
    planted = tmp_path / "ssib_veg_tables.json"
    planted.write_text(json.dumps(doc, indent=1) + "\n")
    with pytest.raises(ValueError, match="pinned"):
        ssib.load_tables(planted)


def test_fixture_is_the_one_the_oracle_wrote():
    cols, ref, meta = _fixture()
    assert hashlib.sha256(cols).hexdigest() == meta["columns_sha256"]
    assert hashlib.sha256(ref).hexdigest() == meta["out_ref_sha256"]
    assert meta["ncol"] >= 64


def _ulps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance in float32 units in the last place; +0 and -0 are equal."""
    return np.abs(monotone_fp32_key(a) - monotone_fp32_key(b))


def _replay(tmp_path, *, fixes, tables=None):
    cols, ref, meta = _fixture()
    path = tmp_path / "columns.bin"
    path.write_bytes(cols)
    out, errors = ssib.replay_columns(path, fixes=fixes, tables=tables)
    oracle = np.frombuffer(ref, np.float32).reshape(out.shape)
    return out, oracle, errors, meta


@pytest.mark.gpu
def test_strict_arm_is_zero_ulp_on_every_field_step_and_column(tmp_path):
    from woof import wrf_exact
    if not wrf_exact.ENABLED:
        pytest.skip("the 0 ULP proof runs under GPUWM_WRF_EXACT=1")
    out, oracle, errors, meta = _replay(tmp_path, fixes=0)
    assert errors & ~ssib.ERR_ICASE_UNSET == 0
    d = _ulps(out, oracle)
    bad = np.argwhere(out.view(np.uint32) != oracle.view(np.uint32))
    if bad.size:
        s, c, k = bad[0]
        raise AssertionError(
            f"{len(bad)} words differ; first at step {s + 1}, column "
            f"{meta['names'][c]}, field {ssib.STATE[k]}: gpu {out[s, c, k]!r} "
            f"oracle {oracle[s, c, k]!r}")


@pytest.mark.gpu
def test_planted_table_bit_is_caught_by_the_oracle(tmp_path):
    from woof import wrf_exact
    if not wrf_exact.ENABLED:
        pytest.skip("graded under GPUWM_WRF_EXACT=1")
    tab = ssib.load_tables().copy()
    doc = json.loads(ssib.TABLE_PATH.read_text())
    at = 0
    for name in doc["layout"]:
        if name == "poros0":
            break
        at += len(doc["tables"][name]["f32_hex"])
    # One bit of the porosity of SSiB type 7 (ground cover), which every
    # veg7 column reads every step.
    tab.view(np.uint32)[at + 6] ^= 1
    out, oracle, _, _ = _replay(tmp_path, fixes=0, tables=tab)
    assert (_ulps(out, oracle) > 0).any()


#: The default arithmetic's measured distance from WRF, one block per card architecture: NVRTC contracts and divides
#: differently for each, so the words differ between compute 12.0 and 8.9 though strict is WRF's on both.  The file says
#: what each block was recorded with and why it moved; ``python -m tools.ssib_wrf461_oracle.compare --record-default``
#: writes the block of the card it runs on.
DEFAULT_RECEIPT = json.loads(FIXTURE.with_name("default-field-receipt.json").read_text())


def _default_bounds(card: str) -> dict[str, float]:
    """Largest |gpu - WRF| allowed per field: the card's recorded one plus 1 percent, so a field recorded equal must be
    equal.  A card architecture with no block is held to the largest over the recorded ones."""
    blocks = DEFAULT_RECEIPT["cards"]
    used = [blocks[card]] if card in blocks else list(blocks.values())
    return {name: 1.01 * max(block["fields"][name]["max_abs"] for block in used) for name in ssib.STATE}


def test_default_receipt_names_its_cards_compilers_and_reasons():
    assert set(DEFAULT_RECEIPT["cards"]) == {"12.0", "8.9"}
    for card, block in DEFAULT_RECEIPT["cards"].items():
        assert set(block["fields"]) == set(ssib.STATE)
        assert block["different_bits"] == sum(row["different_bits"] for row in block["fields"].values())
        assert block["recorded_with"]["compute_capability"] == card and block["recorded_with"]["nvrtc"]
    assert all(entry["commit"] and entry["why"] for entry in DEFAULT_RECEIPT["history"])


@pytest.mark.gpu
def test_default_arm_within_measured_tolerance(tmp_path):
    from woof import wrf_exact
    if wrf_exact.ENABLED:
        pytest.skip("the default arm is graded without GPUWM_WRF_EXACT")
    # The canopy-level repair moves whole columns by design; its own tests
    # below hold it, and this one grades the arithmetic on every column.
    out, oracle, errors, meta = _replay(
        tmp_path, fixes=ssib.FIXES_ALL & ~ssib.FIX_CANOPY_LEVEL)
    assert np.isfinite(out).all()
    assert np.isfinite(oracle).all()
    assert errors & ~ssib.ERR_ICASE_UNSET == 0
    from tools.ssib_wrf461_oracle.compare import card
    bounds = _default_bounds(card()["compute_capability"])
    for k, name in enumerate(ssib.STATE):
        err = float(np.max(np.abs(out[..., k].astype(np.float64)
                                  - oracle[..., k].astype(np.float64))))
        assert err <= bounds[name], (name, err)

@pytest.mark.gpu
def test_table_mutation_cannot_poison_a_later_default_launch():
    tab = ssib.load_tables()
    planted = tab.copy()
    planted.view(np.uint32)[0] ^= 1
    ssib.kernel(tab)
    ssib.kernel(planted)
    ssib.kernel(tab)
    mod = ssib._module_with_tables(tab.tobytes())
    actual = ssib._table_view(mod).get()
    np.testing.assert_array_equal(actual.view(np.uint32), tab.view(np.uint32))



@pytest.mark.gpu
def test_seaice_unit_repair_matches_explicitly_corrected_fortran(tmp_path):
    from woof import wrf_exact
    if not wrf_exact.ENABLED:
        pytest.skip('the operation-order proof runs under strict arithmetic')
    cols, ref, meta = _fixture()
    path = tmp_path / 'columns.bin'
    path.write_bytes(cols)
    actual, errors = ssib.replay_columns(path, fixes=ssib.FIX_SEAICE_SNOW_UNITS)
    with np.load(FIXTURE) as z:
        ref = bytes(z['out_default_units'])
    assert hashlib.sha256(ref).hexdigest() == meta['out_default_units_sha256']
    expected = np.frombuffer(ref,np.float32).reshape(actual.shape)
    assert errors == 0
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.gpu
def test_default_arm_reproduces_the_retained_field_receipt(tmp_path):
    from woof import wrf_exact
    if wrf_exact.ENABLED:
        pytest.skip("the retained default receipt uses ordinary arithmetic")
    from tools.ssib_wrf461_oracle.compare import card, grade
    here = card()
    expected = DEFAULT_RECEIPT["cards"].get(here["compute_capability"])
    if expected is None:
        pytest.skip(f"no default receipt for compute {here['compute_capability']}; the tolerance test grades this card")
    if here["nvrtc"] < [13, 1]:
        pytest.skip("the receipt holds for NVRTC 13.1 and later: on compute 12.0, 12.9 and 13.0 count 621,261 differing "
                    "words against its 621,262; the tolerance test grades this compiler")
    out, oracle, errors, meta = _replay(
        tmp_path, fixes=ssib.FIXES_ALL & ~ssib.FIX_CANOPY_LEVEL)
    assert errors == 0
    actual = grade(out, oracle)
    assert sum(row["different_bits"] for row in actual.values()) == expected["different_bits"]
    for name, row in expected["fields"].items():
        assert {key: actual[name][key] for key in row} == row, name


def _canopy_top_and_level(cols, ref):
    """Each oracle column's canopy top Z2 and lowest level, metres."""
    ncol, nstep, nz = (int(v) for v in np.frombuffer(cols[:12], "<i4"))
    nc, ns, nf = len(ssib.STATIC), len(ssib.STATE), len(ssib.FORCING) + nz
    words = np.frombuffer(cols, "<f4", offset=12)
    forcing = words[ncol * (nc + ns):].reshape(nstep, ncol, nf)
    level = np.float32(0.5) * forcing[0, :, ssib.FORCING.index("dz8w1")]
    veg = np.frombuffer(ref, np.float32).reshape(nstep, ncol, ns)[
        0, :, ssib.STATE.index("ssib_veg")].astype(int)
    tables = json.loads(ssib.TABLE_PATH.read_text())["tables"]
    z2 = np.array([int(h, 16) for h in tables["z20"]["f32_hex"]],
                  "<u4").view("<f4").reshape(12, 13)
    assert (z2 == z2[0]).all()      # the canopy top does not vary by month
    top = np.where(veg > 0, z2[0][np.maximum(veg, 1) - 1], np.float32(0.0))
    return top.astype(np.float32), level.astype(np.float32)


def test_native_wrf_friction_velocity_is_negative_below_the_canopy_top():
    """What the canopy-level repair answers, read from WRF's own output."""
    cols, ref, meta = _fixture()
    top, level = _canopy_top_and_level(cols, ref)
    ust = np.frombuffer(ref, np.float32).reshape(
        -1, meta["ncol"], len(ssib.STATE))[..., ssib.STATE.index("ust")]
    below = level <= top
    assert 0 < below.sum() < meta["ncol"]
    assert (ust[:, below] < 0.0).all()
    assert (ust[:, ~below] >= 0.0).all()
    assert ssib.FIXES_ALL & ssib.FIX_CANOPY_LEVEL


@pytest.mark.gpu
def test_a_level_below_the_canopy_top_is_measured_from_it(tmp_path):
    """The repaired column IS WRF's column with its level at Z2 + level.

    Before the repair the default arm returned WRF's negative friction
    velocity here, and a 2.5 km forecast over the southeastern US (lowest
    level near 9 m, 60,150 forest cells) stopped with "YSU returned
    non-finite du tendency ... ust (60150 <= 0)".
    Every other column keeps every word.
    """
    cols, ref, meta = _fixture()
    top, level = _canopy_top_and_level(cols, ref)
    below = level <= top
    units = ssib.FIXES_ALL & ~ssib.FIX_CANOPY_LEVEL
    path = tmp_path / "columns.bin"
    path.write_bytes(cols)
    repaired, errors = ssib.replay_columns(path, fixes=ssib.FIXES_ALL)
    assert errors & ~ssib.ERR_ICASE_UNSET == 0
    as_wrf, _ = ssib.replay_columns(path, fixes=units)

    ncol, nstep, nz = (int(v) for v in np.frombuffer(cols[:12], "<i4"))
    nc, ns, nf = len(ssib.STATIC), len(ssib.STATE), len(ssib.FORCING) + nz
    words = np.frombuffer(cols, "<f4", offset=12).copy()
    forcing = words[ncol * (nc + ns):].reshape(nstep, ncol, nf)
    forcing[:, below, ssib.FORCING.index("dz8w1")] = (
        np.float32(2.0) * (top + level))[below]
    raised_path = tmp_path / "raised.bin"
    raised_path.write_bytes(cols[:12] + words.tobytes())
    raised, _ = ssib.replay_columns(raised_path, fixes=units)

    np.testing.assert_array_equal(repaired.view(np.uint32), raised.view(np.uint32))
    np.testing.assert_array_equal(repaired[:, ~below].view(np.uint32),
                                  as_wrf[:, ~below].view(np.uint32))
    ust = ssib.STATE.index("ust")
    assert (as_wrf[:, below, ust] < 0.0).all()
    assert np.isfinite(repaired[:, below]).all()
    assert (repaired[:, below, ust] > 0.0).all()
    assert (repaired[:, below, ust] < 3.0).all()


def test_only_strict_compilation_disables_contraction():
    from woof.core.kernels import module_options
    from woof import wrf_exact
    # Both modes keep IEEE division with no FTZ (A146, the port IEEE-division
    # route, 2fe8903a99); only strict disables contraction.
    expected = (("-std=c++17", "--fmad=false", "--ftz=false") if wrf_exact.ENABLED
                else ("-std=c++17", "--ftz=false"))
    assert module_options("ssib") == expected


@pytest.mark.gpu
def test_table_views_accept_both_cuda_module_interfaces():
    import cupy as cp
    tab = ssib.load_tables()
    module = ssib._module_with_tables(tab.tobytes())
    # The loader compiles SSiB on the direct no-FTZ route (A146 IEEE
    # division, 2fe8903a99): a driver Module behind the loader's wrapper.
    native = getattr(module, "_module", module)
    assert isinstance(native, cp.cuda.function.Module)
    # The other interface, a CuPy RawModule, holding the same symbol.
    raw = cp.RawModule(code=f"__constant__ float ssib_tab[{ssib.NTAB}];")
    ssib._table_view(raw).set(tab)
    for owner in (module, native, raw):
        view = ssib._table_view(owner).get()
        np.testing.assert_array_equal(view.view(np.uint32), tab.view(np.uint32))
