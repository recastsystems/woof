# SPDX-License-Identifier: Apache-2.0
"""--inner-physics simplified (EXPERIMENTAL, off by default) without a card: that it is off unless asked, refused by
name where it does not apply, says what it is and is not, and that its sources carry no third-party or private text.
The GPU checks (every reverse kernel against finite differences, every forward against NumPy) are
test_ad_compiled_simplified_physics_gpu.py."""
from __future__ import annotations

import hashlib

import argparse
import re
from pathlib import Path

import pytest

import woof.hex
from woof.hex import ad_doors as d
from woof.hex.ad.compiled import simplified_door as SD
from woof.hex.ad.compiled import simplified_physics as SP

PKG = Path(woof.hex.__file__).resolve().parent / "ad" / "compiled"
FILES = ("simplified_physics.py", "simplified_model.py", "simplified_door.py")


def _parse(door, *argv):
    parser = argparse.ArgumentParser(prog="woof hex")
    d.add_ad_parsers(parser.add_subparsers(dest="command"))
    return parser.parse_args([door, *argv])


def _refused(door, *argv) -> str:
    with pytest.raises(d.AdDoorError) as error:
        d.compiled_route(_parse(door, "--out", "o", *argv), door)
    return str(error.value)


def test_off_by_default_and_the_default_route_is_unchanged():
    for door in ("adjoint-test", "sensitivity"):
        args = _parse(door, "--out", "o")
        assert args.inner_physics is None and args.inner_physics_keep is None
        assert d.compiled_route(args, door) is False


def test_refused_by_name_off_the_regional_moist_model(tmp_path):
    grid, init = tmp_path / "g.nc", tmp_path / "i.nc"
    grid.write_bytes(b"")
    init.write_bytes(b"")
    want = "run only with --reverse compiled --compiled-model regional-moist"
    for door in ("adjoint-test", "sensitivity"):
        assert want in _refused(door, "--inner-physics", "simplified")
        assert want in _refused(door, "--inner-physics-keep", "land")
        assert want in _refused(door, "--reverse", "compiled", "--dycore-only", "--grid", str(grid), "--init",
                                str(init), "--inner-physics", "simplified")


def test_its_own_words_refused_by_name_on_the_regional_moist_model():
    base = ("--reverse", "compiled", "--compiled-model", "regional-moist")
    assert "--inner-physics-keep is a word of --inner-physics simplified" in _refused(
        "adjoint-test", *base, "--inner-physics-keep", "land")
    said = _refused("adjoint-test", *base, "--inner-physics", "simplified", "--inner-physics-keep", "land,ocean")
    assert "the pieces are radiation, boundary-layer, land" in said
    for metric in SD.SURFACE_METRICS:
        assert f"--metric {metric} is a surface diagnostic of --inner-physics simplified" in _refused(
            "adjoint-test", *base, "--metric", metric)


def test_land_without_radiation_is_refused_by_name():
    """THE BREAKAGE THIS CATCHES: land without radiation offered again (no sun, a fixed long-wave: on the 3 km case its
    15-minute gradient read rho_theta 0.035 and qv 0.0002 against finite differences)."""
    for text in ("land", "boundary-layer,land", "land,boundary-layer"):
        with pytest.raises(ValueError, match="land without radiation is refused"):
            SP.keep_of(text)
    for text in ("radiation", "boundary-layer", "radiation,land", "radiation,boundary-layer",
                 "radiation,boundary-layer,land"):
        assert SP.keep_of(text)
    base = ("--reverse", "compiled", "--compiled-model", "regional-moist", "--inner-physics", "simplified")
    for door in ("adjoint-test", "sensitivity"):
        said = _refused(door, *base, "--inner-physics-keep", "boundary-layer,land")
        assert "land without radiation is refused" in said and "Nothing ran" in said
    assert "land without radiation is refused" in SD.KEEP_HELP


def test_keep_and_metrics():
    assert SP.keep_of(None) == SP.PIECES == ("radiation", "boundary-layer", "land")
    assert SP.keep_of("land,radiation") == ("radiation", "land")
    for bad in ("", ",", "pbl", "radiation,mynn"):
        with pytest.raises(ValueError):
            SP.keep_of(bad)
    assert SD.metrics_of(argparse.Namespace(inner_physics=None), ("theta_m",)) == ("theta_m",)
    assert SD.metrics_of(argparse.Namespace(inner_physics="simplified"), ("theta_m",)) == (
        "theta_m", "t2m", "q2m", "u10", "v10")


def test_the_model_keys_blocks_and_receipt_follow_the_model():
    class Plain:
        pass

    class WithLand:
        state_keys = ("rho", "rho_theta", "rho_u", "rho_w", "scalars", "tskin", "tsoil")
        land_keys = ("tskin", "tsoil")
        keep = ("radiation", "land")

    base = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
    assert SD.state_keys(Plain(), base) == base and SD.land_blocks(Plain()) == ()
    assert SD.state_keys(WithLand(), base)[-2:] == ("tskin", "tsoil")
    assert SD.land_blocks(WithLand()) == (("tskin", "tskin", None), ("tsoil", "tsoil", None))
    assert SD.receipt_words(Plain()) == {"inner_physics": None}
    words = SD.receipt_words(WithLand())["inner_physics"]
    assert words["keep"] == ["radiation", "land"] and words["checked_window_s"] == 1800.0
    assert SD.host_need_extra(30120, 90675, 59, 50) > 0


def test_it_says_what_it_is_and_is_not():
    """THE BREAKAGE THIS CATCHES: the simplified schemes documented or named as adjoints of the hrrrv5 schemes."""
    for text in (SD.HELP, SD.INNER_PHYSICS_COVERS):
        for scheme in ("RRTMG", "MYNN-EDMF", "RUC"):
            assert re.search(r"not (the |or )?" + scheme, text), (scheme, text)
    assert "EXPERIMENTAL" in SD.HELP and "off by default" in SD.HELP
    names = re.findall(r"extern \"C\" __global__ void (\w+)\(", SP.RADIATION_SOURCE + SP.SURFACE_BL_SOURCE
                       + SP.LAND_SOURCE)
    assert len(names) == 10
    classes = [n for n in dir(SP) if isinstance(getattr(SP, n), type)]
    for word in ("mynn", "ruc", "rrtm"):
        assert not [n for n in names + classes if word in n.lower()], word


def test_sources_carry_no_private_or_third_party_text():
    """THE BREAKAGE THIS CATCHES: private-system headers, paths or names folded into public code, or a
    third-party licence header in code that ships as Apache-2.0 original."""
    # Private words are held as salted sha256 digests, so this public file does not carry them as text (as in
    # test_ad_compiled_regional.py); machine paths and licence words are not private and stay plain.
    plain = ("/workspace", "/opt/", "sys.path.insert", "GPL", "Copyright", "MYNN-aligned")
    for name in FILES + ("../../../../tests/test_ad_compiled_simplified_physics_gpu.py",):
        p = (PKG / name).resolve()
        if not p.is_file():
            continue
        text = p.read_text()
        assert text.startswith("# SPDX-License-Identifier: Apache-2.0"), name
        for word in plain:
            assert word not in text, (name, word)
        assert not _private_hits(text), (name, _private_hits(text))


_SALT = "woof hex simplified-physics shipped-text word:"
_PRIVATE_DIGESTS = frozenset({
    "0a7fa87310f2d1f93648d3ffa6563a323bec0c61793abef558262415c9d6909b",
    "15932030090182ec55e1c5b097816c712376dcef1a16b55a43dde3770145662a",
    "2f4cde1eaee0fda77c320000d7fa475d36fbfa60d7b80c01b719021080b85cca",
    "3054bcd7e627fc87f3b09823048c8b62f218a7275d8210b83ce5c6c19fb760ca",
    "65221ec555df85feacfd5ff858cd48af3f2c5bfed54ca06034a0062f41d396ce",
    "80e3007f8113c4f638697a6a57f3625fb53fa2b0d08b1b0e0b46841fbb3afc34",
    "8844f70c2cf954303abb7d034e7be876e87615d151e36250d22288bf6554d9a4",
    "8ca4dc956fc5ef0617bfc29278c1ab0ee91ae7730ed4d129cf8062cf7dd2a4d6",
    "b1b1ba458e770d6adb50aff43d71c7f60262da72f4f366307f971bde7cca7abd",
    "bc8a9b814895404f036461b36ed800796abe6708628eedf56783d552c659ab4d",
    "bd87516a0b76c1e7ea5d7bfb0014046af36cbebcf1447e146b535566e6179b4d",
    "de602154fb6287ddcb6791ca8eb3dd049bd9bdcd825bc181270db600fc50061a",
    "ff1858c022c0c197c648c3a71924a71c4017dace22b63fa49fa87bb1a7977ef6",
})


def _private_hits(text: str, digests=_PRIVATE_DIGESTS) -> list[str]:
    """Words (lower case, joined by - or _ kept whole) and pairs of neighbouring words whose salted digest is listed."""
    import hashlib
    import re
    words = re.findall(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", text.lower())
    phrases = set(words) | {f"{a} {b}" for a, b in zip(words, words[1:])}
    return sorted(w for w in phrases if hashlib.sha256((_SALT + w).encode("utf-8")).hexdigest() in digests)


def test_the_private_word_check_bites():
    probe = frozenset({hashlib.sha256((_SALT + w).encode("utf-8")).hexdigest() for w in ("alpha beta", "x_y")})
    assert _private_hits("the ALPHA beta and x_y here", probe) == ["alpha beta", "x_y"]
    assert _private_hits("alpha, then beta", frozenset({hashlib.sha256((_SALT + "alpha beta").encode()).hexdigest()})) == []


def test_double_precision_source_is_the_same_code():
    for src in (SP.RADIATION_SOURCE, SP.SURFACE_BL_SOURCE, SP.LAND_SOURCE):
        dbl = SP.source_for(src, "f64")
        assert not re.search(r"\bfloat\b", dbl)
        assert dbl.count("double") >= src.count("float")
        assert SP.source_for(src, "f32") is src
    with pytest.raises(ValueError):
        SP.source_for(SP.LAND_SOURCE, "f16")


def test_the_noinline_workaround_names_its_breakage():
    """The two functions NVRTC 12.9 miscompiles inlined stay out of line, each with the sentence that says why."""
    src = SP.SURFACE_BL_SOURCE
    for fn in ("eval_k_profile_f32", "thomas_fwd_f32", "thomas_adj_f32"):
        assert re.search(r"__device__ __noinline__ void " + fn + r"\(", src), fn
    assert "THE BREAKAGE THIS PREVENTS: NVRTC 12.9" in src
