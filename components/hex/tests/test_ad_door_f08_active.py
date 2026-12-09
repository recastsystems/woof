"""The two F08 image names select independently pinned files and preserve the shipped default."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from woof.hex import ad_doors


def test_parser_exposes_active_f08():
    parser=argparse.ArgumentParser()
    ad_doors.add_ad_parsers(parser.add_subparsers())
    def walk(node):
        for action in node._actions:
            if "--tempo-image" in action.option_strings:
                yield action
            if isinstance(action,argparse._SubParsersAction):
                for child in action.choices.values():
                    yield from walk(child)
    words=list(walk(parser))
    assert words
    assert all(word.default=="shipped" and {"f08","f08-active"}<=set(word.choices) for word in words)


def test_named_images_have_distinct_paths_and_hash_checks(tmp_path,monkeypatch):
    assets=tmp_path/"latest"/"aux"
    assets.mkdir(parents=True)
    original={"tempo_cubin":Path("row-image.cubin")}
    ctx=SimpleNamespace(root=tmp_path,assets=original.copy(),row_name="test")
    ctx.runner = tmp_path / "ad-binder"
    ctx.runner.write_text("#!/bin/sh\ntest \"$1\" = --tempo-bl-abi && echo 1\n")
    ctx.runner.chmod(0o755)
    monkeypatch.delenv("WOOF_HEX_AD_TEMPO_F08",raising=False)
    monkeypatch.delenv("WOOF_HEX_AD_TEMPO_F08_ACTIVE",raising=False)
    ad_doors.tempo_image_word(ctx,SimpleNamespace(tempo_image="shipped"))
    assert ctx.assets==original
    for word in ("f08","f08-active"):
        target=assets/f"split2-{word}.cubin"
        payload=word.encode()
        target.write_bytes(payload)
        monkeypatch.setitem(ad_doors.TEMPO_IMAGES,word,hashlib.sha256(payload).hexdigest())
        ad_doors.tempo_image_word(ctx,SimpleNamespace(tempo_image=word))
        assert ctx.assets["tempo_cubin"]==target
    monkeypatch.setenv("WOOF_HEX_AD_TEMPO_F08_ACTIVE",str(assets/"split2-f08.cubin"))
    # 0.7.4: an image that is not the release's own bytes runs with its digest recorded (it was refused)
    ad_doors.tempo_image_word(ctx,SimpleNamespace(tempo_image="f08-active"))
    assert ctx.rebuilt_images[-1]["sha256"]==hashlib.sha256(b"f08").hexdigest()


def test_active_image_refuses_older_runner(tmp_path, monkeypatch):
    image = tmp_path / "active.cubin"
    image.write_bytes(b"active")
    runner = tmp_path / "ad-binder"
    runner.write_text("#!/bin/sh\nexit 1\n")
    runner.chmod(0o755)
    ctx = SimpleNamespace(assets={"tempo_cubin": Path("historical")}, runner=runner, row_name="30km")
    monkeypatch.setenv("WOOF_HEX_AD_TEMPO_F08_ACTIVE", str(image))
    monkeypatch.setitem(ad_doors.TEMPO_IMAGES, "f08-active", hashlib.sha256(image.read_bytes()).hexdigest())
    with pytest.raises(ad_doors.AdDoorError, match="requires a runner"):
        ad_doors.tempo_image_word(ctx, SimpleNamespace(tempo_image="f08-active"))
    assert ctx.assets["tempo_cubin"] == Path("historical")


def test_manifest_binds_active_library():
    import ctypes
    from woof.hex.ad.tempo_image import F08_ACTIVE_SHA256, check_tempo_library
    manifest = {"tempo": {"mode": "all", "cubin_sha256": F08_ACTIVE_SHA256[:16]}}
    with pytest.raises(ValueError, match="cloud-input ABI 1"):
        check_tempo_library(manifest, SimpleNamespace())
    compatible = ctypes.CFUNCTYPE(ctypes.c_uint32)(lambda: 1)
    check_tempo_library(manifest, SimpleNamespace(hexad_tempo_bl_abi=compatible))
    check_tempo_library({"tempo": {"mode": "all", "cubin_sha256": "0123456789"}}, SimpleNamespace())
