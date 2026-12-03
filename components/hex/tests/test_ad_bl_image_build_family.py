# SPDX-License-Identifier: Apache-2.0
"""The boundary-layer derivative images are built for the card family asked for, by a compiler that builds them right.

THE BREAKAGE: ad/phys/mynn/weakshear/bimg.sh built sm_120 whatever was asked, so the images of another card family
were built with other commands. For compute capability 9.0 that was NVRTC 13.2, whose taped reverse and tape count
(entries 1 and 2) are wrong for sm_90: built with M9_EXT (13.2.51, 13.2.86) the taped reverse stops with CUDA status
716 in the fused stage's record function; built without it (13.2.86) it runs and the whole-state dot is wrong
(+355.9 single-precision roundings over two 3 km steps; the bar is 4). The shipped images are NVRTC 13.4.92's, and
13.4.92 builds the same entries for sm_90 into images that read +0.15 roundings on the same plan, beside the 13.2.86
tangent too. That compiler was installed as plain libnvrtc.so.13 (as pip installs it), so the script asks the library
what it is when its file name does not say, and reads the note the compiler leaves in an image when it cannot ask.

The script is run here with a stand-in for the harness that writes down its arguments: no compiler and no card.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

MYNN = Path(__file__).resolve().parents[1] / "ad" / "phys" / "mynn"
BIMG = MYNN / "weakshear" / "bimg.sh"
KIT = MYNN / "fast-closure" / "build-kit.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None or os.name == "nt", reason="the build scripts are bash")

HARNESS = r"""#!/bin/bash
printf "%s\n" "$@" > "$(dirname "$0")/args.txt"
while [ $# -gt 0 ]; do [ "$1" = --out ] && out=$2; shift; done
# as the harness does, all three entries are written whatever was asked
[ -n "${STANDIN_NOTE:-}" ] && for n in 0 1 2; do
  printf 'image\0Cuda compilation tools, release %s, V%s\0bytes' "${STANDIN_NOTE%.*}" "$STANDIN_NOTE" > "$out.$n.cubin"
done
echo "{}"
"""


def _answering_library(path, major, minor):
    """A shared library that answers nvrtcVersion as a compiler library does, and holds nothing else."""
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("no C compiler to build the stand-in library with")
    source = path.parent / "standin.c"
    source.write_text(f"int nvrtcVersion(int *major, int *minor) {{ *major = {major}; *minor = {minor}; return 0; }}\n")
    subprocess.run([compiler, "-shared", "-fPIC", "-o", str(path), str(source)], check=True)


def _build(tmp_path, entries, arch=None, version="13.4.92", answers=None, note=None):
    """version: the library's file name carries it (None: installed as plain libnvrtc.so.13). answers: (major, minor)
    the library says itself (None: a file that cannot be asked). note: the full version the stand-in harness writes
    into the image it makes, as the compiler does (None: it makes no image)."""
    source = tmp_path / "src"
    (source / "inc").mkdir(parents=True)
    (source / "mynn_whole.gen.cu").write_text("// stand-in\n")
    library = tmp_path / "lib"
    library.mkdir()
    real = library / ("libnvrtc.so.13" if version is None else f"libnvrtc.so.{version}")
    if answers is None:
        real.write_bytes(b"")
    else:
        _answering_library(real, *answers)
    if version is not None:
        (library / "libnvrtc.so.13").symlink_to(real.name)
    harness = tmp_path / "p3-mynn"
    harness.write_text(HARNESS)
    harness.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("ARCH", "STANDIN_NOTE")}
    env.update(P3_MYNN=str(harness), NVRTC=str(library / "libnvrtc.so.13"))
    if arch is not None:
        env["ARCH"] = arch
    if note is not None:
        env["STANDIN_NOTE"] = note
    done = subprocess.run(["bash", str(BIMG), str(source), entries], env=env, capture_output=True, text=True)
    ran = tmp_path / "args.txt"
    args = ran.read_text().split("\n") if ran.is_file() else None
    out = source / f"rel-{entries}"
    record = out / "build.rc"
    return done, args, (record.read_text() if record.is_file() else ""), out


def _word(args, name):
    return args[args.index(name) + 1]


def test_the_family_is_sm_120_unless_asked(tmp_path):
    done, args, record, _ = _build(tmp_path, "1,2")
    assert done.returncode == 0, done.stderr
    assert _word(args, "--arch") == "sm_120"
    assert "M9_EXT" in args and "MW_TILE=8" in args
    assert "arch sm_120" in record and "nvrtc 13.4.92" in record


def test_the_reverse_and_count_of_a_9_0_card_are_built_for_it_with_the_fused_stage(tmp_path):
    done, args, record, out = _build(tmp_path, "1,2", arch="sm_90", note="13.4.92")
    assert done.returncode == 0, done.stderr
    assert _word(args, "--arch") == "sm_90"
    assert "M9_EXT" in args, "the taped reverse of a 9.0 card must be built with M9_EXT, as the sm_120 one is"
    assert "arch sm_90" in record and "nvrtc 13.4.92" in record
    assert "image note: Cuda compilation tools, release 13.4, V13.4.92" in record
    assert (out / "rel.1.cubin").is_file()


@pytest.mark.parametrize("entries", ["1,2", "1", "2"])
@pytest.mark.parametrize("version", ["13.2.51", "13.2.86"])
def test_the_compiler_that_builds_the_reverse_wrongly_for_9_0_is_refused_before_it_runs(tmp_path, version, entries):
    done, args, _, _ = _build(tmp_path, entries, arch="sm_90", version=version)
    assert done.returncode == 3
    assert args is None, "the harness ran with a compiler whose sm_90 reverse is wrong on the card"
    assert f"NVRTC {version}" in done.stderr and "716" in done.stderr and "+355.9" in done.stderr
    assert "13.4.92" in done.stderr


def test_a_library_whose_name_does_not_say_is_asked(tmp_path):
    """The 13.2.86 of the breakage was a pip install: libnvrtc.so.13, no version in the name."""
    done, args, _, _ = _build(tmp_path, "1,2", arch="sm_90", version=None, answers=(13, 2))
    assert done.returncode == 3 and args is None
    assert "NVRTC 13.2 " in done.stderr
    other = tmp_path / "b"
    other.mkdir()
    done, args, record, _ = _build(other, "1,2", arch="sm_90", version=None, answers=(13, 4))
    assert done.returncode == 0, done.stderr
    assert _word(args, "--arch") == "sm_90" and "nvrtc 13.4 " in record


def test_a_library_that_cannot_be_asked_is_judged_by_the_note_in_its_image(tmp_path):
    done, args, record, out = _build(tmp_path, "1,2", arch="sm_90", version=None, note="13.2.86")
    assert args is not None, "nothing said what the compiler was, so the build had to run"
    assert done.returncode == 3 and "NVRTC 13.2.86" in done.stderr
    assert not list(out.glob("rel.*.cubin")), "an image of the refused compiler was kept"
    assert record == ""
    other = tmp_path / "b"
    other.mkdir()
    done, _, record, out = _build(other, "1,2", arch="sm_90", version=None, note="13.4.92")
    assert done.returncode == 0 and "nvrtc unknown" in record and "V13.4.92" in record
    assert (out / "rel.1.cubin").is_file()


def test_that_compiler_still_builds_the_tangent_and_the_sm_120_entries(tmp_path):
    done, args, _, out = _build(tmp_path, "0", arch="sm_90", version="13.2.86", note="13.2.86")
    assert done.returncode == 0 and _word(args, "--arch") == "sm_90" and "M9_EXT" not in args
    assert (out / "rel.0.cubin").is_file(), "the tangent's image was removed"
    other = tmp_path / "b"
    other.mkdir()
    done, args, _, out = _build(other, "1,2", arch="sm_120", version="13.2.86", note="13.2.86")
    assert done.returncode == 0 and _word(args, "--arch") == "sm_120"
    assert sorted(f.name for f in out.glob("rel.*.cubin")) == ["rel.0.cubin", "rel.1.cubin", "rel.2.cubin"]


@pytest.mark.parametrize("version, answers", [("13.2.86", None), (None, (13, 2)), (None, None)])
def test_a_tangent_build_for_9_0_by_that_compiler_keeps_the_tangent_only(tmp_path, version, answers):
    """The harness writes all three entries whatever is asked, so a tangent build (no M9_EXT) leaves a reverse and a
    count beside the tangent: for sm_90 by NVRTC 13.2 that is the pair that read +355.9 roundings on the card."""
    done, _, _, out = _build(tmp_path, "0", arch="sm_90", version=version, answers=answers, note="13.2.86")
    assert done.returncode == 0, done.stderr
    assert [f.name for f in out.glob("rel.*.cubin")] == ["rel.0.cubin"]
    assert "rel.1.cubin and rel.2.cubin" in done.stderr and "removed" in done.stderr
    other = tmp_path / "b"
    other.mkdir()
    done, _, _, out = _build(other, "0", arch="sm_90", note="13.4.92")
    assert done.returncode == 0 and "removed" not in done.stderr
    assert sorted(f.name for f in out.glob("rel.*.cubin")) == ["rel.0.cubin", "rel.1.cubin", "rel.2.cubin"]


def test_a_word_that_is_not_a_card_family_is_refused(tmp_path):
    done, args, _, _ = _build(tmp_path, "1,2", arch="hopper")
    assert done.returncode == 2 and args is None


def test_the_generator_opens_the_pinned_form_with_the_words_it_was_pinned_with():
    """The two comment lines that open gen_whole.py's output are part of the bytes fast-closure/test_form.sh and
    integrated/test_weakshear.sh pin (generated 307b51e7, composed 33ba6f36; composed 793084cd). THE BREAKAGE: one
    wording for both captures moved them, and neither byte test could pass on this tree any more (they need the
    captured forward source, which no test tier holds, so nothing said so). The wording is read here; the bytes are
    the two scripts' to check where the capture is at hand."""
    text = (MYNN / "gen_whole.py").read_text()
    assert "'// GENERATED by tree/ad/phys/mynn/gen_whole.py from the captured hex MYNN-EDMF c6d08709 source" in text
    assert "f'// sha256 {CAPTURE} (hex pin 16251589). Do not edit; regenerate." in text
    assert "from MYNN-EDMF v6.1.1 (NCAR/MYNN-EDMF 2b2da61, Apache-2.0)" in text


def test_the_kit_script_names_its_join_images_after_the_family_and_hands_it_on():
    text = KIT.read_text()
    assert 'ARCH="$ARCH" bash "$M/weakshear/bimg.sh"' in text
    assert "direct$N" in text and "cap$N.cubin" in text
    assert "sm_120 " not in text.split("for s in", 1)[1], "a step of the kit script still builds sm_120 whatever is asked"
