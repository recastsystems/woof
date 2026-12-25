"""tools/kernel_lane_exits.py: the machine code that parted the reflectivity's columns is named, its repairs are not."""
import base64
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "tools" / "kernel_lane_exits.py").is_file():
    pytest.skip("the pack tools are not beside these tests", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("kernel_lane_exits", ROOT / "tools" / "kernel_lane_exits.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

# The search and the loop after it, as NVRTC 13.0 writes them for sm_86, cut to the instructions that matter.
PARTS = """\t.section\t.text.column,"ax",@progbits
.text.column:
        /*0000*/                   R2UR UR9, R1 ;
.L_x_63:
        /*0010*/                   BSSY B1, `(.L_x_60) ;
        /*0020*/              @!P0 BRA `(.L_x_61) ;
        /*0030*/               @P1 BREAK B1 ;
        /*0040*/               @P1 BRA `(.L_x_62) ;
.L_x_61:
        /*0050*/                   BSYNC B1 ;
.L_x_60:
        /*0060*/               @P2 BRA `(.L_x_63) ;
.L_x_62:
        /*0070*/                   UIADD3 UR9, UR9, 0x83c, URZ ;
        /*0080*/                   STL [UR9], R12 ;
        /*0090*/                   EXIT ;
"""


def test_the_code_that_stopped_the_alpine_start_is_named():
    assert tool.named(PARTS) == {"column": [9]}


@pytest.mark.parametrize("old, new", [
    ("BREAK B1", "BREAK.RELIABLE B1"),                                      # the 50-series' own instruction
    ("        /*0030*/               @P1 BREAK B1 ;\n", ""),                 # one test: the exit is no nested one
    ("UIADD3 UR9, UR9, 0x83c, URZ", "IADD3 R9, R1, 0x83c, RZ"),             # the address belongs to each column
    ("UIADD3 UR9, UR9, 0x83c, URZ", "UIADD3 UR10, UR9, 0x83c, URZ"),        # the shared one is not moved
    ("BRA `(.L_x_62)", "BRA `(.L_x_60)"),                                   # it goes on inside the loop
])
def test_the_repairs_are_not_named(old, new):
    text = PARTS.replace(old, new)
    assert text != PARTS
    assert tool.named(text) == {}


def test_a_register_set_anew_after_the_exit_is_not_shared():
    text = PARTS.replace("UIADD3 UR9, UR9, 0x83c, URZ", "UMOV UR9, 0x83c")
    assert tool.named(text) == {}
    assert tool.named(text.replace("UMOV UR9", "@UP0 UMOV UR9").replace("STL", "ULDC UR9, c[0x0][0x28] ;\n"
                                                                       "        /*0084*/ STL")) == {}


def test_a_load_of_four_words_sets_all_four():
    """MYNN-EDMF on compute capability 10.0 and 12.0: its third word was read as one from before the exit."""
    load = ("        /*0060*/                   LDCU.128 UR8, c[0x3][0xf00] ;\n"
            "        /*0070*/                   DFMA R2, R2, UR10, R4 ;\n")
    text = PARTS.replace("        /*0070*/                   UIADD3 UR9, UR9, 0x83c, URZ ;\n", load).replace(
        "STL [UR9], R12", "R2UR UR10, R58")
    assert tool.named(text) == {}
    assert tool.named(text.replace("LDCU.128", "LDCU.64")) == {"column": [10]}


def test_a_counter_moved_later_is_shared():
    text = PARTS.replace("UIADD3 UR9, UR9, 0x83c, URZ", "ISETP.LE.AND P0, PT, R2, UR9, PT").replace(
        "STL [UR9], R12", "UIADD3 UR9, UR9, 0x8, URZ")
    assert tool.named(text) == {"column": [9]}


def _loop(*leaving, behind=()):
    """A loop whose columns leave by the given instructions, and an address that is read and moved behind it."""
    lines = ["UMOV UR4, 0x1", ".L_x_1", "IADD3 R1, R1, 0x1, RZ", *leaving, ".L_x_2", "IMAD.U32 R2, RZ, RZ, UR4",
             "UIADD3 UR4, UR4, 0x1, URZ", "EXIT", *behind]
    return ".section .text.column\n" + "\n".join(
        line + ":" if line.startswith(".") else f"        /*{16 * at:04x}*/ {line} ;" for at, line in enumerate(lines))


@pytest.mark.parametrize("leaving, behind", [
    (("@P0 BREAK B1", "@P0 BRA `(.L_x_2)", "BRA `(.L_x_1)"), ()),           # the branch of the columns that leave comes first
    (("@P0 BREAK B1", "@!P0 BRA `(.L_x_1)", "BRA `(.L_x_2)"), ()),          # that of the columns that stay comes first
    (("@P0 BREAK B1", "@!P0 BRA `(.L_x_1)"), ()),                           # they run on past the loop's last line
    (("@P0 BREAK B1", "@P0 BRA `(.L_x_3)", "BRA `(.L_x_1)"), (".L_x_3", "BRA `(.L_x_2)")),      # by way of a bare branch
    (("@P0 BREAK B1", "@P1 BRA `(.L_x_2)", "BRA `(.L_x_1)"), ()),           # another condition: they may go either way
    (("@P0 BREAK B1", "ISETP.NE.AND P0, PT, R3, RZ, PT", "@!P0 BRA `(.L_x_2)", "BRA `(.L_x_1)"), ()),   # theirs was set anew
])
def test_the_columns_that_leave_are_followed(leaving, behind):
    assert tool.named(_loop(*leaving, behind=behind)) == {"column": [4]}


def test_columns_that_go_on_inside_the_loop_do_not_leave():
    assert tool.named(_loop("@P0 BREAK B1", "@P0 BRA `(.L_x_1)", "BRA `(.L_x_1)")) == {}
    assert tool.named(_loop("@P0 BREAK.RELIABLE B1", "@!P0 BRA `(.L_x_1)", "BRA `(.L_x_2)")) == {}


def _pack(folder, image):
    (folder / "pack.json").write_text(json.dumps({"entries": [{"arguments": {
        "arch": "sm_89", "cubin_base64": base64.b64encode(image).decode()}}]}))
    return folder


def _elf(short=0):
    head = bytearray(b"\x7fELF" + bytes(60))
    head[32:40] = (64).to_bytes(8, "little")
    head[54:56], head[56:58] = (56).to_bytes(2, "little"), (1).to_bytes(2, "little")
    return bytes(head) + bytes(56 - short)


def test_the_dropped_end_of_an_image_is_put_back():
    assert tool.whole(_elf(short=1)) == _elf()
    assert tool.whole(_elf()) == _elf()


@pytest.mark.parametrize("text, code", [(PARTS, 1), (PARTS.replace("BREAK B1", "BREAK.RELIABLE B1"), 0)])
def test_it_ends_with_1_for_a_pack_that_holds_one(tmp_path, monkeypatch, capsys, text, code):
    monkeypatch.setattr(tool, "listing", lambda nvdisasm, image: text)
    assert tool.main(["--nvdisasm", "x", str(_pack(tmp_path, _elf()))]) == code
    assert ("SHARED column sm_89" in capsys.readouterr().out) == bool(code)


def test_an_image_it_cannot_read_is_no_pass(tmp_path, capsys):
    fails = tmp_path / "bin"
    fails.mkdir()
    packs = tmp_path / "packs"
    packs.mkdir()
    assert tool.main(["--nvdisasm", sys.executable, str(_pack(packs, _elf()))]) == 2
    assert "UNREAD pack.json sm_89" in capsys.readouterr().out
    (packs / "pack.json").unlink()
    assert tool.main(["--nvdisasm", sys.executable, str(packs)]) == 2


def test_the_pack_build_runs_it():
    assert "kernel_lane_exits.py" in (ROOT / "tools" / "build_kernel_packs.py").read_text(encoding="utf-8").split("def main():")[1]
