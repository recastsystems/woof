# SPDX-License-Identifier: Apache-2.0
"""The control of ad/kset/retarget_from_ptx.py: the image's own PTX through ptxas must give the shipped machine code.

THE BREAKAGE: a fat binary pads each entry to 8 bytes, so a shipped payload is the ELF and up to 7 zero bytes after
it; the control compared whole payloads and refused 16 kernel-set images whose ELF length is not a multiple of 8,
although ptxas 13.5.37 gave their code byte for byte (the 0.7.0 sm_90 build). Any other difference still refuses.
"""
import importlib.util
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "ad" / "kset" / "retarget_from_ptx.py"


def _tool():
    spec = importlib.util.spec_from_file_location("retarget_from_ptx", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_padding_is_not_a_difference_and_anything_else_is():
    same = _tool().same_code
    elf = b"\x7fELF" + bytes(range(256)) * 3 + b"\x01\x02"      # 774 bytes: not a multiple of 8
    assert same(elf, elf)
    assert same(elf, elf + bytes(2))                              # padded to 776
    assert not same(elf, elf + b"\x00\x01")                       # padding that is not zero
    assert not same(elf, elf + bytes(8))                          # more than an entry's padding
    assert not same(elf, elf[:-1] + b"\x03" + bytes(2))           # one byte of code differs
    assert not same(elf + b"\x00", elf)                           # the made code is longer
