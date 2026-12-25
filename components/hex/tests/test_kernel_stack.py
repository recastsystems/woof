"""No compiled kernel takes more stack per thread than tools/kernel_stack_limits.json states (CPU tier).

THE BREAKAGE THIS PREVENTS: tools/kernel_stack.py's: a stack ten times wider took about 3.7 GiB of a card and no test saw it.
"""
import base64
import importlib.util
import json
import lzma
import struct
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "tools" / "kernel_stack.py").is_file():
    pytest.skip("the pack tools are not beside these tests", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("kernel_stack", ROOT / "tools" / "kernel_stack.py")
kernel_stack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kernel_stack)


def image(name: str, stack: int) -> bytes:
    """The smallest compiled image that says ``name`` takes ``stack`` bytes."""
    strings = b"\0" + name.encode() + b"\0"
    heads = b"\0.symtab\0.strtab\0.nv.info\0.shstrtab\0"
    symbols = bytes(24) + struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, 0)
    info = struct.pack("<BBHII", 4, 0x11, 8, 1, stack) + struct.pack("<BBH", 3, 0x37, 1) + struct.pack("<BBHII", 4, 0x12, 8, 1, stack)
    body, rows = b"", []
    for label, data, link in ((b".symtab", symbols, 2), (b".strtab", strings, 0), (b".nv.info", info, 0), (b".shstrtab", heads, 0)):
        rows.append((heads.index(label), 0, 0, 0, 64 + len(body), len(data), link, 0, 0, 0))
        body += data
    table = 64 + len(body)
    head = b"\x7fELF" + bytes(36) + struct.pack("<Q", table) + bytes(10) + struct.pack("<HHH", 64, 5, 4)
    assert len(head) == 64
    return head + body + bytes(64) + b"".join(struct.pack("<IIQQQQIIQQ", *row) for row in rows)


def pack(path: Path, name: str, stack: int) -> Path:
    blob = base64.b64encode(lzma.compress(image(name, stack))).decode()
    path.write_text(json.dumps({"entries": [{"arguments": {"cubin_xz_base64": blob}}]}), encoding="utf-8")
    return path


def test_the_wide_longwave_march_is_refused(tmp_path, capsys):
    assert kernel_stack.main([str(pack(tmp_path / "p.json", "rlw_rtrn_march_coalesced", 20_480))]) == 1
    assert "rlw_rtrn_march_coalesced takes 20,480 bytes" in capsys.readouterr().out
    assert kernel_stack.main([str(pack(tmp_path / "p.json", "rlw_rtrn_march_coalesced", 2_048))]) == 0


def test_a_stated_kernel_is_held_to_its_own_number(tmp_path):
    name, stated = max(json.loads(kernel_stack.TABLE.read_text()).items(), key=lambda row: row[1])
    assert kernel_stack.main([str(pack(tmp_path / "p.json", name, stated))]) == 0
    assert kernel_stack.main([str(pack(tmp_path / "p.json", name, stated + 16))]) == 1


def test_the_pack_builder_runs_the_check():
    assert "kernel_stack.py" in (ROOT / "tools" / "build_kernel_packs.py").read_text(encoding="utf-8").split("def main():")[1]
