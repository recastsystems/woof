"""libhex_history_deflate.so carries its crates' licence texts in the helper notice.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 history speed fold): the wheel ships libhex_history_deflate.so, which compiles
libdeflate (MIT) in through libdeflate-sys; no helper program row listed it."""
import importlib.util
from pathlib import Path

from _layout import FOLDED

TREE = Path(__file__).resolve().parents[1]
#: (WOOF) a tree that folds hex in keeps hex's licence texts in its own root licenses/ (the fold flattens them there)
LICENSES = TREE.parents[1] / "licenses" if FOLDED else TREE / "licenses"


def _tool():
    spec = importlib.util.spec_from_file_location("helper_licences", TREE / "tools/helper_licences.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_history_deflate_library_has_a_program_row():
    rows = {key: names for key, names, _ in _tool().PROGRAMS}
    assert "libhex_history_deflate.so" in rows["L"]
    if FOLDED:
        # (WOOF) no hex setup.py builds it here: the library ships in the hex helper archive, and the history writer
        # loads it by this name
        from woof.hex import history_deflate
        assert history_deflate.LIBRARY_NAME == "libhex_history_deflate.so"
        return
    setup = (TREE / "setup.py").read_text()
    assert 'HISTORY_DEFLATE = "libhex_history_deflate.so"' in setup


def test_the_helper_notice_names_the_library_and_libdeflate_sys():
    notice = (LICENSES / "THIRD-PARTY-LICENSES-helper-binaries.txt").read_text()
    assert "libhex_history_deflate.so" in notice and "libdeflate-sys" in notice
    assert (LICENSES / "LICENSE-libdeflate-MIT.txt").is_file()
