"""Every test file is on a battery list, or named in tools/battery/off_list_files.txt with its reason.

What it prevents: a test file that no gate runs.  On 15 Dec 2026 1,333 of 3,634 test files were on no list, and one
of them (tests/test_fetch_request_identity.py) had failed since before the 3.0.16 cut began without any gate seeing
it.  The curated lists stay curated (stage 1 is short on purpose); a file that stays off them says why, in one place,
and the full CPU estate (tools/battery/run_full_estate_260.ps1) is the occasional sweep of those.
"""
from pathlib import Path

from tools.release_exclusions import matches, read_exclusions

ROOT = Path(__file__).resolve().parents[1]
BATTERY = ROOT / "tools" / "battery"
OFF_LIST = BATTERY / "off_list_files.txt"


def _entries(path):
    for raw in path.read_text(encoding="utf-8").splitlines():
        entry = raw.split("#", 1)[0].strip()
        if entry:
            yield entry.split("::", 1)[0], raw


def _listed():
    return {entry for path in sorted(BATTERY.glob("*_files.txt")) if path != OFF_LIST
            for entry, _raw in _entries(path)}


def _off_list():
    reasons = {}
    for entry, raw in _entries(OFF_LIST):
        reason = raw.split("#", 1)[1].strip() if "#" in raw else ""
        reasons[entry] = reason
    return reasons


def _test_files():
    """Every test file that ships: a release-excluded file runs on its named private leg, not on these lists.

    The public tree carries no exclusion list (the export drops it) and none of the files it names."""
    rules = read_exclusions(ROOT) if (ROOT / "RELEASE-EXCLUDE.txt").is_file() else []
    files = (path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").rglob("test_*.py"))
    return {name for name in files if matches(name, rules) is None}


def test_every_test_file_is_on_a_list_or_says_why_not():
    named = _listed() | set(_off_list())
    stray = sorted(_test_files() - named)
    assert not stray, (
        f"{len(stray)} test file(s) on no battery list: put each on the list whose gate should run it "
        "(tools/battery/stage1_files.txt for CPU tests, gpu_shard_files.txt for card tests), or name it in "
        "tools/battery/off_list_files.txt with the reason no gate runs it:\n  " + "\n  ".join(stray[:40]))


def test_every_off_list_entry_has_a_reason_and_exists():
    reasons = _off_list()
    files = _test_files()
    unreasoned = sorted(path for path, reason in reasons.items() if not reason)
    missing = sorted(path for path in reasons if path not in files)
    both = sorted(set(reasons) & _listed())
    assert not unreasoned, "off-list entries without a reason: " + ", ".join(unreasoned[:20])
    assert not missing, "off-list entries that are no test file: " + ", ".join(missing[:20])
    assert not both, "off-list entries that a battery list also names: " + ", ".join(both[:20])


def test_the_check_sees_a_stray_file(tmp_path):
    """The failing form first: a file on no list is found."""
    assert "tests/test_every_test_file_is_listed.py" in _test_files()
    assert "tests/test_not_a_real_file_x.py" not in _listed() | set(_off_list())
