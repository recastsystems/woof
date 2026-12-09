"""A crop asked of a source published only as whole files is refused in plain words.

THE BREAKAGE (3.0.11 fresh-install walk, 5 Dec 2026): `woof fetch --source nam218
... --area 28,-115,50,-80` exited 2 with "the fetch command line: area names a crop
`woof fetch --source nam218` refuses. This source publishes whole objects ...",
a sentence assembled from the table key and the door's prefix.  The refusal is
right (NAM 218 has no subsetting service, so a crop could only follow the whole
download, which `woof prep` does anyway); the words now name the flag typed and
the way on.
"""

from __future__ import annotations

import pytest

from woof import fetch

_WINDOW = {"source": "nam218", "cycle": "2016-05-01T12", "hours": 6}


def test_the_command_line_names_the_flag_and_the_way_on():
    with pytest.raises(ValueError) as refusal:
        fetch.validate_fetch_hints({**_WINDOW, "area": "28,-115,50,-80"},
                                   source=fetch.COMMAND_LINE_HINTS)
    assert str(refusal.value) == (
        "woof fetch --source nam218 takes no --area: nam218 is published as whole "
        "files with no subsetting service, so the whole grid is downloaded and "
        "`woof prep` cuts it to the domain. Run the same command without --area.")


def test_a_point_crop_names_both_flags():
    with pytest.raises(ValueError, match="takes no --point and --radius-km: "):
        fetch.validate_fetch_hints({**_WINDOW, "point": "39,-98", "radius_km": 300},
                                   source=fetch.COMMAND_LINE_HINTS)


def test_a_fetch_table_names_its_keys_and_the_table():
    with pytest.raises(ValueError) as refusal:
        fetch.validate_fetch_hints({**_WINDOW, "area": "28,-115,50,-80"}, source="nam.toml")
    message = str(refusal.value)
    assert message.startswith("area in [fetch] of nam.toml does not apply to source = 'nam218'")
    assert message.endswith("Remove area from [fetch].")


def test_the_cli_says_it_once_and_exits_2(tmp_path, capsys):
    from woof.cli import main

    rc = main(["fetch", "--source", "nam218", "--cycle", "2016-05-01T12", "--hours", "6",
               "--area", "28,-115,50,-80", "--out", str(tmp_path / "data")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "woof fetch --source nam218 takes no --area" in err
    assert "names a crop" not in err and "the fetch command line:" not in err
    assert not (tmp_path / "data").exists()
