"""The fast TEMPO columns test every amount against the ordinary column's own limits (CPU tier).

THE BREAKAGE THIS PREVENTS (before 0.7.15): the fast column dropped graupel below 1e-9 kg/kg where TEMPO's limit is
1e-12, and rain then evaporated at its full rate beside melting graupel.  This holds every limit of every species, so the
same change to rain, snow, ice, cloud or hail is caught too.
"""
import collections
import re

import pytest

from woof.hex.mpasphys.rrfs import tempo_phase_v303, tempo_phase_v325, tempo_v303, tempo_v325

LIMIT = re.compile(r"[<>]=?\s*(?:PS\((?:r1|r2|eps)\)|[0-9.]+e-?[0-9]+f?)")


def limits(text):
    return collections.Counter(found.replace(" ", "").rstrip("f") for found in LIMIT.findall(text))


@pytest.mark.parametrize("version,phase", [(tempo_v303, tempo_phase_v303), (tempo_v325, tempo_phase_v325)], ids=["v303", "v325"])
def test_the_plain_fast_columns_hold_every_limit_of_the_ordinary_one(monkeypatch, version, phase):
    monkeypatch.delenv("WOOF_HEX_TEMPO_TINY_MASS", raising=False)
    ordinary = limits(version._COLUMN)
    assert sum(ordinary.values()) > 30
    for column in (version._column_source("fast"), phase.fast_column()):
        assert limits(column) == ordinary
