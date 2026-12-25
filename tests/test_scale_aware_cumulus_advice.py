"""The cumulus advice knows every scale-aware scheme, not only Grell-Freitas.

The breakage it prevents (item 320 of 20 Dec 2026): `woof domain` and `woof physics` told a user running
multi-scale Kain-Fritsch (cu_physics = 11) or KIAPS SAS (14) at 3 km that the scheme's heating and rain
were "counted twice", and at 8 km that the gray-zone closure "only partly holds" -- advice written for
classic schemes, while both scale their share with the grid spacing as Grell-Freitas does.
"""
from __future__ import annotations

import pytest

from woof.domain_wizard import SCALE_AWARE_CUMULUS, cumulus_gray_zone_advisory


def test_the_table_holds_the_three_scale_aware_schemes():
    assert sorted(SCALE_AWARE_CUMULUS) == [3, 11, 14]


@pytest.mark.parametrize("cu", sorted(SCALE_AWARE_CUMULUS))
def test_a_scale_aware_scheme_gets_the_soft_sentence_below_4_km(cu):
    [line] = cumulus_gray_zone_advisory([3.0], [cu])
    assert line.startswith("CUMULUS: 1 domain(s) run ")
    assert f"(cu_physics = {cu})" in line and SCALE_AWARE_CUMULUS[cu][0] in line
    assert "counted twice" not in line
    assert "WOOF-ArWen-versus-WRF trajectory receipt" not in line


@pytest.mark.parametrize("cu", sorted(SCALE_AWARE_CUMULUS))
def test_a_scale_aware_scheme_is_silent_in_the_gray_zone(cu):
    assert cumulus_gray_zone_advisory([8.0], [cu]) == []


def test_classic_kain_fritsch_keeps_both_sentences():
    both = cumulus_gray_zone_advisory([8.0, 2.0], [1, 1])
    assert "twice" in both[0] and both[1].startswith("CUMULUS GRAY ZONE")


@pytest.mark.parametrize("cu", sorted(SCALE_AWARE_CUMULUS))
def test_the_page_wording_says_the_scheme_scales_its_share(cu):
    from woof.physics_catalog import _plain_advisory

    [line] = cumulus_gray_zone_advisory([3.0], [cu])
    plain = _plain_advisory(line, {"cu_physics": cu}, 3.0)
    assert "scales its own share down" in plain and "can be counted twice" not in plain
