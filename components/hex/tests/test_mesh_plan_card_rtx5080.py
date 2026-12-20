"""`mesh-plan --card rtx-5080` is priced in the measured 16 GB class, not refused (woof hex 0.7.6 post, 9 Dec 2026)."""
from woof.hex import mesh_point


def test_rtx_5080_is_priced_in_the_measured_16_gb_class():
    assert mesh_point.CARD_ALIASES["rtx-5080"] == mesh_point.CARD_ALIASES["rtx-5070-ti"]
