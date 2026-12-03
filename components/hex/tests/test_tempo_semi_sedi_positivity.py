"""Verify MPAS-route TEMPO positivity test guard preserves hrrrv5 default and fixes semi_sedi_flag >= 2 (Item #14)."""
from pathlib import Path


def test_tempo_v325_and_v303_guard_positivity_test_on_semi_sedi_flag():
    root = Path(__file__).resolve().parents[1] / ".." / ".." / "woof" / "hex" / "mpasphys" / "rrfs"
    expected = "if ((C.semi_sedi_flag >= 2 ? qpi[k] < 0.0f : qpi[k] > 0.0f) || qmi[k] < 0.0f) {"
    for name in ("tempo_v325.py", "tempo_v303.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert expected in text, f"{name} missing guarded semi_sedi positivity test"
        assert "if (qpi[k] > 0.0f || qmi[k] < 0.0f) {" not in text
