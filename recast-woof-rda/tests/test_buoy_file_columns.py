"""The buoy file's own columns are read: pressure, air temperature and dewpoint.

File of 22 Dec 2026 01Z: 578 pressures and 633 air temperatures. The reader took the wave direction for the pressure, the pressure tendency for the air
temperature and the water temperature for the dewpoint: no pressure, and 162 temperatures that were off by 13 K rms, 27 at most."""
import numpy as np
import pytest

FILE = """#STN       LAT      LON  YYYY MM DD hh mm WDIR WSPD   GST WVHT  DPD APD MWD   PRES  PTDY  ATMP  WTMP  DEWP  VIS   TIDE
#text      deg      deg   yr mo day hr mn degT  m/s   m/s   m   sec sec degT   hPa   hPa  degC  degC  degC  nmi     ft
15001   -10.000  -10.000 2026 12 22 01 00 129   5.8   7.2   MM  MM   MM  MM 1015.6    MM  24.7  25.7    MM   MM     MM
41001    34.700  -72.200 2026 12 22 01 00 270  10.0  12.0  2.1   8  5.9 285 1012.3  +1.4  15.2  21.0  10.0   MM     MM
"""


def test_pressure_temperature_and_dewpoint_come_from_their_columns(tmp_path):
    pytest.importorskip("eccodes")
    from woof_rda.engines.global_4dvar.obs_ingest import parse_ndbc_latest

    (tmp_path / "ndbc_latest.txt").write_text(FILE)
    a, b = parse_ndbc_latest(tmp_path / "ndbc_latest.txt", 0.0, 4e9)
    assert (a["psfc_pa"], round(a["T2m_k"], 2)) == (101560.0, 297.85) and np.isnan(a["qv2m"])
    assert (b["psfc_pa"], round(b["T2m_k"], 2), round(b["u10"], 6)) == (101230.0, 288.35, 10.0)
    assert abs(b["qv2m"] - 0.00757) < 2e-5                                        # specific humidity at a dewpoint of 10 C
