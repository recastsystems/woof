"""Whole made-up volumes for the tests of the radar gather."""
from __future__ import annotations

import numpy as np

from woof_rda.obs.level2_decoder import DecodedRadarData, MomentGrid, SweepData

VCP212 = (0.5, 0.9, 1.3, 1.8, 2.4, 3.1, 4.0, 5.1, 6.4, 8.0, 10.0, 12.5, 15.6, 19.5)
AZ = np.arange(360, dtype=np.float32) + 0.5
NG = 460                              # 500 m gates to 230 km


def moment(x):
    return MomentGrid(data=np.asarray(x, np.float32), range_folded=np.zeros(np.shape(x), bool), first_gate_m=250.0, gate_step_m=500.0)


def volume(icao, lat, lon, alt, t0, fields, tilts=VCP212, step_s=20.0):
    """``fields(el, r_m)`` gives {"REF": ..., "VEL": ..., "SW": ..., "RHO": ...}, each (360, 460); NaN is below threshold."""
    r = 250.0 + 500.0 * np.arange(NG)
    sweeps = [SweepData(elev_num=n + 1, elev_deg_mean=el, az_deg=AZ, el_deg=np.full(360, el, np.float32),
                        timestamps_utc=t0 + step_s * n + step_s * np.arange(360) / 360.0, nyquist_ms=np.full(360, 28.0, np.float32),
                        site_lat=lat, site_lon=lon, site_alt_m=alt, moments={k: moment(x) for k, x in fields(el, r).items()})
              for n, el in enumerate(tilts)]
    return DecodedRadarData(icao=icao, site_lat=lat, site_lon=lon, site_alt_m=alt, vcp=212, sweeps=sweeps, n_radials_total=360 * len(tilts),
                            min_timestamp_utc=t0, max_timestamp_utc=t0 + step_s * len(tilts))


def silent(el, r):
    return {"REF": np.full((360, r.size), np.nan)}
