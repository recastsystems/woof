"""Member readers: each gives its grid and, by valid time, the 2-D fields the scores use.

Kinds (LIST.json ``members[].kind``):

- ``wrfout``: a folder of ``wrfout_d01_*`` histories (a WOOF-ArWen member, or a member's ``wrfout/`` kept by
  ``woof go --members N --keep-member-files``).
- ``pool``: a member's pool folder on the roster lattice (roster contract ``members/<row id>/pool/``): one NetCDF file
  per valid time, XLAT/XLONG (2-D, or 1-D lat/lon), and fields under the collector's names (``temperature2``,
  ``dewpoint2``, ``wind10``, ``u10``, ``v10``, ``gust``, ``refl``, ``rain_total``, ``qpf_1h``, ``ltg3``, ``psfc``,
  ``t850``/``u850``/``v850`` ...) or the wrfout names (T2, Q2, PSFC, U10, V10, REFL_10CM, RAINNC ...).
- ``npz-extract``: one .npz of arrays (lat, lon, land, hgt, times, t2, td2, ws10, refc, rain).

``expand`` entries of kind ``ensemble-run`` list every member of a ``woof go --members N --keep-member-files`` run
folder (``run/members/member-NNNN/wrfout``).

Every reader aligns members by valid time, so a member from an earlier cycle (a lagged member) is scored on the hours
it shares with the product window: no lead offset is ever added by hand.
"""
from __future__ import annotations

import glob
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from woof.ensemble.gust import INPUTS as GUST_INPUTS, OPTIONAL as GUST_OPTIONAL, host_gust
from woof.io.netcdf_serialization import netcdf4_session

RCP = 287.04 / 1004.5
#: The model's ground (m) under the names the member files give it.
TERRAIN_NAMES = ("HGT", "hgt", "terrain", "orography")
TIME_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})[_T](\d{2})[:_](\d{2})[:_](\d{2})")


def parse_time(text: str) -> datetime:
    m = TIME_RE.search(text)
    if m:
        return datetime(*map(int, m.groups()), tzinfo=timezone.utc)
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})[_T](\d{2})", text)
    if m:
        return datetime(*map(int, m.groups()), tzinfo=timezone.utc)
    raise ValueError(f"no time in {text!r}")


def td_from_q(q, p, t=None):
    """2 m dew point (K) from the mixing ratio and pressure, never above the 2 m temperature ``t`` (K) of the same air."""
    q = np.clip(np.asarray(q, np.float64), 1e-7, None)
    e = q * np.asarray(p, np.float64) / (0.622 + q) / 100.0
    ln = np.log(e / 6.112)
    td = (243.5 * ln / (17.67 - ln) + 273.15).astype(np.float32)
    return td if t is None else np.where(td > t, np.asarray(t, np.float32), td)


class Member:
    kind = "?"

    def __init__(self, row: dict):
        self.id = row["id"]
        self.engine = row.get("engine", "")
        self.label = row.get("label", self.id)
        self.row = row

    def grid(self):  # lat, lon, land (or None)
        raise NotImplementedError

    def terrain(self):
        """The model's ground (m) on the member's grid, or None when its files carry none."""
        return None

    def valid_times(self):
        raise NotImplementedError

    def fields(self, valid: datetime) -> dict:
        raise NotImplementedError

    def columns(self, valid: datetime, cells) -> dict:
        """{var: (pressure Pa [ncell, nz], values [ncell, nz])} for var in t, u, v; {} when the member has none."""
        return {}

    def levels(self, valid: datetime, cells, hpa) -> dict:
        """Pressure-level values the member carries as 2-D fields: {(var, hpa): values at cells}."""
        return {}


class WrfoutMember(Member):
    kind = "wrfout"

    def __init__(self, row):
        super().__init__(row)
        path = Path(row["path"])
        files = sorted(glob.glob(str(path / "wrfout_d0*"))) if path.is_dir() else sorted(glob.glob(str(path)))
        if not files:
            raise FileNotFoundError(f"member {self.id}: no wrfout files at {path}")
        self.files = {parse_time(os.path.basename(f)): f for f in files}

    def _open(self, valid):
        import netCDF4
        f = self.files.get(valid)
        return None if f is None else netCDF4.Dataset(f)

    @netcdf4_session()
    def grid(self):
        d = self._open(min(self.files))
        try:
            g = lambda n: np.asarray(d.variables[n][0], np.float32)  # noqa: E731
            land = g("LANDMASK") if "LANDMASK" in d.variables else None
            if land is not None and "LAKEMASK" in d.variables:
                land = np.where(g("LAKEMASK") > 0.5, 0.0, land).astype(np.float32)
            self.dx_km = float(getattr(d, "DX", 3000.0)) / 1000.0
            return g("XLAT"), g("XLONG"), land
        finally:
            d.close()

    @netcdf4_session()
    def terrain(self):
        d = self._open(min(self.files))
        try:
            return np.asarray(d.variables["HGT"][0], np.float32) if "HGT" in d.variables else None
        finally:
            d.close()

    def valid_times(self):
        return sorted(self.files)

    @netcdf4_session()
    def fields(self, valid):
        d = self._open(valid)
        if d is None:
            return {}
        try:
            v = d.variables
            g = lambda n: np.asarray(v[n][0], np.float32)  # noqa: E731
            out = {"t2": g("T2"), "td2": td_from_q(g("Q2"), g("PSFC"), g("T2")), "psfc": g("PSFC")}
            u, w = g("U10"), g("V10")
            if "COSALPHA" in v:
                ca, sa = g("COSALPHA"), g("SINALPHA")
                u, w = u * ca - w * sa, w * ca + u * sa
            out.update(u10=u, v10=w, ws10=np.hypot(u, w))
            if "REFL_10CM" in v:
                out["refc"] = np.asarray(v["REFL_10CM"][0], np.float32).max(axis=0)
            from woof.core.bucket_totals import refill_dataset
            rain = refill_dataset(d, "RAINNC", g("RAINNC")) if "RAINNC" in v else None
            if rain is not None:
                for extra in ("RAINC", "RAINSH"):
                    if extra in v:
                        rain = rain + refill_dataset(d, extra, g(extra))
                out["rain_acc"] = rain
            # Interval maxima (LTG3_MAX) are zero in a run's first history: no interval has passed.
            started = "XTIME" in v and float(np.asarray(v["XTIME"][:]).ravel()[0]) <= 0.0
            if "LTG3_MAX" in v and not started:
                out["ltg3"] = g("LTG3_MAX")
            # Gust: the file's own GUST, else the model's gust made from its columns by the formula of the gust maps
            # (woof.ensemble.gust). A file with neither has no gust to score: the hourly maximum 10 m wind is a
            # sustained wind, and is never scored as one (docs/ensemble-output-contract.md).
            if "GUST" in v:
                out["gust"] = g("GUST")
            elif all(name in v for name in GUST_INPUTS):
                made = host_gust({name: g(name) for name in GUST_INPUTS + GUST_OPTIONAL if name in v})
                if made is not None:
                    out["gust"] = made
            if "IC_FLASHRATE" in v or "CG_FLASHRATE" in v:
                fr = sum(g(n) for n in ("IC_FLASHRATE", "CG_FLASHRATE") if n in v)
                out["flash_rate"] = (fr * 3600.0).astype(np.float32)
            return out
        finally:
            d.close()

    @netcdf4_session()
    def columns(self, valid, cells):
        d = self._open(valid)
        if d is None or not cells:
            return {}
        try:
            v = d.variables
            js = np.array([c[0] for c in cells])
            is_ = np.array([c[1] for c in cells])
            col = lambda n: np.asarray(v[n][0], np.float64)[:, js, is_].T  # noqa: E731  [ncell, nz]
            p = col("P") + col("PB")
            t = (col("T") + 300.0) * (p / 1e5) ** RCP
            uu = np.asarray(v["U"][0], np.float64)
            vv = np.asarray(v["V"][0], np.float64)
            u = 0.5 * (uu[:, js, is_] + uu[:, js, is_ + 1]).T
            w = 0.5 * (vv[:, js, is_] + vv[:, js + 1, is_]).T
            if "COSALPHA" in v:
                ca = np.asarray(v["COSALPHA"][0], np.float64)[js, is_][:, None]
                sa = np.asarray(v["SINALPHA"][0], np.float64)[js, is_][:, None]
                u, w = u * ca - w * sa, w * ca + u * sa
            return {"t": (p, t), "u": (p, u), "v": (p, w)}
        finally:
            d.close()


POOL_NAMES = {
    "t2": ("temperature2", "T2", "t2"), "td2": ("dewpoint2", "td2"), "ws10": ("wind10", "ws10"),
    "u10": ("u10", "U10"), "v10": ("v10", "V10"), "gust": ("gust", "GUST"),
    "refc": ("refl", "refc", "REFC"), "rain_acc": ("rain_total", "rain_acc"), "rain1h": ("qpf_1h", "rain1h"),
    "ltg3": ("ltg3", "LTG3_MAX", "lightning_threat_3"), "psfc": ("psfc", "PSFC"),
}


class PoolMember(Member):
    """Pool frames on the roster lattice: NetCDF (XLAT/XLONG, valid_time attribute) or .npz (latitude, longitude,
    dx_m, valid_time or a time in the file name), fields under the collector's or the WRF names."""
    kind = "pool"

    def __init__(self, row):
        super().__init__(row)
        root = Path(row["path"])
        self.files = {}
        self.coordinates = None
        # woof's member pool (gpuwm.member-pool.v1, written by the regional roster door): frames listed in pool.json,
        # the lattice's XLAT/XLONG once in coordinates.nc, not in each frame.
        index = root / "pool.json"
        doc = {}
        if index.is_file():
            import json
            doc = json.loads(index.read_text())
        frames = doc.get("frames") or []
        if isinstance(doc.get("coordinates"), dict):
            self.coordinates = root / doc["coordinates"]["path"]
        if frames and all(isinstance(r, dict) and "path" in r for r in frames):
            for r in frames:
                self.files[parse_time(str(r["valid_time"]))] = str(root / r["path"])
            self._cache = (None, None)
            return
        files = sorted(glob.glob(str(root / "*.nc"))) + sorted(glob.glob(str(root / "*.npz")))
        if self.coordinates is not None:
            files = [f for f in files if Path(f) != self.coordinates]
        if not files:
            raise FileNotFoundError(f"member {self.id}: no pool frames (*.nc, *.npz) in {root}")
        for f in files:
            t = None
            if f.endswith(".npz"):
                with np.load(f, allow_pickle=False) as z:
                    if "valid_time" in z.files:
                        t = str(z["valid_time"])
            else:
                import netCDF4
                with netcdf4_session(), netCDF4.Dataset(f) as d:
                    t = getattr(d, "valid_time", None)
                    if t is None and "Times" in d.variables:
                        t = b"".join(np.asarray(d.variables["Times"][0])).decode()
            self.files[parse_time(str(t) if t is not None else os.path.basename(f))] = f
        self._cache = (None, None)

    def _frame(self, valid):
        if self._cache[0] == valid:
            return self._cache[1]
        f = self.files.get(valid)
        if f is None:
            return None
        if f.endswith(".npz"):
            with np.load(f, allow_pickle=False) as z:
                data = {k: np.asarray(z[k]) for k in z.files}
        else:
            import netCDF4
            with netcdf4_session(), netCDF4.Dataset(f) as d:
                data = {k: np.asarray(d.variables[k][:]).squeeze() for k in d.variables
                        if d.variables[k].dtype.kind == "f"}
                # Run totals with what a run with bucket_mm emptied into its counters.
                from woof.core.bucket_totals import MM, refill_dataset
                for k in MM.keys() & data.keys():
                    data[k] = refill_dataset(d, k, data[k], record=slice(None))
                for attr in ("grid_spacing_m", "DX"):
                    if hasattr(d, attr):
                        data["dx_m"] = np.asarray(float(getattr(d, attr)))
        self._cache = (valid, data)
        return data

    def grid(self):
        data = self._frame(min(self.files))
        if self.coordinates is not None and not any(k in data for k in ("XLAT", "latitude", "lat")):
            import netCDF4
            with netcdf4_session(), netCDF4.Dataset(self.coordinates) as d:
                data = {**data, "XLAT": np.asarray(d.variables["XLAT"][:]).squeeze(),
                        "XLONG": np.asarray(d.variables["XLONG"][:]).squeeze()}
        lat = next(data[k] for k in ("XLAT", "latitude", "lat") if k in data).astype(np.float32)
        lon = next(data[k] for k in ("XLONG", "longitude", "lon") if k in data).astype(np.float32)
        if lat.ndim == 1:
            lon, lat = np.meshgrid(lon, lat)
        land = next((data[k].astype(np.float32) for k in ("LANDMASK", "land", "landmask") if k in data), None)
        self.dx_km = float(data["dx_m"]) / 1000.0 if "dx_m" in data else float(self.row.get("dxKm", 3.0))
        return lat, lon, land

    def terrain(self):
        data = self._frame(min(self.files))
        name = next((k for k in TERRAIN_NAMES if k in data and np.ndim(data[k]) == 2), None)
        if name is not None:
            return np.asarray(data[name], np.float32)
        if self.coordinates is None:
            return None
        import netCDF4
        with netcdf4_session(), netCDF4.Dataset(self.coordinates) as d:
            return np.asarray(d.variables["HGT"][:], np.float32).squeeze() if "HGT" in d.variables else None

    def valid_times(self):
        return sorted(self.files)

    def fields(self, valid):
        data = self._frame(valid)
        if data is None:
            return {}
        out = {}
        for key, names in POOL_NAMES.items():
            for n in names:
                if n in data and np.ndim(data[n]) == 2:
                    out[key] = np.asarray(data[n], np.float32)
                    break
        if "rain_acc" not in out and "RAINNC" in data:
            out["rain_acc"] = (data["RAINNC"] + data.get("RAINC", 0.0) + data.get("RAINSH", 0.0)).astype(np.float32)
        if "td2" not in out and "Q2" in data and "PSFC" in data:
            out["td2"] = td_from_q(data["Q2"], data["PSFC"], out.get("t2"))
        if "u10" in out and "v10" in out and "ws10" not in out:
            out["ws10"] = np.hypot(out["u10"], out["v10"])
        if "refc" not in out and "REFL_10CM" in data:
            out["refc"] = np.asarray(data["REFL_10CM"], np.float32).max(axis=0)
        if "IC_FLASHRATE" in data or "CG_FLASHRATE" in data:
            out["flash_rate"] = ((data.get("IC_FLASHRATE", 0.0) + data.get("CG_FLASHRATE", 0.0)) * 3600.0).astype(np.float32)
        elif "flash_rate" in data:
            out["flash_rate"] = np.asarray(data["flash_rate"], np.float32)
        return out

    def levels(self, valid, cells, hpa):
        data = self._frame(valid) or {}
        out = {}
        for var in ("t", "u", "v"):
            for p in hpa:
                a = data.get(f"{var}{p}")
                if a is not None and np.ndim(a) == 2:
                    out[(var, p)] = np.array([a[j, i] for j, i in cells], np.float64)
        return out


class NpzExtractMember(Member):
    kind = "npz-extract"

    def __init__(self, row):
        super().__init__(row)
        self.z = np.load(row["path"])
        self.times = {parse_time(str(t)): k for k, t in enumerate(self.z["times"])}

    def grid(self):
        lat = self.z["lat"]
        self.dx_km = float(self.row.get("dxKm", 3.0))
        return lat.astype(np.float32), self.z["lon"].astype(np.float32), (self.z["land"].astype(np.float32)
                                                                          if "land" in self.z.files else None)

    def terrain(self):
        return next((self.z[k].astype(np.float32) for k in TERRAIN_NAMES if k in self.z.files), None)

    def valid_times(self):
        return sorted(self.times)

    def fields(self, valid):
        k = self.times.get(valid)
        if k is None:
            return {}
        out = {n: self.z[n][k].astype(np.float32) for n in ("t2", "td2", "ws10", "refc") if n in self.z.files}
        if "rain" in self.z.files:
            out["rain_acc"] = self.z["rain"][k].astype(np.float32)
        return out


KINDS = {"wrfout": WrfoutMember, "pool": PoolMember, "npz-extract": NpzExtractMember}


def expand(entry: dict) -> list[dict]:
    """Rows for every member of a ``woof go --members N --keep-member-files`` run folder."""
    root = Path(entry["path"])
    dirs = sorted(glob.glob(str(root / "**" / "members" / "member-*" / "wrfout"), recursive=True))
    dirs = [d for d in dirs if ".ensemble-resume" not in d]
    rows = []
    for d in dirs:
        name = Path(d).parent.name
        rows.append({"id": f"{entry.get('prefix', '')}{name.replace('member-', 'm')}", "engine": entry.get("engine", ""),
                     "kind": "wrfout", "path": d, "label": f"{entry.get('label', '')} {name}".strip()})
    if not rows:
        raise FileNotFoundError(f"ensemble-run {root}: no members/member-*/wrfout folders (was it run with --keep-member-files?)")
    return rows


def expand_roster(entry: dict) -> list[dict]:
    """Rows for a roster run (gpuwm.roster.v1): each row's ``members/<row id>/pool`` (or ``wrfout``) in the run folder;
    a reuse row (``engine: reuse``, ``from: {cycleLagHours, row}``) reads that row of the earlier run named by
    ``previous`` (the run of cycle C - cycleLagHours), aligned by valid time like every member."""
    import json
    roster = json.loads(Path(entry["roster"]).read_text())
    run = Path(entry["path"])
    previous = Path(entry["previous"]) if entry.get("previous") else None
    rows = []
    for r in roster["rows"]:
        rid, engine, root = r["id"], r.get("engine", ""), run
        if engine == "reuse":
            src = (r.get("from") or {}).get("row")
            if previous is None or not src:
                # Recorded, not dropped unseen: the group is scored with one member fewer and scores.json says so.
                rows.append({"id": rid, "kind": "missing", "label": r.get("label", rid),
                             "reason": "reuse row: no previous run named" if previous is None else "reuse row names no row"})
                continue
            # The reused member is the same model as the row it repeats (its engine's bias is removed with it).
            root = previous
            engine = next((x.get("engine", "") for x in roster["rows"] if x["id"] == src), "")
            rid_dir = src
        else:
            rid_dir = rid
        folder = root / "members" / rid_dir
        kind, path = ("pool", folder / "pool") if (folder / "pool").is_dir() else ("wrfout", folder / "wrfout")
        if not path.exists():
            rows.append({"id": rid, "kind": "missing", "label": r.get("label", rid),
                         "reason": f"no pool or wrfout folder at {folder}"})
            continue
        rows.append({"id": rid, "engine": engine, "kind": kind, "path": str(path), "label": r.get("label", rid)})
    if not any(r["kind"] != "missing" for r in rows):
        raise FileNotFoundError(f"roster run {run}: no members/<row id>/pool or wrfout folders")
    return rows


def load(doc: dict, missing: list | None = None) -> list[Member]:
    """Members of LIST.json; roster rows with nothing to read are appended to ``missing`` (id, label, reason)."""
    rows = list(doc.get("members", []))
    for e in doc.get("expand", []):
        rows += expand_roster(e) if e.get("kind") == "roster-run" else expand(e)
    seen = set()
    out = []
    for r in rows:
        if r["id"] in seen:
            raise ValueError(f"member id {r['id']} repeated")
        seen.add(r["id"])
        if r.get("kind") == "missing":
            if missing is not None:
                missing.append({k: r[k] for k in ("id", "label", "reason")})
            continue
        out.append(KINDS[r.get("kind", "wrfout")](r))
    return out


def hours(init: datetime, n: int) -> list[datetime]:
    return [init + timedelta(hours=h) for h in range(n + 1)]
