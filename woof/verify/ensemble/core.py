"""verify-ensemble orchestration: members and baselines onto one lattice, observations matched, Rust scores, tables."""
from __future__ import annotations

import csv
import json
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import baselines as base_mod
from . import members as mem_mod
from . import native, obs as obs_mod

# Bumped when the gridded observation readers change what they write (cache key).
OBS_CODE = "mrms-noecho-v2"
SURFACE_VARS = ("t2", "td2", "ws10", "u10", "v10", "gust", "refc", "rain1h", "ltg3", "flash_rate", "psfc")
UNITS = {"t2": "K", "td2": "K", "ws10": "m s-1", "gust": "m s-1", "ws10_buoy": "m s-1", "pres_buoy": "Pa",
         "t": "K", "u": "m s-1", "v": "m s-1", "ws": "m s-1"}
DEFAULT_EVENTS = [
    # name, field, obs, forecast threshold, obs threshold, comparison, neighbourhood radii km, FSS windows km
    {"name": "refc_35dbz", "field": "refc", "obs": "mrms_refc", "threshold": 35.0, "obsThreshold": 35.0, "cmp": "ge",
     "radiiKm": [27.0], "fssKm": [27.0]},
    {"name": "rain1h_1mm", "field": "rain1h", "obs": "mrms_qpe01h", "threshold": 1.0, "obsThreshold": 1.0, "cmp": "ge",
     "radiiKm": [27.0], "fssKm": [27.0]},
    # Lightning: the members' LTG3 at 0.5, 1 and 2 flashes km-2 per 5 min and their flash rate (1, 10, 50 flashes per
    # hour) against at least one GOES GLM flash in the hour, NMEP within 18.52 and 9.26 km (10 and 5 nautical miles, the
    # aviation vicinity radii). HRRR's and RRFS's LTNG is the same diagnostic.
    *({"name": f"ltg3_{t:g}", "field": "ltg3", "obs": "glm_flashes", "threshold": t, "obsThreshold": 1.0, "cmp": "ge",
       "radiiKm": [18.52, 9.26], "fssKm": [27.0]} for t in (0.5, 1.0, 2.0)),
    *({"name": f"flash_rate_{t:g}", "field": "flash_rate", "obs": "glm_flashes", "threshold": t, "obsThreshold": 1.0,
       "cmp": "ge", "radiiKm": [18.52, 9.26], "fssKm": [27.0]} for t in (1.0, 10.0, 50.0)),
]
DEFAULT_POINT_EVENTS = [
    # Gust at 35, 45 and 50 kt.
    {"name": "gust_18ms", "var": "gust", "threshold": 18.0, "cmp": "ge"},
    {"name": "gust_23.1ms", "var": "gust", "threshold": 23.1, "cmp": "ge"},
    {"name": "gust_26ms", "var": "gust", "threshold": 26.0, "cmp": "ge"},
    {"name": "wind10_10ms", "var": "ws10", "threshold": 10.0, "cmp": "ge"},
]


def parse_cycle(text: str) -> datetime:
    return datetime.strptime(text[:13], "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)


class Lattice:
    def __init__(self, lat, lon, land, dx_km, work: Path):
        self.lat = np.asarray(lat, np.float32)
        self.lon = np.asarray(((np.asarray(lon, np.float64) + 180.0) % 360.0) - 180.0, np.float32)
        self.land = None if land is None else np.asarray(land, np.float32)
        self.ny, self.nx = self.lat.shape
        self.dx_km = float(dx_km)
        self.work = work
        self.lat_path = work / "lattice-lat.f32"
        self.lon_path = work / "lattice-lon.f32"
        self.land_path = work / "lattice-land.f32"
        self.lat.tofile(self.lat_path)
        self.lon.tofile(self.lon_path)
        if self.land is not None:
            self.land.tofile(self.land_path)
        self._maps = {}

    def set_land(self, land):
        self.land = np.asarray(np.where(np.isfinite(land), land, 1.0), np.float32)
        self.land.tofile(self.land_path)

    def in_box(self, la, lo, margin=0.1):
        lat0, lat1, lon0, lon1 = self.box(margin)
        return lat0 <= la <= lat1 and lon0 <= lo <= lon1

    def box(self, margin=0.0):
        return (float(self.lat.min()) - margin, float(self.lat.max()) + margin,
                float(self.lon.min()) - margin, float(self.lon.max()) + margin)

    def index_map(self, name, src, max_km=None):
        if name not in self._maps:
            path = self.work / f"map-{name}.i32"
            native.run("regrid", self.lat_path, self.lon_path, self.ny, self.nx, src, path, max_km or self.dx_km)
            self._maps[name] = np.fromfile(path, "<i4")
        return self._maps[name]

    def same_grid(self, lat, lon):
        lon = ((np.asarray(lon, np.float64) + 180.0) % 360.0) - 180.0
        return lat.shape == self.lat.shape and float(np.nanmax(np.abs(lat - self.lat))) < 1e-3 and \
            float(np.nanmax(np.abs(lon - self.lon))) < 1e-3


def _write_tsv(path: Path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")


def run(members_doc: dict, baselines_doc: dict, obs_doc: dict, out: Path, keep_fields=False, log=print) -> dict:
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    init = parse_cycle(members_doc["init"])
    hours = int(members_doc["hours"])
    valids = mem_mod.hours(init, hours)
    nl = len(valids)
    leads = list(range(hours + 1))
    missing = []
    members = mem_mod.load(members_doc, missing)
    for r in missing:
        log(f"member {r['id']} ({r['label']}): not scored, {r['reason']}")
    spec_l = members_doc.get("lattice") or {}
    if "domain" in spec_l:
        # A lattice of its own (a rectangle of dxKm cells about a centre; land from HRRR's analysis): baselines can be
        # scored with no member, and members on any grid are put on it.
        d = spec_l["domain"]
        dx = float(d.get("dxKm", 3.0))
        ny, nx = int(round(d["heightKm"] / dx)), int(round(d["widthKm"] / dx))
        y = (np.arange(ny) - (ny - 1) / 2) * dx
        x = (np.arange(nx) - (nx - 1) / 2) * dx
        lat = (d["lat"] + y / 111.32)[:, None] * np.ones((1, nx))
        lon = d["lon"] + x[None, :] / (111.32 * np.cos(np.radians(lat)))
        anchor = None
        lattice = Lattice(lat, lon, None, dx, work)
        land_src = spec_l.get("landFrom", {"source": "hrrr", "cycle": f"{init:%Y-%m-%dT%H}"})
        msgs = __import__("woof.verify.ensemble.grib", fromlist=["fetch"]).fetch(
            base_mod._url(land_src["source"], parse_cycle(land_src["cycle"]), 0), {"land": ":LAND:surface:"})
        if msgs:
            from . import grib as grib_mod
            v, _ = grib_mod.decode(msgs["land"])
            idx = lattice.index_map("lambert3km", base_mod.LAMBERT_3KM)
            lattice.set_land(np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan).reshape(ny, nx))
        log(f"lattice {ny} x {nx} at {dx:g} km about {d['lat']}, {d['lon']} (land from {land_src['source']} "
            f"{'read' if msgs else 'absent: no surface rule'}); {len(members)} members, {nl} valid hours from {init:%Y-%m-%d %HZ}")
    else:
        if not members:
            raise ValueError("no members, and no lattice domain to score baselines on")
        lattice_from = spec_l.get("member", members[0].id)
        anchor = next(m for m in members if m.id == lattice_from)
        lat, lon, land = anchor.grid()
        lattice = Lattice(lat, lon, land, getattr(anchor, "dx_km", 3.0), work)
        log(f"lattice {lattice.ny} x {lattice.nx} at {lattice.dx_km:g} km from member {anchor.id}; {len(members)} members, "
            f"{nl} valid hours from {init:%Y-%m-%d %HZ}")

    # ------------------------------------------------------------------ observations at points
    rule = obs_doc.get("surfaceRule", "nearest-land")
    match = int(obs_doc.get("matchMinutes", 15))
    edge = int(obs_doc.get("edgeCells", 10))
    max_km = float(obs_doc.get("stationMaxKm", lattice.dx_km))
    cache = work / "obs"
    cache.mkdir()
    point_obs, stations = {}, {}
    a = obs_doc.get("asos")
    if a:
        files = [Path(p) for p in a.get("csv", [])]
        if a.get("fetch"):
            files += obs_mod.fetch_asos(a["fetch"]["networks"], lattice, valids[0] - timedelta(minutes=match + 5),
                                        valids[-1] + timedelta(minutes=match + 5), cache)
        o, st = obs_mod.read_asos(files, valids, match)
        point_obs.update(o)
        stations.update({s["id"]: s for s in st if lattice.in_box(s["lat"], s["lon"])})
    r = obs_doc.get("raob")
    if r:
        files = [Path(p) for p in r.get("csv", [])]
        if r.get("fetch"):
            files += obs_mod.fetch_raob(r["fetch"]["stations"], valids[0] - timedelta(hours=1),
                                        valids[-1] + timedelta(hours=1), cache)
        o, st = obs_mod.read_raob(files, valids, obs_mod.raob_sites(r.get("sites"), cache))
        point_obs.update(o)
        stations.update({s["id"]: s for s in st})
    b = obs_doc.get("ndbc")
    if b:
        o, st = obs_mod.read_ndbc(b["files"], b["table"], valids, int(b.get("matchMinutes", 30)))
        point_obs.update(o)
        stations.update({s["id"]: s for s in st})
    obs_error = {**obs_mod.OBS_ERROR, **obs_doc.get("obsError", {})}

    # Locate every station on the lattice (Rust): surface rule for land and water sites, nearest cell for soundings.
    loc = {}
    for kind_rule, sel in ((rule, lambda s: s["kind"] != "any"), ("nearest", lambda s: s["kind"] == "any")):
        rows = [(s["id"], s["lat"], s["lon"], s["kind"]) for s in stations.values() if sel(s)]
        if not rows:
            continue
        pin, pout = work / f"stations-{kind_rule}.tsv", work / f"located-{kind_rule}.tsv"
        _write_tsv(pin, rows)
        native.run("locate", lattice.lat_path, lattice.lon_path, lattice.ny, lattice.nx, pin, pout, max_km, edge,
                   kind_rule, lattice.land_path if lattice.land is not None else "-", 1.5 * lattice.dx_km)
        for line in pout.read_text().splitlines():
            sid, j, i, d, status = line.split("\t")
            loc[sid] = (int(j), int(i), float(d) if d != "NaN" else None, status)
    with open(out / "stations.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "network", "lat", "lon", "kind", "j", "i", "distance_km", "status"])
        for sid, s in sorted(stations.items()):
            j, i, d, status = loc.get(sid, (-1, -1, None, "outside"))
            w.writerow([sid, s.get("network", ""), s["lat"], s["lon"], s["kind"], j, i, d, status])
    used = {sid: (v[0], v[1]) for sid, v in loc.items() if v[3] in ("kept", "moved")}
    upper_sites = {sid: ij for sid, ij in used.items() if stations[sid]["kind"] == "any"}
    log(f"stations: {len(stations)} read, {len(used)} scored "
        f"({sum(1 for v in loc.values() if v[3] == 'moved')} moved to the nearest cell of their own surface, "
        f"{sum(1 for v in loc.values() if v[3].startswith('dropped'))} dropped by the surface rule)")

    # ------------------------------------------------------------------ members onto the lattice
    fields_dir = work / "fields"
    fields_dir.mkdir()
    field_files = {}   # (var, member id) -> path
    upper_vals = {}    # (var, lead, station, member id) -> value
    member_rows = []
    hpa = obs_mod.UPPER_HPA
    for m in members:
        t0 = time.time()
        mlat, mlon, _ = (lattice.lat, lattice.lon, None) if m is anchor else m.grid()
        idx = None
        if not lattice.same_grid(mlat, mlon):
            mlat_p, mlon_p = work / f"src-{m.id}-lat.f32", work / f"src-{m.id}-lon.f32"
            np.asarray(mlat, np.float32).tofile(mlat_p)
            np.asarray(mlon, np.float32).tofile(mlon_p)
            idx = lattice.index_map(f"member-{m.id}", f"points|{mlat_p}|{mlon_p}", lattice.dx_km)
        # Sounding cells on the member's own grid (for column reads).
        if idx is None:
            mcells = dict(upper_sites)
        else:
            mcells = {}
            for sid, (j, i) in upper_sites.items():
                k = int(idx[j * lattice.nx + i])
                if k >= 0:
                    mcells[sid] = divmod(k, mlat.shape[1])
        cubes = {}
        have = set()
        prev_rain = None
        prev_valid = None
        for n, v in enumerate(valids):
            f = m.fields(v)
            if not f:
                continue
            have.add(n)
            if "rain1h" not in f and "rain_acc" in f:
                if prev_valid != v - timedelta(hours=1):
                    before = m.fields(v - timedelta(hours=1)) if n == 0 or prev_valid is None else {}
                    prev_rain = before.get("rain_acc")
                if prev_rain is not None:
                    f["rain1h"] = np.maximum(f["rain_acc"] - prev_rain, 0.0)
                prev_rain, prev_valid = f["rain_acc"], v
            for var in SURFACE_VARS:
                if var not in f:
                    continue
                plane = np.asarray(f[var], np.float32).ravel()
                if idx is not None:
                    plane = np.where(idx >= 0, plane[np.clip(idx, 0, None)], np.nan)
                if var not in cubes:
                    path = fields_dir / f"{m.id.replace(':', '_')}-{var}.f32"
                    cubes[var] = np.lib.format.open_memmap(path.with_suffix(".npy"), "w+", np.float32, (nl, lattice.ny * lattice.nx))
                    cubes[var][:] = np.nan
                cubes[var][n] = plane
            if mcells:
                cells = list(mcells.values())
                sids = list(mcells)
                cols = m.columns(v, cells)
                if cols:
                    rows = []
                    for var, (p, vals) in cols.items():
                        for c, sid in enumerate(sids):
                            for target in hpa:
                                rows.append((f"{var}|{target}|{sid}", target, ",".join(f"{x:.3f}" for x in p[c]),
                                             ",".join(f"{x:.5f}" for x in vals[c])))
                    cin, cout = work / "columns-in.tsv", work / "columns-out.tsv"
                    _write_tsv(cin, rows)
                    native.run("columns", cin, cout)
                    got = {}
                    for line in cout.read_text().splitlines():
                        key, val = line.split("\t")
                        var, target, sid = key.split("|")
                        got[(var, int(target), sid)] = float(val)
                    for (var, target, sid), val in got.items():
                        upper_vals[(f"{var}{target}", n, sid, m.id)] = val
                    for target in hpa:
                        for sid in sids:
                            uu, vv = got.get(("u", target, sid)), got.get(("v", target, sid))
                            if uu is not None and vv is not None:
                                upper_vals[(f"ws{target}", n, sid, m.id)] = float(np.hypot(uu, vv))
                else:
                    for (var, target), arr in m.levels(v, cells, hpa).items():
                        for c, sid in enumerate(sids):
                            upper_vals[(f"{var}{target}", n, sid, m.id)] = float(arr[c])
        for var, cube in cubes.items():
            raw = fields_dir / f"{m.id.replace(':', '_')}-{var}.f32"
            np.asarray(cube).tofile(raw)
            del cube
            raw.with_suffix(".npy").unlink()
            field_files[(var, m.id)] = raw
        member_rows.append({"id": m.id, "engine": m.engine, "label": m.label, "kind": m.kind,
                            "path": m.row.get("path"), "hours_on_window": len(have), "fields": sorted(cubes),
                            "regridded": idx is not None, "seconds": round(time.time() - t0, 1)})
        log(f"member {m.id}: {len(have)} of {nl} hours, fields {','.join(sorted(cubes))}"
            f"{' (regridded)' if idx is not None else ''}, {time.time() - t0:.1f} s")

    # ------------------------------------------------------------------ baselines
    baseline_rows = []
    baseline_groups = []
    from concurrent.futures import ThreadPoolExecutor
    lattice.index_map("lambert3km", base_mod.LAMBERT_3KM)

    import hashlib
    cache_dir = Path(obs_doc.get("baselineCache", out / "baseline-cache"))
    lattice_key = hashlib.sha256(lattice.lat.tobytes() + lattice.lon.tobytes()).hexdigest()[:16]

    def fetch(item):
        # A fetched baseline member is kept on the lattice (npz) so a rerun of the scores reads it, not the network.
        t0 = time.time()
        bid, source, cyc, number = item
        want_psfc = "pres_buoy" in point_obs
        key = hashlib.sha256(json.dumps([source, f"{cyc:%Y%m%d%H}", number, f"{init:%Y%m%d%H}", nl, lattice_key,
                                         sorted(upper_sites.items()), want_psfc]).encode()).hexdigest()[:24]
        path = cache_dir / f"{source}-{cyc:%Y%m%d%H}-{number or 0}-{key}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                cubes = {k: z[k] for k in z.files if k not in ("_upper", "_found")}
                upper = {tuple(json.loads(k)): v for k, v in json.loads(str(z["_upper"])).items()}
                found = int(z["_found"])
            return item, (cubes, upper, found), time.time() - t0
        cubes, upper, found = base_mod.fetch_member(lattice, source, cyc, number, valids, upper_sites, want_psfc=want_psfc)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(path, _upper=np.asarray(json.dumps({json.dumps(list(k)): v for k, v in upper.items()})),
                 _found=np.asarray(found), **cubes)
        return item, (cubes, upper, found), time.time() - t0

    for row in (baselines_doc or {}).get("baselines", []):
        ids = []
        with ThreadPoolExecutor(int(obs_doc.get("baselineThreads", 4))) as pool:
            fetched = list(pool.map(fetch, base_mod.expand(row, init)))
        for (bid, source, cyc, number), (cubes, upper, found), seconds in fetched:
            if not found:
                log(f"baseline {bid}: nothing posted for {source} {cyc:%Y-%m-%d %HZ} (left out)")
                baseline_rows.append({"id": bid, "source": source, "cycle": f"{cyc:%Y-%m-%dT%H}", "member": number,
                                      "hours_on_window": 0})
                continue
            for var, cube in cubes.items():
                if var in ("u10", "v10") and var not in SURFACE_VARS:
                    continue
                raw = fields_dir / f"{bid.replace(':', '_')}-{var}.f32"
                cube.astype(np.float32).tofile(raw)
                field_files[(var, bid)] = raw
            for (var, n, sid), val in upper.items():
                upper_vals[(var, n, sid, bid)] = val
            ids.append(bid)
            have = int(np.isfinite(cubes["t2"]).any(axis=(1, 2)).sum()) if "t2" in cubes else found
            baseline_rows.append({"id": bid, "source": source, "cycle": f"{cyc:%Y-%m-%dT%H}", "member": number,
                                  "hours_on_window": have, "seconds": round(seconds, 1)})
            log(f"baseline {bid}: {source} {cyc:%Y-%m-%d %HZ}, {have} of {nl} hours, {seconds:.1f} s")
        if ids:
            kind = row.get("as") or ("deterministic" if len(ids) == 1 else "ensemble")
            baseline_groups.append((row["id"], kind, ids))

    # ------------------------------------------------------------------ gridded observations
    gridded = {}
    receipts = {}
    want = {e["obs"] for e in obs_doc.get("events", DEFAULT_EVENTS)}
    mr = obs_doc.get("mrms", {})
    gl = obs_doc.get("glm", {})

    def cached(name, make):
        # Gridded observations on the lattice are kept beside the baselines so a rerun of the scores reads them.
        key = hashlib.sha256(json.dumps([name, OBS_CODE, f"{init:%Y%m%d%H}", nl, lattice_key]).encode()).hexdigest()[:24]
        path = cache_dir / f"obs-{name}-{key}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                return z["grid"], json.loads(str(z["receipt"]))
        grid, receipt = make()
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(path, grid=grid, receipt=np.asarray(json.dumps(receipt)))
        return grid, receipt

    if mr.get("fetch") and "mrms_refc" in want:
        gridded["mrms_refc"], receipts["mrms_refc"] = cached("mrms_refc", lambda: obs_mod.mrms(
            lattice, valids, "MergedReflectivityQCComposite_00.50", 300, work))
    if mr.get("fetch") and "mrms_qpe01h" in want:
        q, k = cached("mrms_qpe01h", lambda: obs_mod.mrms(lattice, valids, "MultiSensor_QPE_01H_Pass2_00.00", 60, work))
        q = q.copy()
        q[0] = np.nan  # the hour before the first valid time is outside the window
        gridded["mrms_qpe01h"], receipts["mrms_qpe01h"] = q, k
    if gl.get("fetch") and "glm_flashes" in want:
        gridded["glm_flashes"], receipts["glm_flashes"] = cached("glm_flashes", lambda: obs_mod.glm(
            lattice, valids, gl.get("satellite", "goes19"), work))
    for name, arr in gridded.items():
        arr.astype(np.float32).tofile(work / f"obs-{name}.f32")
        log(f"gridded obs {name}: {int(np.isfinite(arr).any(axis=(1, 2)).sum())} of {nl} hours")
    mask = np.zeros((lattice.ny, lattice.nx), np.float32)
    mask[edge:lattice.ny - edge, edge:lattice.nx - edge] = 1.0
    mask.tofile(work / "interior.f32")

    # ------------------------------------------------------------------ spec for the Rust scorer
    all_ids = [m.id for m in members] + [bid for _, _, ids in baseline_groups for bid in ids]
    engines = {m.id: m.engine for m in members}
    engines.update({bid: f"baseline:{g}" for g, _, ids in baseline_groups for bid in ids})
    spec = [("dims", nl, lattice.ny, lattice.nx), ("leads", ",".join(str(h) for h in leads)),
            ("seed", int(obs_doc.get("seed", 1))), ("common", "1" if obs_doc.get("commonSample") else "0")]
    spec += [("member", mid, engines[mid]) for mid in all_ids]
    name = members_doc.get("name", "ensemble")
    groups = [(name, "ensemble" if len(members) > 1 else "deterministic", [m.id for m in members])] if members else []
    by_engine = {}
    for m in members:
        by_engine.setdefault(m.engine, []).append(m.id)
    if len(by_engine) > 1:
        groups += [(f"{name} [{e}]", "ensemble" if len(ids) > 1 else "deterministic", ids) for e, ids in by_engine.items()]
    if members_doc.get("scoreMembers", len(members) <= 10) and len(members) > 1:
        groups += [(f"member {m.id}", "deterministic", [m.id]) for m in members]
    groups += baseline_groups
    for g, kind, ids in groups:
        spec.append(("group", g, kind, ",".join(ids)))
    aliases = {"ws10_buoy": "ws10", "pres_buoy": "psfc", "t2_debiased": "t2", "td2_debiased": "td2"}
    for (var, mid), path in field_files.items():
        spec.append(("field", var, mid, path))
        for alias, src in aliases.items():
            if src == var:
                spec.append(("field", alias, mid, path))
    sid_ok = set(used)
    lead_of = {v: n for n, v in enumerate(valids)}
    scored_vars = []
    for var, rows in sorted(point_obs.items()):
        base = var.rstrip("0123456789") if var[-3:].isdigit() else var
        err = obs_error.get(var, obs_error.get(base, 1.0))
        if var[-3:].isdigit():  # sounding level: member values given
            lines = []
            for v, sid, val in rows:
                if sid not in upper_sites or v not in lead_of:
                    continue
                n = lead_of[v]
                vals = [upper_vals.get((var, n, sid, mid), float("nan")) for mid in all_ids]
                lines.append((n, sid, val, *vals))
            if not lines:
                continue
            p = work / f"pointvals-{var}.tsv"
            _write_tsv(p, lines)
            spec.append(("pointvals", var, p, err, 0, UNITS.get(base, "")))
            scored_vars.append(var)
            continue
        field = aliases.get(var, var)
        if not any(k[0] == field for k in field_files):
            continue
        lines = [(lead_of[v], sid, used[sid][0], used[sid][1], val) for v, sid, val in rows
                 if sid in sid_ok and v in lead_of and np.isfinite(val)]
        if not lines:
            continue
        p = work / f"points-{var}.tsv"
        _write_tsv(p, lines)
        spec.append(("points", var, p, err, 0, UNITS.get(var, "")))
        scored_vars.append(var)
        if var in ("t2", "td2"):
            spec.append(("points", f"{var}_debiased", p, err, 1, UNITS.get(var, "")))
            scored_vars.append(f"{var}_debiased")
    for pe in obs_doc.get("pointEvents", DEFAULT_POINT_EVENTS):
        if pe["var"] in scored_vars:
            spec.append(("pointevent", pe["name"], pe["var"], pe["threshold"], pe.get("cmp", "ge")))
    events_skipped = []
    for ev in obs_doc.get("events", DEFAULT_EVENTS):
        if ev["obs"] not in gridded or not any(k[0] == ev["field"] for k in field_files):
            continue
        # The Rust scorer leaves an event out of any group with a member that lacks its field: say which.
        lacking = [m.id for m in members if (ev["field"], m.id) not in field_files]
        if lacking:
            events_skipped.append({"event": ev["name"], "field": ev["field"], "members_lacking": lacking})
            log(f"event {ev['name']}: members {','.join(lacking)} carry no {ev['field']}; every group holding one "
                f"of them is not scored on it")
        radii = ",".join(str(max(0, int(round(r / lattice.dx_km)))) for r in ev.get("radiiKm", []))
        sizes = ",".join(str(max(1, int(round(s / lattice.dx_km))) | 1) for s in ev.get("fssKm", []))
        spec.append(("event", ev["name"], ev["field"], work / f"obs-{ev['obs']}.f32", ev["threshold"],
                     ev.get("obsThreshold", ev["threshold"]), ev.get("cmp", "ge"), radii, sizes, work / "interior.f32"))
    spec_path = work / "spec.tsv"
    _write_tsv(spec_path, spec)
    raw_scores = work / "scores-raw.json"
    t0 = time.time()
    native.run("score", spec_path, raw_scores)
    score_seconds = time.time() - t0
    scores = json.loads(raw_scores.read_text())
    doc = {
        "schema": "gpuwm.verify-ensemble.v1",
        "name": name, "init": f"{init:%Y-%m-%dT%H}", "hours": hours,
        "lattice": {"ny": lattice.ny, "nx": lattice.nx, "dx_km": lattice.dx_km,
                    "from": anchor.id if anchor is not None else {"domain": spec_l["domain"]},
                    "box": lattice.box(), "edge_cells": edge},
        "members": member_rows, "members_missing": missing, "events_skipped": events_skipped,
        "baselines": baseline_rows,
        "groups": scores["groups"],
        "observations": {"stations_read": len(stations), "stations_scored": len(used), "surface_rule": rule,
                         "match_minutes": match, "obs_error": obs_error, "point_vars": scored_vars,
                         "gridded": {k: (v if isinstance(v, dict) else [x for x in v]) for k, v in receipts.items()},
                         "common_sample": bool(obs_doc.get("commonSample"))},
        "events": [e for e in obs_doc.get("events", DEFAULT_EVENTS)],
        "point_events": obs_doc.get("pointEvents", DEFAULT_POINT_EVENTS),
        "method": {
            "spread": "sqrt(mean ensemble variance, ddof 1); spread_obs adds the observation error in quadrature",
            "spread_error_ratio": "spread_obs / RMSE of the ensemble mean",
            "spread_error_ratio_corrected": "sqrt((N+1)/N spread^2 + obs_error^2) / RMSE: 1 for a reliable ensemble",
            "crps": "empirical-distribution CRPS; crps_fair uses N(N-1) for the member-pair term",
            "rank": "N+1 bins; members perturbed by N(0, obs_error) before ranking (Hamill 2001); ties random; seeded",
            "debiased": "each engine's mean error over the whole sample removed from its members (in-sample)",
            "nmep": "event probability = share of members with the event anywhere in a (2r+1)^2 square of cells; "
                    "observed = the event anywhere in the same square; Brier, reliability (11 bins), ROC (101 levels)",
            "fss": "square windows; efss = neighbourhood ensemble probability against observed fractions; "
                   "dispersion_fss = members against each other",
            "station": "nearest lattice cell within stationMaxKm, more than edgeCells inside; nearest-land moves a "
                       "land station on a water cell (or a buoy on a land cell) to the nearest cell of its own surface "
                       "within 1.5 dx, else drops it",
        },
        "seconds": {"total": round(time.time() - started, 1), "rust_score": round(score_seconds, 2)},
    }
    (out / "scores.json").write_text(json.dumps(doc, indent=1, default=str))
    from . import tables
    tables.write(doc, out)
    if not keep_fields:
        shutil.rmtree(fields_dir, ignore_errors=True)
        for p in work.glob("obs-*.f32"):
            p.unlink()
        for p in work.glob("glm-flashes.tsv"):
            p.unlink()
    log(f"scores: {out / 'scores.json'} ({time.time() - started:.1f} s; Rust scoring {score_seconds:.2f} s)")
    return doc
