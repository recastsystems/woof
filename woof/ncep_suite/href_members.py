"""Assemble HREF member frames (orchestration and download only); `woof href` calls :func:`assemble`.

For each member slot and valid hour, reads the member's wgrib2 inventory,
fetches only the needed records by HTTP byte range (merged ranges,
concurrent, rate-governed for NOMADS) and writes the records, in key
order, as WORK/members/<slot>/vHH.grib2 plus vHH.json (keys, interpolation,
fill, member forecast hour).  No GRIB decoding happens here; rw_href
decodes.  Sources and slots are data rows in woof/data/ncep_suite/href_sources.json.

    python -m woof.ncep_suite.href_members --cycle 2026110600 --hours 1-48 --work DIR \
        --slots hrrr,hrrr_lag6,fv3,fv3_lag12 [--workers 24]
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import json
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.request

SOURCES = pathlib.Path(__file__).resolve().parents[1] / "data" / "ncep_suite" / "href_sources.json"
ROOT = [""]  # --local-root, for members written on this machine


class Governor:
    """At most `per_min` requests a minute across threads (0 = unlimited)."""

    def __init__(self, per_min):
        self.gap = 60.0 / per_min if per_min else 0.0
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self):
        if not self.gap:
            return
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        if t > now:
            time.sleep(t - now)


def get(url, gov, rng=None, tries=6):
    if not url.startswith(("http://", "https://")):
        # a member written on this machine (WOOF-NAM, WOOF HiresW): same
        # inventory and byte-range contract, read from disk
        f = pathlib.Path(url)
        if not f.exists():
            return None
        with f.open("rb") as fh:
            if rng is None:
                return fh.read()
            fh.seek(rng[0])
            return fh.read() if rng[1] is None else fh.read(rng[1] - rng[0] + 1)
    for k in range(tries):
        gov.wait()
        req = urllib.request.Request(url, headers={"User-Agent": "rw-href/0.1"})
        if rng:
            req.add_header("Range", f"bytes={rng[0]}-{rng[1] if rng[1] is not None else ''}")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except Exception as e:  # network hiccup: retry with backoff
            err = e
        time.sleep(min(30, 2 ** k))
    raise RuntimeError(f"{url} {rng}: {err}")


def _sub_level(x, p):
    """{P} in a wgrib2 level text, or {P}/{Pa} (hPa/Pa) in a code selector's level value."""
    if isinstance(x, str):
        return x.replace("{Pa}", str(p * 100)).replace("{P}", str(p))
    if isinstance(x, list):
        return [_sub_level(v, p) for v in x]
    return x


def expand(src, levels):
    out = []
    for f in src["fields"]:
        if len(f) > 5:
            for p in levels[f[5]]:
                out.append([f[0].replace("{P}", str(p)), f[1], _sub_level(f[2], p), _sub_level(f[3], p), f[4]])
        else:
            out.append(f[:5])
    return out


def _scaled(scale, raw):
    """A GRIB2 scaled value (sign-magnitude integer, signed scale factor); None when missing."""
    if raw == 0xFFFFFFFF or scale == 0xFF:
        return None
    v = -(raw & 0x7FFFFFFF) if raw & 0x80000000 else raw
    sc = scale - 256 if scale > 127 else scale
    return v / (10.0 ** sc)


def header_inventory(blob):
    """(start, end, identity) of every message of a local GRIB2 file from its section 0 lengths and section 4
    headers: identity = (discipline, category, number, lt, lv, lt2, lv2, stat, fcst_time). No data is decoded."""
    out, at, n = [], 0, len(blob)
    while at + 16 <= n:
        if blob[at:at + 4] != b"GRIB":
            at += 1
            continue
        ln = int.from_bytes(blob[at + 8:at + 16], "big")
        disc = blob[at + 6]
        s = at + 16
        ident = None
        while s + 5 <= at + ln and blob[s:s + 4] != b"7777":
            sl = int.from_bytes(blob[s:s + 4], "big")
            if blob[s + 4] == 4:
                s4 = blob[s:s + sl]
                pdt = int.from_bytes(s4[7:9], "big")
                if pdt in (0, 8, 1, 11):
                    lt2 = None if s4[28] == 255 else s4[28]
                    ident = (disc, s4[9], s4[10], s4[22], _scaled(s4[23], int.from_bytes(s4[24:28], "big")),
                             lt2, _scaled(s4[29], int.from_bytes(s4[30:34], "big")) if lt2 is not None else None,
                             s4[46] if pdt == 8 else (s4[49] if pdt == 11 else None),
                             int.from_bytes(s4[18:22], "big"))
            if sl < 5:
                break
            s += sl
        out.append((at, at + ln - 1, ident))
        at += ln
    return out


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= 1e-6 * max(abs(a), abs(b), 1.0)


def code_match(ident, sel, kind):
    """sel = [d, c, p, lt, lv(, lt2, lv2)]; kind inst (no statistic) or accrun (accumulation from the start)."""
    if ident is None:
        return False
    d, c, p_, lt, lv = (float(x) if i == 4 else int(x) for i, x in enumerate(sel[:5]))
    lt2 = int(sel[5]) if len(sel) > 5 and sel[5] is not None else None
    lv2 = float(sel[6]) if len(sel) > 6 and sel[6] is not None else None
    if ident[:4] != (d, c, p_, lt) or not _same(ident[4] if ident[4] is not None else 0.0, lv):
        return False
    if lt2 is not None and (ident[5] != lt2 or not _same(ident[6], lv2)):
        return False
    if kind == "accrun":
        return ident[7] == 1 and ident[8] == 0
    return ident[7] is None


def time_texts(kind, fh):
    """wgrib2 time texts a member record of this kind can carry at forecast hour fh: inst, or accN/maxN for
    an N-hour bucket ending at fh (HREF members are hourly, acc1/max1; SREF members are 3-hourly, acc3)."""
    if kind == "inst":
        return [f"{fh} hour fcst", "anl"] if fh == 0 else [f"{fh} hour fcst"]
    stat, n = kind[:3], int(kind[3:])
    if fh < n:
        return []
    return [f"{fh - n}-{fh} hour {stat} fcst"]


def frame(slot, src, fields, keys_cfg, cyc, vh, out_dir, gov, gap):
    fh = vh + slot["lag"]
    if fh > src["max_fh"]:
        return vh, "beyond member length", 0
    ymd, hh = cyc.strftime("%Y%m%d"), cyc.strftime("%H")
    urls = {k: u.format(ymd=ymd, hh=hh, fh2=f"{fh:02d}", fh3=f"{fh:03d}", root=ROOT[0], member=slot.get("member", ""),
                    valid=(cyc + dt.timedelta(hours=fh)).strftime("%Y%m%dT%H%M%SZ"))
            for k, u in src["files"].items()}
    want = {}
    for key, fk, name, level, kind in ([] if src.get("select") == "codes" else fields):
        for tt in time_texts(kind, fh):
            want[(fk, name, level, tt)] = key
    found = {}
    if src.get("select") == "codes":
        # local files with no wgrib2 inventory: select by GRIB2 identity from a header scan
        for fk, url in urls.items():
            blob = get(url, gov)
            if blob is None:
                return vh, f"no {fk} file", 0
            inv = header_inventory(blob)
            for key, fk2, sel, _unused, kind in fields:
                if fk2 != fk or key in found:
                    continue
                for a0, a1, ident in inv:
                    if code_match(ident, sel, kind):
                        found[key] = (fk, a0, a1)
                        break
        want = {}
    for fk, url in ([] if src.get("select") == "codes" else urls.items()):
        idx = get(url + ".idx", gov)
        if idx is None:
            return vh, f"no {fk} inventory", 0
        lines = [l.split(":") for l in idx.decode().splitlines() if l.strip()]
        starts = [int(l[1]) for l in lines]
        for i, l in enumerate(lines):
            tag = (fk, l[3], l[4], l[5])
            if tag in want and want[tag] not in found:
                end = starts[i + 1] - 1 if i + 1 < len(lines) else None
                found[want[tag]] = (fk, starts[i], end)
    missing = [f[0] for f in fields if f[0] not in found]
    # merged byte ranges per file, fetched concurrently
    data = {}
    reqs = []
    for fk, url in urls.items():
        spans = sorted((s, e, k) for k, (f, s, e) in found.items() if f == fk)
        groups = []
        for s, e, k in spans:
            if groups and groups[-1][1] is not None and s - groups[-1][1] <= gap:
                groups[-1][1] = e
                groups[-1][2].append((k, s, e))
            else:
                groups.append([s, e, [(k, s, e)]])
        for s, e, ks in groups:
            reqs.append((fk, url, s, e, ks))
    with cf.ThreadPoolExecutor(8) as px:
        blobs = list(px.map(lambda q: get(q[1], gov, (q[2], q[3])), reqs))
    for (fk, url, s, e, ks), blob in zip(reqs, blobs):
        if blob is None:
            return vh, f"{fk} range gone", 0
        for k, ks_, ke in ks:
            data[k] = blob[ks_ - s:(ke - s + 1) if ke is not None else None]
    order = [f[0] for f in fields if f[0] in data]
    out = bytearray()
    for k in order:
        b = data[k]
        if b[:4] != b"GRIB":
            raise RuntimeError(f"{slot['slot']} v{vh:02d} {k}: range does not start a GRIB message")
        out += b
    nb = set(keys_cfg["neighbor"])
    meta = {"fh": fh, "cycle": cyc.strftime("%Y%m%d%H"), "missing": missing,
            "keys": [{"key": k, "interp": "neighbor" if k in nb else "bilinear",
                      **({"fill": keys_cfg["fill"][k]} if k in keys_cfg["fill"] else {})} for k in order]}
    tmp = out_dir / f"v{vh:02d}.grib2.part"
    tmp.write_bytes(out)
    tmp.rename(out_dir / f"v{vh:02d}.grib2")
    (out_dir / f"v{vh:02d}.json").write_text(json.dumps(meta))
    return vh, ("ok" if not missing else f"ok, missing {missing}"), len(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m woof.ncep_suite.href_members")
    ap.add_argument("--cycle", required=True)
    ap.add_argument("--hours", default="1-48")
    ap.add_argument("--step", type=int, default=1, help="hours between frames (SREF: 3)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--slots", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--sources", default=str(SOURCES))
    ap.add_argument("--local-root", default="", help="root of locally written members (WOOF-NAM, WOOF HiresW)")
    a = ap.parse_args(argv)
    summary = assemble(a.cycle, a.hours, a.work, a.slots.split(","), sources=a.sources, local_root=a.local_root,
                       step=a.step, workers=a.workers)
    print(json.dumps({"seconds": summary["seconds"], "GB": round(summary["bytes"] / 1e9, 2),
                      "slots": {k: (v if isinstance(v, str) else hours_read(v)) for k, v in summary["slots"].items()}}))


def hours_read(report):
    """How many hours of one slot's report hold a frame."""
    return sum(1 for status in report.values() if status.startswith("ok"))


def assemble(cycle, hours, work, slots, *, sources=SOURCES, local_root="", step=1, workers=24):
    """Write WORK/members/<slot>/vHH.grib2 for every slot and hour; returns the summary it also writes to
    WORK/fetch-<cycle>.json (slots: hour to status, or why the slot has none)."""
    ROOT[0] = str(local_root)
    cfg = json.loads(pathlib.Path(sources).read_text())
    cyc0 = dt.datetime.strptime(cycle, "%Y%m%d%H")
    h0, _, h1 = hours.partition("-")
    h0, h1 = int(h0), int(h1 or h0)
    work = pathlib.Path(work)
    jobs, govs, report = [], {}, {}
    with cf.ThreadPoolExecutor(workers) as ex:
        for name in slots:
            slot = dict(cfg["slots"][name], slot=name)
            src = cfg["sources"].get(slot["source"])
            if src is None:
                report[name] = f"source '{slot['source']}' has no member output to read yet"
                continue
            cyc = cyc0 - dt.timedelta(hours=slot["lag"])
            d = work / "members" / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "slot.json").write_text(json.dumps({"slot": name, "source": slot["source"], "cycle": cyc.strftime("%Y%m%d%H"),
                                                     "lag": slot["lag"], "label": slot["label"], "winds": src["winds"],
                                                     **({"member": slot["member"]} if "member" in slot else {}),
                                                     **({"earth_radius_m": src["earth_radius_m"]} if "earth_radius_m" in src else {})}))
            gov = govs.setdefault(slot["source"], Governor(src["rate_per_min"]))
            gap = 8_000_000 if src["rate_per_min"] else 1_000_000
            fields = expand(src, cfg["levels"])
            for vh in range(h0, h1 + 1, step):
                if (d / f"v{vh:02d}.grib2").exists():
                    report.setdefault(name, {})[f"v{vh:02d}"] = "ok, already here"
                    continue
                jobs.append((name, ex.submit(frame, slot, src, fields, cfg["keys"], cyc, vh, d, gov, gap)))
        t0 = time.time()
        total = 0
        for name, fut in jobs:
            vh, status, nb = fut.result()
            total += nb
            report.setdefault(name, {})
            if isinstance(report[name], dict):
                report[name][f"v{vh:02d}"] = status
    summary = {"cycle": cycle, "seconds": round(time.time() - t0, 1), "bytes": total, "slots": report}
    (work / f"fetch-{cycle}.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    sys.exit(main())
