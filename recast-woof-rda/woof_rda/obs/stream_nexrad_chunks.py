#!/usr/bin/env python3
"""Part 1: Super-Low-Latency Live Multi-Radar WSR-88D Level-II Chunk Streaming Ingestor.

Queries AWS Open Data public unsigned HTTPS:
    https://unidata-nexrad-level2-chunks.s3.amazonaws.com/?list-type=2&prefix=<site>/

Features:
  - Automatic multi-radar site selection for any (lat_c, lon_c, radius_km) box
    (for Central AL KBMX: KBMX, KHTX, KGWX, KMXX, KDGX, KOHX, KFFC, KEOX, KMOB)
  - Fast contiguous-run active volume discovery (< 0.5 s/site, handles 999 -> 1 wrap-around)
  - Concurrent 16-32 HTTP worker pool with keep-alive & retries (works around slow single TCP streams)
  - Live arrival polling for newly published BZIP2 Message Type 31 radial chunks
  - Exact end-to-end wall-clock latency breakdown per arriving chunk:
      * aws_pub_delay_s = t_fetch_start - sweep_timestamp_utc
      * fetch_s = t_fetch_done - t_fetch_start
      * decode_s = t_decode_done - t_fetch_done
      * qc_dealias_obs_s = t_obs_done - t_decode_done
      * total_sweep_to_4dvar_ready_s = t_obs_done - sweep_timestamp_utc
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .level2_decoder import DecodedRadarData, decode_nexrad_bytes
from .nexrad_sites import KBMX_NINE_RADARS, NEXRAD_SITES, find_covering_radars
from .radar_3d_obs_builder import (
    GridSpec3D,
    WindBackground3D,
    build_multi_radar_3d_obs,
    write_radar_obs_bundle,
)

BUCKET = "unidata-nexrad-level2-chunks"
S3_BASE = f"https://{BUCKET}.s3.amazonaws.com"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def make_http_session(pool_size: int = 32) -> requests.Session:
    sess = requests.Session()
    retry = Retry(total=3, backoff_factor=0.25, status_forcelist=(429, 500, 502, 503, 504))
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=retry)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "woof-low-latency-radar/1.0"})
    return sess


def _parse_iso_utc(s: str) -> float:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _s3_list_xml(sess: requests.Session, prefix: str, delimiter: str = "", max_keys: int = 1000, timeout: float = 12.0) -> ET.Element:
    params = {"list-type": "2", "prefix": prefix, "max-keys": str(max_keys)}
    if delimiter:
        params["delimiter"] = delimiter
    url = f"{S3_BASE}/?{urllib.parse.urlencode(params)}"
    resp = sess.get(url, timeout=timeout)
    resp.raise_for_status()
    return ET.fromstring(resp.content)


def discover_active_volume(sess: requests.Session, site: str) -> Tuple[str, int, List[Tuple[str, str, int]]]:
    """Locate the currently streaming volume number for `site` in ~0.3-1.5 s (handles 999->1 wrap)."""
    root = _s3_list_xml(sess, f"{site}/", delimiter="/", max_keys=1000)
    vols: List[int] = []
    for el in root.findall(".//s3:CommonPrefixes/s3:Prefix", S3_NS):
        txt = (el.text or "").strip("/")
        parts = txt.split("/")
        if len(parts) == 2 and parts[1].isdigit():
            vols.append(int(parts[1]))
    if not vols:
        raise RuntimeError(f"No live volume prefixes found for {site}")
    vols.sort()

    # Candidate active volumes are endpoints of contiguous integer runs (plus last 2 and +1 rollover)
    cands: List[int] = []
    for i in range(len(vols)):
        if i == len(vols) - 1 or vols[i + 1] - vols[i] > 1:
            cands.append(vols[i])
    for v in vols[-2:]:
        if v not in cands:
            cands.append(v)
    # Also probe (v % 999) + 1 for every candidate in case a brand-new volume just began.
    extra = []
    for v in cands:
        nv = (v % 999) + 1
        if nv not in cands and nv not in extra:
            extra.append(nv)
    cands = cands + extra

    best_lm = ""
    best_vol = vols[-1]
    best_chunks: List[Tuple[str, str, int]] = []
    for v in reversed(cands):
        pref = f"{site}/{v}/"
        vroot = _s3_list_xml(sess, pref, max_keys=250)
        chunks = []
        for c in vroot.findall(".//s3:Contents", S3_NS):
            k = c.find("s3:Key", S3_NS).text
            lm = c.find("s3:LastModified", S3_NS).text
            sz = int(c.find("s3:Size", S3_NS).text)
            chunks.append((lm, k, sz))
        if not chunks:
            continue
        chunks.sort()
        lm_max = chunks[-1][0]
        if lm_max > best_lm:
            best_lm = lm_max
            best_vol = v
            best_chunks = chunks
            # Only early-exit if this volume is actively streaming (not ended with -E) and fresh (< 45s)
            if (not chunks[-1][1].endswith("-E")) and (time.time() - _parse_iso_utc(lm_max) < 45.0):
                break

    return site, best_vol, best_chunks


def list_volume(sess: requests.Session, site: str, vol: int) -> List[Tuple[str, str, int]]:
    """(published, key, bytes) of every part of one volume, oldest first."""
    vroot = _s3_list_xml(sess, f"{site}/{vol}/", max_keys=250)
    return sorted((c.find("s3:LastModified", S3_NS).text, c.find("s3:Key", S3_NS).text, int(c.find("s3:Size", S3_NS).text))
                  for c in vroot.findall(".//s3:Contents", S3_NS))


def poll_site_volume(sess: requests.Session, site: str, vol: int) -> Tuple[str, int, List[Tuple[str, str, int]]]:
    """Fast poll of active volume (and next volume if current ended with -E)."""
    chunks = list_volume(sess, site, vol)
    next_vol = (vol % 999) + 1
    if chunks and chunks[-1][1].endswith("-E"):
        next_chunks = list_volume(sess, site, next_vol)
        if next_chunks:
            return site, next_vol, next_chunks
    elif not chunks:
        next_chunks = list_volume(sess, site, next_vol)
        if next_chunks:
            return site, next_vol, next_chunks
    return site, vol, chunks


def fetch_and_process_chunk(
    sess: requests.Session,
    site: str,
    key: str,
    last_modified: str,
    size_bytes: int,
    out_dir: Path,
) -> Dict[str, Any]:
    """Fetch one live chunk, decode Msg31, run QC+dealias+grouped NetCDF4 obs write, and measure exact latency."""
    t_fetch_start = time.time()
    url = f"{S3_BASE}/{key}"
    resp = sess.get(url, timeout=15.0)
    resp.raise_for_status()
    raw = resp.content
    t_fetch_done = time.time()

    dec = decode_nexrad_bytes(raw, moments=("REF", "VEL", "SW", "RHO"), fallback_icao=site, decompress_workers=2)
    t_decode_done = time.time()

    if dec.n_radials_total == 0 or dec.max_timestamp_utc <= 0:
        return {
            "site": site,
            "key": key,
            "size_bytes": len(raw),
            "s3_last_modified": last_modified,
            "n_radials": 0,
            "is_metadata_or_start_only": True,
            "fetch_s": round(t_fetch_done - t_fetch_start, 4),
            "decode_s": round(t_decode_done - t_fetch_done, 4),
        }

    # Build a local 230 km domain centered on this radar for instant chunk-to-obs conversion
    slat, slon = dec.site_lat, dec.site_lon
    grid = GridSpec3D(
        south=slat - 2.3, north=slat + 2.3,
        west=slon - 2.7, east=slon + 2.7,
        dx_km=3.0, dz_m=500.0, dt_sec=120,
    )
    res = build_multi_radar_3d_obs(
        [dec],
        grid=grid,
        t_start_utc=dec.min_timestamp_utc - 10.0,
        t_end_utc=dec.max_timestamp_utc + 10.0,
        wind_bg=None,  # automatic VAD
        min_gates_z=1,
        min_gates_vr=1,
        build_clear_air=False,
    )
    t_qc_dealias_done = time.time()

    chunk_tag = Path(key).name
    obs_info = write_radar_obs_bundle(res, out_dir / "live_chunks_obs" / site, prefix=chunk_tag)
    t_obs_done = time.time()

    sweep_ts = dec.max_timestamp_utc
    lm_ts = _parse_iso_utc(last_modified)
    return {
        "site": site,
        "key": key,
        "size_bytes": len(raw),
        "n_radials": dec.n_radials_total,
        "n_sweeps_in_chunk": len(dec.sweeps),
        "elev_deg": [round(sw.elev_deg_mean, 2) for sw in dec.sweeps],
        "vcp": dec.vcp,
        "sweep_timestamp_utc": dt.datetime.fromtimestamp(sweep_ts, dt.timezone.utc).isoformat(),
        "s3_last_modified_utc": last_modified,
        "t_fetch_start_utc": dt.datetime.fromtimestamp(t_fetch_start, dt.timezone.utc).isoformat(),
        "t_obs_done_utc": dt.datetime.fromtimestamp(t_obs_done, dt.timezone.utc).isoformat(),
        "s3_publish_lag_s": round(lm_ts - sweep_ts, 3),
        "aws_pub_plus_poll_delay_s": round(t_fetch_start - sweep_ts, 3),
        "fetch_s": round(t_fetch_done - t_fetch_start, 4),
        "decode_s": round(t_decode_done - t_fetch_done, 4),
        "qc_dealias_s": round(t_qc_dealias_done - t_decode_done, 4),
        "obs_write_s": round(t_obs_done - t_qc_dealias_done, 4),
        "pipeline_compute_s": round(t_obs_done - t_fetch_start, 4),
        "total_sweep_to_4dvar_ready_s": round(t_obs_done - sweep_ts, 3),
        "obs_counts": obs_info["counts"],
        "dealiasing": {
            "n_gates_vr_qc_pass": res["dealiasing"]["n_gates_vr_qc_pass"],
            "n_gates_vr_unfolded_bg": res["dealiasing"]["n_gates_vr_unfolded_bg"],
            "n_gates_vr_unfolded_spatial": res["dealiasing"]["n_gates_vr_unfolded_spatial"],
            "nyquist_min_ms": res["dealiasing"]["nyquist_min_ms"],
            "nyquist_max_ms": res["dealiasing"]["nyquist_max_ms"],
        },
        "obs_paths": obs_info["paths"],
        "is_metadata_or_start_only": False,
    }


def run_live_stream_benchmark(
    sites: Sequence[str],
    out_dir: Path,
    duration_sec: float = 45.0,
    poll_interval_sec: float = 2.0,
    workers: int = 24,
) -> Dict[str, Any]:
    """Stream real-time incoming Level-II chunks across multiple radars and measure exact live latency."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = make_http_session(pool_size=max(32, workers))

    t0_disc = time.time()
    print(f"[stream] Discovering active live volumes across {len(sites)} radars: {list(sites)} ...", flush=True)
    active_vols: Dict[str, int] = {}
    seen_keys: Dict[str, set] = {}
    initial_latest: Dict[str, Tuple[str, str, int]] = {}

    with cf.ThreadPoolExecutor(max_workers=min(workers, len(sites))) as ex:
        futs = {ex.submit(discover_active_volume, sess, s): s for s in sites}
        for fut in cf.as_completed(futs):
            s = futs[fut]
            try:
                site, vol, chunks = fut.result()
                active_vols[site] = vol
                seen_keys[site] = {k for _, k, _ in chunks}
                if chunks:
                    initial_latest[site] = chunks[-1]
                print(
                    f"  [init] {site}: vol={vol}, {len(chunks)} chunks, latest={chunks[-1][1] if chunks else 'NONE'} "
                    f"(lm={chunks[-1][0] if chunks else 'NONE'})",
                    flush=True,
                )
            except Exception as e:
                print(f"  [init WARN] {s}: {e}", flush=True)

    disc_sec = round(time.time() - t0_disc, 3)
    print(f"[stream] Discovery finished in {disc_sec:.2f}s. Polling live arrivals for {duration_sec:.0f}s ...", flush=True)

    # First, process the initial newest chunk of each site as a cold-start snapshot (tagged separately)
    cold_records: List[Dict[str, Any]] = []
    with cf.ThreadPoolExecutor(max_workers=min(workers, max(1, len(initial_latest)))) as ex:
        futs = [
            ex.submit(fetch_and_process_chunk, sess, s, k, lm, sz, out_dir)
            for s, (lm, k, sz) in initial_latest.items()
            if not k.endswith("-S")
        ]
        for fut in cf.as_completed(futs):
            try:
                rec = fut.result()
                rec["arrival_mode"] = "initial_snapshot"
                cold_records.append(rec)
            except Exception as e:
                print(f"  [snapshot WARN] {e}", flush=True)

    # Now live-poll for brand-new arriving chunks.
    live_records: List[Dict[str, Any]] = []
    t_live_start = time.time()
    t_end = t_live_start + duration_sec
    poll_round = 0

    while time.time() < t_end:
        poll_round += 1
        t_poll_start = time.time()
        new_items: List[Tuple[str, str, str, int]] = []
        with cf.ThreadPoolExecutor(max_workers=min(workers, max(1, len(active_vols)))) as ex:
            futs = {ex.submit(poll_site_volume, sess, s, v): s for s, v in active_vols.items()}
            for fut in cf.as_completed(futs):
                try:
                    site, new_vol, chunks = fut.result()
                    if new_vol != active_vols[site]:
                        active_vols[site] = new_vol
                    sk = seen_keys[site]
                    for lm, k, sz in chunks:
                        if k not in sk:
                            sk.add(k)
                            # Only treat chunks published right around or after t_live_start as live arrivals
                            if _parse_iso_utc(lm) >= t_live_start - 3.0:
                                new_items.append((site, lm, k, sz))
                except Exception as e:
                    pass

        if new_items:
            with cf.ThreadPoolExecutor(max_workers=min(workers, len(new_items))) as ex:
                futs = [
                    ex.submit(fetch_and_process_chunk, sess, s, k, lm, sz, out_dir)
                    for (s, lm, k, sz) in new_items
                ]
                for fut in cf.as_completed(futs):
                    try:
                        rec = fut.result()
                        rec["arrival_mode"] = "live_arriving_chunk"
                        live_records.append(rec)
                        if not rec.get("is_metadata_or_start_only"):
                            print(
                                f"  [LIVE] {rec['site']} {Path(rec['key']).name} | "
                                f"rads={rec['n_radials']:3d} | s3_pub={rec['s3_publish_lag_s']:5.2f}s | "
                                f"fetch={rec['fetch_s']*1000:5.0f}ms | dec={rec['decode_s']*1000:4.0f}ms | "
                                f"qc+da+io={((rec['qc_dealias_s']+rec['obs_write_s'])*1000):4.0f}ms | "
                                f"TOTAL={rec['total_sweep_to_4dvar_ready_s']:5.2f}s | "
                                f"Z={rec['obs_counts'].get('radar_z_echo',0)} Vr={rec['obs_counts'].get('radar_vr',0)}",
                                flush=True,
                            )
                    except Exception as e:
                        print(f"  [live chunk WARN] {e}", flush=True)

        elapsed = time.time() - t_poll_start
        sleep_s = max(0.1, poll_interval_sec - elapsed)
        if time.time() + sleep_s < t_end:
            time.sleep(sleep_s)

    valid_live = [r for r in live_records if not r.get("is_metadata_or_start_only")]
    sites_with_live = sorted({r["site"] for r in valid_live})

    def summarize(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not recs:
            return {"count": 0}
        tot = np.array([r["total_sweep_to_4dvar_ready_s"] for r in recs], dtype=np.float64)
        pub = np.array([r["s3_publish_lag_s"] for r in recs], dtype=np.float64)
        ap = np.array([r["aws_pub_plus_poll_delay_s"] for r in recs], dtype=np.float64)
        fet = np.array([r["fetch_s"] for r in recs], dtype=np.float64)
        dec = np.array([r["decode_s"] for r in recs], dtype=np.float64)
        qio = np.array([r["qc_dealias_s"] + r["obs_write_s"] for r in recs], dtype=np.float64)
        comp = np.array([r["pipeline_compute_s"] for r in recs], dtype=np.float64)
        return {
            "count": len(recs),
            "unique_sites": sorted({r["site"] for r in recs}),
            "n_unique_sites": len({r["site"] for r in recs}),
            "total_sweep_to_4dvar_ready_s": {
                "min": round(float(np.min(tot)), 3),
                "median": round(float(np.median(tot)), 3),
                "mean": round(float(np.mean(tot)), 3),
                "p95": round(float(np.percentile(tot, 95)), 3),
                "max": round(float(np.max(tot)), 3),
            },
            "s3_publish_lag_s": {
                "median": round(float(np.median(pub)), 3),
                "mean": round(float(np.mean(pub)), 3),
                "max": round(float(np.max(pub)), 3),
            },
            "aws_pub_plus_poll_delay_s": {
                "median": round(float(np.median(ap)), 3),
                "mean": round(float(np.mean(ap)), 3),
                "max": round(float(np.max(ap)), 3),
            },
            "fetch_s": {"median": round(float(np.median(fet)), 4), "mean": round(float(np.mean(fet)), 4)},
            "decode_s": {"median": round(float(np.median(dec)), 4), "mean": round(float(np.mean(dec)), 4)},
            "qc_dealias_obs_s": {"median": round(float(np.median(qio)), 4), "mean": round(float(np.mean(qio)), 4)},
            "pipeline_compute_s": {"median": round(float(np.median(comp)), 4), "mean": round(float(np.mean(comp)), 4)},
            "under_30s_rate": round(float(np.mean(tot < 30.0)), 4),
            "under_15s_rate": round(float(np.mean(tot < 15.0)), 4),
        }

    receipt = {
        "benchmark_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "bucket": BUCKET,
        "requested_sites": list(sites),
        "active_volumes": active_vols,
        "discovery_wall_s": disc_sec,
        "poll_duration_s": duration_sec,
        "poll_interval_s": poll_interval_sec,
        "poll_rounds": poll_round,
        "live_arriving_summary": summarize(valid_live),
        "initial_snapshot_summary": summarize([r for r in cold_records if not r.get("is_metadata_or_start_only")]),
        "live_arriving_chunks": live_records,
        "initial_snapshot_chunks": cold_records,
    }
    receipt_path = out_dir / "live_chunk_latency_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n[stream] Saved receipt: {receipt_path}", flush=True)
    print(json.dumps(receipt["live_arriving_summary"], indent=2), flush=True)
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="Live Multi-Radar WSR-88D Level-II Chunk Streaming Ingestor")
    ap.add_argument("--sites", type=str, default="", help="Comma-separated WSR-88D ICAOs (default: 9 KBMX cluster)")
    ap.add_argument("--center", type=float, nargs=2, default=None, metavar=("LAT", "LON"), help="Center lat lon")
    ap.add_argument("--radius-km", type=float, default=220.0, help="Box radius km around --center")
    ap.add_argument("--duration-sec", type=float, default=45.0, help="Live streaming duration in seconds")
    ap.add_argument("--poll-sec", type=float, default=2.0, help="Poll interval seconds")
    ap.add_argument("--workers", type=int, default=24, help="Concurrent HTTP worker threads")
    ap.add_argument("--out-dir", type=str, default="./low_latency_radar", help="Output directory")
    args = ap.parse_args()

    if args.sites:
        sites = [s.strip().upper() for s in args.sites.split(",") if s.strip()]
    elif args.center is not None:
        cov = find_covering_radars(args.center[0], args.center[1], args.radius_km)
        sites = [c[0] for c in cov]
    else:
        sites = list(KBMX_NINE_RADARS)

    run_live_stream_benchmark(
        sites=sites,
        out_dir=Path(args.out_dir),
        duration_sec=args.duration_sec,
        poll_interval_sec=args.poll_sec,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
