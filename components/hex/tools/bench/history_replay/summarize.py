"""One table per frame from the bench's JSONL rows: median and range of each stage over the repeats."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

STAGES = (
    ("transfer_seconds", "ranks 1.. to rank 0 (AF_UNIX; TCP for the 2nd host) [capture, not writer]"),
    ("assemble_seconds", "assemble_owned_arrays (writer thread)"),
    ("hash_wall_seconds", "array hashes (pool, overlaps the spool)"),
    ("spool_seconds", "spool the frame for the child (history_spool)"),
    ("hash_wait_after_spool_seconds", "hash wait after the spool"),
    ("load_payload_seconds", "child: start + map the spool"),
    ("import_prepare_seconds", "child: imports + deflate prepare"),
    ("deflate_setup_seconds", "child: deflate setup (layout probe, jobs)"),
    ("netcdf_write_seconds", "child: write_snapshot_netcdf (HDF5 + parallel deflate)"),
    ("digest_seconds", "child: sha256 of the file (overlaps fsync)"),
    ("fsync_seconds", "child: fsync of the file"),
    ("publish_seconds", "child: rename + markers + dir syncs"),
    ("child_seconds", "child total"),
    ("writer_span_seconds", "writer span (= forecast.output.history)"),
)


def main(paths) -> int:
    rows = [json.loads(line) for path in paths for line in Path(path).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if "case" in r]
    groups = {}
    for row in rows:
        groups.setdefault((row["host"], row["cells"], row["levels"], row["case"]), []).append(row)
    for (host, cells, levels, case), group in sorted(groups.items()):
        first = group[0]
        print(f"\n## {host}, {cells:,} cells x {levels} levels, {case} ({len(group)} repeats), "
              f"{first['cores']} cores, disk {first['work_disk']}, spool {first['spool']}"
              + (f", {first['batches']} batches of <= {first['batch_gib']} GiB" if first.get("batches") else ""))
        file_gib = f"{first['file_bytes'] / 2**30:.2f} GiB" if first.get("file_bytes") else "not written"
        print(f"frame words {first['raw_bytes'] / 2**30:.2f} GiB; file {file_gib}; words {first.get('words', '')}; "
              f"check: {first.get('check')}" + (f"; {first['writer']}" if first.get("writer") else ""))
        for key, label in STAGES:
            values = [r[key] for r in group if r.get(key) is not None]
            if not values:
                continue
            print(f"| {label} | {statistics.median(values):.2f} | {min(values):.2f} to {max(values):.2f} |")
        deflate = first.get("deflate") or {}
        if deflate:
            print("deflate (first repeat):", json.dumps(deflate)[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
