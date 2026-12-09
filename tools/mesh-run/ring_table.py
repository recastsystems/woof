"""mesh-survey: print the ring-noise JSONs of both arms as one table (formatting only; the numbers are rw_mpas_ringq's)."""
import json, os, sys
from pathlib import Path

S = Path(os.environ["MESH_RUN_ROOT"])   # the folder door.sh and specdoor.sh write into
skip = int(sys.argv[1]) if len(sys.argv) > 1 else 4   # frames left out at the start (spin-up)
for arm in sys.argv[2:]:
    d = json.loads((S / "q" / f"ring-{arm}.json").read_text())
    frames = d["frames"][skip:]
    print(f"##### {arm}: cells {d['cells']}, kept {d['cells_kept']} (rim rings left out {d['rim_rings_left_out']}), not hexagons among kept {d['cells_not_hexagons_kept']}; frames used {len(frames)} of {len(d['frames'])}")
    fields = [k for k in frames[-1] if k != "frame"]
    for field in fields:
        print("  ", field)
        groups = list(frames[-1][field].keys())
        for g in groups:
            rows = [f[field][g] for f in frames if field in f and f[field][g].get("cells")]
            if not rows:
                continue
            n = rows[0]["cells"]
            mean = lambda k: (sum(r[k] ** 2 for r in rows) / len(rows)) ** 0.5
            print(f"      {g:58s} cells {n:6d}  rms {mean('rms'):.4e}  rough rms {mean('rough_rms'):.4e}  rough/rms {mean('rough_rms') / mean('rms'):.3f}  max {max(r['max_abs'] for r in rows):.3e}")
