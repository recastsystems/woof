"""The large-eddy throughput probe's summing (tools/les_throughput.py).

CPU only. The sum is what THROUGHPUT.md's several-runs-per-card rows are
read from; a set with a missing or late process must say so, or its total
would misstate what the card did.
"""
import json
import subprocess
import sys
from pathlib import Path

from tools.les_throughput import main, summarize


def _line(tag, rate, cells=1.0e6, late=False):
    return json.dumps({"tag": tag, "model_s_per_wall_s": rate,
                       "cell_steps_per_s": cells, "start_late": late})


def test_a_set_sums_its_processes():
    lines = [_line("dry117-ctx-n2-p1", 10.0, 2.0e7),
             _line("dry117-ctx-n2-p2", 12.0, 3.0e7)]
    (row,) = summarize(lines)
    assert row["set"] == "dry117-ctx" and row["runs"] == 2
    assert row["complete"] and row["late_starts"] == 0
    assert row["model_s_per_wall_s_total"] == 22.0
    assert row["model_s_per_wall_s_each"] == 11.0
    assert row["cell_steps_per_s_total"] == 5.0e7


def test_missing_and_late_processes_are_named():
    lines = [_line("full117-mps-n3-p1", 5.0, late=True),
             _line("full117-mps-n3-p2", 5.0),
             ""]
    (row,) = summarize(lines)
    assert row["finished"] == 2 and not row["complete"]
    assert row["late_starts"] == 1


def test_sets_stay_apart_and_untagged_lines_are_skipped():
    lines = [_line("a-n1-p1", 1.0), _line("loose", 9.0),
             _line("b-n2-p1", 2.0), _line("b-n2-p2", 2.0)]
    rows = summarize(lines)
    assert [(r["set"], r["runs"]) for r in rows] == [("a", 1), ("b", 2)]


def test_summarize_command_prints_one_line_per_set(tmp_path, capsys):
    path = tmp_path / "probe.jsonl"
    path.write_text("\n".join([_line("s-n1-p1", 3.5)]) + "\n")
    assert main(["summarize", str(path)]) == 0
    out = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert out[0]["model_s_per_wall_s_total"] == 3.5


def test_importing_the_tool_needs_no_card():
    code = ("import sys, tools.les_throughput; "
            "print('cupy' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.stdout.strip() == "False"
