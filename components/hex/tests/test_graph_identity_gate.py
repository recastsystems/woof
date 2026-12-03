"""tools/graph_identity_gate.sh checks graph replay on the route that replays subcycle graphs (no card needed).

THE BREAKAGE THIS PREVENTS (rehearsal hand-070l, 27 Nov 2026): the gate's forecasts named no physics, so they took the
door's default (the MPAS physics route, which captures no subcycle graph). The gate compared their frames and then
read cuda-v841-forecast-receipt.json, which that route never writes, so no graph replay was checked.
"""
import re
from pathlib import Path

from woof.hex import physics_default
from woof.hex.cli import build_parser
from woof.hex.drivers import run_cuda_v841_forecast as arwen

ROOT = Path(__file__).resolve().parents[1]
GATE = (ROOT / "tools/graph_identity_gate.sh").read_text()


def test_the_gate_names_the_arwen_route_and_reads_its_replay_receipt():
    assert f"--physics-suite {physics_default.arwen_suite()}" in GATE
    assert f'graphs/out/{arwen.RECEIPT_NAME}' in GATE


def test_only_the_arwen_route_captures_subcycle_graphs():
    """The gate's header says the MPAS physics route replays no subcycle graph; this keeps that true."""
    # (WOOF) the package is woof/hex at the tree's root, not src/hexcore here; its files are named from that root
    from _layout import PACKAGE_DIR
    base = PACKAGE_DIR.resolve().parents[1]
    users = sorted(p.relative_to(base).as_posix() for p in PACKAGE_DIR.resolve().rglob("*.py")
                   if re.search(r"\bimport\s+attach_subcycle_graphs\b|attach_subcycle_graphs\(", p.read_text()))
    assert "woof/hex/drivers/run_cuda_v841_forecast.py" in users
    assert not [u for u in users if u.startswith("woof/hex/mpasphys/")]


def test_the_gate_forecast_command_parses_on_the_arwen_route(tmp_path):
    command = re.search(r"python -m woof\.hex\.cli forecast (.*?)>\"\$OUT/\$arm\.log\"", GATE, re.S).group(1)
    words = re.sub(r"\\\n", " ", command).split()
    values = {'"$MESH"': "x1.40962", '"$GRID"': "g.nc", '"$STATIC"': "s.nc", '"$INIT"': "i.nc", '"$HOURS"': "0.5",
              '"$OUT/$arm/out"': str(tmp_path / "out"), '"$OUT/$arm/scratch"': str(tmp_path / "s")}
    argv, i = [], 0
    while i < len(words):
        word = words[i]
        if word.startswith('"') and not word.endswith('"'):
            j = i
            while not words[j].endswith('"'):
                j += 1
            word = " ".join(words[i:j + 1]).strip('"')
            i = j
        argv.append(values.get(word, word.strip('"')))
        i += 1
    arguments = build_parser().parse_args(["forecast", *argv])
    assert arguments.physics_suite == physics_default.arwen_suite()
    assert arguments.no_products and arguments.history_every_minutes == 10
