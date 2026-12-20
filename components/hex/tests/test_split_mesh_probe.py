"""Negative controls for the full-grid transfer checks."""
from pathlib import Path
import sys

import pytest

from test_fullstep_lts_blocks import block_plan, RATES

sys.path.insert(0, str(Path(__file__).parent))
try:
    import split_mesh_probe as probe
finally:
    sys.path.pop(0)


@pytest.mark.parametrize("mutation", ["peer", "mail", "packet"])
def test_bad_transfer_is_detected(mutation):
    plan, blocks, edges = block_plan(RATES, (0, 1, 2), (3, 3, 3))
    layouts = [(t.index, t.layout) for t in plan.classes]
    whole = dict(cell=probe.owners(layouts, "cell", len(RATES)),
                 edge=probe.owners(layouts, "edge", len(edges)))
    counts = probe.check_transfers(blocks, whole)
    assert counts["cell"]["peer"] and counts["edge"]["mail"] and counts["packets"]
    if mutation == "peer":
        target = next(p.cell_send for rows in blocks.transport for row in rows for p in row.peers
                      if p.cell_send.size)
        target[0] = -1
    elif mutation == "mail":
        blocks.route_edges.clear()
    else:
        target = next(b.packet_edge_local for b in blocks.blocks if b.packet_slot.size)
        target[0] = (target[0] + 1) % 2
    with pytest.raises(AssertionError, match=mutation):
        probe.check_transfers(blocks, whole)
