# SPDX-License-Identifier: Apache-2.0
"""The plan and commands on docs/public/LES-BATCH.md run as written.

Breakage it prevents: the page's example asked for a member alone that its
own plan does not hold (``--alone 3`` beside a two-member plan), which the
door refuses by name, so a user copying the page got a refusal.
"""
import re
from pathlib import Path

from woof.ensemble import les_batch as lb

PAGE = Path(__file__).resolve().parents[1] / "docs" / "public" / "LES-BATCH.md"


def test_page_plan_loads_and_alone_ids_are_plan_members(tmp_path):
    text = PAGE.read_text(encoding="utf-8")
    blocks = re.findall(r"```toml\n(.*?)```", text, flags=re.S)
    plan_text = next(block for block in blocks if "[les]" in block)
    plan_path = tmp_path / "plan.toml"
    plan_path.write_text(plan_text, encoding="utf-8")
    plan = lb.load_plan(plan_path)
    ids = {member.member_id for member in plan.members}
    asked = [int(n) for n in re.findall(r"les-batch run \S+ --out \S+ --alone (\d+)", text)]
    assert asked, "the page names no --alone example"
    for member_id in asked:
        assert member_id in ids, f"--alone {member_id} is not a member of the page's plan {sorted(ids)}"


def test_the_pages_strict_radiation_refusal_stands_while_the_engine_has_it():
    """Strict numerics launch the stand-alone Planck kernel, which holds 128 layers. When that ceiling goes, this
    fails and the page's sentence goes with it."""
    from woof.core import rrtmgp
    text = " ".join(PAGE.read_text(encoding="utf-8").split())
    assert f"at most {rrtmgp.STANDALONE_PLANCK_MAX_LAYERS} layers including the buffer above the model top" in text
