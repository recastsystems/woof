"""A live map draw sees no card, so a run's card price is the forecast's alone.

THE BREAKAGE THIS PREVENTS: a run's price (the door's ask, and whatever packs runs onto a card by it) holds the forecast
and nothing beside it. Live draws that inherited the door's card opened a CUDA context each for their raster fills
(542 MiB a draw, 2,154 MiB with four at once; woof hex 0.7.11, 18 Dec 2026) that no price held, so packed runs could
fill a card. Every live draw is started with ``card_lease.CPU_ONLY`` instead. MEASURED (woof hex 0.7.15, the README's
first globe, 120 km gfs_v17, 1 h, RTX 5090, 21 Dec 2026): the forecast process held 13,022 MiB at its peak, with no other
process of the run on the card during the forecast, against 13,112 asked. A draw on the card would need its share in
the price; this test fails first."""
import ast
from pathlib import Path

import woof.hex

SOURCE = Path(woof.hex.__file__).parent / "first_look.py"


def _popen_calls(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) == "Popen":
            yield node


def _drawer(tree):
    """The class that starts the live draws (the one with ``_launch``)."""
    return next(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
                and any(isinstance(item, ast.FunctionDef) and item.name == "_launch" for item in node.body))


def test_every_live_draw_starts_without_a_card():
    calls = list(_popen_calls(_drawer(ast.parse(SOURCE.read_text(encoding="utf-8")))))
    assert len(calls) >= 2  # the first look, and every later hour's draw (a draw's own steps inherit its environment)
    for call in calls:
        env = next((kw.value for kw in call.keywords if kw.arg == "env"), None)
        assert isinstance(env, ast.Dict), f"line {call.lineno}: a draw must be given its environment"
        unpacked = [value.id for key, value in zip(env.keys, env.values) if key is None and isinstance(value, ast.Name)]
        assert "CPU_ONLY" in unpacked, f"line {call.lineno}: a live draw started with a visible card"
        # Nothing after CPU_ONLY gives the card back.
        later = env.keys[env.values.index(next(v for k, v in zip(env.keys, env.values)
                                               if k is None and getattr(v, "id", "") == "CPU_ONLY")) + 1:]
        assert not any(isinstance(k, ast.Constant) and k.value == "CUDA_VISIBLE_DEVICES" for k in later)


def test_cpu_only_hides_every_card():
    from woof.hex.card_lease import CPU_ONLY
    assert CPU_ONLY["CUDA_VISIBLE_DEVICES"] == "" and CPU_ONLY["GPUWM_NO_LOCAL_GPU"] == "1"
