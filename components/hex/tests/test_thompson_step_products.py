"""The plain Thompson column rounds every product with the time step on its own, as MPAS does.

Breakage: contracted into the add that follows, ``rate*dt`` is exact, and at 18 s a used-up species kept a last place of its old
value at a third of the points, above the 1e-12 clip. 1,051 columns of a 3 km region held cloud that only the plain run had.
"""
import re

import numpy as np
import pytest

from woof.hex.mpasphys import thompson_v842 as t

STEP = r"(?:dt|odt|odts|dtsave)"


def _calls(text, name):
    """The full text of every call of ``name``."""
    at = 0
    while (start := text.find(name + "(", at)) >= 0:
        depth, end = 1, start + len(name) + 1
        while depth:
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        yield text[start:end]
        at = start + len(name) + 1


def _with_step(text, name):
    found = 0
    for call in _calls(text, name):
        body, depth, cut = call[len(name) + 1:-1], 0, None
        for i, c in enumerate(body):
            depth += {"(": 1, ")": -1}.get(c, 0)
            if c == "," and not depth:
                cut = i
        if cut is not None and (re.fullmatch(STEP, body[:cut].strip()) or re.fullmatch(STEP, body[cut + 1:].strip())):
            found += 1
    return found


@pytest.mark.parametrize("workspace", [False, True])
def test_no_product_with_the_step_is_left_to_contract(workspace):
    text = t.cuda_source(device_math_source="// maths", max_levels=55, numerics="fast", workspace=workspace)
    assert _with_step(text, "tc_mul") == 0
    assert _with_step(text, "tc_mul_rn") > 100


@pytest.mark.parametrize("workspace", [False, True])
def test_the_strict_text_is_native_s(workspace):
    text = t.cuda_source(device_math_source="// maths", max_levels=55, numerics="strict", workspace=workspace)
    assert "tc_mul_rn" not in text and _with_step(text, "tc_mul") > 100


@pytest.mark.parametrize("step", [6, 10, 18, 20, 30, 120, 360])
def test_rounded_products_leave_nothing_of_a_used_up_species(step):
    """The arithmetic behind it, for the step lengths in use."""
    q = np.random.default_rng(3).uniform(1e-6, 1e-3, 20000).astype("f4")
    dt = np.float32(step)
    rate = q * (np.float32(1.0) / dt)
    assert not (q - rate * dt > 1e-12).any()
    contracted = (q.astype("f8") - rate.astype("f8") * float(dt)).astype("f4")   # one fused operation
    if step in (10, 18, 20, 360):
        assert (contracted > 1e-12).mean() > 0.1
