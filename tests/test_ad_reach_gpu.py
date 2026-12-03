"""woof adjoint-test --kernels --reach on a card: one offered kernel of each physics family.

Breakage this prevents: an offered derivative kernel that no longer compiles, or whose dot
test, same-source double-precision Taylor test or repeatability no longer holds on the
card it runs on (a header or NVRTC change under committed generated files).
"""
import pytest

cp = pytest.importorskip("cupy")


def test_reach_selftest_passes_on_this_card():
    from woof.ad import reach
    receipt = reach.run_selftest()
    assert receipt["cases"], "REACH.json names no self-test kernels"
    assert receipt["passed"], "\n".join(receipt["failures"])
