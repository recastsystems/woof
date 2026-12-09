"""Two ranks on one card through the roads a split-run overlay for 3.0.11 broke on.

An overlay for 3.0.11 that wrapped the split machinery from outside stopped on
real two- and four-card runs in three places: its balanced cut took no
``shares`` (a TypeError at the first plan), its cached seam band table was
keyed on the carrier pointers alone (a launch packing the same carriers into
a different staging buffer would have reused a table aimed at the old
buffer), and its owned-column radiation cut ``latitude_deg``,
``longitude_deg`` and the ozone grid with NumPy, which refuses the device
arrays the RTE-RRTMGP adapter holds.  3.0.12's own port does none of these:
the balanced cut lives inside ``multigpu.plan_split`` beside ``shares``; the
band table's key is (stream, staging pointer, carrier pointers)
(tests/test_seam_band_table_reuse_gpu.py holds a new staging buffer to a new
upload); and owned-column radiation runs only on the legacy RRTMG adapter,
which computes a column subset of its own grid and never cuts its latitude,
while every other adapter keeps its whole-window call.

THE BREAKAGES THESE PIN, each on two ranks sharing one card, stepped by
threads with the stage exchange, against the resident one-card run (every
carrier, the clock scalars and the canonical digest,
``tilestream.ranks_gate.integrate``): an uneven ``shares`` cut that stops or
moves a word, and a radiation adapter whose latitude lives on the card sent
down the owned-column road.
"""
import pytest

pytestmark = pytest.mark.gpu


def test_an_uneven_share_cut_on_two_ranks_writes_the_resident_words():
    from tilestream import multigpu
    from tilestream.ranks_gate import config, integrate

    cfg = config(96, 80, 12, rung="lean")
    planned = []
    plan = multigpu.plan_split

    def recorded(*args, **kwargs):
        specs = plan(*args, **kwargs)
        planned.append((kwargs.get("shares"), [s.tile_nx for s in specs]))
        return specs

    import woof.core.streaming  # noqa: F401  (ranked_specs imports plan_split per call)
    multigpu.plan_split = recorded
    try:
        result = integrate(cfg, grid=(1, 2), mode="threads", nsteps=12, devices=[0],
                           shares=(0.4, 0.6))
    finally:
        multigpu.plan_split = plan
    assert result["differing"] == [] and result["scalar_equal"]
    assert result["resident_digest"] == result["ranked_digest"]
    cuts = [widths for shares, widths in planned if shares is not None]
    assert cuts, "the split never planned with the shares: this test would prove nothing"
    assert all(len(w) == 2 and w[0] < w[1] for w in cuts), cuts


def test_a_device_latitude_adapter_keeps_its_whole_window_call_on_two_ranks(monkeypatch):
    import cupy as cp
    from woof.core import streaming
    from woof.core.devices import DeviceOptions
    from tilestream import radiation_halo
    from tilestream.ranks_gate import config, fixture, integrate, make_ranked

    cfg = config(96, 80, 12, rung="lean")
    _, bundle = fixture(cfg)
    options = DeviceOptions(count=2, ids=(0, 0))
    streamed = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options),
                           options, None, "threads")
    run = streamed.tiled_run
    try:
        adapters = [tile.physics.radiation_callable for tile in run.tiles]
        assert all(isinstance(a.latitude_deg, cp.ndarray) for a in adapters), (
            "this rung's adapter no longer holds its latitude on the card: "
            "the test would prove nothing")
        assert not any(radiation_halo.columnwise(a) for a in adapters)
        assert run._radiation_halo is None
    finally:
        run.close()

    exchanged = []
    issue = radiation_halo.RadiationHaloExchange._issue

    def counted(self):
        exchanged.append(1)
        return issue(self)

    monkeypatch.setattr(radiation_halo.RadiationHaloExchange, "_issue", counted)
    result = integrate(cfg, grid=(1, 2), mode="threads", nsteps=12, devices=[0])
    assert result["differing"] == [] and result["scalar_equal"]
    assert result["resident_digest"] == result["ranked_digest"]
    assert result["resident_fires"]["radiation"] >= 2
    assert exchanged == []
