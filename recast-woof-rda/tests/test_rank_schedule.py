"""A missing local seed must never change the peer packet layout."""

import pytest

pytest.importorskip("cupy")
from woof_rda.engines.fourdvar.distributed_4dvar import ShmHaloExchanger


class Schedule(ShmHaloExchanger):
    def __init__(self):
        self.batch_enabled = self.gpu_flags_enabled = True
        self.ad_rounds = self.ad_halo_s = 0
        self.calls = []

    def _global_max_peer_idx_count(self, name, kind):
        return 173 if kind == "cell" else 97

    def _split_batches(self, items, size):
        for item in items:
            assert size(item) > 0
        return [items]

    def _exchange_ad_batched_gpu_flags(self, batch, out):
        self.calls.append(("gpu", [(i, name, kind) for i, name, _, kind, _ in batch]))

    def _exchange_ad_batched_cpu_barrier(self, batch, out):
        self.calls.append(("host", [(i, name, kind) for i, name, _, kind, _ in batch]))


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("mask", [(False, True), (False, False)])
def test_sparse_receivers_participate(uniform, mask):
    def trace(active):
        halo = Schedule()
        req = []
        for keep, kind in zip(active, ("cell", "edge")):
            shape = (59, 94592)
            req.append((kind, object() if keep else None, kind, shape))
        halo.exchange_ad(req, uniform_active=uniform)
        return halo.calls

    assert (
        trace(mask)
        == trace((True, True))
        == [("gpu", [(0, "cell", "cell"), (1, "edge", "edge")])]
    )


def test_cuda_stream_memops_uses_pointer_sized_driver_abi(monkeypatch):
    """A legacy 32-bit pointer entry must not override the CUDA v2 entry."""
    from types import SimpleNamespace
    from woof_rda.engines.fourdvar import distributed_4dvar as model

    driver = SimpleNamespace()
    for name in (
        "cuStreamWaitValue32",
        "cuStreamWriteValue32",
        "cuMemHostGetDevicePointer",
    ):
        setattr(driver, name, SimpleNamespace())
        setattr(driver, name + "_v2", SimpleNamespace())
    monkeypatch.setattr(model.ctypes, "CDLL", lambda name: driver)
    ops = model._CudaStreamMemOps()
    assert ops._dev_ptr is driver.cuMemHostGetDevicePointer_v2
    assert ops._wait is driver.cuStreamWaitValue32_v2
    assert ops._write is driver.cuStreamWriteValue32_v2


@pytest.mark.parametrize("full", [False, True])
def test_sparse_state_uses_forward_layout(full):
    """Omitting an entire field locally must still leave space for its peer."""
    from types import SimpleNamespace

    n, e, k = 94593, 284905, 59
    state = dict(
        rho=(k, n), rho_theta=(k, n), rho_u=(k, e), rho_w=(k + 1, n), scalars=(8, k, n)
    )
    if full:
        state.update(tskin=(n,), tsoil=(n,))
    values = {key: SimpleNamespace(shape=shape) for key, shape in state.items()}
    halo = Schedule()
    halo.exchange_fwd = lambda fields, tag: None
    packets = []

    def receive(req, **kwargs):
        packets.extend(req)
        return list(values.values())

    halo.exchange_ad = receive
    if full:
        halo.exchange_full_state_fwd(values, tag="H_end_10")
        adj = halo.exchange_full_state_ad({"tsoil": values["tsoil"]}, tag="H_end_T_10")
    else:
        halo.exchange_atm_state_fwd(values, tag="H_A_10")
        adj = halo.exchange_atm_state_ad({}, tag="H_A_T_10")
    assert adj == values
    assert packets == [
        (
            f"physics/{key}",
            values[key] if key == "tsoil" else None,
            "edge" if key == "rho_u" else "cell",
            shape,
        )
        for key, shape in state.items()
    ]
