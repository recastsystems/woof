"""The card's reducer against the Rust reducer, word for word, on what the repairs of 23 December 2026 changed: echo below
0 dBZ, the matched mean's pool and its hold, unequal weights and a member of no weight."""
import numpy as np
import pytest

from conftest import requires_gpu
from woof.ensemble.batch_products import apply_member_weights, default_product_requests, prepare_product_frame
from test_ensemble_reducer_repairs import broad_rain, reduced, renderer  # noqa: F401  (renderer: the fixture)

pytestmark = [pytest.mark.gpu, requires_gpu]


def fields():
    rng = np.random.default_rng(90)
    echo = np.where(rng.random((8, 40, 60)) < 0.3, rng.uniform(-15, 65, (8, 40, 60)), -35).astype(np.float32)
    echo[2][echo[2] == -35] = 0                                      # NSSL's word for no echo
    echo[5][echo[5] == -35] = -99
    rain = broad_rain()
    rain[6, :, 50:] = np.nan                                         # a member that ends before the map does
    return {"refl": echo, "rain_total": rain}


@pytest.mark.parametrize("weights", [None, (1.0,) * 8, tuple(float(k) for k in range(1, 9)), (0.5, 0.5) + (0.0,) * 6,
                                     (1.0,) + (0.0,) * 7])
@pytest.mark.parametrize("field", ["refl", "rain_total"])
def test_card_and_rust_reducer_write_the_same_words(renderer, tmp_path, field, weights):  # noqa: F811
    import cupy as cp
    stack = fields()[field]
    rust = reduced(renderer, tmp_path, field, stack, weights=weights)
    requests, _ = default_product_requests((field,), postage_stamp=False)
    given = cp.asarray(stack)
    frame = prepare_product_frame({field: given}, requests, available_bytes=1 << 30, array_module=cp,
                                  member_weights=None if weights is None else list(weights))
    frame()
    # The matched mean too: these weights add up without rounding, in the card's order as in Rust's. (Weights such as 0.16
    # may round in another order on the card, and a sum that ends on a rank then takes the neighbour in the sorted pool.)
    for kind in ("mean", "spread", "min", "max", "finite_count", "probability", "paintball", "spaghetti", "pmm"):
        ours, theirs = frame.outputs[f"{field}:{kind}"].get(), rust[f"{field}:{kind}"]
        np.testing.assert_array_equal(ours, theirs, err_msg=kind)
    np.testing.assert_array_equal(given.get(), stack, err_msg="the members are only read")


def test_family_weights_put_on_a_finished_frame_count_as_the_frame_made_with_them():
    import cupy as cp
    weights = [float(k) for k in range(1, 9)]
    for field, stack in fields().items():
        requests, _ = default_product_requests((field,), postage_stamp=False)
        made = prepare_product_frame({field: cp.asarray(stack)}, requests, available_bytes=1 << 30, array_module=cp,
                                     member_weights=weights)
        made()
        put = prepare_product_frame({field: cp.asarray(stack)}, requests, available_bytes=1 << 30, array_module=cp)
        put()
        apply_member_weights(put, weights)
        for kind, tolerance in (("mean", 2e-5), ("spread", 2e-4), ("probability", 1e-6), ("pmm", 0.1)):
            np.testing.assert_allclose(put.outputs[f"{field}:{kind}"].get(), made.outputs[f"{field}:{kind}"].get(),
                                       atol=tolerance, err_msg=f"{field} {kind}")
