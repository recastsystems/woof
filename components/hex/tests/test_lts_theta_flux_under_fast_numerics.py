"""A local-time-step class reads the theta flux of the third stage under fast numerics too.

THE BREAKAGE THIS PREVENTS (0.7.15): the fast tendencies compute the theta and w edge fluxes in one kernel of another name,
so the class saw no theta flux and every moving region stopped in its first step ("the third-stage theta edge flux was not
observed before recovery") once fast numerics were the default."""
import inspect
from types import SimpleNamespace

import pytest

from woof.hex import cuda_driver_fast_v841 as fast
from woof.hex import cuda_fullstep_lts_active, cuda_fullstep_lts_multi


def _driver(mixing="2d_smagorinsky", context=object(), **more):
    return SimpleNamespace(v841_context=context, config=SimpleNamespace(config_horiz_mixing=mixing), **more)


def test_a_driver_with_one_step_takes_the_fast_tendencies():
    assert fast.fast_tendencies_refusal(_driver()) is None


@pytest.mark.parametrize("driver, why", [
    (_driver(lts_theta_correction_in_edge_flux=True), "local-time-step class"),
    (_driver(mixing="3d_smagorinsky"), "3d_smagorinsky"),
    (_driver(context=None), "no v8.4.1 dynamics context")])
def test_the_others_keep_the_separate_kernels_and_say_why(driver, why):
    assert why in fast.fast_tendencies_refusal(driver)


def test_both_class_drivers_carry_the_mark_the_refusal_reads():
    for module in (cuda_fullstep_lts_active, cuda_fullstep_lts_multi):
        assert "driver.lts_theta_correction_in_edge_flux = True" in inspect.getsource(module)
