# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers written by hand from woof's acoustic, advection and positive-definite advection kernels (acoustic.cu, advection.cu, pd_advection.cu, acoustic_fusion.py).
# Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
"""Adjoint registry for Family 2 (`acoustic_adv`, 15 woof kernels).

Exports:
  HANDLERS: dict[str, Callable] mapping func_name -> bwd_handler(meta_launch, pre_args, cotangents_out, grads_in)
  JVP_HANDLERS: dict[str, Callable] mapping func_name -> jvp_handler(pre_args, tangents_in)
"""
from __future__ import annotations

from .acoustic_simple_ad import (
    bwd_accumulate_sumflux,
    bwd_calc_coefs,
    bwd_calc_cq,
    bwd_finish_sumflux,
    bwd_zero_sumflux,
    jvp_accumulate_sumflux,
    jvp_calc_coefs,
    jvp_calc_cq,
    jvp_finish_sumflux,
    jvp_zero_sumflux,
)
from .acoustic_col_ad import (
    bwd_advance_frame_phi_w_ring,
    bwd_advance_mu_th,
    bwd_advance_w_phi,
    bwd_advance_mu_th_msf,
    bwd_advance_w_phi_msf,
    jvp_advance_frame_phi_w_ring,
    jvp_advance_mu_th,
    jvp_advance_w_phi,
    jvp_advance_mu_th_msf,
    jvp_advance_w_phi_msf,
)
from .acoustic_uv_ad import (
    bwd_acoustic_uv_substep,
    jvp_acoustic_uv_substep,
)
from .advection_ad import (
    bwd_flux_div_scalar,
    bwd_flux_div_u,
    bwd_flux_div_v,
    bwd_flux_div_w,
    jvp_flux_div_scalar,
    jvp_flux_div_u,
    jvp_flux_div_v,
    jvp_flux_div_w,
)
from .pd_advection_ad import (
    bwd_pd_fluxes,
    bwd_pd_renorm_apply,
    jvp_pd_fluxes,
    jvp_pd_renorm_apply,
)


HANDLERS = {
    # acoustic.cu (8 kernels)
    "calc_cq": bwd_calc_cq,
    "calc_coefs": bwd_calc_coefs,
    "zero_sumflux": bwd_zero_sumflux,
    "advance_mu_th": bwd_advance_mu_th,
    "advance_w_phi": bwd_advance_w_phi,
    "advance_mu_th_msf": bwd_advance_mu_th_msf,
    "advance_w_phi_msf": bwd_advance_w_phi_msf,
    "advance_frame_phi_w_ring": bwd_advance_frame_phi_w_ring,
    "accumulate_sumflux": bwd_accumulate_sumflux,
    "finish_sumflux": bwd_finish_sumflux,
    # core/acoustic_fusion.py (1 kernel)
    "acoustic_uv_substep": bwd_acoustic_uv_substep,
    # advection.cu (4 kernels)
    "flux_div_scalar": bwd_flux_div_scalar,
    "flux_div_u": bwd_flux_div_u,
    "flux_div_v": bwd_flux_div_v,
    "flux_div_w": bwd_flux_div_w,
    # pd_advection.cu (2 kernels)
    "pd_fluxes": bwd_pd_fluxes,
    "pd_renorm_apply": bwd_pd_renorm_apply,
}

#: Grid constants the map-factor kernels read and never carry a tangent for (the vertical coordinate and
#: the map factors): their handlers hold them at zero tangent, so the per-kernel dot test (G2) leaves them
#: unperturbed on both sides.  Indices are the kernels' argument positions in acoustic.cu (not WRF-exact).
CONSTANT_ARGUMENTS = {
    # dnw rdnw fnm fnp c1h c2h, msft msfu msfv
    "advance_mu_th_msf": {18, 19, 20, 21, 22, 23, 25, 26, 27},
    # rdn rdnw fnm fnp c1h c2h c1f c2f, msft
    "advance_w_phi_msf": {23, 24, 25, 26, 27, 28, 29, 30, 34},
}

JVP_HANDLERS = {
    "calc_cq": jvp_calc_cq,
    "calc_coefs": jvp_calc_coefs,
    "zero_sumflux": jvp_zero_sumflux,
    "advance_mu_th": jvp_advance_mu_th,
    "advance_w_phi": jvp_advance_w_phi,
    "advance_mu_th_msf": jvp_advance_mu_th_msf,
    "advance_w_phi_msf": jvp_advance_w_phi_msf,
    "advance_frame_phi_w_ring": jvp_advance_frame_phi_w_ring,
    "accumulate_sumflux": jvp_accumulate_sumflux,
    "finish_sumflux": jvp_finish_sumflux,
    "acoustic_uv_substep": jvp_acoustic_uv_substep,
    "flux_div_scalar": jvp_flux_div_scalar,
    "flux_div_u": jvp_flux_div_u,
    "flux_div_v": jvp_flux_div_v,
    "flux_div_w": jvp_flux_div_w,
    "pd_fluxes": jvp_pd_fluxes,
    "pd_renorm_apply": jvp_pd_renorm_apply,
}
