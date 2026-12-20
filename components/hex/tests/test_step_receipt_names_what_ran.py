"""The column-physics step receipt names the schemes the run selected, not the v8.4.1 template's.

THE BREAKAGE THIS PREVENTS (a 60 km tempo_edmf case, 30 Nov 2026): every step receipt listed
physics_components legacy_rrtmg_lw, legacy_rrtmg_sw, cld_fraction, sf_monin_obukhov_rev, sf_noahmp, bl_ysu,
cu_grell_freitas, mp_wsm6_post_rk and gwd_scheme "off", while the configuration was tempo_edmf (RRTMGP,
sat-MEDMF, scale-aware SAS, TEMPO) and the column aggregate ran the GSL drag. A run on the template's own selectors
keeps the receipt it always had. Host-only: the provenance is a stand-in carrier."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from woof.hex import arwen_les, cuda_driver, cuda_physics_v841

FACTORY = "woof.core.mpas_column_batch.run_mpas_column_batch"
TEMPLATE = ("legacy_rrtmg_lw", "legacy_rrtmg_sw", "cld_fraction", "sf_monin_obukhov_rev", "sf_noahmp", "bl_ysu",
            "cu_grell_freitas", "mp_wsm6_post_rk")
TEMPO_EDMF = {"config_microp_scheme": "mp_tempo@900", "config_convection_scheme": "cu_gfs_sas",
              "config_pbl_scheme": "bl_satmedmf", "config_sfclayer_scheme": "sf_monin_obukhov_rev",
              "config_lsm_scheme": "sf_noahmp", "config_gwdo_scheme": "bl_ugwp_gwdo",
              "config_radt_lw_scheme": "rrtmgp_lw", "config_radt_sw_scheme": "rrtmgp_sw",
              "config_radt_cld_scheme": "cld_fraction"}
TEMPLATE_SELECTORS = {"config_microp_scheme": "mp_wsm6", "config_convection_scheme": "cu_grell_freitas",
                      "config_pbl_scheme": "bl_ysu", "config_sfclayer_scheme": "sf_monin_obukhov_rev",
                      "config_lsm_scheme": "sf_noahmp", "config_gwdo_scheme": "off",
                      "config_radt_lw_scheme": "rrtmg_lw", "config_radt_sw_scheme": "rrtmg_sw",
                      "config_radt_cld_scheme": "cld_fraction"}


def _lane(monkeypatch, selectors):
    carrier = cuda_physics_v841.CudaPhaseOneExecutionProvenanceV841
    monkeypatch.setattr(carrier, "validate", lambda self: None)
    monkeypatch.setattr(arwen_les, "validate", lambda config: None)
    provenance = object.__new__(carrier)
    for name, value in {"arwen_commit": "c", "aggregate_factory": FACTORY, "phase1_orchestration": "o",
                        "source_manifest": (("a", "b"),), "h_diabatic_applied": True, "gwd_selector": "off"}.items():
        object.__setattr__(provenance, name, value)
    config = SimpleNamespace(phase1_arwen_commit="c", phase1_aggregate_factory=FACTORY, phase1_orchestration="o",
                             phase1_source_manifest=(("a", "b"),), phase1_h_diabatic_applied=True,
                             config_les_model="none", **selectors)
    return cuda_driver._v841_physics_receipt_lane(config, provenance)


def test_a_tempo_edmf_step_receipt_names_tempo_edmf_and_its_drag(monkeypatch):
    lane = _lane(monkeypatch, TEMPO_EDMF)
    assert lane["physics_components"] == ("rrtmgp_lw", "rrtmgp_sw", "cld_fraction", "sf_monin_obukhov_rev",
                                          "sf_noahmp", "bl_satmedmf", "cu_gfs_sas", "mp_tempo@900",
                                          "bl_ugwp_gwdo")
    assert lane["gwd_scheme"] == "bl_ugwp_gwdo" and lane["gwd_evidence"] is None


def test_convection_off_is_left_out():
    config = SimpleNamespace(**{**TEMPO_EDMF, "config_convection_scheme": "off"})
    assert "cu_grell_freitas" not in cuda_driver._v841_ran_components(config, TEMPLATE)
    assert "off" not in cuda_driver._v841_ran_components(config, TEMPLATE)


def test_the_template_selectors_keep_the_receipt_they_always_had(monkeypatch):
    lane = _lane(monkeypatch, TEMPLATE_SELECTORS)
    assert lane["physics_components"] == TEMPLATE == tuple(cuda_driver.CUDA_V841_PHYSICS_COMPONENTS)
    assert lane["gwd_scheme"] == "off"
