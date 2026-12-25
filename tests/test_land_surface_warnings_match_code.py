"""The RUC and Noah-MP warnings say what the code does.

The breakage it prevents (item 382 of 20 Dec 2026): `woof physics` showed RUC users "SFCEVP is DOUBLE
COUNTED, on purpose ... A user integrating SFCEVP as a water budget must halve it" while both RUC paths
accumulate it once, so a user who followed it halved a correct budget; it named the microphysics with
their own SR as (1, 6, 8, 10, 18), leaving out 28, the default HRRR scheme; and Noah-MP's said crop,
irrigation, infiltration and tile drainage were "admitted at 0 only" while the config admits more.
tools/build_registry.py now writes the three sentences from the code; this holds the shipped registry
to it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _land():
    registry = json.loads((REPO / "woof" / "physics_registry_v2.json").read_text(encoding="utf-8"))
    return registry["components"]["land_surface"]["options"]


def test_sfcevp_is_one_accumulation_in_the_code_and_the_warning():
    driver = (REPO / "woof/core/kernels/ruc_fused_driver.cuh").read_text(encoding="utf-8")
    assert driver.count("D_F(sfcevp)=A(D_F(sfcevp),M(D_F(qfx),dt))") == 1
    text = " ".join(_land()["ruc-lsm"]["warnings"])
    assert "DOUBLE COUNTED" not in text and "must halve" not in text
    assert "SFCEVP is accumulated once per step" in text


def test_the_sr_warning_names_every_scheme_that_hands_ruc_its_own_sr():
    from woof.core.physics import microphysics_scheme_sr_available

    with_sr = [mp for mp in range(0, 256) if microphysics_scheme_sr_available(mp)]
    assert 28 in with_sr and 8 in with_sr
    [warning] = [w for w in _land()["ruc-lsm"]["warnings"] if w.startswith("SR reaches RUC")]
    named = [int(n) for n in re.search(r"under mp_physics ([\d, ]+) \(", warning).group(1).split(", ")]
    assert named == with_sr
    assert "(1, 6, 8, 10, 18)" not in warning


def test_the_noahmp_warning_names_the_values_the_config_admits():
    from woof.config import NOAHMP_OPTION_VALUES

    [warning] = [w for w in _land()["noah-mp"]["warnings"]
                 if w.startswith("The pinned option identity is the exact WRF Registry default")]
    assert "admitted at 0 only" not in warning
    for name in ("opt_crop", "opt_irr", "opt_irrm", "opt_infdv", "opt_tdrn"):
        values = sorted(NOAHMP_OPTION_VALUES[name])
        assert len(values) > 1, name
        spelled = re.search(rf"{name} ([\d/-]+)", warning).group(1)
        if "-" in spelled:
            low, high = map(int, spelled.split("-"))
            assert list(range(low, high + 1)) == values, name
        else:
            assert [int(v) for v in spelled.split("/")] == values, name
