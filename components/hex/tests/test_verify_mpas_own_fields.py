# SPDX-License-Identifier: Apache-2.0
"""``verify-mpas`` compares whole files with MPAS's own, so its forecast writes MPAS's fields and attributes alone."""
import inspect

from woof.hex import parcel_fields, verify_mpas, wind_max


def test_the_comparison_run_leaves_our_added_fields_out(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (21 Dec 2026, before 0.7.15): 650,457,072 words of the headline forecast were equal
    and the check was red, because the maps' CAPE fields, two comments and the hour's strongest wind were in the files."""
    source = inspect.getsource(verify_mpas)
    for name in (parcel_fields.ENV, wind_max.ENV):
        assert f'"{name}": "off"' in source
        monkeypatch.setenv(name, "off")
    assert not parcel_fields.enabled()
    output = type("Output", (), {"streams": {}})()
    assert wind_max.attach_mpas(object(), output) == {"enabled": False, "reason": f"{wind_max.ENV} is off"}
