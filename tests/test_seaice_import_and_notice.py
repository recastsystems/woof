"""An imported WRF setup keeps WRF's fixed sea ice; the sea-ice model says when it switches on."""
from types import SimpleNamespace


def test_an_imported_wrf_namelist_leaves_the_ice_model_off(tmp_path):
    from test_namelist_import import WPS_TEXT, INPUT_TEXT
    from woof.experiment import load_experiment
    from woof.namelist_import import import_namelists
    wps, inp, out = (tmp_path / name for name in ("namelist.wps", "namelist.input", "experiment.toml"))
    wps.write_text(WPS_TEXT)
    inp.write_text(INPUT_TEXT)
    text, report = import_namelists(wps, inp)
    out.write_text(text)
    assert {domain.run.seaice_prognostic for domain in load_experiment(out).domains} == {False}
    assert "seaice_prognostic = false" in text


def test_a_written_setting_wins(tmp_path):
    from woof.physics_source_defaults import with_physics_defaults_text
    text = with_physics_defaults_text("[shared]\nseaice_prognostic = true\n", {"seaice_prognostic": False})
    assert "seaice_prognostic = true" in text and "false" not in text


def test_the_line_names_the_prior_and_the_switch():
    from woof.ocean.seaice import activation_line
    cfg = SimpleNamespace(seaice_initial_thickness=1.0)
    line = activation_line(12345, cfg, thickness_given=False)
    assert "12,345" in line and "1 m thick" in line and "seaice_prognostic = false" in line
    assert "1 m" not in activation_line(5, cfg, thickness_given=True)
    line = activation_line(900, cfg, thickness_given=False, mean=0.234, without=12)
    assert "source's own thickness, 0.23 m on average (12 columns without one at 1 m)" in line
