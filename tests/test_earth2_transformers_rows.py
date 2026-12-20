"""Earth-2 rows that run a Hugging Face transformers weather model (WeatherNext 2).

The rows are table data: the runner's generic transformers runtime reads the vocabulary,
derived inputs and member noise from the row's ``transformers`` block. These tests hold the
table to what the runtime writes, and the runtime to member replay: member k's output depends
only on its own seed, alone or inside an ensemble.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TABLE = json.loads((ROOT / "woof" / "authorities" / "earth2-models.v1.json").read_text(encoding="utf-8"))
ROWS = {key: row for key, row in TABLE["models"].items() if row.get("transformers")}
WEATHERNEXT2 = ("weathernext2", "weathernext2-model2", "weathernext2-model3", "weathernext2-model4",
                "weathernext2-mini")


def _runner():
    # The runner runs in the Earth-2 interpreter and imports no woof module; load it as that file.
    spec = importlib.util.spec_from_file_location("earth2_runner_under_test", ROOT / "woof" / "earth2_runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_weathernext2_rows_run_transformers_and_the_cyclones_rows_keep_their_class():
    assert set(WEATHERNEXT2) <= set(ROWS)
    for key in WEATHERNEXT2:
        assert "earth2studio_class" not in ROWS[key]
        assert ROWS[key]["experimental"] is True
        assert "not an official warning system" in ROWS[key]["scope"]
    assert TABLE["models"]["weathernext-cyclones"]["earth2studio_class"] == "WeatherNext2Cyclones"
    assert TABLE["models"]["weathernext-cyclones-mini"]["earth2studio_class"] == "WeatherNext2CyclonesMini"


@pytest.mark.parametrize("key", sorted(ROWS))
def test_row_declares_exactly_the_channels_the_runtime_writes(key):
    row, forecaster = ROWS[key], _runner().TransformersForecaster
    spec = row["transformers"]
    written = [name for template in spec["outputs"].values() for name in forecaster._expand(template, spec["levels_hpa"])]
    assert written == row["channels"]
    assert len(written) == len(set(written))
    asked = forecaster.initial_variables(spec, spec["levels_hpa"])
    for name, steps in spec["derived_inputs"].items():
        assert name not in asked
        for step in steps:
            for field in (step.get("copy"), step.get("where", {}).get("field")):
                assert field is None or field in asked
    assert set(spec["ic_surface_levtype"]) <= set(asked)
    assert row["members"]["native_rng"] == {"seed_method": "set_rng"}
    assert row["members"]["batch_size"] == 1
    assert row["initial_condition_source"] in TABLE["runtime"]["initial_condition_sources"]
    files = {item["path"]: item for item in row["weights"]["files"]}
    assert {"model.safetensors", "attention_mask.safetensors", "config.json", "preprocessor_config.json"} <= set(files)
    assert all(len(item["sha256"]) == 64 and item["size"] > 0 for item in files.values())
    assert row["weights"]["revision"] in row["weights"]["uri"]


@pytest.mark.parametrize("mode", ["forecast", "hindcast"])
def test_weathernext2_donor_is_the_ifs_analysis_it_starts_from(mode):
    from woof.earth2_run import resolve_donor_policy
    donor = resolve_donor_policy(ROWS["weathernext2"], datetime(2026, 12, 8, tzinfo=timezone.utc), mode)
    assert donor["id"] == "ifs"


def test_input_coords_are_read_from_the_checkpoint_config(tmp_path):
    forecaster = _runner().TransformersForecaster
    spec = ROWS["weathernext2-mini"]["transformers"]
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "pressure_levels": spec["levels_hpa"], "time_step_hours": 6, "num_input_timesteps": 2,
        "grid_latitudes": 181, "grid_longitudes": 360}))
    coords = forecaster.input_coords_from_package(spec, tmp_path)
    assert [int(value / np.timedelta64(1, "h")) for value in coords["lead_time"]] == [-6, 0]
    assert (coords["lat"][0], coords["lat"][-1], len(coords["lat"])) == (90.0, -90.0, 181)
    assert (coords["lon"][1], len(coords["lon"])) == (1.0, 360)
    variables = list(coords["variable"])
    assert "sst" not in variables and {"skt", "sithick", "lsm", "z", "t1000", "q50"} <= set(variables)
    assert "u100m" not in variables  # the Mini checkpoint has no 100 m wind


# --- the runtime itself, on a stand-in model with the transformers weather API ---------------

ICE = 271.46
NLAT, NLON = 5, 8


def _fake_transformers(spec, seen):
    import torch

    class Processor:
        def __init__(self):
            self.pressure_levels = spec["levels_hpa"]
            self.time_step_hours, self.num_input_timesteps = 6, 2
            self.grid_latitudes, self.grid_longitudes = NLAT, NLON
            self.static_variables = ["geopotential_at_surface", "land_sea_mask"]
            self.forcing_variables = ["year_progress_sin"]
            self.input_variables = list(spec["inputs"]) + self.forcing_variables
            self.target_variables = list(spec["outputs"])
            self.attention_mask = None
            self.noise_channels = 4

        @classmethod
        def from_pretrained(cls, root):
            return cls()

        def compute_forcings(self, seconds):
            return {"year_progress_sin": torch.zeros(np.shape(seconds))}

        def sample_noise(self, count, generator=None, device=None):
            return torch.randn(count, self.noise_channels, generator=generator, dtype=torch.float32).to(device)

    class Model:
        dtype = torch.float32
        config = SimpleNamespace(_attn_implementation="sdpa")

        @classmethod
        def from_pretrained(cls, root, use_kernels=False, **kwargs):
            return cls()

        def eval(self):
            return self

        def to(self, device):
            return self

        def generate(self, state, feature_extractor, seconds_since_epoch, num_steps, noise, attention_mask):
            seen.append({name: value.clone() for name, value in state.items()})
            assert num_steps == 1 and noise.shape[0] == 1
            kick = noise[0].sum(dim=1)
            forecast, advanced = {}, dict(state)
            for name in spec["outputs"]:
                if name in state:
                    last = state[name][:, -1]
                    shape = (-1,) + (1,) * (last.ndim - 1)
                    forecast[name] = last + kick.reshape(shape)
                    advanced[name] = torch.cat([state[name][:, 1:], forecast[name][:, None]], dim=1)
                else:
                    forecast[name] = kick.reshape(-1, 1, 1).expand(-1, NLAT, NLON).clone()
            return SimpleNamespace(forecasts=[forecast], state=advanced,
                                   valid_time=torch.as_tensor(seconds_since_epoch) + 21600)

    module = ModuleType("transformers")
    setattr(module, spec["processor_class"], Processor)
    setattr(module, spec["model_class"], Model)
    return module


def _initial_state(forecaster, members):
    rng = np.random.default_rng(5)
    coords = forecaster.input_coords()
    variables = list(coords["variable"])
    lat = np.linspace(90.0, -90.0, NLAT)
    x = rng.normal(280.0, 5.0, (1, 1, 2, len(variables), NLAT, NLON)).astype("float32")
    x[..., variables.index("skt"), :, :] = np.linspace(260.0, 300.0, NLAT * NLON).reshape(NLAT, NLON)
    x[..., variables.index("sithick"), :, :] = np.nan  # land and lakes carry no ice thickness
    x[..., variables.index("sithick"), 0, :] = 0.8      # sea ice along the northernmost row
    x[..., variables.index("lsm"), :, :] = 0.0
    x[..., variables.index("lsm"), :, :2] = 1.0         # land in the first two columns
    x = np.repeat(x, members, axis=0)
    out = OrderedDict(ensemble=np.arange(members), time=np.array([np.datetime64("2026-12-08T00:00")]),
                      lead_time=coords["lead_time"], variable=np.array(variables), lat=lat, lon=coords["lon"])
    return x, out


def _run(forecaster, seeds, steps=3):
    import torch
    x, coords = _initial_state(forecaster, len(seeds))
    forecaster.seeds = [int(seed) for seed in seeds]
    frames = []
    for frame, _ in forecaster.create_iterator(torch.as_tensor(x), coords):
        frames.append(frame.clone())
        if len(frames) > steps:
            break
    return torch.stack(frames), coords


@pytest.fixture()
def forecaster(monkeypatch):
    pytest.importorskip("torch")
    spec = ROWS["weathernext2"]["transformers"]
    seen = []
    monkeypatch.setitem(__import__("sys").modules, "transformers", _fake_transformers(spec, seen))
    import torch
    model = _runner().TransformersForecaster(spec, "unused-package-root")
    model.seen = seen
    model.nlat, model.nlon = NLAT, NLON
    yield model
    torch.use_deterministic_algorithms(False)


def test_rows_that_ask_for_it_run_torch_deterministic_algorithms(forecaster, monkeypatch):
    import torch
    assert all(ROWS[key]["transformers"]["deterministic_algorithms"] for key in WEATHERNEXT2)
    assert torch.are_deterministic_algorithms_enabled()
    assert forecaster.deterministic is True
    torch.use_deterministic_algorithms(False)
    spec = dict(ROWS["weathernext2"]["transformers"], deterministic_algorithms=False)
    monkeypatch.setitem(__import__("sys").modules, "transformers", _fake_transformers(spec, []))
    assert _runner().TransformersForecaster(spec, "unused-package-root").deterministic is False
    assert not torch.are_deterministic_algorithms_enabled()


def _same(a, b):
    """Bitwise equal, NaN where the other is NaN (sst is missing over land)."""
    import torch
    return torch.equal(a.isnan(), b.isnan()) and torch.equal(torch.nan_to_num(a, nan=0.0), torch.nan_to_num(b, nan=0.0))


def test_member_replays_alone_exactly_as_inside_an_ensemble(forecaster):
    ensemble, _ = _run(forecaster, [333, 334])
    alone, _ = _run(forecaster, [333])
    second, _ = _run(forecaster, [334])
    assert _same(ensemble[:, 0], alone[:, 0])
    assert _same(ensemble[:, 1], second[:, 0])
    assert _same(ensemble[0, 0], ensemble[0, 1])                # one analysis at lead 0
    assert not _same(ensemble[1, 0], ensemble[1, 1])            # their own noise afterwards
    again, _ = _run(forecaster, [333])
    assert _same(again, alone)


def test_rows_without_their_own_seed_are_refused(forecaster):
    import torch
    x, coords = _initial_state(forecaster, 2)
    forecaster.seeds = [333]
    with pytest.raises(ValueError, match="one member seed each"):
        next(forecaster.create_iterator(torch.as_tensor(x), coords))


def test_sst_is_derived_and_the_model_sees_ascending_latitude(forecaster):
    frames, coords = _run(forecaster, [333], steps=1)
    variables = list(coords["variable"])
    x, _ = _initial_state(forecaster, 1)
    skt = x[0, 0, -1, variables.index("skt")]
    state = forecaster.seen[0]
    sst = state["sea_surface_temperature"][0, -1].numpy()       # ascending latitude, as the model reads it
    expected = np.where(skt < ICE, ICE, skt)
    expected[0, :] = ICE                                         # sea ice
    expected[:, :2] = np.nan                                     # land
    expected = expected.astype(np.float32)
    np.testing.assert_array_equal(sst, expected[::-1])
    written = list(forecaster.output_variables())
    lead0 = frames[0, 0, 0, 0].numpy()                           # back in Earth-2 order (north first)
    np.testing.assert_array_equal(lead0[written.index("t2m")], x[0, 0, -1, variables.index("t2m")])
    np.testing.assert_array_equal(lead0[written.index("sst")], expected)
    assert (lead0[written.index("tp06")] == 0).all()
    assert state["geopotential_at_surface"].shape == (NLAT, NLON)


def test_surface_levtype_is_requested_only_for_the_named_parameters(tmp_path, monkeypatch):
    pytest.importorskip("earth2studio")
    from earth2studio.data import ecmwf
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))
    source_class = ecmwf._ECMWFOpenDataSource
    monkeypatch.setattr(source_class, "_download_ifs_grib_cached", source_class._download_ifs_grib_cached)
    unfixed = source_class._download_ifs_grib_cached
    requests = []

    class Client:
        def retrieve(self, request):
            requests.append(dict(request))
            Path(request["target"]).parent.mkdir(parents=True, exist_ok=True)
            Path(request["target"]).write_bytes(b"")

    source = ecmwf.IFS(source="aws", cache=True, verbose=False)
    source.client = Client()

    def fetch(download, variable, levtype, level):
        return asyncio.run(download(source, datetime(2026, 12, 8), timedelta(0), variable, levtype, level))

    _runner()._surface_levtype_requests(["z"])
    fixed = source_class._download_ifs_grib_cached
    surface = fetch(fixed, "z", "sfc", "")
    pressure = fetch(fixed, "t", "pl", "500")
    assert requests[0]["levtype"] == "sfc"
    assert "levtype" not in requests[1]
    # A file cached by the unfixed request (all 14 z messages) is never read back as surface z.
    assert fetch(unfixed, "z", "sfc", "") != surface
    assert fetch(unfixed, "t", "pl", "500") == pressure


def test_a_cut_short_open_data_download_is_never_read_back(tmp_path, monkeypatch):
    pytest.importorskip("earth2studio")
    from earth2studio.data import ecmwf
    monkeypatch.setenv("EARTH2STUDIO_CACHE", str(tmp_path))
    source_class = ecmwf._ECMWFOpenDataSource
    monkeypatch.setattr(source_class, "_download_ifs_grib_cached", source_class._download_ifs_grib_cached)
    message = b"GRIB" + bytes(16) + b"7777"
    answers, targets = [], []

    class Client:
        def retrieve(self, request):
            target = Path(request["target"])
            target.parent.mkdir(parents=True, exist_ok=True)
            targets.append(target)
            answer = answers.pop(0)
            target.write_bytes(answer if isinstance(answer, bytes) else b"")
            if not isinstance(answer, bytes):
                raise answer

    source = ecmwf.IFS(source="aws", cache=True, verbose=False)
    source.client = Client()

    def fetch(download, variable="t", levtype="pl", level="500"):
        return asyncio.run(download(source, datetime(2026, 12, 8), timedelta(0), variable, levtype, level))

    answers[:] = [b""]                                          # what an interrupted download left before this rule
    left = Path(fetch(source_class._download_ifs_grib_cached))
    assert left.read_bytes() == b""
    runner = _runner()
    runner._whole_open_data_files(source)
    fixed = source_class._download_ifs_grib_cached
    runner._whole_open_data_files(source)
    assert source_class._download_ifs_grib_cached is fixed      # installed once
    answers[:] = [message]
    assert Path(fetch(fixed)) == left and left.read_bytes() == message
    assert Path(fetch(fixed)).read_bytes() == message           # a whole file is read back, not fetched again
    assert len(targets) == 2

    answers[:] = [TimeoutError("read timed out")]
    with pytest.raises(TimeoutError):
        fetch(fixed, "u")
    answers[:] = [message[:-4]]
    with pytest.raises(OSError, match="cut-short"):
        fetch(fixed, "v")
    assert [path for path in left.parent.iterdir() if path.is_file()] == [left]     # neither left a file
    # The surface request marker still works over it.
    runner._surface_levtype_requests(["z"])
    runner._whole_open_data_files(source)
    marked = source_class._download_ifs_grib_cached
    assert marked._gpuwm_original is fixed
    answers[:] = [message]
    assert Path(fetch(marked, "z", "sfc", "")).read_bytes() == message
