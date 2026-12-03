"""The strict environment capture pins the CUDA 12 and CUDA 13 wheel spellings alike.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 rehearsal HX5 and HX6, 27 Nov 2026): on a CUDA 12 pip install with no nvcc every
gate refused with "CUDA capture: No package metadata was found for nvidia-cuda-nvrtc"."""
import importlib.metadata

import pytest

from woof.hex import verification_environment as ve


def _installed(present):
    def version(name):
        if name in present:
            return present[name]
        raise importlib.metadata.PackageNotFoundError(name)
    return version


def test_cuda12_wheels_are_pinned_by_their_own_names(monkeypatch):
    monkeypatch.setattr(ve.importlib.metadata, "version", _installed(
        {"nvidia-cuda-nvrtc-cu12": "12.9.86", "nvidia-cuda-runtime-cu12": "12.9.79"}))
    assert ve.cuda_wheel_versions() == {"nvidia-cuda-nvrtc-cu12": "12.9.86", "nvidia-cuda-runtime-cu12": "12.9.79"}


def test_cuda13_wheels_and_the_toolkit_are_pinned(monkeypatch):
    monkeypatch.setattr(ve.importlib.metadata, "version", _installed(
        {"cuda-toolkit": "13.0.2", "nvidia-cuda-nvrtc": "13.0.88", "nvidia-cuda-runtime": "13.0.96"}))
    assert ve.cuda_wheel_versions() == {"cuda-toolkit": "13.0.2", "nvidia-cuda-nvrtc": "13.0.88",
                                        "nvidia-cuda-runtime": "13.0.96"}


def test_a_missing_compiler_wheel_is_named(monkeypatch):
    monkeypatch.setattr(ve.importlib.metadata, "version", _installed({"nvidia-cuda-runtime-cu12": "12.9.79"}))
    with pytest.raises(importlib.metadata.PackageNotFoundError, match="nvidia-cuda-nvrtc-cu12"):
        ve.cuda_wheel_versions()
