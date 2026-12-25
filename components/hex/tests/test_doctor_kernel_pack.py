"""``woof hex doctor`` names the kernel pack this install uses, and warns when there is none.

THE BREAKAGE (woof hex 0.4.12 post-publish check, 2026-11-05): ``cupy-cuda13x[ctk]`` pulled NVRTC 13.5.37,
published after the gate.  No pack was pinned for it, so a fresh ``[gpu-cu13]`` install compiled every kernel
through NVRTC for about 100 s before its first step, and doctor printed "Every check passed".  Since 0.7.15 a pack
serves every NVRTC of its CUDA major, so what is left to warn of is a CUDA major with no pack.
"""

from __future__ import annotations

from woof.hex import assets, doctor


def _identity(nvrtc, library, package):
    return {"cupy": "14.2.0", "nvrtc": list(nvrtc), "cupy_package": "cupy-cuda13x==14.2.0",
            "nvrtc_package": package, "nvrtc_library_sha256": library,
            "cache_key": "87417f5ddafec4c853dab1863f8bb308dafc152c", "use_ptx": False, "use_pch": False,
            "debug": "0"}


#: An NVRTC published after the newest pack (a stand-in library digest): what 13.5.37 was to 0.4.12.
NVRTC_NEWER = _identity((13, 6), "0" * 64, "nvidia-cuda-nvrtc==13.6.0")
#: A CUDA major with no pack.
NVRTC_UNPINNED = _identity((11, 8), "0" * 64, "nvidia-cuda-nvrtc-cu11==11.8.89")


def test_a_cuda_major_without_a_pack_is_a_warning_and_not_every_check_passed(monkeypatch):
    monkeypatch.setattr(doctor, "_compiler_identity_probe", lambda: {"identity": NVRTC_UNPINNED})
    monkeypatch.setattr(doctor.cards, "installed_architectures", lambda: ("sm_120",))
    [finding] = doctor.check_kernel_pack()
    assert finding.status == doctor.WARN
    assert not finding.required
    assert "NVRTC major 11" in finding.detail
    assert "\nWARN    prebuilt kernel pack: none for this compiler" in doctor.render([finding], explain=False)


def test_an_nvrtc_newer_than_every_pack_has_one(monkeypatch):
    monkeypatch.setattr(doctor, "_compiler_identity_probe", lambda: {"identity": NVRTC_NEWER})
    monkeypatch.setattr(doctor.cards, "installed_architectures", lambda: ("sm_120",))
    [finding] = doctor.check_kernel_pack()
    assert finding.status in (doctor.INFO, doctor.VERIFIED), finding
    assert "13.6" in finding.detail and "built with nvidia-cuda-nvrtc==13." in finding.detail


#: What the ``[gpu-cu13]`` extra installs (nvidia-cuda-nvrtc<=13.5.37), measured on a fresh install 2026-11-05.
NVRTC_135 = _identity((13, 5), "98a317ff5d2176dee5a04235c6663f8d553d5ed95b3104cbf7fb198cbf76a10d",
                      "nvidia-cuda-nvrtc==13.5.37")
#: The NVRTC 0.4.13's capped extra installed; its pack stays pinned for installs that hold it.
NVRTC_134 = _identity((13, 4), "d8f82e7019fe990bcd9efe4c5c444c036ddf2d5df95090d3965ae62be2009a2c",
                      "nvidia-cuda-nvrtc==13.4.92")


def test_the_nvrtc_a_fresh_cu13_install_loads_has_its_pack(monkeypatch):
    monkeypatch.setattr(doctor, "_compiler_identity_probe", lambda: {"identity": NVRTC_135})
    monkeypatch.setattr(doctor.cards, "installed_architectures", lambda: ("sm_120",))
    monkeypatch.setattr(assets, "resolve_pack", lambda identity, card=None: (None, "not staged"))
    [finding] = doctor.check_kernel_pack()
    size = assets.load_pins()["assets"]["kernel-pack-cuda13.4.json"]["parts"]["sm_120"]["bytes"]   # this card's own file
    assert finding.status == doctor.INFO and finding.brief == f"{size / 1e6:.0f} MB, fetched once by the first run", finding
    monkeypatch.setattr(assets, "resolve_pack", lambda identity, card=None: (assets.PINS, None))
    [finding] = doctor.check_kernel_pack()
    assert finding.status == doctor.VERIFIED and finding.brief == "on this machine", finding.detail
    name, row, reason = assets.compatible_pack(NVRTC_135)
    assert reason is None and name == "kernel-pack-cuda13.4.json"
    assert row["compiler"]["nvrtc_package"] == "nvidia-cuda-nvrtc==13.4.92"
    name, row, reason = assets.compatible_pack(NVRTC_134)
    assert reason is None and name == "kernel-pack-cuda13.4.json"


def test_no_compiler_is_information_only(monkeypatch):
    monkeypatch.setattr(doctor, "_compiler_identity_probe", lambda: {"error": "ModuleNotFoundError: cupy"})
    [finding] = doctor.check_kernel_pack()
    assert finding.status == doctor.INFO and not finding.required


def test_the_runtime_and_doctor_share_one_rule():
    path, reason = assets.resolve_pack(NVRTC_UNPINNED)
    assert path is None and "no kernel-pack pin for loaded NVRTC major 11" in reason
