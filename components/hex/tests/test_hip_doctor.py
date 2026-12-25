"""An explicitly selected AMD doctor fails as a required gap, names its first failed check with the install step for
it, and skips the CUDA probes."""
from woof.hex import doctor


def test_failed_amd_smoke_is_a_required_missing_finding(monkeypatch):
    monkeypatch.setenv("WOOF_BACKEND", "amd")
    # A machine that selects AMD has its card: the public battery declares none (WOOF_HEX_NO_LOCAL_GPU=1), which
    # makes every runtime gap optional, so this test failed there and only there.
    for variable in ("WOOF_HEX_NO_LOCAL_GPU", "GPUWM_NO_LOCAL_GPU"):
        monkeypatch.delenv(variable, raising=False)
    from woof import hip_doctor
    report=dict(ok=False,backend="amd",rocm_version="7.2",gfx_target="gfx942",wave_size=64,kernel_smoke=False)
    monkeypatch.setattr(hip_doctor,"run",lambda:report)
    findings=doctor.check_gpu_runtime()
    assert doctor.blocking_gaps(findings)==findings
    assert findings[0].evidence==report


def test_amd_architecture_comes_from_the_hip_smoke(monkeypatch):
    monkeypatch.setenv("WOOF_BACKEND", "amd")
    def forbidden():raise AssertionError("AMD doctor must not probe CUDA")
    monkeypatch.setattr(doctor,"_card_probe",forbidden)
    assert doctor.check_gpu_architecture()==[]


def _report(*checks):
    return dict(ok=False, backend="amd", rocm_version=None, gfx_target=None, wave_size=None, kernel_smoke=False,
                checks=[dict(name=name, ok=error is None, **({"error": error} if error else {"detail": "fine"}))
                        for name, error in checks])


def _finding(monkeypatch, report):
    monkeypatch.setenv("WOOF_BACKEND", "amd")
    monkeypatch.setattr(doctor, "_no_local_gpu", lambda: False)
    from woof import hip_doctor
    monkeypatch.setattr(hip_doctor, "run", lambda: report)
    (finding,) = doctor.check_gpu_runtime()
    return finding


def test_a_missing_hipcc_is_named_with_the_rocm_tools_not_the_same_command(monkeypatch):
    """0.7.13 printed "ROCm None; gfx None; wave None; kernel smoke False" and, as its remedy, the command that had just
    failed."""
    finding = _finding(monkeypatch, _report(
        ("backend", None), ("device", None),
        ("compiler", "RuntimeError: HIP compilation needs hipcc on PATH or HIPCC pointing to the ROCm compiler"),
        ("kernel/warp grouping", "RuntimeError: HIP compilation needs hipcc on PATH")))
    assert finding.status == doctor.MISSING and finding.required
    assert "woof hex doctor" not in finding.remedy
    assert "compiler failed" in finding.detail and "hipcc on PATH" in finding.detail
    assert finding.commands() == ["export PATH=/opt/rocm/bin:$PATH"]
    assert "ROCm 7 development tools" in finding.remedy


def test_a_cuda_cupy_is_replaced_by_the_rocm_extra(monkeypatch):
    monkeypatch.setattr(doctor, "_installed_cupy_wheels", lambda: ["cupy-cuda12x"])
    finding = _finding(monkeypatch, _report(
        ("backend", "RuntimeError: WOOF_BACKEND=hip needs a ROCm-built CuPy; this CuPy is compiled for CUDA")))
    assert "woof hex doctor" not in finding.remedy
    assert finding.commands()[:2] == ["python -m pip uninstall -y cupy-cuda12x",
                                      "python -m pip install 'recast-woof[rocm]'"]
    assert "backend failed" in finding.detail


def test_an_engine_without_the_amd_checks_is_a_gap_with_the_install_line(monkeypatch):
    monkeypatch.setenv("WOOF_BACKEND", "amd")
    from woof import hip_doctor

    def broken():
        raise ImportError("No module named 'cupy'")

    monkeypatch.setattr(hip_doctor, "run", broken)
    monkeypatch.setattr(doctor, "_installed_cupy_wheels", lambda: [])
    monkeypatch.setattr(doctor, "_no_local_gpu", lambda: False)
    (finding,) = doctor.check_gpu_runtime()
    assert finding.status == doctor.MISSING and finding.required
    assert "python -m pip install 'recast-woof[rocm]'" in finding.commands()


def test_the_cuda_kernel_compiler_check_is_skipped_when_amd_is_selected(monkeypatch):
    """0.7.13 told an AMD user to upgrade woof hex because the CUDA kernel compiler identity could not be read."""
    monkeypatch.setenv("WOOF_BACKEND", "amd")

    def forbidden():
        raise AssertionError("AMD doctor must not probe the CUDA compiler")

    monkeypatch.setattr(doctor, "_compiler_identity_probe", forbidden)
    assert doctor.check_kernel_pack() == []
