"""A default run holds no binary64: not in a column scheme's text, not in a carrier's, not in the dynamics.

Strict numerics exists to match the reference and keeps every binary64 word. THE BREAKAGE THIS PREVENTS (audit of
20 December 2026): the default physics evaluated its elementary functions in software binary64 and several schemes
their whole arithmetic, up to 24,192 binary64 instructions in one land kernel, on cards that run binary64 at 1/64
of the binary32 rate."""
import ast
import re
from pathlib import Path

import woof
import pytest

import woof.hex
from woof.hex import numerics
from woof.hex.mpasphys import binary32_source as b32

ROOT = Path(woof.hex.__file__).parent
ENGINE_KERNELS = Path(woof.__file__).parent / "core/kernels"
STRICT_WORDS = ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT", numerics.ENV, "WOOF_HEX_FAST_DEFAULT", "WOOF_HEX_FAST_PHYSICS")


@pytest.fixture
def default_run(monkeypatch):
    """A process as every front door leaves it for a plain forecast (the suite's own setting is strict)."""
    for name in STRICT_WORDS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    numerics._reset_for_tests()
    assert b32.form() == "fast"
    yield
    numerics._reset_for_tests()


#: Opt-in schemes and shapes whose own arrays are binary64, by the file that compiles them. None is in a suite's row.
OPT_IN = {
    "mpasphys/cam_rad_v842.py": "CAM radiation (config_radt_lw_scheme=cam_lw)",
    "mpasphys/ocean_pwp_v842.py": "the column ocean",
    "mpasphys/oml_v842.py": "the slab ocean (config_oml1d): some sixty operations per ocean column",
    "mpasphys/mcica_seed_rule.py": "integer seeds",
}
COMPILES = re.compile(r"\b(?:compile_using_nvrtc|direct_image|raw_image|compileProgram)$")
#: Compile points whose text is a scheme's own binary32 form (its composing function takes the form by name).
OWN_FORM = {
    "mpasphys/bl_mynn_v842.py", "mpasphys/thompson_v842.py", "mpasphys/thompson_aero_v842.py",
    "mpasphys/rrtmg_lw_v842.py", "mpasphys/rrtmg_sw_v842.py", "mpasphys/ugwp_oro_v842.py", "mpasphys/gf_mpas_v842.py",
    "mpasphys/strict_cache_v842.py",       # the carriers' cache, given text its caller converted
    "mpasphys/ice_size_v842.py",           # one text, binary32 in every mode
    "mpasphys/rrfs/tempo_v303.py", "mpasphys/rrfs/tempo_v325.py", "mpasphys/rrfs/tempo_phase_v303.py",
    "mpasphys/rrfs/tempo_phase_v325.py", "mpasphys/rrfs/tempo_start_sizes.py", "mpasphys/rrfs/mynn_fast_v611.py",
    "mpasphys/rrfs/mp_nssl2m.py", "mpasphys/rrfs/mynn_start_cover.py", "mpasphys/rrfs/nssl_start_sizes.py",
}


def _compile_points():
    for path in sorted((ROOT / "mpasphys").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef):
                continue
            calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]
            names = {getattr(c.func, "attr", getattr(c.func, "id", "")) for c in calls}
            if any(COMPILES.search(name) for name in names):
                yield path.relative_to(ROOT).as_posix(), function.name, names


def test_every_column_scheme_compiles_its_default_text():
    """A scheme that hands NVRTC its strict text in a default run brings its binary64 back."""
    missed = [(path, name) for path, name, names in _compile_points()
              if path not in OPT_IN and path not in OWN_FORM and "default_text" not in names]
    assert not missed


def test_no_default_text_of_a_column_scheme_holds_binary64(default_run):
    from woof.hex.cuda_backend.aot_build import physics_inventory
    held = {}
    from woof.hex.mpasphys import (bl_mynn_v842 as mynn, resources_build as resources, rrtmg_sw_v842 as sw,
                                  thompson_aero_v842 as aerosol, thompson_v842 as thompson)
    own = [{"physics_family": "rrtmg_sw", "source": sw.module_source("", ENGINE_KERNELS, "fast")},
           {"physics_family": "bl_mynn", "source": mynn.module_source(resources.mynn_maths(resources._vendored_maths()),
                                                                       numerics="fast")}]
    # The pack holds these three in the form of WOOF_HEX_FAST_PHYSICS=0 too; a default run composes the binary32 one.
    maths = resources.thompson_maths(resources._vendored_maths())
    own += [{"physics_family": family, "source": module.cuda_source(device_math_source=maths, max_levels=55,
                                                                    workspace=workspace, numerics="fast")}
            for family, module, workspace in (("thompson_workspace", thompson, True), ("thompson", thompson, False),
                                              ("thompson_aero_workspace", aerosol, True))]
    named = {row["physics_family"] for row in own}
    for row in [row for row in physics_inventory("fast") if row.get("physics_family") not in named] + own:
        text = b32.default_text(row["source"], "fast")
        if "MPAS_FTZ_FALLBACK_ENABLED" in text:
            text = b32.without_fallback(text)
        words = b32.binary64_words(text)
        if words:
            held[row.get("physics_family")] = words[:6]
    assert not held


#: Families of :data:`OWN_FORM` whose run compiles the text as it stands. Their texts still carry the strict arithmetic's
#: helper functions, which a default run never calls, so the text says nothing: the compiled instructions do.
COMPILED_AS_WRITTEN = ("tempo_rrfs", "tempo_rrfs_v325", "tempo_rrfs_phase", "tempo_rrfs_tail", "tempo_rrfs_phase_v325",
                       "tempo_rrfs_tail_v325", "gf_mpas", "nssl_rrfs", "rrfs_mynnedmf_fast", "rrfs_ruc_lsm_fast",
                       "rrfs_sf_mynnsfc_fast", "ugwp_oro_fast", "tempo_rrfs_start_sizes")


def _binary64_instructions(row):
    """The binary64 instructions NVRTC keeps of a pack row's text (its PTX; no card needed). Declarations are not counted."""
    from cupy_backends.cuda.libs import nvrtc
    program = nvrtc.createProgram(row["source"], "kern.cu", (), ())
    options = [o for o in row["options"] if "arch" not in o and "gpu" not in o] + ["--gpu-architecture=compute_89"]
    nvrtc.compileProgram(program, options)
    text = nvrtc.getPTX(program)
    text = text if isinstance(text, str) else text.decode(errors="replace")
    return [line.strip() for line in text.splitlines()
            if re.search(r"\.f64\b", line) and not re.match(r"\s*\.(?:global|reg|param|visible|extern)\b", line)]


def test_a_scheme_compiled_as_written_keeps_no_binary64_instruction(default_run):
    pytest.importorskip("cupy_backends.cuda.libs.nvrtc")
    from concurrent.futures import ThreadPoolExecutor
    from woof.hex.cuda_backend.aot_build import physics_inventory
    rows = [row for row in physics_inventory("fast") if row.get("physics_family") in COMPILED_AS_WRITTEN]
    assert {row["physics_family"] for row in rows} == set(COMPILED_AS_WRITTEN)
    rows = [row for row in rows if b32.binary64_words(row["source"])]  # a text without a word needs no compile (NSSL's)
    with ThreadPoolExecutor(4) as pool:
        kept = {row["physics_family"]: words[:6] for row, words in zip(rows, pool.map(_binary64_instructions, rows)) if words}
    assert not kept


def _radiation_instructions(form):
    """The binary64 instructions of RRTMG's longwave and shortwave modules in ``form``, as the kernel packs compose
    and compile them (NVRTC for compute 8.9, no card), by module."""
    from cupy_backends.cuda.libs import nvrtc
    from woof.hex.cuda_backend.aot_build import shortwave_source
    from woof.hex.mpasphys import rrtmg_lw_v842 as lw, rrtmg_sw_v842 as sw
    texts = {"rrtmg_lw": (lw.module_source(0, form), ("-std=c++17", "--ftz=false", "--fmad=false", "--prec-div=true",
                                                       "--prec-sqrt=true")),
             "rrtmg_sw": (shortwave_source(form), tuple(sw.COMPILE_OPTIONS))}
    found = {}
    for name, (source, options) in texts.items():
        program = nvrtc.createProgram(source, "kern.cu", (), ())
        nvrtc.compileProgram(program, [*numerics.options(options, numerics="fast" if form == "fast64" else form),
                                       "--gpu-architecture=compute_89"])
        text = nvrtc.getPTX(program)
        found[name] = [line.strip() for line in (text if isinstance(text, str) else text.decode(errors="replace")).splitlines()
                       if re.search(r"\.f64\b", line) and not re.match(r"\s*\.(?:global|reg|param|visible|extern|const)\b", line)]
    return found


def test_the_radiation_of_a_plain_run_holds_no_binary64_instruction(default_run):
    """THE BREAKAGE THIS PREVENTS (audit of woof hex 0.7.13): RRTMG's longwave and shortwave took log, exp and pow from
    the engine's glibc header, which evaluates them in binary64, in every mode. A plain run's two modules hold no binary64
    instruction; the old default's form (``WOOF_HEX_FAST_DEFAULT=0``) keeps the header, and the check sees it there."""
    pytest.importorskip("cupy_backends.cuda.libs.nvrtc")
    assert b32.form() == "fast"
    assert _radiation_instructions("fast") == {"rrtmg_lw": [], "rrtmg_sw": []}
    assert all(len(found) > 1000 for found in _radiation_instructions("fast64").values())


def test_the_pinned_dynamics_kernels_compile_in_binary32(default_run):
    from woof.hex import cuda_driver, cuda_driver_fast_v841 as fast, cuda_dynamics_v841, cuda_horizontal
    for module, name in ((cuda_driver, "_CUDA_SOURCE"), (cuda_dynamics_v841, "_CUDA_SOURCE"),
                         (cuda_horizontal, "_SCALING_GNU_SOURCE")):
        assert not b32.binary64_words(b32.default_text(getattr(module, name)))

    class Cache:
        seen = []

        def raw_kernel(self, name, source, *, module_key, options=()):
            self.seen.append((name, source, module_key))
    cache = Cache()
    fast._compile_in_binary32(cache)
    cache.raw_kernel("recover_cells_f32", cuda_driver._CUDA_SOURCE, module_key="hexcore.cuda_driver")
    cache.raw_kernel("euler_w_f32", cuda_driver._CUDA_SOURCE, module_key="hexcore.cuda_driver")
    cache.raw_kernel("another", cuda_horizontal._CUDA_SOURCE, module_key="hexcore.cuda_horizontal")
    (_, text, key), (_, same_text, same_key), (_, kept, own) = Cache.seen
    assert not b32.binary64_words(text) and key == "hexcore.cuda_driver.binary32"
    assert (same_text, same_key) == (text, key)       # the whole text is one binary32 module
    assert kept is cuda_horizontal._CUDA_SOURCE and own == "hexcore.cuda_horizontal"


def _pinned_texts():
    from woof.hex import cuda_driver, cuda_dynamics_v841, cuda_horizontal
    return {"hexcore.cuda_driver": cuda_driver._CUDA_SOURCE, "hexcore.cuda_dynamics_v841": cuda_dynamics_v841._CUDA_SOURCE,
            "hexcore.cuda_horizontal_gnu_scaling": cuda_horizontal._SCALING_GNU_SOURCE}


def _instructions(source):
    """Each kernel's PTX instructions under the fast options, by name (NVRTC, no card); blank lines are not counted."""
    from cupy_backends.cuda.libs import nvrtc
    program = nvrtc.createProgram(source, "kern.cu", (), ())
    nvrtc.compileProgram(program, [*numerics.options(("--std=c++17",)), "--gpu-architecture=compute_89"])
    text = nvrtc.getPTX(program)
    kernels, name = {}, None
    for line in (text if isinstance(text, str) else text.decode(errors="replace")).splitlines():
        found = re.match(r"\s*(?:\.(?:visible|weak|extern)\s+)?\.(entry|func)\s+(?:\([^)]*\)\s*)?(\w+)", line)
        if found:
            name = found.group(2) if found.group(1) == "entry" else None     # a device function is not a kernel
            if name:
                kernels[name] = []
        elif name and line.strip():
            kernels[name].append(line.strip())
    return kernels


def test_the_rest_of_a_pinned_text_keeps_its_instructions_in_binary32(default_run):
    """Every kernel of the three pinned texts that holds no binary64 has the same instructions from the binary32 text
    as from the text as written, and the three that held one hold none."""
    pytest.importorskip("cupy_backends.cuda.libs.nvrtc")
    from woof.hex import cuda_driver_fast_v841 as fast
    for key, source in _pinned_texts().items():
        written, given = _instructions(source), _instructions(b32.default_text(source))
        assert set(written) == set(given), key
        for name in written:
            wide = [line for line in given[name] if re.search(r"\.f64\b", line) and not line.startswith(".param")]
            if name in fast._BINARY64_KERNELS:
                assert not wide or set(wide) <= {line for line in wide if "0d3BF921FB54442D19" in line}, (key, name)
            else:
                assert given[name] == written[name], (key, name)


#: Texts a default run never hands NVRTC as they are written, by module and name, with the reason.
NOT_COMPILED_AS_WRITTEN = {
    ("woof.hex.cuda_backend.arch_admission", "_PROBE_KERNEL"): "asks the card how it rounds a binary64 word; no step loads it",
    ("woof.hex.mixing_v842", "_CUDA_SOURCE"): "the 8.4.2 mixing without LES, which no forecast route calls",
    ("woof.hex.mpasphys.bl_mynn_v842", "ADAPTER_CUDA_SOURCE"): "a default run compiles adapter_source(), checked below",
    ("woof.hex.mpasphys.cam_rad_v842", "CUDA_SOURCE"): OPT_IN["mpasphys/cam_rad_v842.py"],
}


def test_the_engine_pass_takes_every_text_a_default_run_compiles(default_run):
    """THE BREAKAGE THIS PREVENTS (0.7.15's candidate, hrrrv5 on a zoom globe): the engine's binary32 pass (woof.fp32)
    met a text it cannot read and the run said three of its kernels stay in binary64. Every module-level kernel text of
    the package, in the form a default run compiles it, goes through the pass without that refusal."""
    import importlib
    fp32_source = pytest.importorskip("woof.fp32_source")
    from woof.hex import cuda_driver_fast_v841 as fast
    from woof.hex.mpasphys import bl_mynn_v842
    texts = {("woof.hex.mpasphys.bl_mynn_v842", "adapter_source()"): bl_mynn_v842.adapter_source("fast")}
    for path in sorted(ROOT.rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        if relative.startswith(("ad/", "tests/")) or "__global__" not in path.read_text(errors="replace"):
            continue
        name = "woof.hex." + relative[:-3].replace("/", ".")
        module = importlib.import_module(name)
        for attribute in sorted(set(re.findall(r"^([A-Za-z_]\w*)\s*(?::[^=\n]*)?=", path.read_text(), re.M))):
            value = getattr(module, attribute, None)
            if isinstance(value, str) and "__global__" in value and (name, attribute) not in NOT_COMPILED_AS_WRITTEN:
                texts[name, attribute] = b32.default_text(value) if fast.holds_a_binary64_kernel(value) else value
    assert len(texts) > 150
    refused = {}
    for where, text in texts.items():
        try:
            fp32_source.rewrite_report(text, ())
        except (ValueError, IndexError, KeyError) as error:
            refused[where] = str(error)[:120]
    assert not refused


def test_strict_numerics_and_the_old_default_keep_the_text(monkeypatch):
    from woof.hex.mpasphys import ntiedtke_v842
    text = ntiedtke_v842.cuda_source()
    assert b32.default_text(text, "strict") is text
    assert b32.default_text(text, "fast64") is text
    assert b32.default_text(text, "fast") != text
    assert b32.default_text(b32.default_text(text, "fast"), "fast") == b32.default_text(text, "fast")


def test_a_text_whose_kernel_takes_binary64_arrays_is_left_with_its_caller():
    text = 'extern "C" __global__ void k(const double *a, float *b) { b[0] = (float)(a[0] * 2.0); }'
    assert b32.default_text(text, "fast") is text


@pytest.mark.parametrize("value", [0.0, 1.0, -2.5, 3.14159265, 6.2831853, 100.0, -1.0e3])
def test_the_half_turn_reduction_matches_the_sine(value):
    """sin32/cos32 as numpy evaluates their statements: within two units in the last place of 1."""
    import math
    import numpy as np
    f = np.float32
    x, inv = f(value), f(0.318309873)
    t = f(x * inv)
    rest = f((f(float(x) * float(inv) - float(t)) + f(x * f(1.28412766e-08))) * f(3.14159274))
    sin = float(rest) * math.cos(math.pi * float(t)) + math.sin(math.pi * float(t))
    assert abs(sin - math.sin(float(x))) < 2.4e-7


@pytest.mark.parametrize("numerics", ["fast", "strict"])
@pytest.mark.parametrize("name", ["bl_mynnedmf_v611", "bl_mynnedmf_c942418", "bl_mynnedmf_c6d08709"])
def test_the_built_edmf_image_is_the_one_the_run_accepts(name, numerics, monkeypatch, tmp_path):
    """The image builder and the run compose the same text.

    THE BREAKAGE THIS PREVENTS (found in the first run of this default): the builder made the binary32 image, the loader
    compared it with the binary64 text, and the forecast stopped before its first step."""
    import importlib
    from woof.hex import numerics as mode
    from woof.hex.cuda_backend import aot
    from woof.hex.mpasphys import resources_build
    monkeypatch.setenv(mode.ENV, numerics)
    if numerics == "strict":
        monkeypatch.setenv("GPUWM_NUMERICS", "strict")
        monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
    mode._reset_for_tests()
    module = importlib.import_module("woof.hex.mpasphys.rrfs." + name)
    monkeypatch.setattr(resources_build, "_image_target", lambda **_: "sm_120")
    monkeypatch.setattr(aot, "direct_image", lambda source, options, arch, **_: b"image of " + source.encode()[:64])
    monkeypatch.setattr(module, "_image_target", lambda **_: "sm_120")
    packet = resources_build.build_mynnedmf_image(tmp_path, log=lambda *_: None, module="rrfs." + name)
    assert module.load_cuda_packet(packet, object()).startswith(b"image of ")
    mode._reset_for_tests()


def test_no_binary32_text_counts_bytes_in_eights():
    """Every binary32 text of the packs: no pointer into a byte block is computed with 8-byte planes, and a struct that is
    cleared or copied in 8-byte words is made to start and end on one.

    THE BREAKAGE THIS PREVENTS (21 Dec 2026, before release): Thompson's binary32 column kept one pointer of its
    workspace at 8-byte planes; columns read another block's flags and rained a tenth of what they should."""
    import re
    from woof.hex.cuda_backend.aot_build import physics_inventory
    from woof.hex.mpasphys import binary32_source as b32

    checked, bad = 0, []
    for row in physics_inventory("fast"):
        text = b32.code_only(row["source"])
        if b32.binary64_words(row["source"]):       # the form of WOOF_HEX_FAST_PHYSICS=0, whose words are 8 bytes
            continue
        checked += 1
        family = row.get("physics_family")
        for block in set(re.findall(r"\bunsigned char\s*\*\s*(\w+)", text)):
            for expression in re.findall(rf"\({block}\s*\+([^;]+);", text):
                if re.search(r"\*\s*8\b(?!\.)|\b8\s*\*|<<\s*3\b", expression):
                    bad.append((family, block, expression.strip()[:80]))
        for name in set(re.findall(r"sizeof\((\w+)\)\s*/\s*(?:8\b|sizeof\(unsigned long long\))", text)):
            members = re.search(rf"struct (?:alignas\(8\) )?{name} \{{(.*?)\n\}};", text, re.S)
            nested = members and re.search(r"alignas\(8\) (\w+)", text)
            if not (f"struct alignas(8) {name} " in text or f"static_assert(sizeof({name})%sizeof(unsigned long long)==0" in text
                    or nested and re.search(rf"\b{nested.group(1)}\s+\w+;", members.group(1))):
                bad.append((family, name, "cleared in 8-byte words"))
    assert checked > 20 and not bad, bad[:6]
