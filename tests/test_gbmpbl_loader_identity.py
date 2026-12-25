"""Protect the established loaders and the original GBM compiled bytes."""
import hashlib
from pathlib import Path
from woof.core import gbmpbl


def test_gbm_source_and_options_are_unchanged_by_loader_isolation():
    source = gbmpbl.module_source().encode()
    # 65978 -> 65994 bytes: the export-hygiene scrub of two comments in the
    # composed glibc_flt32.cuh (51bb93111e); no statement changed.
    # 65994 -> 66629: the layer loop's two `break`s and two jumps became the loops' own conditions; same words.
    assert len(source) == 66629
    assert hashlib.sha256(source).hexdigest() == "ca969e819817d803382e2fb68f848745207e29b07b4f5206c8a7bd1be49656a3"
    assert gbmpbl.MODULE_OPTIONS == ("-std=c++17", "-fmad=false", "--ftz=false")


def test_shared_loader_is_pinned_after_qualified_port_merges():
    # GBM still composes the literal bytes pinned above. The shared loader
    # also owns the merged GCE, FLG, CuP, TEMF, km_opt=5, SBU, WDM and SST declarations.
    # test_flg_wiring checks its unchanged source/options for legacy modules.
    # Re-pinned at a05a25ffec (regional adjoint): the pin set at c2f3c05368 first
    # moved at f135c08c40 (UDM merge); 51 loader commits since, the 3.0.0 port
    # merges, the WRF 4.8.0 ports and the woof.ad work among them.
    # Re-pinned at the 3.0.8 B200 folds: the loader composes the opt-in
    # smag2d_wfaces unit after smag2d's source (no other module's source moves;
    # tests/test_physics_params_kernel_isolation.py checks every route).
    # Re-pinned at the GFS v17 fold (1 Dec 2026): entries for new GFS v17 modules only; the legacy word
    # replays read 0 differing words between the public 3.0.6 base f599e9f388 and the fold in all three families (source-extension.json).
    # Re-pinned at 3.0.9 (forward speed v2, opt-in): the loader gained the fast_libm switch, off by default;
    # the legacy word replays read 0 differing words between f599e9f388 and 14fdd50919 in all three families (source-extension.json).
    # Re-pinned at 3.0.10 (Track 6 audit fixes; opt-in thompson_f32 unit, LES closure libm, binary32 sfclay rescue under fast libm): compile notices carry the manifest key, and an explicit
    # fast_libm=True is refused under GPUWM_WRF_EXACT=1; module_source() of all 354 kernels/*.cu units is
    # byte-identical to 7e598eb6da with the switch off.
    # Re-pinned at 3.0.11 (the refusal removals let the loader lift its in-file limits): the legacy word
    # replays read 0 differing words between 7e598eb6da and 8d60782023 in all three families (source-extension.json).
    # Re-pinned on exact/3.0.13 (b64262be94): the strict classic Thompson unit composes
    # glibc_flt32_fma.cuh; no default unit's source moves (tests/test_flg_wiring.py, and the default
    # 3 km HRRR-route forecasts are byte-identical to 2c146f5f3d).
    # Re-pinned at 3.0.15 E3: cb694668ea (KF-CuP strict compiles WRF's arithmetic) and 9e9ce3ed86 (one stable
    # function per symbol on the direct driver route); the legacy word replays read 0 differing words between
    # 32c0ee8df0 and 885bd9d549 in all three families (source-extension.json).
    # Re-pinned for 3.0.16: the loader composes the wave-30 kernel forms (closed/ and w30/); the legacy word
    # replays read 0 differing words between 5f7936cd94 and 130b7a65cc in all three families (source-extension.json).
    # Re-pinned for 3.0.17: the loader builds the advection unit's backward (dt < 0) tier in memory (f439a880f2);
    # the legacy word replays read 0 differing words between 745ad008de and af085969d8 in all three families
    # (source-extension.json).
    # Re-pinned for 3.0.18: the loader builds vert_interp's opt-in ground-floor tier and, above 256 levels, the column
    # arrays in a device workspace; a run that asks for neither compiles the same text, and the legacy word replays read
    # 0 differing words between af085969d8 and 55ceebf568 in all three families (source-extension.json).
    # Re-pinned for 3.0.19: the loader builds the positive-definite advection unit's backward (dt < 0) tier in memory
    # (cc4f8e254a); the legacy word replays read 0 differing words between 55ceebf568 and b333ab0387 in all three
    # families (source-extension.json).
    # Re-pinned for 3.0.20: the replayed Thompson graph (689624121a), the pressure-level ground floor (c9fe687788,
    # 1b67438119), Noah's freezing-rain cap (07537bbf55) and the emissions rows (00393c911f) moved the loader; the
    # legacy word replays read 0 differing words between cdd00f176d and 5cf0ad8ca3 in all three families
    # (source-extension.json).  Once more for the forms folded after it (the land and boundary-layer books, RCON, UDM and
    # Deng rounding, 2a553da2d8): 0 of 32,170,352 words differ between 3.0.19 (61290cab82) and 2374b8a868, compute
    # capability 12.0, strict numerics.
    # Re-pinned for 3.1.0: WENO's scalar tiers, the exact quotients of strict numerics and the physics folds moved the
    # loader; 0 of 32,170,352 words differ between 049369044d and 1e534bcd47 (source-extension.json).
    root = Path(__file__).resolve().parents[1]
    assert hashlib.sha256((root / "woof/core/kernels/__init__.py").read_bytes()).hexdigest() == "baf2d5cdb1ba3c43fd4e4fde379a96a6cd27fa5a685b06df3d3ddbff03dfa85e"


def test_fast_transcendentals_leave_the_strict_replay_image_unchanged(monkeypatch):
    from woof import numerics

    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    strict = gbmpbl.compile_source()
    assert strict == gbmpbl.module_source()
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    fast = gbmpbl.compile_source()
    assert fast != strict
    # Aliases must begin after the helpers, preserving their declarations.
    assert fast.index("#define gfk_exp expf") > fast.index("__device__ float gfk_pow(")
    assert fast.index("#define gfk_pow powf") < fast.index("struct GbCol")
