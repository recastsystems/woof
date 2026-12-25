"""CPU validation of measured current-source numerical proof receipts."""
import hashlib
import json
from pathlib import Path

SOURCE_EXTENSION_SHA = '32017da6769ce9bc2ead0c34a977fdcc3f9f98e5b3a93e618bce7cd8458aba63'
DIFFUSION_CACHE_EXTENSION_SHA = "0158565d1bbdc99729d87213a03651d215c746b783f1e01cb3a3636463e19784"

PROOF_SHAS = {
    # Recaptured for the 3.0.0 fix batch after a comment-only glibc_flt32.cuh edit moved smag2d's
    # assembled source: tools/wrf_diffopt1_oracle/capture.py --mode km2 --revert-deformation-donor,
    # then tools/coordinate_donor_negative_control.py; all 216 control fields equal the sealed proof.
    "coordinate-negative-theta-m-source.json": "d176e1abaf252cd78d9c649bf7aa8e37e7c527c351d9b0d7bd414e0a7eddb430",
    "acoustic-published.json": "356fbfbbfc2208f3b50f1e9f0cc40de29c32e5b82c2baf1f66bd098078793676",
    "coordinate-native.json": "e5a3f1461f0ab0db3b58e1f6ec3492475d5cf0a7e26d1b966101f9da33679dd7",
    "coordinate-negative.json": "b78ff93bc71df6b855452d834d6e41b4fb16751739b91d35fb1dcc9431c486dc",
    "driver-source.json": "7c0251ad96cdcaa591751529e8f259b16f1cf5a6e458b7c1fac63c4d1405be23",
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(root, name):
    path = Path(root) / "tests/data/assembled_legacy_proofs" / name
    assert _sha(path) == PROOF_SHAS[name], name
    return json.loads(path.read_text())


def _identity(proof, modules):
    from woof.core.kernels import module_options, module_source
    capture = proof["capture_identity"]
    assert capture["device"] == "b'NVIDIA RTX PRO 6000 Blackwell Server Edition'"
    assert capture["compute_capability"] == [12, 0]
    assert capture["nvrtc_version"] == [13, 2]
    assert capture["cupy_version"] == "14.2.0"
    assert capture["strict"] is False
    assert capture["default_diffusion"] is True
    for module in modules:
        current = hashlib.sha256(module_source(module).encode()).hexdigest()
        if capture["module_source_sha256"][module] != current:
            _module_source_extension(module, capture["module_source_sha256"][module], current)
        assert capture["module_options"][module] == list(module_options(module))


def _sealed_extension(root):
    extension = Path(root) / "tests/data/assembled_legacy_proofs/source-extension.json"
    assert _sha(extension) == SOURCE_EXTENSION_SHA, "source extension seal"
    return json.loads(extension.read_text())


def _module_source_extension(module, before, after):
    # A kernel source that moved only on a path the receipts do not take (e.g. a GPUWM_WRF_EXACT-only branch)
    # is admitted by the same fresh base-versus-tip reproduction of every receipt with zero differing words,
    # recorded by tools/battery/loader_source_receipt.py --moved-kernel.
    measured = _sealed_extension(Path(__file__).resolve().parents[1])
    transition = measured.get("module_sources", {}).get(module)
    assert transition is not None, f"module {module} source moved without a measured replay"
    # A module that moved twice carries its intermediate digests in "via": a receipt recorded between the two
    # moves (the diffusion cache receipt holds smag2d at its 3.0.11 bytes) is on the same measured chain.
    assert transition["after"] == after, module
    assert before in (transition["before"], *transition.get("via", ())), module
    for family, arrays, words in (("coordinate", 272, 178128),
                                  ("drivers", 2618, 31686592),
                                  ("acoustic", 132, 305632)):
        row = measured["measurements"][family]
        assert (row["arrays"], row["words"], row["changed_arrays"], row["different_words"]) == (arrays, words, 0, 0)


def sealed_source_sha256(root, name, recorded):
    """The digest a proof's recorded source input must have now: the recorded one, or the measured after-pin."""
    transition = _sealed_extension(root)["sources"].get(name)
    if transition is not None and transition["before"] == recorded and transition["after"] != recorded:
        return transition["after"]["sha256"]
    return recorded["sha256"]


def _diffusion_cache_extension(root, before, after):
    from woof.core.kernels import module_options, module_source

    folder = Path(root) / "tests/data/assembled_legacy_proofs"
    path = folder / "diffusion-cache-source-extension.json"
    assert _sha(path) == DIFFUSION_CACHE_EXTENSION_SHA, "diffusion cache extension seal"
    measured = json.loads(path.read_text())
    assert measured["schema"] == "diffusion-cache-source-extension-v1"
    assert measured["source"] == "woof/nvrtc_ptx_cache.py"
    assert measured["before"] == before and measured["after"] == after
    assert measured["generator_sha256"] == _sha(Path(root) / "tools/battery/diffusion_cache_source_receipt.py")
    assert measured["numerics"] == "strict"
    for module in ("smag2d", "diff_opt1"):
        assert measured["module_options"][module] == list(module_options(module))
        current = hashlib.sha256(module_source(module).encode()).hexdigest()
        if measured["module_source_sha256"][module] != current:
            # Compose the immutable cache receipt with the measured kernel
            # transition, exactly as the original capture identity does.
            _module_source_extension(module, measured["module_source_sha256"][module], current)
    driver = _load(root, "driver-source.json")
    expected = {}
    for family in ("horizontal-driver", "vertical-driver", "km-mutations"):
        artifact = family + ".json"
        assert _sha(folder / artifact) == driver["artifacts"][artifact]
        pin = json.loads((folder / artifact).read_text())
        expected[family] = {key: {"words": row["words"], "gpu_sha256": row["gpu_sha256"]}
                            for key, row in _word_rows(pin["cases"]).items()}
    coordinate = _load(root, "coordinate-native.json")
    expected["coordinate"] = {key: {"words": row["current_to_native"]["words"],
                                     "gpu_sha256": row["current_sha256"]}
                              for key, row in coordinate["fields"].items()}
    assert measured["fields"] == expected, "diffusion cache extension changed frozen words"


def _source_extension(root, name, before, after, schema=None):
    if name == "woof/nvrtc_ptx_cache.py" and schema in (
            "assembled-driver-native-word-proof-v1", "assembled-coordinate-native-word-proof-v1"):
        # Only these two families were reproduced with the changed cache.
        # The original WRF receipts and the unrelated acoustic seal stay intact.
        _diffusion_cache_extension(root, before, after)
        return
    # The 2.8.9 captures stay immutable.  A sealed orchestration source that a
    # microphysics port had to extend (new mass packages in calc_cq and
    # slow_buoyancy, new loader rows) is admitted only by a fresh base-versus-tip
    # reproduction of every affected numerical receipt with zero differing words.
    extension = Path(root) / "tests/data/assembled_legacy_proofs/source-extension.json"
    assert _sha(extension) == SOURCE_EXTENSION_SHA, "source extension seal"
    measured = json.loads(extension.read_text())
    assert measured["schema"] == "measured-legacy-source-extension-v1"
    assert measured["baseline"] == "cd336e62d6e6b6312c9636e0fdfff84801909b6a"
    for family, arrays, words in (("coordinate", 272, 178128),
                                  ("drivers", 2618, 31686592),
                                  ("acoustic", 132, 305632)):
        row = measured["measurements"][family]
        assert (row["arrays"], row["words"], row["changed_arrays"], row["different_words"]) == (arrays, words, 0, 0)
    transition = measured["sources"].get(name)
    assert transition is not None, name
    assert transition["before"] == before, name
    assert transition["after"] == after, name
    if name == "woof/core/dycore.py" and "moving_frame_source_replay" in measured:
        seal = measured["moving_frame_source_replay"]
        assert seal["receipt"] == "moving-frame-source-replay.json"
        path = extension.parent / seal["receipt"]
        assert _sha(path) == seal["sha256"], "moving frame replay seal"
        replay = json.loads(path.read_text())
        assert replay["schema"] == "measured-moving-frame-source-replay-v1"
        assert replay["base"] == "afe2905d568d41880ee04a1a26d3efeb80791034"
        assert replay["sources"][name]["after"] == after
        assert replay["measurements"] == measured["measurements"]
        assert replay["numerics"] == "strict"
        assert replay["generator"] == "tools/assembled_legacy_replay.py"
        assert replay["recorder"] == "tools/battery/moving_frame_source_receipt.py"
        assert replay["measurement_tool"] == "tools/battery/fusion_source_receipt.py"
        for role in ("generator", "recorder", "measurement_tool"):
            assert replay[role + "_sha256"] == _sha(Path(root) / replay[role])
        assert set(replay["dependencies"]) == {"woof/moving_frame.py", "woof/config.py"}
        for dependency, pin in replay["dependencies"].items():
            source = Path(root) / dependency
            assert pin == {"bytes": source.stat().st_size, "sha256": _sha(source)}
    if name == "woof/core/dycore.py" and "forecast_entry_replay" in measured:
        seal = measured["forecast_entry_replay"]
        assert seal["receipt"] == "forecast-entry-source-replay.json"
        path = extension.parent / seal["receipt"]
        assert _sha(path) == seal["sha256"], "forecast entry source replay seal"
        replay = json.loads(path.read_text())
        assert replay["purpose"] == "forecast entry admission"
        assert replay["base"] == "afe2905d568d41880ee04a1a26d3efeb80791034"
        assert replay["measurements"] == measured["measurements"]
        assert replay["numerics"] == "strict" and not replay["pin_changes"]
        assert replay["before"] == replay["after"] == measured["sources"]["woof/core/kernels/__init__.py"]["after"]
        assert replay["moved_sources"] == {name: {"sealed": seal["before"], "after": after}}
        assert replay["generator"] == "tools/assembled_legacy_replay.py"
        assert replay["recorder"] == "tools/battery/loader_source_receipt.py"
        assert replay["admission_recorder"] == "tools/battery/forecast_entry_source_receipt.py"
        for role in ("generator", "recorder", "admission_recorder"):
            assert replay[role + "_sha256"] == _sha(Path(root) / replay[role])
    if name == "woof/core/kernels/__init__.py" and "loader_slimming_replay" in measured:
        seal = measured["loader_slimming_replay"]
        assert seal["receipt"] == "slimming-loader-source-replay.json"
        path = extension.parent / seal["receipt"]
        assert _sha(path) == seal["sha256"], "slimming loader replay seal"
        replay = json.loads(path.read_text())
        assert replay["schema"] == "measured-slimming-loader-source-replay-v1"
        assert replay["source"] == name and replay["after"] == after
        # Re-measured for 2.9.7 (the S5 loader rows and the S2/S5 dycore
        # hooks): base 2.9.6 (e5b0c7ff52), zero differing words in all three
        # families, dycore.py re-earned as a moved source.  Previously
        # 89107bdeb2 (the 2.9.4 slimming).
        # Re-measured for 2.9.10 fix batch 9 (c49be92105, the WRF-file nest door, moved dycore.py: strict
        # per-domain p_perturbation): base 2.9.10 pass 5 (30c12f7ae6), zero differing words in all three
        # families on an RTX 5070 Ti. Previously e5b0c7ff52 (2.9.6).
        # Re-measured for 2.9.11 (the folds moved dycore.py, acoustic.py, wrf_exact.py and the loader, and
        # acoustic.cu on its GPUWM_WRF_EXACT-only branches): base 2.9.10 (b8165c59fe) against fold/2.9.11-eb3
        # f5e393fb8c, zero differing words in all three families on an RTX 5070 Ti; acoustic.cu admitted as a
        # moved kernel (--moved-kernel). Previously 30c12f7ae6 (2.9.10 pass 5).
        # Re-measured for 2.9.11 fix 6 (fix/hailcast: the loader names the hail module's third header,
        # hailcast_wrf39.cuh): base fold/2.9.11 fix 4 (a1d20edc51) against fold/2.9.11-fix6 5428796cb0, zero
        # differing words in all three families on an RTX 5090 (Blackwell, sm_120). Previously b8165c59fe.
        # Re-measured for moist theta against rel/2.9.11: zero differing words
        # in all three families; smag2d admitted as a moved kernel.
        # Re-measured for the 3.0.0 fix batch (the nest-settings merge moved the loader, dycore.py and
        # acoustic.py after 248b9f57e9 recorded them): base 248b9f57e9 against f71ab9cba2, zero differing
        # words in all three families on an RTX PRO 6000 Blackwell (sm_120), NVRTC 13.2.51. Previously
        # f61de8cc71 -> 51bb93111e (248b9f57e9 recorded it without moving this base line); before that 34951539d9.
        # Re-measured again after the fix batch moved the loader and dycore.py (merge of rel/3.0.0
        # 21599b1d5a): base 82ab97b146 against 2b67244243, zero differing words in all three
        # families, same card and NVRTC. Previously 248b9f57e9 -> f71ab9cba2.
        # Re-measured at a later fix-batch tip (the loader moved again): base 0f5df7085d
        # against 93a5e7e316, zero differing words in all three families, same card and NVRTC.
        # Previously 82ab97b146.
        # Re-measured for the 3.0.0 sealing pass strict reds (the MYNN and TC folds moved the loader;
        # the dyn-options folds moved dycore.py and acoustic.py): base 93a5e7e316 against eeede1b3b3,
        # zero differing words in all three families, same card and NVRTC. Previously 0f5df7085d.
        # Re-measured for the 3.0.0 fold (the WRF 4.8.0 ports and the MYNN v6.1
        # option moved the loader): base dc3753350b (public 2.9.13) against
        # 5f81efef03, zero differing words in all three families on an RTX 5090
        # (sm_120), NVRTC 13.4.92. Previously 93a5e7e316.
        # Re-measured for the 3.0.5 fold (the frame update over the ring, jacobbieker/woof PR 522, moved
        # acoustic.py and acoustic.cu; the folds moved the loader): base 6137973e1f (public 3.0.4) against
        # bf2a9fd6b6, zero differing words in all three families on an RTX 5070 Ti (sm_120), CuPy 14.2.0,
        # NVRTC 13.4.92; acoustic.cu admitted as a moved kernel. Previously dc3753350b.
        # Re-measured for 3.0.7 (woof.ad: the loaders pass each handle through the empty launch-observer
        # slot): base f599e9f388 (public 3.0.6) against 8e8dc19034, zero differing words in all three
        # families on an RTX 5090 (sm_120), CuPy 14.2.0, NVRTC 13.4.92. Previously 6137973e1f.
        # Re-measured for 3.0.8 (the recorder holds YSU to its tests/test_mp8_frozen.py pin, so its own bytes moved):
        # base f599e9f388 (public 3.0.6) against d749ee37cf, zero differing words in all three families on an
        # RTX 5070 Ti (sm_120), CuPy 14.2.0, NVRTC 13.4; no pin changes. Base unchanged.
        # Re-measured for the GFS v17 fold (1 Dec 2026; the loader gained new-module entries only):
        # base f599e9f388 against 69d7120511, zero differing words in all three families on an RTX 5090
        # (sm_120), CuPy 14.2.0, NVRTC 13.4, GPUWM_NUMERICS=strict; no pin changes. Base unchanged.
        # Re-measured for 3.0.11 (4 Dec 2026; the folds moved the loader and dycore.py): base 3.0.9
        # (7e598eb6da) against 8d60782023, zero differing words in all three families on an RTX 5070 Ti
        # (sm_120), NVRTC 13.4, GPUWM_NUMERICS=strict (a5caa6216b). Previously f599e9f388.
        # Re-measured for 3.0.12 (5 Dec 2026; the dycore speed fold moved the diff_opt1 and acoustic
        # sources, dycore.py and acoustic.py): base f55240432e against b3422e3269, zero differing words in
        # all three families on an RTX 5070 Ti (sm_120), CuPy 14.2.0, NVRTC 13.4, GPUWM_NUMERICS=strict.
        # Previously 7e598eb6da.
        # Re-measured for 3.0.12 after the speed fold's merges (5 Dec 2026; dycore.py gained the opt-in
        # deformation route and the stage-boundary hook): base b3422e3269 (the previous measured tip) against
        # 750c3e08c1, zero differing words in all three families on an RTX 5070 Ti (sm_120), CuPy 14.2.0, NVRTC
        # 13.4, GPUWM_NUMERICS=strict; the base replay reproduced every artifact recorded at b3422e3269 byte for
        # byte; no pin changes. Previously f55240432e.
        # Re-measured for 3.0.13 (6 Dec 2026; the three folds moved dycore.py: the lateral relaxation in one
        # pass, the GPUWM_DYCORE_FAST_SLOW route): base 8eddce5dfd (the frozen 3.0.12 commit, whose dycore.py is
        # the previous seal's after-pin) against 2e89766984, zero differing words in all three families on an
        # RTX 5070 Ti (sm_120), CuPy 14.2.0, NVRTC 13.4, GPUWM_NUMERICS=strict; the driver artifacts are the
        # previous seal's bytes; no pin changes. Previously b3422e3269.
        # Re-measured after rebuilding opt-in WOOF_RK3_GRAPH in dycore.py: base 37efef6d67 (whose dycore.py
        # is the previous seal's after-pin) against 1c35277f4a, zero differing words in all three families on
        # an RTX 5090 (sm_120), CuPy 14.2.0, NVRTC 13.4, GPUWM_NUMERICS=strict; no pin changes.
        # Re-measured for 3.0.13 after the multi-card CFL reads and the RK3 graph merged into dycore.py
        # (7 Dec 2026): base 2c146f5f3d (whose dycore.py is the previous seal's after-pin) against d99bcb728c,
        # zero differing words in all three families on an RTX 5090 (sm_120), CuPy 14.2.0, NVRTC 13.4,
        # GPUWM_NUMERICS=strict; no pin changes. Previously 37efef6d67.
        # Re-measured for 3.0.13 after the storm-scale long-step switches merged into dycore.py (7 Dec 2026): base
        # 26dc69ddbd (whose dycore.py is the previous seal's after-pin) against 143cc666e0, zero differing words in all
        # three families on an RTX 5090 (sm_120), CuPy 14.2.0, NVRTC 13.4, GPUWM_NUMERICS=strict; no pin changes.
        # Previously 2c146f5f3d.
        # Re-measured for 3.0.13 after the strict classic Thompson FMA powf header joined the loader's extra-header
        # table (b64262be94; thompson_classic only, so the smag2d, diff_opt1 and acoustic sources are unchanged)
        # (8 Dec 2026): base 143cc666e0 (whose loader is the previous seal's after-pin) against ea8cd257a6, zero
        # differing words in all three families on an RTX 5070 Ti (sm_120), CuPy 14.2.0, NVRTC 13.4,
        # GPUWM_NUMERICS=strict; the tip's coordinate capture equals native WRF 4.7.1 in all 178,128 words; no pin
        # changes. Previously 26dc69ddbd.
        # Re-measured for 3.0.14 after the eager deformation launcher moved dycore.py (9 Dec 2026): base 86fb42f05d
        # (whose dycore.py is the previous seal's after-pin) against 32c0ee8df0, zero differing words in all three
        # families on an RTX 5090 (sm_120), CuPy 14.2.0, NVRTC 13.4, GPUWM_NUMERICS=strict; no pin changes.
        # Previously 143cc666e0.
        # Re-measured for 3.0.15 E3 (12 Dec 2026) after cb694668ea (KF-CuP strict) and 9e9ce3ed86 (one stable function
        # per symbol) moved the loader: base 32c0ee8df0 (whose loader is the previous seal's after-pin) against
        # 885bd9d549, zero differing words in all three families on an RTX 5090 (sm_120), CuPy 14.2.0, NVRTC 13.4,
        # GPUWM_NUMERICS=strict; no pin changes. Previously 86fb42f05d.
        # Re-measured for 3.0.16 after the wave-30 physics (the closed and w30 kernel forms) moved the loader: base
        # 5f7936cd94 (whose loader is the previous seal's after-pin) against 130b7a65cc, RTX 5090, NVRTC 13.4,
        # zero differing words in all three families; no pin changes. Previously 32c0ee8df0.
        # Re-measured for 3.0.16 after two orchestration sources moved with no kernel change: dycore.py (1a9c40ab88,
        # seam buffers wait for the kernels that write them; aff9d79b4a and 7abbe19913, one capture scratch array per
        # stream and shape) and nvrtc_ptx_cache.py (the kernel cache lock): base 130b7a65cc (the tip of the previous
        # seal) against fd8f9115a4 and again against b9d73504b5, RTX 5090, NVRTC 13.4, GPUWM_NUMERICS=strict, zero
        # differing words in all three families both times; no pin changes. Previously 5f7936cd94.
        # Measured again at 745ad008de after the opt-in folds moved dycore.py and acoustic.py (ArWen+ 2d12207820 and
        # 7b70ee401a, the sixth-order filter bypass fe13acecf0; each off by default): the same base, zero differing
        # words in all three families; no pin changes.
        # Re-measured for 3.0.17 after the backward advection tier (f439a880f2: the loader builds the advection
        # unit's dt < 0 tier in memory; dycore.py runs a negative step inside it, with a8e9a60526) moved the loader
        # and dycore.py: base 745ad008de (the tip of the previous seal) against af085969d8 (3.0.17 candidate
        # 39128a515a plus the registry history), RTX 5090, NVRTC 13.4, GPUWM_NUMERICS=strict, zero differing words
        # in all three families; dycore.py re-earned as a moved source; no pin changes. Previously 130b7a65cc.
        # Re-measured for 3.0.18 after the opt-in ground-floor tier (4d85f43213) and the tiers above 256 levels
        # (833e166e5b) moved the loader and acoustic.py, and CuPy 14.3 support (6debea146c) moved nvrtc_ptx_cache.py:
        # base af085969d8 (the tip of the previous seal) against 55ceebf568, compute 12.0 card, NVRTC 13.4, GPUWM_NUMERICS=strict, zero differing words in all
        # three families; both re-earned as moved sources; no pin changes. Previously 745ad008de.
        # Re-measured for 3.0.19 after the backward positive-definite advection tier (cc4f8e254a) moved the loader: base
        # 55ceebf568 (the tip of the previous seal) against b333ab0387, compute 12.0 card, NVRTC 13.4,
        # GPUWM_NUMERICS=strict, zero differing words in all three families; no pin changes. Previously af085969d8.
        # Re-measured for 3.0.19 after 15b9d3fb4c let dycore.step take a forcing window that holds no physics rates under
        # use_theta_m: base b333ab0387 (the tip of the previous seal) against cdd00f176d, compute 12.0 card, NVRTC 13.4,
        # GPUWM_NUMERICS=strict, zero differing words in all three families; dycore.py re-earned as a moved source; no pin
        # changes. Previously 55ceebf568.
        # Re-measured for 3.0.20 after the replayed Thompson graph, the pressure-level ground floor, Noah's freezing-rain
        # cap and the emissions rows moved the loader, ArWen+ on nests (3675f4c653) moved acoustic.py, the binary32
        # fast default (56e6908606) moved nvrtc_ptx_cache.py, and ten commits (ArWen+, adaptive-step nudging,
        # damp_opt = 1 and others) moved dycore.py: base cdd00f176d (the tip of the
        # previous seal) against 5cf0ad8ca3 (lane/3020-next c95083b59a plus test-only commits), RTX 5090 (compute 12.0),
        # CuPy 14.3.0, NVRTC 13.4, GPUWM_NUMERICS=strict, zero differing words in all three families (the two arms
        # write the same coordinate archive, the same 2,618 driver arrays and the same 132 acoustic arrays); the three
        # re-earned as moved sources; no pin changes. Both arms are native-exact against WRF 4.7.1 on all 178,128
        # coordinate words, and both differ from the frozen prior GPU archive in the same 25,435 km2/deform words (the
        # same base on a development machine's RTX 5070 Ti, CuPy 14.2.0, NVRTC 13.5: 25,435 strict, 25,327 without), so the replay's own
        # prior-GPU check depends on the machine, not on the tree. Previously b333ab0387.
        # Re-measured for 3.0.20 after strict numerics took WRF's own rule for the hourly reflectivity (70550733087, one
        # line pair in dycore.py): base 5cf0ad8ca3 (the tip of the previous seal) against 6d6c161971, RTX 5090
        # (compute 12.0), CuPy 14.3.0, NVRTC 13.4, GPUWM_NUMERICS=strict, zero differing words in all three families;
        # the base arm's proofs are byte for byte the previous seal's tip proofs; dycore.py re-earned as a moved source;
        # no pin changes. Previously cdd00f176d.
        # Re-measured for 3.0.20's last text: the loader (the land and boundary-layer books, RCON, UDM and Deng), dycore.py
        # and smag2d.cu (6a7d3d4a48, the slope factor of the mixing cap): base 61290cab82 (3.0.19) against 049369044d
        # (wrf_exact.py moved too: its searches have one way out), RTX PRO 6000 Blackwell (compute 12.0), CuPy 14.3.0,
        # NVRTC 13.4, GPUWM_NUMERICS=strict, zero differing words in all three families.  Previously 5cf0ad8ca3.
        # Re-measured for 3.1.0 (the loader's WENO tiers, the exact quotients of strict numerics and the physics folds; dycore.py):
        # base 049369044d (the tip of the previous seal) against 1e534bcd47, RTX 5090 (compute 12.0), CuPy 14.3.0, NVRTC
        # 13.4, GPUWM_NUMERICS=strict, zero differing words in all three families; dycore.py re-earned as a moved source;
        # no pin changes.  Previously 61290cab82.
        assert replay["base"] == "049369044d1527c9bf12c9c2f403d6bf42b4ff98"
        assert replay["measurements"] == measured["measurements"]
        assert replay["numerics"] == "strict"
        assert replay["generator"] == "tools/assembled_legacy_replay.py"
        assert replay["recorder"] == "tools/battery/loader_source_receipt.py"
        for role in ("generator", "recorder"):
            assert replay[role + "_sha256"] == _sha(Path(root) / replay[role])


def _sources(root, proof):
    assert proof["source_inputs"]
    for name, row in proof["source_inputs"].items():
        path = Path(root) / name
        actual = {"bytes": path.stat().st_size, "sha256": _sha(path)}
        if actual != row:
            _source_extension(root, name, row, actual, proof.get("schema"))


def validate_published_acoustic(root):
    import numpy as np
    from woof.core.kernels import diffusion_kernel, function_options, module_options
    proof = _load(root, "acoustic-published.json")
    assert proof["schema"] == "assembled-published-acoustic-word-proof-v1"
    assert (proof["array_comparisons"], proof["words"], proof["changed_published_words"]) == (132, 305632, 0)
    assert proof["published_exact"] is True
    assert proof["default_acoustic_diffusion_route"] is False
    assert diffusion_kernel("acoustic", "advance_w_phi") is False
    for entry in ("calc_coefs", "advance_w_phi", "advance_w_phi_msf"):
        assert proof["acoustic_function_options"][entry] == list(function_options("acoustic", entry, module_options("acoustic"))) == ["-std=c++17"]
    _identity(proof, ("acoustic",))
    _sources(root, proof)
    assert {"woof/core/kernels/acoustic.cu", "woof/verify/smallstep_vertical_oracle.py",
            "tools/smallstep_wrf471_oracle/vertical_workspace.py"} <= set(proof["source_inputs"])
    path = Path(root) / "tests/data/wrf471_smallstep/vertical-reference.npz"
    assert _sha(path) == proof["recorded_fixture_sha256"]
    with np.load(path, allow_pickle=False) as frozen:
        expected = {key[:-7].replace("__", "/"): key for key in frozen.files if key.endswith("_native")}
        assert set(proof["fields"]) == set(expected)
        for name, key in expected.items():
            row, array = proof["fields"][name], frozen[key]
            assert row["different_words"] == 0 and row["all_uint32_words_equal_frozen"] is True
            assert row["words"] == array.size and array.dtype == np.float32
            assert row["actual_sha256"] == row["recorded_sha256"] == hashlib.sha256(array.tobytes()).hexdigest()
    return proof


def validate_coordinate(root):
    import numpy as np
    proof = _load(root, "coordinate-native.json")
    assert proof["schema"] == "assembled-coordinate-native-word-proof-v1"
    assert (proof["case_count"], proof["field_count"], proof["words"], proof["native_different_words"]) == (88, 272, 178128, 0)
    assert proof["native_exact"] is True
    assert (proof["prior_gpu_different_words"], proof["previously_native_equal_words"],
            proof["changed_previously_native_equal_words"]) == (25435, 152693, 0)
    _identity(proof, ("smag2d", "diff_opt1"))
    _sources(root, proof)
    data = Path(root) / "tests/data/wrf471_diff_opt1"
    assert _sha(data / "wrf471.npz") == proof["native_archive_sha256"]
    assert _sha(data / "wrf471.json") == proof["native_case_schema_sha256"]
    assert _sha(data / "merged-gpu.npz") == proof["prior_gpu_archive_sha256"]
    cases = json.loads((data / "wrf471.json").read_text())["cases"]
    families = {"horizontal": ("tendency",), "km4": ("km", "kh"), "deform": ("d11", "d22", "d12"),
                "km2": ("km", "kh", "kmv", "khv", "tke", "bn2")}
    expected = {case["name"] + "_" + field: case["name"] + ("_expected" if case["family"] == "horizontal" else "_expected_" + field)
                for case in cases for field in families[case["family"]]}
    assert set(proof["fields"]) == set(expected)
    with np.load(data / "wrf471.npz", allow_pickle=False) as native, np.load(data / "merged-gpu.npz", allow_pickle=False) as prior:
        for name, native_name in expected.items():
            row, reference, old = proof["fields"][name], native[native_name], prior[name]
            assert reference.dtype == old.dtype == np.float32 and reference.shape == old.shape
            assert row["current_to_native"]["words"] == reference.size
            assert row["current_to_native"]["different_words"] == 0
            assert row["current_sha256"] == row["native_sha256"] == hashlib.sha256(reference.tobytes()).hexdigest()
            assert row["prior_gpu_sha256"] == hashlib.sha256(old.tobytes()).hexdigest()
            equal = int(np.count_nonzero(old.view(np.uint32) == reference.view(np.uint32)))
            assert row["previously_native_equal_words"] == equal
            assert row["changed_previously_native_equal_words"] == 0
    return proof


def _word_rows(value, prefix=""):
    if isinstance(value, dict) and "gpu_sha256" in value:
        return {prefix: value}
    rows = {}
    for name, child in value.items():
        rows.update(_word_rows(child, prefix + "/" + name if prefix else name))
    return rows


def validate_drivers(root):
    root = Path(root)
    proof = _load(root, "driver-source.json")
    assert proof["schema"] == "assembled-driver-native-word-proof-v1"
    _identity(proof, ("smag2d",))
    folder = root / "tests/data/assembled_legacy_proofs"
    artifacts = {}
    for name, digest in proof["artifacts"].items():
        assert _sha(folder / name) == digest, name
        artifacts[name] = json.loads((folder / name).read_text())
    _sources(root, proof)
    native = artifacts["vertical-native-control.json"]
    assert native["schema"] == "vertical-declared-xkmv-native-control-v1"
    assert (native["case_count"], native["arrays"], native["words"],
            native["stock_w_control_different_words"], native["non_w_control_different_words"]) == (14, 1764, 21500976, 143424, 0)
    _sources(root, {"source_inputs": native["tool_inputs"]})
    for name, row in native["fixtures"].items():
        path = root / "tests/data/wrf471_diffusion/vertical-driver" / name
        assert path.stat().st_size == row["bytes"] and _sha(path) == row["sha256"]
    manifest = root / "tests/data/wrf471_diffusion/vertical-driver/manifest.json"
    assert _sha(manifest) == native["stock_manifest_sha256"]
    for receipt in (native["library_build_receipt"], native["preparation_build_receipt"]):
        assert receipt["wrf_commit"] == "f52c197ed39d12e087d02c50f412d90d418f6186"
        assert "-ffp-contract=off" in receipt["commands"][0] and "-fcheck=bounds" in receipt["commands"][0]
    totals = {"horizontal-driver": (364, 5575696), "km-mutations": (490, 4609920),
              "vertical-driver": (1764, 21500976)}
    answer = {}
    for family, (arrays, words) in totals.items():
        pin = artifacts[family + ".json"]
        assert pin["kernel_source_sha256"] == proof["capture_identity"]["module_source_sha256"]["smag2d"]
        assert pin["device"] == proof["capture_identity"]["device"]
        rows = _word_rows(pin["cases"])
        assert len(rows) == arrays and sum(row["words"] for row in rows.values()) == words
        if family != "vertical-driver":
            assert all(row["different_words"] == row["max_ulp"] == 0 for row in rows.values())
        else:
            assert set(rows) == set(native["fields"])
            stock_differences = 0
            for key, row in rows.items():
                reference = native["fields"][key]
                assert row["words"] == reference["words"]
                assert row["gpu_sha256"] == reference["controlled_native_sha256"], key
                assert reference["stock_reproduction"]["different_words"] == 0
                # Isotropic packets already have identical kmh/kmv words.
                # Require the exact byte-change inventory, including that
                # zero-change control, rather than claiming a change there.
                changed = ([] if reference["stock_w_coefficient_sha256"] ==
                           reference["declared_w_coefficient_sha256"] else ["kmh"])
                assert reference["changed_driver_inputs"] == changed
                assert (reference["stock_w_coefficient"], reference["declared_w_coefficient"]) == ("xkmh", "xkmv")
                assert row["different_words"] == reference["control_to_stock"]["different_words"]
                stock_differences += row["different_words"]
                if key.rsplit("/", 1)[1] != "w":
                    assert row["different_words"] == 0
                    assert reference["stock_native_sha256"] == reference["controlled_native_sha256"]
            assert stock_differences == 143424
        answer[family] = pin
    return answer


def validate_coordinate_negative(root):
    import ast
    from woof.core.kernels import module_source
    positive = validate_coordinate(root)
    proof = _load(root, "coordinate-negative.json")
    assert proof["schema"] == "current-coordinate-donor-negative-control-v1"
    assert proof["positive_proof_sha256"] == PROOF_SHAS["coordinate-native.json"]
    assert (proof["case_count"], proof["field_count"], proof["words"], proof["changed_native_words"]) == (40, 216, 139968, 492)
    assert proof["native_archive_sha256"] == positive["native_archive_sha256"]
    assert proof["capture_identity"] == positive["capture_identity"]
    assert proof["control_device"] == ast.literal_eval(positive["capture_identity"]["device"]).decode()
    assert proof["source_inputs"] == positive["source_inputs"]
    capture = Path(root) / "tools/wrf_diffopt1_oracle/capture.py"
    assert _sha(capture) == proof["capture_tool_sha256"]
    assert _sha(Path(root) / "tools/coordinate_donor_negative_control.py") == proof["measurement_tool_sha256"]
    tree = ast.parse(capture.read_text())
    donor = next(ast.literal_eval(node.value) for node in ast.walk(tree) if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "donor" for target in node.targets))
    production = module_source("smag2d")
    assert production.count(donor) == 1
    controlled = hashlib.sha256(production.replace(donor, "").encode()).hexdigest()
    if proof["controlled_module_source_sha256"]["smag2d"] != controlled:
        # A fresh capture through the maintained donor-removal tool preserves
        # every control word, independently of the positive-source replay.
        replay = _load(root, "coordinate-negative-theta-m-source.json")
        for key in ("schema", "positive_proof_sha256", "native_archive_sha256",
                    "measurement_tool_sha256", "capture_tool_sha256", "capture_identity",
                    "case_count", "field_count", "words", "changed_native_words",
                    "changed_fields", "fields", "intervention", "source_inputs"):
            assert replay[key] == proof[key], key
        assert replay["controlled_module_source_sha256"]["smag2d"] == controlled
        assert replay["controlled_module_source_sha256"]["diff_opt1"] == proof["controlled_module_source_sha256"]["diff_opt1"]
    assert proof["controlled_module_source_sha256"]["diff_opt1"] == positive["capture_identity"]["module_source_sha256"]["diff_opt1"]
    expected = {name for name, row in positive["fields"].items() if row["family"] in ("km2", "deform")}
    assert set(proof["fields"]) == expected
    assert proof["changed_fields"] == {"deform_1_d12": 54, "deform_2_d12": 72, "deform_3_d12": 120,
                                      "deform_5_d12": 54, "deform_6_d12": 72, "deform_7_d12": 120}
    for name, row in proof["fields"].items():
        assert row["native_sha256"] == positive["fields"][name]["native_sha256"]
        assert row["words"] == positive["fields"][name]["current_to_native"]["words"]
        assert row["different_words"] == proof["changed_fields"].get(name, 0)
        if name not in proof["changed_fields"]:
            assert row["control_sha256"] == row["native_sha256"]
    return proof
