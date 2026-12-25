#!/usr/bin/env python3
"""Rebuild every pinned kernel pack from one tree, one compiler environment per CUDA major.

usage: build_kernel_packs.py TREE --out DIR [--base DIR] [--work DIR] [--family NAME ...]
                             [--workers N] [--reserve-gib G] [--tag kernel-packs-vX.Y.Z] [--older-cards]

For each family below it makes (once) a venv holding CuPy 14.2.0, the family's NVRTC and the CUDA
headers a fresh ``[gpu-cu12]`` / ``[gpu-cu13]`` install carries, plus the published engine; checks
that the loaded NVRTC library has the family's SHA-256; and runs ``tools/build_hex_aot.py`` from
TREE in it.  A pack in ``--base`` built by the same compiler is reused image by image (only kernels
whose source or options changed compile) and pruned to this tree's inventory.  Compiles run one
process per image under a memory-admitted scheduler on every core, resumable from ``WORK/jobs``.
Families run concurrently.  Each finished pack is then compared with the releases of CuPy in NEWER_CUPY
(``tools/prove_pack_cupy.py``): what their headers change is added to the pack, and with ``--tag`` the wheel's table of
the kernels they leave alone is written.  Finally the packs are pinned into
``TREE/src/hexcore/data/on-demand-assets.json`` under ``--tag``, which also writes one file for each card
(``kernel-pack-cuda12.sm_120.json``: what an install downloads), and ``SHA256SUMS`` names all of them in OUT.

``--older-cards`` builds, from the same inventory, one file for each older card family (sm_75, sm_80, sm_86) under
the two compilers a fresh ``[gpu-cu12]`` or ``[gpu-cu13]`` install gets, and adds their pins beside the main packs'.
Run it after the main packs are pinned.

THE BREAKAGE THIS ENDS (woof hex 0.4.12, 2026-11-05): NVRTC 13.5.37 reached PyPI after the gate,
no pack was built for it, and every fresh ``[gpu-cu13]`` install compiled every kernel for about
100 s before its first step; the five packs were rebuilt by five hand-made environments on rented
boxes, so a kernel change late in a release could not be followed by a pack rebuild in one step.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path


#: ``--after``: an earlier build whose proofs still hold for unchanged images.
AFTER = None


def engine_requirement(tree):
    """The woof a pack is built with: the newest published one this tree has a measured row for.

    THE BREAKAGE IT PREVENTS: some units are put together from woof's own source text (the RRTMG longwave one).  The
    packs of 0.7.10 and 0.7.12 were built with gpuwm 3.0.0, whose longwave text no woof since 3.0.13 has, so every
    install compiled that unit on its first run with the pack loaded.
    """
    src = str(Path(tree) / "src")
    sys.path.insert(0, src)
    try:
        from woof.hex import engine_pin
    finally:
        sys.path.remove(src)
    rows = [row.version for row in engine_pin.PUBLISHED_ENGINES if row.on_pypi]
    return f"{engine_pin.DISTRIBUTION}=={max(rows, key=lambda v: tuple(int(n) for n in v.split('.')))}"


#: Before the engine is on PyPI (gpuwm 3.0.0 and woof hex 0.5.0 publish together), its sealed wheels come from this
#: folder. THE BREAKAGE IT PREVENTS: packs for the 3.0 floor could not be built before the joint publish, so they would
#: have been built against an engine the release does not declare.
ENGINE_FIND_LINKS = os.environ.get("PACK_ENGINE_FIND_LINKS")
CUPY = "14.2.0"
#: The later CuPy releases a fresh install can get.  The packs serve them without a compile (see :func:`serve_cupy`).
NEWER_CUPY = ("14.3.0",)
BASE_REQUIREMENTS = ("numpy==2.5.4", "scipy==1.18.1", "netcdf4", "packaging", "psutil", "jsonschema",
                     "threadpoolctl")
APT = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/"

#: name -> pack file, requirements, the loaded NVRTC's SHA-256 (and, for a system toolkit, its deb and library folder).
#: One compiler for each CUDA major: its images serve every NVRTC release of that major (woof.hex.kernel_pack.BINDING_KEYS).
#: Until 0.7.13 six were built, one for each NVRTC library an install was seen with, and the next release had none.
FAMILIES = {
    "12.9.86": {"pack": "kernel-pack-cuda12.json",
                "requirements": (f"cupy-cuda12x[ctk]=={CUPY}", "nvidia-cuda-nvrtc-cu12==12.9.86"),
                "nvrtc_sha256": "7c67c6b51ea0e0279634cebd676ff7efda1674806444520c84430ad5c35fe625"},
    # What woof's gpu-cu13 extra installs, and what the release gate runs.
    "13.4.92": {"pack": "kernel-pack-cuda13.4.json",
                "requirements": (f"cupy-cuda13x[ctk]=={CUPY}", "nvidia-cuda-nvrtc==13.4.92"),
                "nvrtc_sha256": "d8f82e7019fe990bcd9efe4c5c444c036ddf2d5df95090d3965ae62be2009a2c"},
}

#: The compilers a fresh install gets (woof's gpu-cu12 and gpu-cu13 extras): the only ones the older cards' files cover.
OLDER_CARD_FAMILIES = ("12.9.86", "13.4.92")
OLDER_CARDS = ("sm_75", "sm_80", "sm_86")


def pack_name(family, card=None):
    """The file a family's pack ships as: ``kernel-pack-cuda12.json``, or ``kernel-pack-cuda12-sm_86.json``."""
    name = FAMILIES[family]["pack"]
    return name if card is None else name.removesuffix(".json") + f"-{card}.json"


PROBE = ("import json\nfrom woof.hex.cuda_backend.aot import compiler_identity\n"
         "print(json.dumps(compiler_identity(), sort_keys=True))\n")


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _deb_data(blob):
    """The data member of a .deb (an ar archive) as an open tarfile."""
    if blob[:8] != b"!<arch>\n":
        raise ValueError("not a .deb archive")
    offset = 8
    while offset < len(blob):
        name = blob[offset:offset + 16].decode().strip().rstrip("/")
        size = int(blob[offset + 48:offset + 58].decode().strip())
        body = blob[offset + 60:offset + 60 + size]
        if name.startswith("data.tar"):
            return tarfile.open(fileobj=io.BytesIO(body))
        offset += 60 + size + (size & 1)
    raise ValueError("the .deb has no data member")


def system_library(work, family):
    """Extract a system toolkit's NVRTC from NVIDIA's apt repository; return its library directory."""
    root = work / "system" / family["deb"].removesuffix(".deb")
    lib = root / family["lib"]
    if not lib.is_dir():
        with urllib.request.urlopen(APT + family["deb"], timeout=120) as response:
            blob = response.read()
        partial = root.with_suffix(".partial")
        shutil.rmtree(partial, ignore_errors=True)
        with _deb_data(blob) as archive:
            archive.extractall(partial, filter="tar")
        partial.rename(root)
    return lib


def make_env(work, name, family, engine):
    env = work / "envs" / name
    python = env / "bin" / "python"
    stamp = env / ".requirements.json"
    wanted = [engine, *family["requirements"], *BASE_REQUIREMENTS]
    if python.is_file() and stamp.is_file() and json.loads(stamp.read_text()) == wanted:
        return python
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    log = work / "logs" / f"env-{name}.log"
    with log.open("w") as out:
        if Path(uv).is_file():
            if not python.is_file():
                subprocess.run([uv, "venv", "-q", "--python", sys.executable, str(env)], check=True, stdout=out, stderr=out)
            install = [uv, "pip", "install", "-q", "--python", str(python)]
        else:
            if not python.is_file():
                subprocess.run([sys.executable, "-m", "venv", str(env)], check=True, stdout=out, stderr=out)
            install = [str(python), "-m", "pip", "install", "-q"]
        # The engine without its dependencies: the build reads its compile probes, not its CUDA stack.
        subprocess.run([*install, "--no-deps", *(["--find-links", ENGINE_FIND_LINKS] if ENGINE_FIND_LINKS else []), engine],
                       check=True, stdout=out, stderr=out)
        subprocess.run([*install, *family["requirements"], *BASE_REQUIREMENTS], check=True, stdout=out, stderr=out)
    stamp.write_text(json.dumps(wanted))
    return python


def serve_cupy(tree, work, name, output, environment, workers, release):
    """Make a finished pack serve CuPy ``release`` too, and write its proof into WORK/proofs.

    THE BREAKAGE THIS PREVENTS (CuPy 14.3.0, 17 Dec 2026): a pack rebuilt without this step serves the new CuPy none of
    the kernels that read CuPy's headers, about a quarter of them, and every new install compiles those in its first run."""
    family = FAMILIES[name]
    newer = {**family, "requirements": tuple(r.replace(f"=={CUPY}", f"=={release}") for r in family["requirements"])}
    python = make_env(work, f"{name}-cupy-{release}", newer, engine_requirement(tree))
    proof = work / "proofs" / f"{output.stem}-{release}.json"
    proof.parent.mkdir(exist_ok=True)
    log = work / "logs" / f"prove-{output.stem}-{release}.log"
    before = [AFTER / output.name, AFTER / "proofs" / proof.name] if AFTER else []
    after = ["--after", *map(str, before)] if before and all(path.is_file() for path in before) else []
    with log.open("w") as stream:
        rc = subprocess.run([str(python), str(tree / "tools" / "prove_pack_cupy.py"), "prove", "--add", "--pack", str(output),
                             "--out", str(proof), "--workers", str(workers), *after],
                            env={**environment, "CUPY_CACHE_DIR": str(work / "cupy-cache" / f"{name}-cupy-{release}")},
                            stdout=stream, stderr=stream).returncode
    if rc:
        raise SystemExit(f"{output.name}: prove_pack_cupy.py rc {rc}; see {log}")
    return json.loads(proof.read_text(encoding="utf-8"))["added"]


def write_table(tree, work, out=None, earlier=None):
    """The wheel's table, from the proof of every pinned pack; with ``earlier`` (a folder of the packs the pins fall back
    to) the table also names them where it holds for them (prove_pack_cupy.py earlier)."""
    pins = json.loads((tree / "src/hexcore/data/on-demand-assets.json").read_text(encoding="utf-8"))["assets"]
    proofs = [path for path in sorted((work / "proofs").glob("*.json"))
              for proof in [json.loads(path.read_text(encoding="utf-8"))]
              if pins.get(proof["pack"], {}).get("sha256") == proof["pack_sha256"]]
    subprocess.run([sys.executable, str(tree / "tools" / "prove_pack_cupy.py"), "table", *map(str, proofs), "--output",
                    str(tree / "src/hexcore/data/pack-cupy-headers.v1.json")], check=True)
    if earlier:
        subprocess.run([sys.executable, str(tree / "tools" / "prove_pack_cupy.py"), "earlier", "--packs", str(out),
                        "--earlier", str(earlier), "--pins", str(tree / "src/hexcore/data/on-demand-assets.json"),
                        "--table", str(tree / "src/hexcore/data/pack-cupy-headers.v1.json")], check=True)


def run_family(tree, out, base, work, name, workers, reserve_gib, helper=None, card=None):
    family = FAMILIES[name]
    started = time.time()
    python = make_env(work, name, family, engine_requirement(tree))
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("GPUWM", "HEX_", "CUPY_", "CUDA_", "LD_LIBRARY_PATH", "PYTHON"))}
    environment.update(PYTHONPATH=str(tree / "src"), CUDA_VISIBLE_DEVICES="-1", WOOF_HEX_NO_LOCAL_GPU="1",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       CUPY_CACHE_DIR=str(work / "cupy-cache" / name),
                       WOOF_HEX_AOT_LEDGER=str(work / "ledger"))
    if helper is not None:
        # A second machine compiling into a synchronised WORK/jobs: smallest first, nothing over its memory.
        environment.update(WOOF_HEX_AOT_ORDER="small-first", WOOF_HEX_AOT_MAX_JOB_GIB=str(helper))
    if "deb" in family:
        environment["LD_LIBRARY_PATH"] = str(system_library(work, family))
    identity = json.loads(subprocess.run([str(python), "-c", PROBE], env=environment, check=True,
                                         capture_output=True, text=True).stdout.splitlines()[-1])
    if identity["nvrtc_library_sha256"] != family["nvrtc_sha256"]:
        raise SystemExit(f"{name}: loaded NVRTC sha256 {identity['nvrtc_library_sha256']}, "
                         f"expected {family['nvrtc_sha256']}")
    output = out / pack_name(name, card)
    command = [str(python), str(tree / "tools" / "build_hex_aot.py"), "--output", str(output),
               "--job-dir", str(work / "jobs" / name), "--workers", str(workers),
               "--reserve-gib", str(reserve_gib)]
    if card is not None:
        command += ["--older-card", card]
    reuse = None
    # The per-card files (``.sm_<NNN>.json``) are made from the whole packs, never built from.
    candidates = [base / output.name, *(sorted(path for path in base.glob("kernel-pack-cuda*.json")
                                               if ".sm_" not in path.name) if card is None else [])] if base else []
    for candidate in candidates:
        if candidate.is_file():
            built = subprocess.run([str(python), "-c",
                                    "import json,sys\nfrom woof.hex.kernel_pack import compiler_of\n"
                                    "print(json.dumps(compiler_of(sys.argv[1])))", str(candidate)],
                                   env=environment, capture_output=True, text=True).stdout.strip()
            from_pack = json.loads(built or "null") or {}
            if from_pack.get("nvrtc_library_sha256") == family["nvrtc_sha256"] and from_pack.get("cupy") == identity["cupy"]:
                reuse = candidate
                break
    if reuse is not None:
        command += ["--base-pack", str(reuse), "--prune"]
    log = work / "logs" / f"build-{name}{'' if card is None else '-' + card}.log"
    with log.open("w") as stream:
        rc = subprocess.run(command, env=environment, stdout=subprocess.PIPE, stderr=stream, text=True)
    if rc.returncode:
        raise SystemExit(f"{name}: build_hex_aot.py rc {rc.returncode}; see {log}")
    summary = json.loads(rc.stdout.strip().splitlines()[-1])
    if helper is None:
        summary["added"] = {release: serve_cupy(tree, work, name, output, environment, min(workers, 24), release)
                            for release in NEWER_CUPY}
    return {"family": name, "pack": output.name, "nvrtc": identity["nvrtc"],
            "nvrtc_package": identity["nvrtc_package"], "base_pack": str(reuse) if reuse else None,
            "bytes": output.stat().st_size, "sha256": sha256(output), "seconds": round(time.time() - started, 1),
            **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tree", type=Path, help="woof hex tree (the directory holding src/ and tools/)")
    parser.add_argument("--out", type=Path, required=True, help="directory for the pack files and SHA256SUMS")
    parser.add_argument("--base", type=Path, help="earlier packs to reuse unchanged images from")
    parser.add_argument("--work", type=Path, help="environments, compile jobs and logs (default OUT/../work)")
    parser.add_argument("--family", action="append", choices=sorted(FAMILIES), help="build only these")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--reserve-gib", type=float, default=8.0)
    parser.add_argument("--helper-max-job-gib", type=float, metavar="GIB",
                        help="run as a helper machine: compile smallest images first and none expected over GIB, "
                             "into a WORK/jobs that is synchronised with the main builder's (rsync *.json both ways)")
    parser.add_argument("--older-cards", action="store_true",
                        help="build the files of the older card families instead of the main packs")
    parser.add_argument("--tag", help="pin the packs into the tree's on-demand-assets.json under this release tag")
    parser.add_argument("--repository", default="recastsystems/gpuwm-hex")
    parser.add_argument("--earlier", type=Path, help="the published packs the pins fall back to (each pin's earlier row): "
                        "the table names them where it holds for them; without it the pack test of the table fails")
    parser.add_argument("--nvdisasm", default=shutil.which("nvdisasm"),
                        help="NVIDIA's disassembler (of the CUDA toolkit or its cuda_nvdisasm archive), which the last check "
                             "reads the packs with (default: the one on PATH)")
    parser.add_argument("--after", type=Path, metavar="DIR", help="the packs of an earlier build and their proofs/: a kernel "
                        "whose images did not change is not compiled again for the newer CuPy")
    args = parser.parse_args()
    global AFTER
    AFTER = args.after and args.after.resolve()
    if not args.nvdisasm:                               # asked now, not after hours of compiling
        parser.error("no nvdisasm on PATH: name it with --nvdisasm; the packs are read with it before they may ship")
    tree = args.tree.resolve()
    out = args.out.resolve()
    work = (args.work or out.parent / "work").resolve()
    for directory in (out, work / "logs", work / "envs", work / "jobs", work / "cupy-cache"):
        directory.mkdir(parents=True, exist_ok=True)
    names = args.family or list(OLDER_CARD_FAMILIES if args.older_cards else FAMILIES)
    jobs = [(name, card) for name in names for card in (OLDER_CARDS if args.older_cards else (None,))]
    started = time.time()
    for name in names if args.older_cards else ():
        make_env(work, name, FAMILIES[name], engine_requirement(tree))    # once, before its three builds share it
    # Each family's scheduler admits compiles by the machine's live free memory, so families share it.
    with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
        futures = [pool.submit(run_family, tree, out, args.base and args.base.resolve(), work, name, args.workers,
                               args.reserve_gib, args.helper_max_job_gib, card) for name, card in jobs]
        results = [future.result() for future in futures]
    if args.tag:
        environment = dict(os.environ, PYTHONPATH=str(tree / "src"))
        python = work / "envs" / names[-1] / "bin" / "python"
        subprocess.run([str(python), "-m", "woof.hex.assets", "pin", "--from", str(out), "--tag", args.tag,
                        "--repository", args.repository, *(["--keep-others"] if args.older_cards else []),
                        "--output", str(tree / "src/hexcore/data/on-demand-assets.json")],
                       env=environment, check=True)
        write_table(tree, work, out, args.earlier)
    # After the pin, which writes one file for each card beside the whole packs: both are uploaded.
    packs = sorted(path.name for path in out.glob("kernel-pack-cuda*.json"))
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / name)}  {name}\n" for name in packs))
    # A kernel's stack is card memory no price holds: a kernel wider than its stated number stops the build here.
    subprocess.run([sys.executable, str(tree / "tools" / "kernel_stack.py"), *(str(out / name) for name in packs)], check=True)
    # Columns that part at a loop's exit and then share an address give wrong values or stop the run: none is packed.
    subprocess.run([sys.executable, str(tree / "tools" / "kernel_lane_exits.py"), "--nvdisasm", args.nvdisasm,
                    *(str(out / name) for name in packs)], check=True)
    receipt = {"tree": str(tree), "tree_head": subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"],
                                                              capture_output=True, text=True).stdout.strip(),
               "tag": args.tag, "wall_seconds": round(time.time() - started, 1), "families": results}
    (out / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
