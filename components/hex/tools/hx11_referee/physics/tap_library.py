"""HX11: the native physics library with the f1 tap transport, for the driver-seam device tests.

usage: tap_library.py OUT MPAS_SOURCE JOBS     (hexcore from the release's source tree on PYTHONPATH)

The release's own referee builder steps (pinned MPICH, PnetCDF, the manifest-checked source tree), then
backend/build.py exactly as the default library build runs it, plus --tap-transport (the tree's
tools/native_physics_reference/oracle/mpas_oracle_dump.F) and the oracle transport library (rustc). Every licence
stub the default build compiles is compiled here too; physics_noahmp need not exist in MPAS_SOURCE. Writes
OUT/tap/{libmpasphys_native.so, libmpas_oracle_transport.so, probe_cloudiness_capture, build-receipt.json}.
"""
import os
import subprocess
import sys
from pathlib import Path

from woof.hex.mpasphys import native_library_build as nlb
from woof.hex.mpasphys import resources_build as rb

out, source, jobs = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3])
ref = nlb.referee_builder()
cache = out / "resources"
cache.mkdir(parents=True, exist_ok=True)
log = lambda m: print(m, flush=True)
stubs = ref.stubbed_components([])
skip = [directory for terms, (component, directory) in ref.LICENCE_COMPONENTS.items() if component in stubs]
mpich = ref.build_mpich(cache, rb.fetch_url, jobs=jobs, offline=False, log=log)
pnetcdf = ref.build_pnetcdf(cache, rb.fetch_url, mpich, jobs=jobs, offline=False, log=log)
tree = ref.fetch_mpas_tree(cache, rb.fetch, mpas_source=source, offline=False, log=log, skip=skip, pin_set="v8.4.2")
backend = ref.backend_directory("v8.4.2")
manifest = nlb.source_manifest_path("v8.4.2")
dump = backend.parent / "oracle" / "mpas_oracle_dump.F"
work = out / "tap"
work.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PATH=f"{mpich / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}")
env["LD_LIBRARY_PATH"] = f"{mpich / 'lib'}{os.pathsep}{os.environ.get('LD_LIBRARY_PATH', '')}"
command = [sys.executable, str(backend / "build.py"), "--source", str(tree), "--work", str(work),
           "--pnetcdf", str(pnetcdf), "--source-manifest", str(manifest), "--jobs", str(jobs),
           *nlb.PIN_SETS["v8.4.2"].get("build_arguments", []), "--probe", "--tap-transport", str(dump),
           *[part for stub in stubs for part in ("--licence-stub", stub)]]
log("tap build: " + " ".join(command))
subprocess.run(command, cwd=work, env=env, check=True)
for name in ("libmpasphys_native.so", "libmpas_oracle_transport.so", "probe_cloudiness_capture"):
    if not (work / name).is_file():
        raise SystemExit(f"tap build did not produce {name}")
log("TAP-OK " + str(work))
