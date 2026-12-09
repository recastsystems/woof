"""Precompile the single-card strict training forward on a CPU host, before moving the cache to a GPU host."""
import argparse
import hashlib
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, help="Explicit target, e.g. sm_120 or sm_89")
    parser.add_argument("--levels", required=True, type=int, help="Number of TEMPO model layers")
    parser.add_argument("--tempo-math", required=True, type=Path,
                        help="The mp-tempo-rrfs-maths.cuh named by the run's physics-resources packet")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--training-cloud-onset", choices=["hold-radius", "hold-radius-and-extinction"],
                        help="Build the TEMPO image used to hold the optical radius at liquid-cloud onset")
    parser.add_argument("--training-snow-donor", choices=["hold-trace"],
                        help="Build the TEMPO image for replay of the trace-snow donor decision")
    args = parser.parse_args()
    if args.levels < 1:
        parser.error("levels must be positive")
    os.environ["GPUWM_NUMERICS"] = os.environ["WOOF_HEX_NUMERICS"] = "strict"
    from woof.hex import numerics, physics_training_smooth as smooth
    from woof.hex.cuda_fp32 import CUDA_FTZ_HELPERS
    from woof.hex.mynn_glibc_math import mynn_glibc_source
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_c6d08709 as mynn, tempo_v303 as tempo
    tempo_source = smooth.tempo_source(tempo.warp_source(
        args.tempo_math.read_text(), max_levels=args.levels, numerics="strict"))
    if args.training_cloud_onset:
        from woof.hex.training_cloud_onset import kernel
        tempo_source = kernel(tempo_source)
    if args.training_snow_donor == "hold-trace":
        from woof.hex.training_trace_snow import kernel as snow_kernel
        tempo_source = snow_kernel(tempo_source)
    sources = [
        ("rrfs_mynnedmf.cu", smooth.mynn_source(CUDA_FTZ_HELPERS + mynn_glibc_source() +
                                                mynn.ARRAY_SUPPORT + mynn.module_cuda()), mynn.CUDA_OPTIONS),
        ("kern.cu", tempo_source, tempo.COMPILE_OPTIONS)
    ]
    for name, source, options in sources:
        binary = smooth.image(source, numerics.options(options), args.arch, name, cache=args.cache)
        print(f"{name} {args.arch} {hashlib.sha256(binary).hexdigest()} {len(binary)} bytes", flush=True)


if __name__ == "__main__":
    main()
