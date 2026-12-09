#!/usr/bin/env python3
"""Compile kernels/href.cu to kernels/href.ptx with NVRTC (build tooling).

The crate ships the PTX (driver-only at run time, JIT on the card), like
rw-grib2export's rrfs_upp.ptx.  Usage:
    build_ptx.py --nvrtc /path/libnvrtc.so.13 [--arch compute_75]
"""
import argparse
import ctypes
import pathlib
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--nvrtc", required=True)
ap.add_argument("--arch", default="compute_75")
args = ap.parse_args()

here = pathlib.Path(__file__).resolve().parent.parent
src = (here / "kernels" / "href.cu").read_bytes()
lib = ctypes.CDLL(args.nvrtc)
prog = ctypes.c_void_p()
rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src, b"href.cu", 0, None, None)
if rc:
    sys.exit(f"nvrtcCreateProgram {rc}")
opts = [f"--gpu-architecture={args.arch}".encode(), b"--std=c++17", b"--fmad=true"]
arr = (ctypes.c_char_p * len(opts))(*opts)
rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
size = ctypes.c_size_t()
lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
log = ctypes.create_string_buffer(size.value)
lib.nvrtcGetProgramLog(prog, log)
if log.value.strip():
    print(log.value.decode(), file=sys.stderr)
if rc:
    sys.exit(f"nvrtcCompileProgram {rc}")
lib.nvrtcGetPTXSize(prog, ctypes.byref(size))
ptx = ctypes.create_string_buffer(size.value)
lib.nvrtcGetPTX(prog, ptx)
out = here / "kernels" / "href.ptx"
out.write_bytes(ptx.value)
print(f"wrote {out} ({len(ptx.value)} bytes, {args.arch})")
