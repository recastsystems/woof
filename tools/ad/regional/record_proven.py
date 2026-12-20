#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write woof/ad/regional/PROVEN.json: per family, the architectures its card gates passed on.

    python tools/ad/regional/record_proven.py --arch sm_89,sm_120 [--family NAME ...] [--cuda sm_89=13 --cuda sm_120=12,13]
    python tools/ad/regional/record_proven.py --single --arch sm_120 [--family NAME ...] --checks "what ran"
    python tools/ad/regional/record_proven.py --check

Run it only after the card gates of the families named (default: every family
folder except proven.SEPARATELY_PROVEN, recorded only when named) passed
on every architecture named, at the tree whose kernel files it
records (woof.ad.regional.proven.kernel_files); the other families' entries
are kept as they are.  ``--single`` records the architectures the gates of
the single-precision build (``woof adjoint-test CASE --ad-grad-prec f32``)
passed on, beside the double record, which must already cover the same files;
recording a family's double gates again drops its single entry, whose files
those were not.  ``--check`` fails when a recorded file's sha256 no
longer matches, or a family folder or a kernel file is not in the record.
A developer and release tool; nothing here runs on a user's machine.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from woof.ad.regional import proven  # noqa: E402

WHAT = ("per family of the regional adjoint (woof/ad/regional/families/<family>): the card architectures "
        "its card gates passed on, and its kernel files (relative to woof/ad) as they were then; "
        "woof/ad/regional/proven.py")


def problems() -> list[str]:
    fams = json.loads(proven.RECORD.read_text(encoding="utf-8")).get("families", {}) if proven.RECORD.exists() else {}
    out = [f"family {f}: no entry (proven on no architecture)" for f in proven.family_names() if f not in fams]
    for fam, ent in sorted(fams.items()):
        files = ent.get("files", {})
        for rel in sorted(files):
            if not (proven.KERNEL_FILES_ROOT / rel).exists():
                out.append(f"{fam}: {rel}: in the record but gone")
            elif proven.file_sha256(rel) != files[rel]:
                out.append(f"{fam}: {rel}: changed since its proof (sha256 {files[rel][:12]}..., "
                           f"now {proven.file_sha256(rel)[:12]}...)")
        if fam in proven.family_names():
            out += [f"{fam}: {rel}: a kernel file the record does not cover"
                    for rel in proven.kernel_files(fam) if rel not in files]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--arch", help="comma-separated architectures the gates passed on, e.g. sm_89,sm_120")
    g.add_argument("--check", action="store_true", help="fail if a kernel file changed since the record")
    ap.add_argument("--single", action="store_true",
                    help="record the gates of the single-precision build (--ad-grad-prec f32), beside the double record")
    ap.add_argument("--family", action="append", help="a family to record (repeatable; default: all)")
    ap.add_argument("--checks", action="append", default=[], help="what ran (repeatable), kept in the entry")
    ap.add_argument("--not-proven", action="append", default=[], metavar="ARCH=KERNEL=REASON",
                    help="a kernel of the family whose checks did not pass on ARCH (repeatable): the family is recorded "
                         "on ARCH for the configurations that do not launch it, and refused by name for those that do")
    ap.add_argument("--cuda", action="append", default=[], metavar="ARCH=MAJOR[,MAJOR]",
                    help="the CUDA majors (NVRTC) the gates passed under on ARCH (repeatable); with any given, the "
                         "regional adjoint refuses a major not listed for the card's architecture")
    args = ap.parse_args(argv)
    if args.check:
        bad = problems()
        for line in bad:
            print(f"record_proven --check: {line}")
        if bad:
            print("record_proven --check: prove the family again on every architecture it names, then run "
                  "python tools/ad/regional/record_proven.py --family NAME --arch ...")
            return 1
        rec = json.loads(proven.RECORD.read_text(encoding="utf-8"))["families"]
        print("record_proven --check: " + "; ".join(f"{f} on {', '.join(e['proven_on'])}"
                                                   for f, e in sorted(rec.items())))
        return 0
    archs = [a.strip() for a in args.arch.split(",") if a.strip()]
    rec = json.loads(proven.RECORD.read_text(encoding="utf-8")) if proven.RECORD.exists() else {}
    rec["what"] = WHAT
    fams = rec.setdefault("families", {})
    # a separately proven family (proven.SEPARATELY_PROVEN) is recorded only when named
    chosen = args.family or [f for f in proven.family_names() if f not in proven.SEPARATELY_PROVEN]
    for fam in chosen:
        if fam not in proven.family_names():
            raise SystemExit(f"record_proven: no family folder {fam}")
        if args.single:
            now = {rel: proven.file_sha256(rel) for rel in proven.kernel_files(fam)}
            if fams.get(fam, {}).get("files") != now:
                raise SystemExit(f"record_proven: --single {fam}: its files are not the ones the double record holds; "
                                 "record its double gates first")
            fams[fam]["single"] = {"proven_on": archs, "checks": list(args.checks)}
            continue
        fams[fam] = {"proven_on": archs, "checks": list(args.checks),
                     "files": {rel: proven.file_sha256(rel) for rel in proven.kernel_files(fam)}}
        if args.cuda:
            with_ = {}
            for item in args.cuda:
                arch, _, majors = item.partition("=")
                if arch not in archs:
                    raise SystemExit(f"record_proven: --cuda names {arch}, which --arch does not")
                with_[arch] = sorted(int(m) for m in majors.split(",") if m.strip())
            fams[fam]["proven_with"] = {a: with_.get(a, []) for a in archs}
        if args.not_proven:
            out = {}
            for item in args.not_proven:
                arch, kernel, reason = (item.split("=", 2) + ["", ""])[:3]
                if arch not in archs or not kernel or not reason:
                    raise SystemExit(f"record_proven: --not-proven {item!r}: ARCH (one of --arch)=KERNEL=REASON")
                out.setdefault(arch, {})[kernel] = reason
            fams[fam]["kernels_not_proven"] = out
    rec["families"] = dict(sorted(fams.items()))
    proven.RECORD.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"record_proven: {proven.RECORD.relative_to(ROOT)}: "
          + "; ".join(f"{f} on {', '.join((fams[f]['single'] if args.single else fams[f])['proven_on'])}"
                      + (" in single precision" if args.single else "") for f in chosen))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
