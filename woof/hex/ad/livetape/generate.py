# SPDX-License-Identifier: Apache-2.0
"""Build step: write the live-tape back end's derivative kernels from the engine's own sources.

The tangent-linear and adjoint of the scale-aware TKE moist EDMF column (SA-TKE-EDMF, woof's
``satmedmf.cu`` with ``satmedmf_column.cuh``) are made by operator overloading: every ``double`` of
the engine's column source becomes the dual type (``ad::Dual<double>``, tangent) or the tape type
(``ad::RevVar<double>``, adjoint) of ``woof.ad``'s header, and the templates in ``templates/`` add
the arithmetic vocabulary and the kernel entries.  Nothing in the column is frozen, smoothed or
replaced: at a branch the derivative is that of the branch taken.

Run by the release build (and by anyone, from an installed woof)::

    python -m woof.hex.ad.livetape.generate            # writes kernels/ and MANIFEST.json
    python -m woof.hex.ad.livetape.generate --check    # fails on any byte that differs

Each generated file opens with the sources it was made from, their sha256 and their notices.  The
door refuses to run when the installed engine's sources are not the ones named in MANIFEST.json:
THE BREAKAGE THIS PREVENTS is a derivative of one column source applied to another's forward.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATES = HERE / "templates"
OUT = HERE / "kernels"
MANIFEST = HERE / "MANIFEST.json"

#: engine kernel sources each generated unit is made from (relative to woof/core/kernels)
ENGINE_HEADERS = ("glibc_flt32.cuh", "glibc_flt64.cuh", "gfs_physcons.cuh")
COLUMN_SOURCE = "satmedmf_column.cuh"
FORWARD_UNIT = "satmedmf.cu"
#: GFS v17's SA-TKE-EDMF column source (engine feat/308-gfsv17-pbl): the transcription of the production/GFS.v17 scheme.
GFSV17_COLUMN_SOURCE = "satmedmf_column_gfsv17.cuh"
#: The engine kernel unit gfs_v17 runs (woof.core.satmedmf.GROUP_MODULES["gfs_v17_tempo"]): satmedmf.cu with SM_GFS_V17
#: defined and ntke = ntrac - 1 in its two satmedmfvdifq calls, as woof.core.kernels._unit_text makes it.
GFSV17_TEMPO_UNIT = "satmedmf_gfsv17_tempo"

#: Forward-unit (satmedmf.cu) digests the committed kernels also pair with, beside MANIFEST.json's own. The generated
#: units are made from the maths headers and the column source only (see ``build``: the forward unit is in no unit's
#: ``engine_sources``); the forward unit is pinned because the door compares against the engine's own forward kernel.
#: THE BREAKAGE THIS PREVENTS (turbo fold, 27 Nov 2026): MANIFEST.json names the turbo overlay's satmedmf.cu (its
#: dtend/dtidx store elision, engine perf/308-turbo b641c42f5a); an engine candidate without that overlay would have
#: refused every live-tape run although its column source, and so every generated kernel, is byte for byte the same.
FORWARD_UNIT_ALSO = {
    "60cf49bf4720bf0e2b8214182a3ce671016bc908466302a8687f917c31ab6008":
        "satmedmf.cu of gpuwm rel/3.0.8-candidate up to 25756a858e (before the turbo overlay's dtend/dtidx store "
        "elision); satmedmf_column.cuh and the maths headers equal MANIFEST.json's",
    "857841eeb2f9161126d7c59913d9369c02569551fe9bd2c992fc99c4c5790430":
        "satmedmf.cu of engine feat/308-gfsv17-pbl fcd7abe3e9 (GFS v17 SA-TKE-EDMF options behind SM_GFS_V17): with "
        "SM_GFS_V17 undefined its SM_OPT_* macros expand to exactly the candidate ea645aa438 text (sha256 6c488734..., "
        "MANIFEST.json's), checked by expanding them (adjoint guard, 1 Dec 2026); the gfs_v17 mode is refused by "
        "capture.refuse_other_suite",
}

NOTICE = (
    "Derivative kernels generated from gpuwm's transcription of the CCPP scale-aware TKE moist EDMF\n"
    "(satmedmfvdifq, ccpp-physics, Apache-2.0) and gpuwm's maths headers. The engine source text is\n"
    "included below with its own notices (Apache-2.0; Arm optimized-routines and CORE-MATH under MIT),\n"
    "unchanged except that each `double` of the column source is replaced by the derivative type.")

UNITS = {
    "satmedmf_exner": {"templates": ("satmedmf_exner.cuh",), "column": None,
                       "kernels": ("satmedmf_exner_tl", "satmedmf_exner_ad")},
    "satmedmf_column_tl": {"templates": ("satmedmf_column_tl_vocab.cuh", "@column", "satmedmf_column_tl_entry.cuh"),
                           "column": "sm_tl", "kernels": ("satmedmf_column_tl",)},
    "satmedmf_column_ad": {"templates": ("satmedmf_column_ad_vocab.cuh", "@column", "satmedmf_column_ad_entry.cuh"),
                           "column": "sm_ad", "kernels": ("satmedmf_column_ad",)},
    # SA-TKE-EDMF as gfs_v17 runs it (experimental, opt-in; 1 Dec 2026): the GFS v17 column source with
    # the entry of the engine's satmedmf_gfsv17_tempo unit (SM_GFS_V17's options, ntke = ntrac - 1).
    "satmedmf_gfsv17_tempo_column_tl": {
        "templates": ("satmedmf_column_tl_vocab.cuh", "@column", "satmedmf_gfsv17_tempo_column_tl_entry.cuh"),
        "column": "sm_tl", "column_source": GFSV17_COLUMN_SOURCE, "forward_unit": GFSV17_TEMPO_UNIT,
        "kernels": ("satmedmf_gfsv17_tempo_column_tl",)},
    "satmedmf_gfsv17_tempo_column_ad": {
        "templates": ("satmedmf_gfsv17_tempo_column_ad_vocab.cuh", "@column", "satmedmf_gfsv17_tempo_column_ad_entry.cuh"),
        "column": "sm_ad", "column_source": GFSV17_COLUMN_SOURCE, "forward_unit": GFSV17_TEMPO_UNIT,
        "column_transform": "exact_opt_ad",
        "kernels": ("satmedmf_gfsv17_tempo_column_ad",)},
    # Pure-FP32 (0 .f64 PTX ops) generated GFS v17 SA-TKE-EDMF tangent & reverse-mode adjoint units:
    # generated directly from satmedmf_column_gfsv17.cuh with float-literal narrowing, im=1 SMScalar
    # promotion, analytic Thomas tridiagonal adjoints (sm_tridi_analytic), and exact register-mode
    # TKE substep sensitivity (sm_tke_substep_exact).
    "satmedmf_gfsv17_tempo_f32_column_tl": {
        "templates": ("satmedmf_df32_core.cuh", "satmedmf_column_f32_tl_vocab.cuh", "@column", "satmedmf_gfsv17_tempo_f32_column_tl_entry.cuh"),
        "column": "sm_tl_f32", "column_source": GFSV17_COLUMN_SOURCE, "forward_unit": GFSV17_TEMPO_UNIT,
        "precision": "f32", "column_transform": "f32_tl",
        "kernels": ("satmedmf_gfsv17_tempo_f32_column_tl",)},
    "satmedmf_gfsv17_tempo_f32_column_ad": {
        "templates": ("satmedmf_df32_core.cuh", "satmedmf_gfsv17_tempo_s2s_f32_vocab.cuh", "@column_s2s", "satmedmf_gfsv17_tempo_s2s_f32_entry.cuh"),
        "column": "sm_s2s_f32", "column_source": GFSV17_COLUMN_SOURCE, "forward_unit": GFSV17_TEMPO_UNIT,
        "precision": "f32",
        "kernels": ("satmedmf_gfsv17_tempo_s2s_f32_column_ad",)},
    # NAMED APPROXIMATION, opt-in (options "gfs_v17_tempo_heldk"): the same twin with the eddy diffusivities dku, dkt
    # and dkq held at the trajectory's values once the scheme has set them (simplified vertical diffusion, as ECMWF's
    # linearised physics holds the exchange coefficients).  Not the derivative of the forward: it drops the
    # sensitivity of the mixing to the state (shear, stability, TKE), whose exact linearisation grows over hours.
    "satmedmf_gfsv17_tempo_heldk_column_tl": {
        "templates": ("satmedmf_column_tl_vocab.cuh", "@column", "satmedmf_gfsv17_tempo_column_tl_entry.cuh"),
        "column": "sm_tl", "column_source": GFSV17_COLUMN_SOURCE, "forward_unit": GFSV17_TEMPO_UNIT,
        "column_transform": "held_diffusivity",
        "entry_rename": ("satmedmf_gfsv17_tempo_column_tl(", "satmedmf_gfsv17_tempo_heldk_column_tl("),
        "kernels": ("satmedmf_gfsv17_tempo_heldk_column_tl",)},
    "satmedmf_gfsv17_tempo_heldk_column_ad": {
        "templates": ("satmedmf_gfsv17_tempo_column_ad_vocab.cuh", "@column", "satmedmf_gfsv17_tempo_column_ad_entry.cuh"),
        "column": "sm_ad", "column_source": GFSV17_COLUMN_SOURCE, "forward_unit": GFSV17_TEMPO_UNIT,
        "column_transform": "held_diffusivity_opt_ad",
        "entry_rename": ("satmedmf_gfsv17_tempo_column_ad(", "satmedmf_gfsv17_tempo_heldk_column_ad("),
        "kernels": ("satmedmf_gfsv17_tempo_heldk_column_ad",)},
    # NAMED APPROXIMATION, opt-in (options "gfs_v17_tempo_held_massflux"): holds the eddy diffusivities
    # (dku, dkt, dkq), the EDMF updraft/downdraft mass-flux & entrainment coefficients (xmf, xmfd, buou,
    # buod, xlamue, xlamde), and the TVD flux-limiter weight (phkp) at their exact trajectory values while
    # preserving linear plume/diffusive transport of perturbations. Exact transpose pair (TL/AD <= 1e-12);
    # not the derivative of the forward.
    "satmedmf_gfsv17_tempo_held_massflux_column_tl": {
        "templates": ("satmedmf_column_tl_vocab.cuh", "@column", "satmedmf_gfsv17_tempo_column_tl_entry.cuh"),
        "column": "sm_tl", "column_source": GFSV17_COLUMN_SOURCE, "forward_unit": GFSV17_TEMPO_UNIT,
        "column_transform": "held_massflux",
        "entry_rename": ("satmedmf_gfsv17_tempo_column_tl(", "satmedmf_gfsv17_tempo_held_massflux_column_tl("),
        "kernels": ("satmedmf_gfsv17_tempo_held_massflux_column_tl",)},
    "satmedmf_gfsv17_tempo_held_massflux_column_ad": {
        "templates": ("satmedmf_gfsv17_tempo_column_ad_vocab.cuh", "@column", "satmedmf_gfsv17_tempo_column_ad_entry.cuh"),
        "column": "sm_ad", "column_source": GFSV17_COLUMN_SOURCE, "forward_unit": GFSV17_TEMPO_UNIT,
        "column_transform": "held_massflux_opt_ad",
        "entry_rename": ("satmedmf_gfsv17_tempo_column_ad(", "satmedmf_gfsv17_tempo_held_massflux_column_ad("),
        "kernels": ("satmedmf_gfsv17_tempo_held_massflux_column_ad",)},
}

#: The line after which the GFS v17 column has set its eddy diffusivities for a level (satmedmfvdifq.F:1292, the
#: last clamp), in the derivative-typed text.  The held transform keeps their values and drops their derivatives
#: there.  THE BREAKAGE THIS PREVENTS: an edit that moves or doubles the line would hold the wrong quantity; the
#: generator refuses unless the anchor occurs exactly once.
HELD_DIFFUSIVITY_ANCHOR = "dku(i,k) = sm_max<ad_t>(dku(i,k),xkzmo(i,k));\n"
HELD_DIFFUSIVITY_INSERT = ("// HELD (named approximation gfs_v17_tempo_heldk): the diffusivities keep the trajectory's values\n"
                           "dku(i,k) = ad_t(dku(i,k).v); dkt(i,k) = ad_t(dkt(i,k).v); dkq(i,k) = ad_t(dkq(i,k).v);\n")


def _held_diffusivity(text: str) -> str:
    if text.count(HELD_DIFFUSIVITY_ANCHOR) != 1:
        raise RuntimeError("held_diffusivity: the column no longer sets its diffusivities on one known line")
    return text.replace(HELD_DIFFUSIVITY_ANCHOR, HELD_DIFFUSIVITY_ANCHOR + HELD_DIFFUSIVITY_INSERT)


TRIDI_DEF_START = "__device__ void sm_tridi1(int l, int n, ad_t* raw_cl, ad_t* raw_cm, ad_t* raw_cu, ad_t* raw_r1, ad_t* raw_au, ad_t* raw_a1, SMWorkspace& ws) {"
TRIDI_DEF_END = "__device__ void sm_mfpbltq(int im, int ix, int km,"
TRIDI_OPT_REPLACEMENT = """__device__ void sm_tridi1(int l, int n, ad_t* raw_cl, ad_t* raw_cm, ad_t* raw_cu, ad_t* raw_r1, ad_t* raw_au, ad_t* raw_a1, SMWorkspace& ws) {
    sm_tridi_analytic(n, 1, 0, raw_cl, raw_cm, raw_cu, raw_r1, nullptr, raw_au, raw_a1, nullptr);
}
__device__ void sm_tridi2(int l, int n, ad_t* raw_cl, ad_t* raw_cm, ad_t* raw_cu, ad_t* raw_r1, ad_t* raw_r2, ad_t* raw_au, ad_t* raw_a1, ad_t* raw_a2, SMWorkspace& ws) {
    sm_tridi_analytic(n, 1, 1, raw_cl, raw_cm, raw_cu, raw_r1, raw_r2, raw_au, raw_a1, raw_a2);
}
__device__ void sm_tridin(int l, int n, int nt, ad_t* raw_cl, ad_t* raw_cm, ad_t* raw_cu, ad_t* raw_r1, ad_t* raw_r2, ad_t* raw_au, ad_t* raw_a1, ad_t* raw_a2, SMWorkspace& ws) {
    sm_tridi_analytic(n, 1, nt, raw_cl, raw_cm, raw_cu, raw_r1, raw_r2, raw_au, raw_a1, raw_a2);
}
__device__ void sm_tridit(int l, int n, int nt, ad_t* raw_cl, ad_t* raw_cm, ad_t* raw_cu, ad_t* raw_rt, ad_t* raw_au, ad_t* raw_at, SMWorkspace& ws) {
    sm_tridi_analytic(n, nt, 0, raw_cl, raw_cm, raw_cu, raw_rt, nullptr, raw_au, raw_at, nullptr);
}
"""

TKE_SUBSTEP_BLOCK = """// satmedmfvdifq.F:1441
dtn = sm_div((ad_t)(dt2),(ad_t)(((ad_t)(ndt))));
// satmedmfvdifq.F:1442
for(n=1; n<=ndt; n+=1) {
// satmedmfvdifq.F:1443
for(k=1; k<=km1; k+=1) {
// satmedmfvdifq.F:1444
for(i=1; i<=im; i+=1) {
// satmedmfvdifq.F:1445
tem = sm_sqrt(tke(i,k));
// satmedmfvdifq.F:1446
ptem = sm_div((ad_t)(ce0),(ad_t)(ele(i,k)));
// satmedmfvdifq.F:1447
diss(i,k) = sm_mul((ad_t)(sm_mul((ad_t)(ptem),(ad_t)(tke(i,k)))),(ad_t)(tem));
// satmedmfvdifq.F:1448
tem1 = sm_add((ad_t)(prod(i,k)),(ad_t)(sm_div((ad_t)(tke(i,k)),(ad_t)(dtn))));
// satmedmfvdifq.F:1449
diss(i,k) = sm_max<ad_t>(sm_min<ad_t>(diss(i,k),tem1),0x0.0p+0);
// satmedmfvdifq.F:1450
tke(i,k) = sm_add((ad_t)(tke(i,k)),(ad_t)(sm_mul((ad_t)(dtn),(ad_t)(sm_sub((ad_t)(prod(i,k)),(ad_t)(diss(i,k)))))));
// satmedmfvdifq.F:1452
tke(i,k) = sm_max<ad_t>(tke(i,k),tkmnz(i,k));
// satmedmfvdifq.F:1453
}
// satmedmfvdifq.F:1454
}
// satmedmfvdifq.F:1455
}
"""
TKE_SUBSTEP_OPT = """// satmedmfvdifq.F:1441 (exact register-mode forward sensitivity for TKE substepping)
dtn = sm_div((ad_t)(dt2),(ad_t)(((ad_t)(ndt))));
sm_tke_substep_exact(im, km1, ndt, dt2, ce0, tke, prod, ele, tkmnz, diss);
"""


def _exact_opt_ad(text: str) -> str:
    if text.count(TRIDI_DEF_START) != 1:
        raise RuntimeError("exact_opt_ad: sm_tridi1 definition anchor not found exactly once")
    i0 = text.index(TRIDI_DEF_START)
    # Find the sm_mfpbltq definition (not forward declaration) after sm_tridi1
    i1 = text.index(TRIDI_DEF_END, i0)
    text = text[:i0] + TRIDI_OPT_REPLACEMENT + text[i1:]
    if text.count(TKE_SUBSTEP_BLOCK) != 1:
        raise RuntimeError("exact_opt_ad: TKE substepping block anchor not found exactly once")
    text = text.replace(TKE_SUBSTEP_BLOCK, TKE_SUBSTEP_OPT, 1)
    return text


HELD_MASSFLUX_ANCHOR = "// satmedmfvdifq.F:1045\n}\n"
HELD_MASSFLUX_INSERT = (
    "// HELD (named approximation gfs_v17_tempo_held_massflux): hold EDMF mass-flux & entrainment coefficients\n"
    "for (int sm_k = 1; sm_k <= km; ++sm_k) for (int sm_i = 1; sm_i <= im; ++sm_i) {\n"
    "    xmf(sm_i,sm_k) = ad_t(xmf(sm_i,sm_k).v); xmfd(sm_i,sm_k) = ad_t(xmfd(sm_i,sm_k).v);\n"
    "    buou(sm_i,sm_k) = ad_t(buou(sm_i,sm_k).v); buod(sm_i,sm_k) = ad_t(buod(sm_i,sm_k).v);\n"
    "    xlamue(sm_i,sm_k) = ad_t(xlamue(sm_i,sm_k).v); xlamde(sm_i,sm_k) = ad_t(xlamde(sm_i,sm_k).v);\n"
    "}\n"
)
HELD_PHKP_ANCHORS = ("// satmedmfvdifq.F:1544\n", "// satmedmfvdifq.F:1551\n")
HELD_PHKP_INSERT = "phkp = ad_t(phkp.v); // HELD (gfs_v17_tempo_held_massflux): TVD limiter weight\n"


def _held_massflux(text: str) -> str:
    text = _held_diffusivity(text)
    if text.count(HELD_MASSFLUX_ANCHOR) != 1:
        raise RuntimeError("held_massflux: the column no longer ends mass-flux scaling on one known line")
    text = text.replace(HELD_MASSFLUX_ANCHOR, HELD_MASSFLUX_ANCHOR + HELD_MASSFLUX_INSERT, 1)
    for anc in HELD_PHKP_ANCHORS:
        if text.count(anc) != 1:
            raise RuntimeError(f"held_massflux: TVD limiter anchor {anc!r} not found exactly once")
        text = text.replace(anc, HELD_PHKP_INSERT + anc, 1)
    return text


def _held_diffusivity_opt_ad(text: str) -> str:
    return _exact_opt_ad(_held_diffusivity(text))


def _held_massflux_opt_ad(text: str) -> str:
    return _exact_opt_ad(_held_massflux(text))


_FLOAT_LIT = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:"
    r"0[xX][0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?[pP][+-]?\d+"
    r"|\d+\.\d*(?:[eE][+-]?\d+)?"
    r"|\.\d+(?:[eE][+-]?\d+)?"
    r"|\d+[eE][+-]?\d+"
    r")"
    r"(?![A-Za-z0-9_fFlL])"
)
_SCALAR_VIEW_RE = re.compile(
    r"SMView<(\w+)>\s+(\w+)\(ws\.alloc<\1>\(\(im\)\*\(1\)\*\(1\)\),\s*im,\s*1,\s*1,\s*1,\s*1,\s*1\);"
)


def _df32_lit_str(s: str) -> str:
    import struct
    v = float.fromhex(s) if s.lower().startswith("0x") else float(s)
    hi = struct.unpack("f", struct.pack("f", v))[0]
    lo = struct.unpack("f", struct.pack("f", v - hi))[0]
    if lo == 0.0:
        return f"df32({hi!r}f)"
    return f"df32({hi!r}f,{lo!r}f)"


def _narrow_literals_f32(text: str) -> str:
    out = _FLOAT_LIT.sub(lambda m: _df32_lit_str(m.group(0)), text)
    return out.replace("one = df32(1.0f);", "one = 1;")


def _promote_im1_scalars(text: str) -> str:
    candidates = _SCALAR_VIEW_RE.findall(text)
    body_without_decl = _SCALAR_VIEW_RE.sub("", text)
    promotable = set()
    for _ty, nm in candidates:
        if not re.findall(rf"\b{re.escape(nm)}\b(?!\s*\()", body_without_decl):
            promotable.add(nm)
    if not promotable:
        return text
    def _sub(m):
        ty, nm = m.group(1), m.group(2)
        return f"SMScalar<{ty}> {nm};" if nm in promotable else m.group(0)
    return _SCALAR_VIEW_RE.sub(_sub, text)


def _f32_tl(text: str) -> str:
    return _promote_im1_scalars(_narrow_literals_f32(text))


def _f32_exact_opt_ad(text: str) -> str:
    # Apply exact_opt_ad BEFORE literal narrowing so anchors match verbatim, then narrow literals and promote scalars
    return _promote_im1_scalars(_narrow_literals_f32(_exact_opt_ad(text)))


COLUMN_TRANSFORMS = {
    "held_diffusivity": _held_diffusivity,
    "held_massflux": _held_massflux,
    "exact_opt_ad": _exact_opt_ad,
    "held_diffusivity_opt_ad": _held_diffusivity_opt_ad,
    "held_massflux_opt_ad": _held_massflux_opt_ad,
    "f32_tl": _f32_tl,
    "f32_exact_opt_ad": _f32_exact_opt_ad,
}

#: The units of the default (hr4, tempo_edmf) twin; engine_mismatch() with no unit checks these only, so a change to the
#: GFS v17 column turns the GFS v17 twin red without refusing the tempo_edmf one.
DEFAULT_UNITS = ("satmedmf_exner", "satmedmf_column_tl", "satmedmf_column_ad")


def forward_unit_text(unit: str) -> str:
    """The forward unit's text exactly as the engine compiles it (woof.core.kernels._unit_text): for
    satmedmf_gfsv17_tempo, satmedmf.cu with SM_GFS_V17 defined and ntke = ntrac - 1.  Its sha256 is the twin's
    forward-source pin.  THE BREAKAGE THIS PREVENTS: an edit of the GFS v17 options, the ntke edit or the call itself
    leaves the column header's bytes alone but changes the forward the twin differentiates."""
    from woof.core.kernels import _unit_text
    return _unit_text(unit)


def engine_kernel_dir() -> Path:
    import woof.core.kernels as k
    return Path(k.__file__).resolve().parent


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _transform_column(raw: str) -> str:
    return re.sub(r"\bdouble\b", "ad_t", raw)


def build(kdir: Path | None = None) -> tuple[dict[str, str], dict]:
    """(file name -> text, manifest) for the installed engine's sources."""
    kdir = Path(kdir or engine_kernel_dir())
    sources = {name: (kdir / name).read_text(encoding="utf-8")
               for name in (*ENGINE_HEADERS, COLUMN_SOURCE, GFSV17_COLUMN_SOURCE, FORWARD_UNIT)}
    templates = {p.name: p.read_text(encoding="utf-8") for p in sorted(TEMPLATES.glob("*.cuh"))}
    headers = "\n".join(sources[name] for name in ENGINE_HEADERS)
    files, units = {}, {}
    for unit, spec in UNITS.items():
        body = []
        is_f32 = (spec.get("precision") == "f32")
        unit_headers = ("gfs_physcons.cuh",) if is_f32 else ENGINE_HEADERS
        used = list(unit_headers)
        for part in spec["templates"]:
            if part == "@column_s2s":
                from .source_reverse import generate_s2s_column_ad
                column = spec.get("column_source", GFSV17_COLUMN_SOURCE)
                body.append(generate_s2s_column_ad(sources[column]))
                used.append(column)
            elif part == "@column":
                column = spec.get("column_source", COLUMN_SOURCE)
                text = _transform_column(sources[column])
                if spec.get("column_transform"):
                    text = COLUMN_TRANSFORMS[spec["column_transform"]](text)
                body.append(text)
                used.append(column)
            else:
                text = templates[part]
                if spec.get("entry_rename") and part.endswith("_entry.cuh"):
                    a, b = spec["entry_rename"]
                    if text.count(a) != 1:
                        raise RuntimeError(f"{part}: the kernel entry {a!r} is not there exactly once")
                    text = text.replace(a, b)
                body.append(text)
        banner = ["// GENERATED by hexcore.ad.livetape.generate; do not edit.", "//"]
        banner += ["// " + line for line in NOTICE.splitlines()]
        banner += ["//", "// made from (gpuwm/core/kernels, sha256):"]
        banner += [f"//   {name} {_sha(sources[name])}" for name in used]
        banner += [f"//   templates/{part} {_sha(templates[part])}" for part in spec["templates"] if part not in ("@column", "@column_s2s")]
        hdr_text = "\n".join(sources[name] for name in unit_headers)
        inc_line = "" if is_f32 else '#include "ad_dual_rev.cuh"\n'
        text = "\n".join(banner) + "\n" + inc_line + hdr_text + "\n" + "\n".join(body)
        files[f"{unit}.cu"] = text
        units[unit] = {"file": f"kernels/{unit}.cu", "sha256": _sha(text), "kernels": list(spec["kernels"]),
                       "engine_sources": used,
                       "templates": [p for p in spec["templates"] if p != "@column"]}
        if spec.get("column_transform"):
            units[unit]["column_transform"] = spec["column_transform"]
        if spec.get("forward_unit"):
            units[unit]["forward_unit"] = spec["forward_unit"]
            units[unit]["forward_unit_text_sha256"] = _sha(forward_unit_text(spec["forward_unit"]))
    try:
        from woof import __version__ as engine_version
        engine_version = str(engine_version).split("+")[0]   # the public release the sources belong to
    except Exception:  # pragma: no cover - a source tree without metadata
        engine_version = "unknown"
    manifest = {
        "schema": "gpuwm-hex.livetape-kernels/v1",
        "generator": "hexcore.ad.livetape.generate",
        "engine_version_at_generation": engine_version,
        "engine_sources_sha256": {name: _sha(sources[name])
                                  for name in (*ENGINE_HEADERS, COLUMN_SOURCE, GFSV17_COLUMN_SOURCE, FORWARD_UNIT)},
        "templates_sha256": {name: _sha(text) for name, text in templates.items()},
        "notice": NOTICE,
        "units": units,
    }
    return files, manifest


def render_manifest(manifest: dict) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True) + "\n"


def write(kdir: Path | None = None) -> dict:
    files, manifest = build(kdir)
    # A forward unit FORWARD_UNIT_ALSO pairs with keeps the committed digest (as check() reads it): regenerating on
    # such an engine must not move the pin the released kernels were made against.
    committed = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else None
    if committed is not None and manifest["engine_sources_sha256"][FORWARD_UNIT] in FORWARD_UNIT_ALSO:
        manifest["engine_sources_sha256"][FORWARD_UNIT] = committed["engine_sources_sha256"][FORWARD_UNIT]
    OUT.mkdir(exist_ok=True)
    for name, text in files.items():
        (OUT / name).write_text(text, encoding="utf-8", newline="\n")
    MANIFEST.write_text(render_manifest(manifest), encoding="utf-8", newline="\n")
    return manifest


def check(kdir: Path | None = None) -> list[str]:
    files, manifest = build(kdir)
    bad = []
    for name, text in files.items():
        path = OUT / name
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            bad.append(f"kernels/{name}")
    # The manifest names the engine version the committed kernels were generated on. A later engine whose column
    # sources are byte for byte the same generates the same kernels, so that one field is not a difference.
    def _pinned(doc):
        return {key: value for key, value in doc.items() if key != "engine_version_at_generation"}
    committed = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else None
    if committed is not None and manifest["engine_sources_sha256"][FORWARD_UNIT] in FORWARD_UNIT_ALSO:
        manifest["engine_sources_sha256"][FORWARD_UNIT] = committed["engine_sources_sha256"][FORWARD_UNIT]
    if committed is None or _pinned(committed) != _pinned(manifest):
        bad.append("MANIFEST.json")
    return bad


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--engine-kernels", type=Path, default=None,
                        help="woof/core/kernels of the engine to generate from (default: the installed woof)")
    args = parser.parse_args(argv)
    if args.check:
        bad = check(args.engine_kernels)
        if bad:
            print("livetape kernels differ from a fresh generation: " + ", ".join(bad), file=sys.stderr)
            return 1
        print("livetape kernels match a fresh generation")
        return 0
    manifest = write(args.engine_kernels)
    print(f"wrote {len(manifest['units'])} units from woof {manifest['engine_version_at_generation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
