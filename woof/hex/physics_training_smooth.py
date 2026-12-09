"""Trajectory decisions for the opt-in single-rank strict HRRRv5 training forward."""
from __future__ import annotations

import hashlib
import json
import os
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
import tempfile

import numpy as np

from .training_radiation_index import RadiationCall


SITES = {
    "sw": "RRTMG shortwave McICA g-point cloudy occupancy",
    "lw": "RRTMG longwave McICA g-point cloudy occupancy",
    "mynn": "MYNN condensation F3994: qc > 1.e-5 and zagl > pblh2",
    "tempo": "TEMPO first thermo_vars ice supersaturation at each microphysics substep",
}
_active = ContextVar("hex_training_decisions", default=None)
_module_receipts = {}


def current():
    return _active.get()


def start(mode, directory, *, hold_new_cloud_radius=False, hold_extinction_radius=False, hold_trace_snow_donor=False):
    if current() is not None:
        raise RuntimeError("a training decision trajectory is already open")
    session = Decisions(mode, directory, hold_new_cloud_radius=hold_new_cloud_radius, hold_extinction_radius=hold_extinction_radius,
                        hold_trace_snow_donor=hold_trace_snow_donor)
    session._token = _active.set(session)
    return session


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write((json.dumps(data, sort_keys=True, indent=2) + "\n").encode())
    os.replace(tmp.name, path)


class Decisions:
    def __init__(self, mode, directory, *, hold_new_cloud_radius=False, hold_extinction_radius=False, hold_trace_snow_donor=False):
        if mode not in ("record", "replay"):
            raise ValueError("training decisions require record or replay")
        self.mode = mode
        self.directory = Path(directory)
        self.manifest = self.directory / "physics-decisions.json"
        self.counts = dict.fromkeys(SITES, 0)
        if hold_extinction_radius and not hold_new_cloud_radius:
            raise ValueError("the extinction-radius training mode includes the cloud-onset treatment")
        self.hold_extinction_radius = hold_extinction_radius
        self.hold_trace_snow_donor = hold_trace_snow_donor
        self.hold_new_cloud_radius = hold_new_cloud_radius
        self.onsets = []
        self.expected_onsets = []
        self.epochs = dict(sw=0, lw=0)
        self.indexed = False
        self.events = []
        self.images = {}
        self.expected = []
        if mode == "record":
            self.directory.mkdir(parents=True, exist_ok=True)
            if any(self.directory.iterdir()):
                raise FileExistsError(f"training decision directory contains files: {self.directory}")
        else:
            doc = json.loads(self.manifest.read_text())
            if doc.get("schema") != "hex.training-decisions/v1" or doc["sites"] != SITES:
                raise ValueError("unknown training decision manifest")
            if bool(doc.get("hold_new_cloud_radius", False)) != hold_new_cloud_radius:
                raise ValueError("captured and requested training cloud-radius modes differ")
            if bool(doc.get("hold_extinction_radius", False)) != hold_extinction_radius:
                raise ValueError("captured and requested extinction-radius modes differ")
            if bool(doc.get("hold_trace_snow_donor", False)) != hold_trace_snow_donor:
                raise ValueError("captured and requested trace-snow donor modes differ")
            self.expected_onsets = doc.get("new_cloud_radius", [])
            self.expected = doc["events"]
            self.indexed = doc.get("radiation_index") == "physical-columns/v1"

    def close(self):
        if current() is self:
            _active.reset(self._token)

    def radiation_call(self, site, model_levels):
        epoch = self.epochs[site]
        self.epochs[site] += 1
        if self.mode == "record":
            self.indexed = True
        return RadiationCall(self, site, epoch, model_levels)

    def begin(self, site, shape, columns=None):
        index = self.counts[site]
        meta = dict(site=site, call=index, shape=list(map(int, shape)))
        if columns is not None:
            meta["column_order"] = _sha(np.asarray(columns, dtype="<i8").tobytes())
        expected = None
        if self.mode == "replay":
            if self.indexed:
                # Indexed radiation may use a different number/order of solver batches.
                expected = next((e for e in self.expected if e["site"] == site and e["call"] == index), None)
            else:
                pos = len(self.events)
                expected = self.expected[pos] if pos < len(self.expected) else None
            if expected is None or any(expected[k] != v for k, v in meta.items()):
                raise ValueError(f"training decision call or column layout differs at {site} {index}")
        self.counts[site] += 1
        return meta, expected

    def write(self, meta, packed):
        raw = np.ascontiguousarray(packed, dtype=np.uint8).tobytes()
        filename = f"{meta['site']}-{meta['call']:04}.bits"
        (self.directory / filename).write_bytes(raw)
        self.events.append(dict(**meta, filename=filename, sha256=_sha(raw)))

    def read(self, meta, expected):
        filename = f"{meta['site']}-{meta['call']:04}.bits"
        if expected["filename"] != filename:
            raise ValueError(f"training decision filename differs at {meta}")
        raw = (self.directory / filename).read_bytes()
        if _sha(raw) != expected["sha256"]:
            raise ValueError(f"training decision hash differs at {meta}")
        return np.frombuffer(raw, dtype=np.uint8)

    def physics_input(self, xp, site, shape, module=None):
        """Return a device array. 0 means unvisited, 1 false, 2 true; bit 2 marks a disagreement."""
        if module is not None:
            binding = _module_receipts[id(module)]
            if self.images.setdefault(site, binding) != binding:
                raise ValueError(f"the active {site} kernel image changed within the training trajectory")
        meta, expected = self.begin(site, shape)
        if expected is None:
            data = xp.zeros(shape, dtype=xp.uint8)
        else:
            n = int(np.prod(shape))
            packed = self.read(meta, expected)
            bits = np.unpackbits(packed, count=2*n).reshape(2,n)
            data = xp.asarray((bits[0] + bits[1]).reshape(shape))
        return (meta, expected, data)

    def physics_output(self, token):
        meta, expected, data = token
        words = data.get() if hasattr(data, "get") else np.asarray(data)
        if expected is None:
            bits = np.concatenate(((words != 0).ravel(), (words == 2).ravel()))
            self.write(dict(**meta, visited=int(np.count_nonzero(words)), true=int(np.count_nonzero(words == 2))),
                       np.packbits(bits))
        else:
            self.events.append(dict(**meta, sha256=expected["sha256"],
                                    flips=int(np.count_nonzero(words & 4)),
                                    newly_visited=int(np.count_nonzero((words & 11) == 8)),
                                    no_longer_visited=int(np.count_nonzero((words & 8 == 0) & (words & 3 != 0)))))

    def radiation(self, xp, site, outputs, paths, columns, *, group=None, fraction=None):
        """Read the original g-point occupancy and apply it to current in-cloud water paths."""
        actual = outputs[0]
        host_columns = columns.get() if hasattr(columns, "get") else columns
        if self.mode == "replay" and self.indexed:
            if group is None or fraction is None:
                raise ValueError(f"missing {site} physical radiation index")
            index = self.counts[site]
            self.counts[site] += 1
            meta = dict(site=site, call=index, epoch=group.epoch, shape=list(map(int,actual.shape)))
            cloudy, new_levels = group.replay(xp, host_columns, actual.shape, fraction, paths)
            packed = xp.packbits(cloudy.ravel())
            raw = packed.get() if hasattr(packed, "get") else packed
            expected = dict(sha256=_sha(raw.tobytes()))
            meta["new_clear_top_layers"] = new_levels
        else:
            meta, expected = self.begin(site, actual.shape, host_columns)
        if self.mode == "record":
            if group is not None:
                group.capture(meta, host_columns)
            packed = xp.packbits((actual != 0).ravel())
            self.write(dict(**meta, true=int(xp.count_nonzero(actual))),
                       packed.get() if hasattr(packed, "get") else packed)
            return
        if not self.indexed:
            packed = xp.asarray(self.read(meta, expected))
            cloudy = xp.unpackbits(packed)[:actual.size].reshape(actual.shape).astype(bool)
        count = int(xp.count_nonzero((actual != 0) != cloudy))
        actual[...] = cloudy
        for target, path in zip(outputs[1:], paths, strict=True):
            target[...] = xp.where(cloudy, path[..., None], xp.float32(0))
        self.events.append(dict(**meta, sha256=expected["sha256"], flips=count))

    def finish(self, receipt=None):
        counts = dict(self.counts)
        if self.mode == "replay" and self.indexed:
            for site in SITES:
                rows = [e for e in self.expected if e["site"] == site]
                if site in self.epochs:
                    if self.epochs[site] != len({row["epoch"] for row in rows}):
                        raise ValueError(f"missing {site} radiation epoch")
                    counts[site] = len(rows)  # partition-independent comparisons to the capture
                elif self.counts[site] != len(rows):
                    raise ValueError(f"unexpected number of {site} training calls")
        if self.mode == "replay" and not self.indexed and len(self.events) != len(self.expected):
            raise ValueError(f"consumed {len(self.events)} of {len(self.expected)} training decisions")
        if not all(self.counts[s] for s in ("mynn", "tempo")):
            raise ValueError(f"training requires the MYNN c6d08709 and TEMPO v3.0.3 warp route: {self.counts}")
        if self.mode == "replay" and len(self.onsets) != len(self.expected_onsets):
            raise ValueError("one or more expected training cloud-radius calls were not consumed")
        if self.mode == "record":
            _json(self.manifest, dict(schema="hex.training-decisions/v1", sites=SITES, events=self.events,
                                      hold_new_cloud_radius=self.hold_new_cloud_radius, new_cloud_radius=self.onsets,
                                      **({"hold_trace_snow_donor": True} if self.hold_trace_snow_donor else {}),
                                      **({"hold_extinction_radius": True} if self.hold_extinction_radius else {}),
                                      radiation_index="physical-columns/v1" if self.indexed else None))
        info = dict(mode=self.mode, calls=counts, actual_calls=self.counts, radiation_epochs=self.epochs,
                    events=self.events, images=self.images, new_cloud_radius=self.onsets,
                    manifest_sha256=_sha(self.manifest.read_bytes()))
        if receipt is not None:
            _json(receipt, info)
        return info


_DECISION = """
__device__ __forceinline__ bool training_decide(unsigned char& word, int replay, bool live) {
    if (!replay) { word = 1 + (int)live; return live; }
    unsigned char base = word & 3;
    bool selected = base == 2;
    word = base | 8 | ((live != selected) ? 4 : 0);
    return selected;
}
"""


def mynn_source(source):
    """Extend the generated training-only kernel with an explicit per-column operand."""
    head = "unsigned long long workspace_stride,int* error_flags,int ids,"
    call = "workspace_stride,error_flags,ids,"
    selected = "(((((qc(k)) > (1.e-5f))) && (((zagl) > (pblh2)))))"
    if source.count(head) != 4 or source.count(call) != 3 or source.count("if " + selected) != 1:
        raise ValueError("unexpected MYNN training predicate or argument layout")
    source = source.replace(head, "unsigned long long workspace_stride,int* error_flags,unsigned char* decisions,int replay,int ids,")
    source = source.replace(call, "workspace_stride,error_flags,decisions,replay,ids,")
    source = source.replace("MynnArena& arena;\nint active_i", "MynnArena& arena;\nunsigned char* decision; int replay;\nint active_i")
    source = source.replace("MynnColumn<MYNN_LANES> column{arena};",
                            "MynnColumn<MYNN_LANES> column{arena,decisions + (long long)index*(kte-kts+1),replay};")
    return _DECISION + source.replace("if " + selected,
        "if (training_decide(decision[k-kts], replay, (qc(k) > 1.e-5f && zagl > pblh2)))")


def tempo_source(source):
    """Use each substep's first thermodynamic test, the one whose reduction controls early exit."""
    anchor = "  TEMPO_THERMO();\n\n  do_micro ="
    if source.count(anchor) != 1 or source.count("unsigned* cost,int radii) {") != 1:
        raise ValueError("unexpected TEMPO training predicate or argument layout")
    source = source.replace("  int ml_for_nc_flag;\n", "  int ml_for_nc_flag;\n  unsigned char* decisions; int replay;\n")
    source = source.replace("unsigned* cost,int radii) {","unsigned* cost,int radii,unsigned char* decisions,int replay) {")
    ctx = "            tempo_main_column(P,ctx,nz,W,"
    if source.count(ctx) != 1:
        raise ValueError("missing TEMPO substep")
    source = source.replace(ctx, "            ctx.decisions = decisions + ((long long)sub*columns+c)*nz; ctx.replay = replay;\n" + ctx)
    frozen = """  TEMPO_THERMO();
  bool training_ice = false;
  TEMPO_LEVELS(k, nz) {
    bool vote = training_decide(C.decisions[k-1], C.replay, W.ssati[k] > 0.f);
    training_ice |= vote;
  }
  supersaturated = __any_sync(TEMPO_FULL, training_ice);

  do_micro ="""
    return _DECISION + source.replace(anchor, frozen)


def compile_options(options):
    """One ptxas worker bounds MYNN's peak memory on a shared forecast host."""
    from woof.hex.cuda_backend.aot import effective_options
    return tuple(o.replace("--ptxas-options=--split-compile=0", "--ptxas-options=--split-compile=1")
                 for o in effective_options(options))


@lru_cache(maxsize=1)
def _compiler_hash():
    from cupy_backends.cuda.libs import nvrtc
    from woof.certify.compile_platform import nvrtc_library
    nvrtc.getVersion()  # Resolve the loaded library before identifying its actual bytes.
    library = nvrtc_library()
    if library["status"] != "resolved":
        raise ValueError("cannot identify NVRTC to select a training kernel image")
    return library["sha256"]


def _binding(source, options, arch, filename):
    return dict(source_sha256=_sha(source.encode()), options=list(compile_options(options)),
                arch=str(arch).removeprefix("sm_"), filename=filename, nvrtc_sha256=_compiler_hash())


def load_module(module, source, options, arch, filename):
    """Record the actual bytes loaded, including modules reused by later forecast sessions."""
    binary = image(source, options, arch, filename)
    module.load(binary)
    _module_receipts[id(module)] = dict(**_binding(source, options, arch, filename), cubin_sha256=_sha(binary))


def image(source, options, arch, filename, *, cache=None):
    """Compile or load the same explicit-target NVRTC image on CPU and inside a forecast."""
    from woof.hex.cuda_backend.aot import raw_nvrtc
    from woof.hex.mpasphys.resources_build import default_cache
    arch = str(arch).removeprefix("sm_")
    binding = _binding(source, options, arch, filename)
    key = _sha(json.dumps(binding, sort_keys=True).encode())
    directory = Path(cache or os.environ.get("WOOF_HEX_TRAINING_KERNEL_CACHE") or default_cache() / "training-smooth")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (key + ".cubin")
    metadata = path.with_suffix(".json")
    if metadata.is_file() and path.is_file():
        saved = json.loads(metadata.read_text())
        binary = path.read_bytes()
        if saved.get("binding") == binding and saved.get("sha256") == _sha(binary):
            return binary
        raise ValueError(f"training compiler cache image does not match its receipt: {path}")
    binary = raw_nvrtc(source, binding["options"], arch, filename)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
        tmp.write(binary)
    os.replace(tmp.name, path)
    _json(metadata, dict(binding=binding, sha256=_sha(binary)))
    return binary
