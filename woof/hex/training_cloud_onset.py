"""A separate training experiment for the radiative radius of newly formed grid cloud."""
import math
from pathlib import Path
import numpy as np

from .physics_training_smooth import _sha


def kernel(source):
    start = '            const int re=last && radii;'
    end = '                    if(radii){profiles[1][x]=W.re_cloud[k];'
    signature = 'unsigned char* decisions,int replay) {'
    for marker in (start, end, signature):
        if source.count(marker) != 1:
            raise ValueError("unrecognized TEMPO radiative substep")
    source = source.replace(signature, 'unsigned char* decisions,int replay,unsigned char* onset) {')
    source = source.replace(start, start + """
            if(re && onset) {
                TEMPO_LEVELS(k,nz) onset[(long long)(k-1)*columns+c] = st.f[5][k] <= PS(r1);
                TEMPO_SYNC();
            }""")
    return source.replace(end, """                    if(radii && onset) onset[x] = onset[x] && st.f[5][k] > PS(r1);
""" + end)


def native_liquid_cutoff(tables, layout):
    offset = 0
    for name, shape in layout:
        if name == "r1":
            return tables.reshape(-1)[offset].astype("f4")
        offset += math.prod(shape)
    raise ValueError("TEMPO table packet has no r1 liquid cutoff")


def extinction_mask(resolved, pbl, r1):
    """Select a trace resolved residue over a PBL reservoir at least 100 times larger."""
    liquid, fraction = pbl
    return ((resolved > r1) & (resolved <= np.float32(1e-9)) &
            (liquid > np.float32(1e-9)) & (fraction > 0) &
            (resolved <= np.float32(.01) * liquid))


def apply(session, call, xp, onset, radius, *, extinction=None):
    """Keep the original output in capture; on replay replace only the base onset radii."""
    key = f"new-cloud-radius-{call:04d}"
    mask_path = session.directory / (key + ".mask.u8")
    values_path = session.directory / (key + ".f32")
    live = onset.astype(bool)
    if extinction is not None:
        live = live | extinction
    if session.mode == "record":
        mask = np.ascontiguousarray(live.get() if hasattr(live, "get") else live, dtype=np.uint8)
        selected = radius[live]
        values = np.asarray(selected.get() if hasattr(selected, "get") else selected, dtype="<f4").tobytes()
        raw = mask.tobytes()
        mask_path.write_bytes(raw)
        values_path.write_bytes(values)
        row = dict(call=call, shape=list(mask.shape), selected=int(np.count_nonzero(mask)),
                   mask=mask_path.name, mask_sha256=_sha(raw), values_sha256=_sha(values))
        if getattr(session, "hold_extinction_radius", False):
            row["onset_selected"] = int(xp.count_nonzero(onset))
            row["extinction_selected"] = int(xp.count_nonzero(extinction)) if extinction is not None else 0
    else:
        i = len(session.onsets)
        if i >= len(session.expected_onsets):
            raise ValueError("extra training cloud-radius call")
        expected = session.expected_onsets[i]
        raw, values = mask_path.read_bytes(), values_path.read_bytes()
        if (expected["call"] != call or expected["shape"] != list(radius.shape) or
                _sha(raw) != expected["mask_sha256"] or _sha(values) != expected["values_sha256"]):
            raise ValueError("training cloud-radius tape differs from captured call")
        host_mask = np.frombuffer(raw, dtype=np.uint8).reshape(radius.shape)
        if np.count_nonzero(host_mask) != expected["selected"] or len(values) != 4 * expected["selected"]:
            raise ValueError("training cloud-radius tape has a wrong number of values")
        mask = xp.asarray(host_mask).astype(bool)
        saved = xp.asarray(np.frombuffer(values, dtype="<f4"))
        row = dict(expected, changed_radii=int(xp.count_nonzero(radius[mask] != saved)),
                   different_live_onsets=int(xp.count_nonzero(live != mask)))
        radius[mask] = saved
    session.onsets.append(row)
