"""Address sampled cloud occupancy by radiation call, physical column, layer and g-point."""
import hashlib
import numpy as np


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class RadiationCall:
    def __init__(self, session, site, epoch, model_levels):
        self.site = site
        self.epoch = epoch
        self.model_levels = model_levels
        self.session = session
        self.seen = set()
        self.base = {}
        if session.mode == "replay" and session.indexed:
            rows = [e for e in session.expected if e["site"] == site and e["epoch"] == epoch]
            if not rows:
                raise ValueError(f"unrecorded {site} radiation epoch {epoch}")
            for row in rows:
                if row["model_levels"] != model_levels:
                    raise ValueError(f"{site} training model layers differ")
                col_file = self.column_path(row["call"])
                raw = col_file.read_bytes()
                if digest(raw) != row["columns_sha256"]:
                    raise ValueError(f"incorrect {site} training radiation column index")
                columns = np.frombuffer(raw, dtype="<i4")
                shape = row["shape"]
                if len(columns) != shape[0] or shape[1] < model_levels:
                    raise ValueError(f"invalid {site} training radiation grid")
                packed = session.read(row, row)
                mask = np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape)
                for c, part in zip(columns, mask, strict=True):
                    if int(c) in self.base:
                        raise ValueError(f"duplicate {site} training column in base")
                    self.base[int(c)] = part

    def column_path(self, call):
        return self.session.directory / f"{self.site}-{call:04}.columns.i32"

    def capture(self, meta, ids):
        raw = np.asarray(ids, dtype="<i4").tobytes()
        self.column_path(meta["call"]).write_bytes(raw)
        meta.update(epoch=self.epoch, model_levels=self.model_levels, columns_sha256=digest(raw))
        ids = set(map(int, ids))
        if self.seen.intersection(ids) or len(ids) != meta["shape"][0]:
            raise ValueError(f"duplicate {self.site} training column in radiation call")
        self.seen.update(ids)

    def replay(self, xp, ids, shape, fraction, paths):
        n, levels, gpoints = shape
        if levels < self.model_levels or len(ids) != n:
            raise ValueError(f"invalid {self.site} training radiation grid")
        restore = np.zeros(shape, dtype=np.uint8)
        new_at = []
        for i, col in enumerate(ids):
            c = int(col)
            if c not in self.base or c in self.seen:
                raise ValueError(f"missing or duplicate {self.site} radiation column {c}")
            self.seen.add(c)
            source = self.base[c]
            if source.shape[1] != gpoints:
                raise ValueError(f"{self.site} spectral grid differs")
            count = min(levels, len(source))
            restore[i, :count] = source[:count]
            if levels > count:
                new_at.extend((i, k) for k in range(count, levels))
        # MPAS SW has one clear layer above the model; LW adds NINT(ptop/400Pa)
        # clear layers. The forward sets their fraction and all three paths to zero.
        # A signed run can add one of those layers or omit one present at the base.
        if new_at:
            i, k = (xp.asarray(a) for a in zip(*new_at))
            if any(bool(xp.any(a[i, k] != 0)) for a in (fraction, *paths)):
                raise ValueError(f"non-clear new {self.site} training top layer")
        return xp.asarray(restore, dtype=bool), len(new_at)

    def finish(self):
        if self.session.mode == "replay" and self.session.indexed and self.seen != self.base.keys():
            raise ValueError(f"missing {self.site} physical columns at training radiation epoch {self.epoch}")
