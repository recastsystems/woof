"""Atomic, local static-web delivery of rendered forecast hours.

Immutable generations keep a reader's manifest valid while another hour lands.
The manifest replacement is the visibility boundary; no server or upload is
started here. An explicitly supplied command receives the manifest on stdin.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import html
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import threading
import uuid

PRIORITY_PRODUCTS = (
    "composite_reflectivity", "2m_temperature",
    "10m_wind_speed_and_direction", "qpf_1h", "mslp_10m_winds",
)
SCHEMA = "gpuwm.publish.v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def instant(value) -> datetime:
    stamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp.astimezone(timezone.utc)


def add_arguments(parser):
    parser.add_argument("--publish-root", type=Path, default=None, metavar="DIR",
                        help="local static web root (default: run output/www)")
    parser.add_argument("--publish-cmd", default=None, metavar="COMMAND",
                        help="optional delivery command; manifest JSON on stdin, no shell (default: off)")


def _atomic_text(path: Path, text: str):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _manifest_lock(root):
    """Serialize independent forecast processes sharing one static root."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".publish.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.write(b"\0")
            handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


class LocalPublisher:
    def __init__(self, root: Path, *, cycle=None, command=None, hydro="auto"):
        self.hydro = hydro
        self.root = Path(root).absolute()
        self.cycle = None if cycle is None else instant(cycle)
        self.command = shlex.split(command) if command else None
        self._lock = threading.Lock()
        self._hours = {}

    def publish(self, source: Path, pictures, *, domain: int, valid_time,
                hour_closed_at, render_start, render_end, complete: bool,
                timing_source="frame_submitted") -> dict:
        """Link a finished batch, then atomically advertise its immutable paths.

        Call only after the renderer closes its PNGs. A failed/incomplete five
        product set may be browsed, but never gets an ``online_at`` claim.
        """
        valid = instant(valid_time)
        with self._lock, _manifest_lock(self.root):
            manifest_path = self.root / "manifest.json"
            if manifest_path.exists():
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                if existing.get("schema") != SCHEMA:
                    raise ValueError(f"unsupported publication manifest: {manifest_path}")
                self._hours = {(h["cycle"], h["domain"], h["forecast_hour"]): h
                               for h in existing["hours"]}
            if self.cycle is None:
                self.cycle = valid
            cycle = self.cycle.strftime("%Y%m%dT%H%M%SZ")
            lead = (valid - self.cycle).total_seconds() / 3600
            hour = f"f{int(lead):02d}" if lead.is_integer() else f"f{lead:.3f}"
            generation = self.root / cycle / hour / f"d{domain:02d}" / uuid.uuid4().hex
            staging = generation.with_name("." + generation.name)
            staging.mkdir(parents=True)
            products = []
            try:
                for picture in pictures:
                    relative = Path(picture).relative_to(source)
                    target = staging / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        # A priority pass's scratch may be reused by the full
                        # render. Its public bytes must not share that inode.
                        if complete:
                            os.link(picture, target)
                        else:
                            shutil.copyfile(picture, target)
                    except OSError as error:
                        if error.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP):
                            raise
                        shutil.copyfile(picture, target)
                    products.append({"name": relative.as_posix(),
                                     "url": (generation.relative_to(self.root) / relative).as_posix(),
                                     "size_bytes": target.stat().st_size})
                _atomic_text(staging / "index.html", "<!doctype html><meta charset=utf-8>" +
                             "<title>Forecast products</title>" + "".join(
                                 f'<p><a href="{html.escape(p["name"], quote=True)}">{html.escape(p["name"])}</a></p>'
                                 for p in products))
                os.replace(staging, generation)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
            present = [slug for slug in PRIORITY_PRODUCTS if any(
                slug in Path(p["name"]).parts for p in products)]
            key = (cycle, int(domain), lead)
            previous = self._hours.get(key, {})
            # f00 has no preceding hour, hence no 1 h precipitation claim.
            required = [slug for slug in PRIORITY_PRODUCTS if lead > 0 or slug != "qpf_1h"]
            ready = all(slug in present for slug in required)
            _atomic_text(self.root / "index.html", _INDEX)
            now = utc_now()
            online = previous.get("online_at")
            row = dict(cycle=cycle, domain=int(domain), forecast_hour=lead,
                       valid_time=valid.isoformat(), hour_closed_at=hour_closed_at,
                       timing_source=timing_source, hydro=self.hydro, render_start=render_start,
                       render_end=render_end, online_at=online,
                       priority_render_start=previous.get("priority_render_start") or (render_start if ready else None),
                       priority_render_end=previous.get("priority_render_end") or (render_end if ready else None),
                       online_lag_seconds=(None if online is None or hour_closed_at is None else
                           (instant(online) - instant(hour_closed_at)).total_seconds()),
                       all_products_online_at=None,
                       products_count=len(products), priority_products=list(PRIORITY_PRODUCTS),
                       priority_present=present, priority_required=required,
                       complete=complete, products=products,
                       index=(generation.relative_to(self.root) / "index.html").as_posix())
            self._hours[key] = row
            manifest = dict(schema=SCHEMA, updated_at=now,
                            online_at_definition="UTC observed immediately after the atomic manifest replacement naming the products; a second atomic replacement records that observation",
                            hours=[self._hours[k] for k in sorted(self._hours)])
            # The page's own list (maps.js) is written after the manifest, so
            # the page cannot reveal an hour ahead of its manifest.
            _atomic_text(self.root / "manifest.json", json.dumps(manifest, indent=2) + "\n")
            # Observe visibility AFTER replacement, never charge a timestamp
            # sampled before a potentially slow filesystem write as online.
            # The first manifest already names every readable product; this
            # second replacement records when that publication was observed.
            committed = utc_now()
            if ready and online is None:
                row["online_at"] = committed
            if complete:
                row["all_products_online_at"] = committed
            if row["online_at"] is not None and hour_closed_at is not None:
                row["online_lag_seconds"] = (instant(row["online_at"]) - instant(hour_closed_at)).total_seconds()
            manifest["updated_at"] = committed
            _atomic_text(self.root / "manifest.json", json.dumps(manifest, indent=2) + "\n")
            _atomic_text(self.root / "maps.js", _page_data(manifest["hours"]))
        if self.command:
            result = subprocess.run(self.command, input=json.dumps(row), encoding="utf-8",  # text-pipe-ok: a one-shot JSON value, no line protocol
                                    capture_output=True, timeout=120, check=False,
                                    env={**os.environ, "WOOF_PUBLISH_ROOT": str(self.root),
                                         "GPUWM_PUBLISH_MANIFEST": str(self.root / "manifest.json")})
            if result.returncode:
                raise RuntimeError(f"publish command exited {result.returncode}: {result.stderr[-2000:]}")
        return row


def _page_data(hours) -> str:
    """The picture list as a script, for the results page.

    A browser refuses to read a JSON file from disk, so the page that read
    ``manifest.json`` said "Loading forecast hours" for ever when a person
    double-clicked it.  It does run a script from disk, and one from a
    server, so the page has this one way to read the list.
    """

    rows = [{"run": row["cycle"], "domain": row["domain"], "hour": row["forecast_hour"],
             "valid": row["valid_time"],
             "maps": [[_product_key(p["name"]), p["url"]] for p in row["products"]]}
            for row in hours]
    return "forecastHours(" + json.dumps(rows, separators=(",", ":")) + ");\n"


def _product_key(name: str) -> str:
    """The map a picture shows: its folders without the domain and the valid day.

    ``d01-3km/2m_temperature/2026-10-21/arwen_wrf_20261021_00z_f003.png`` is
    ``2m_temperature``; a storm's own folder stays, ``storm1/2m_temperature``.
    """

    folders = Path(name).parts[:-1]
    kept = [part for part in folders[1:]
            if not (part.replace("-", "").isdigit() and len(part.replace("-", "")) == 8)]
    return "/".join(kept) or Path(name).stem


def results_page(*roots) -> Path | None:
    """The results page of the first of ``roots`` that holds one."""

    for root in roots:
        if root is not None and (Path(root) / "index.html").is_file():
            return Path(root) / "index.html"
    return None


_INDEX = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Forecast maps</title>
<style>
:root{color-scheme:light dark}
body{font:16px/1.4 system-ui,sans-serif;margin:0 auto;padding:12px;max-width:1200px}
h1{font-size:20px;margin:0 0 8px}
form{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin:0 0 8px}
label{display:flex;gap:6px;align-items:center}
select,button{font:inherit;padding:6px 10px;min-height:40px}
.time{flex:1 1 100%;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
input[type=range]{flex:1;min-width:0;height:40px}
output{flex:1 1 100%;font-variant-numeric:tabular-nums}
img{display:block;max-width:100%;height:auto;margin:0 auto}
[hidden]{display:none!important}
</style>
<h1>Forecast maps</h1>
<p id="none">No forecast hour has been drawn yet. This page shows each one as it is drawn.</p>
<form id="controls" hidden>
<label id="runs">Run <select id="run"></select></label>
<label id="domains">Domain <select id="domain"></select></label>
<label>Map <select id="map"></select></label>
<div class="time"><button type="button" id="back" aria-label="Earlier hour">&#9664;</button>
<input type="range" id="hour" min="0" max="0" step="1" aria-label="Forecast hour">
<button type="button" id="on" aria-label="Later hour">&#9654;</button>
<output id="when" for="hour"></output></div>
</form>
<a id="open" hidden><img id="picture" alt=""></a>
<p id="missing" hidden>This map was not drawn at this hour.</p>
<script>
let hours = [];
const at = id => document.getElementById(id);
const chosen = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
const unique = list => [...new Set(list)];
const words = name => name.split('/').map(part => part.replace(/_/g, ' ')).join(', ');
const clock = stamp => stamp.slice(0, 16).replace('T', ' ') + ' UTC';
function fill(select, values, text, wanted) {
  const value = values.includes(wanted) ? wanted : values[0];
  if ([...select.options].map(o => o.value).join('|') !== values.join('|'))
    select.replaceChildren(...values.map(v => new Option(text(v), v)));
  select.value = value;
  return value;
}
function show() {
  at('none').hidden = hours.length > 0; at('controls').hidden = hours.length === 0;
  if (!hours.length) return;
  const runs = unique(hours.map(h => h.run)).reverse();
  const run = fill(at('run'), runs, r => r.replace(/^(\\d{4})(\\d\\d)(\\d\\d)T(\\d\\d)(\\d\\d).*/, '$1-$2-$3 $4:$5 UTC'), chosen.run);
  at('runs').hidden = runs.length < 2;
  const inRun = hours.filter(h => h.run === run);
  const domains = unique(inRun.map(h => String(h.domain)));
  const domain = fill(at('domain'), domains, d => d, chosen.domain);
  at('domains').hidden = domains.length < 2;
  const rows = inRun.filter(h => String(h.domain) === domain).sort((a, b) => a.hour - b.hour);
  const maps = unique(rows.flatMap(h => h.maps.map(m => m[0]))).sort();
  const map = fill(at('map'), maps, words, maps.includes(chosen.map) ? chosen.map : 'composite_reflectivity');
  let place = rows.findIndex(h => String(h.hour) === chosen.hour);
  if (place < 0) place = rows.length - 1;
  at('hour').max = rows.length - 1; at('hour').value = place;
  at('back').disabled = place === 0; at('on').disabled = place === rows.length - 1;
  const row = rows[place], found = row.maps.find(m => m[0] === map);
  at('when').textContent = `hour ${+row.hour.toFixed(2)}, ${clock(row.valid)}`;
  at('open').hidden = !found; at('missing').hidden = !!found;
  if (found) {
    if (at('picture').getAttribute('src') !== found[1]) at('picture').src = found[1];
    at('picture').alt = `${words(map)}, ${at('when').textContent}`; at('open').href = found[1];
    for (const near of [rows[place + 1], rows[place - 1]]) {
      const next = near && near.maps.find(m => m[0] === map); if (next) new Image().src = next[1];
    }
  }
}
function choose(key, value) {
  chosen[key] = value;
  history.replaceState(null, '', '#' + new URLSearchParams(chosen));
  show();
}
const place = step => {
  const rows = hours.filter(h => h.run === at('run').value && String(h.domain) === at('domain').value)
    .sort((a, b) => a.hour - b.hour);
  const row = rows[+at('hour').value + step];
  if (row) choose('hour', String(row.hour));
};
for (const key of ['run', 'domain', 'map']) at(key).onchange = event => choose(key, event.target.value);
at('hour').oninput = () => place(0);
at('back').onclick = () => place(-1); at('on').onclick = () => place(1);
at('controls').onsubmit = event => event.preventDefault();
document.onkeydown = event => {
  if (event.target.matches('select,input')) return;
  if (event.key === 'ArrowLeft') place(-1); else if (event.key === 'ArrowRight') place(1);
};
function forecastHours(rows) { hours = rows; show(); }
function read() {
  const script = document.createElement('script');
  script.src = 'maps.js?' + Date.now();
  script.onload = script.onerror = () => script.remove();
  document.head.append(script);
}
read(); setInterval(read, 10000);
</script></html>'''
