"""Record the network-free fixture of the SoilGrids file-server route.

Run with a woof environment that has the Rust static-fields bridge built (usage: record_fixture.py OUT_DIR CACHE_DIR): finds a footprint whose snapped IGH window is
the 8 km window at the corner of four published tiles (inside a window the WCS
answered on 2026-11-11), runs the file-server route for clay 0-5 cm with a
recording opener against the live file server, and writes:

  out/soilgrids_files/clay_0-5cm_Q0.5.vrt       the VRT header + its sources near the window (cut, not edited)
  out/soilgrids_files/ranges.json               every range the route asked for, per tile file
  out/soilgrids_files/ranges.bin.gz             their bytes, in that order
  out/soilgrids_files/footprint.json            the footprint and its snapped window
"""
import gzip
import io
import json
import re
import sys
import urllib.parse
from pathlib import Path

import numpy as np
from pyproj import Transformer

from woof.static import highres_fetch as hf

out = Path(sys.argv[1]) / "soilgrids_files"
out.mkdir(parents=True, exist_ok=True)
cache = Path(sys.argv[2])
TARGET = (-12954000.0, -12946000.0, 5222000.0, 5230000.0)

inv = Transformer.from_crs(hf.SOILGRIDS_CRS, "EPSG:4326", always_xy=True)
lon_c, lat_c = inv.transform(-12950000.0, 5226000.0)
found = None
for dlat in np.arange(0.005, 0.03, 0.0005):
    for dlon in np.arange(0.005, 0.05, 0.0005):
        bbox = hf.FootprintBBox(lat_c - dlat, lat_c + dlat, lon_c - dlon, lon_c + dlon)
        if hf._soilgrids_window_m(bbox) == TARGET:
            found = bbox
            break
    if found:
        break
assert found is not None, "no footprint snaps to the target window"
print("footprint", found)
(out / "footprint.json").write_text(json.dumps(
    {"bbox": found.as_dict(), "window_m": list(TARGET)}, indent=2) + "\n")

recorded = []  # (url, offset, length, status, body, content_range)


def opener(url, offset, length=None):
    response = hf._default_urlopen(url, offset, length)
    body = response.read()
    status = int(response.status)
    content_range = response.headers.get("Content-Range")
    recorded.append((url, offset, length, status, body, content_range))

    class Replay(io.BytesIO):
        pass

    replay = Replay(body)
    replay.status = status
    replay.headers = {"Content-Range": content_range,
                      "Content-Length": str(len(body))}
    return replay


source = hf.SOILGRIDS_SOURCES[0]
windows = hf.SoilgridsWindows()
path = cache / "soilgrids_v2" / "clay_0-5cm_Q0.5_fixture.tif"
item = hf._soilgrids_files_window(source, "clay", "0-5cm", TARGET, path, cache / "soilgrids_v2",
                                  urlopen=opener, windows=windows)
print("window", item.receipt(), windows.receipt())

vrt_text = None
ranges = []
blob = bytearray()
for url, offset, length, status, body, content_range in recorded:
    if url.endswith(".vrt"):
        vrt_text = body.decode("utf-8")
        continue
    name = urllib.parse.urlsplit(url).path.split("/")[-1]
    total = int(content_range.rsplit("/", 1)[1]) if content_range else len(body)
    ranges.append({"file": name, "offset": offset, "length": len(body), "total": total,
                   "asked": length, "status": status, "blob_offset": len(blob)})
    blob += body
assert vrt_text is not None
# Cut the VRT: its header through the band's opening elements, the sources whose
# DstRect lies within 2 tiles of the window (in file order), and the closing tags.
head, rest = vrt_text.split("<ComplexSource>", 1)
sources = re.findall(r"<ComplexSource>.*?</ComplexSource>", vrt_text, re.S)
gt = [float(v) for v in re.search(r"<GeoTransform>([^<]*)</GeoTransform>", vrt_text).group(1).split(",")]
c0 = (TARGET[0] - gt[0]) / gt[1]
r0 = (TARGET[3] - gt[3]) / gt[5]
keep = []
for block in sources:
    d = [float(v) for v in re.search(
        r'DstRect xOff="([0-9.]+)" yOff="([0-9.]+)" xSize="([0-9.]+)" ySize="([0-9.]+)"', block).groups()]
    if abs(d[0] - c0) < 900 and abs(d[1] - r0) < 900:
        keep.append(block)
tail = vrt_text[vrt_text.rindex("</ComplexSource>") + len("</ComplexSource>"):]
cut = head + "\n    ".join(keep) + tail
(out / "clay_0-5cm_Q0.5.vrt").write_text(cut)
(out / "ranges.json").write_text(json.dumps(ranges, indent=1) + "\n")
with gzip.open(out / "ranges.bin.gz", "wb", compresslevel=9) as stream:
    stream.write(bytes(blob))
print("kept sources", len(keep), "ranges", len(ranges), "bytes", len(blob))

import rasterio
with rasterio.open(item.path) as ds:
    values = ds.read(1)
np.save(out / "files_route_values.npy", values)
print("values", values.shape, values.min(), values.max())
