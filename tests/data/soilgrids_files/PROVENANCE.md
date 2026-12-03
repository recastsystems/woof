# SoilGrids file-server fixture

Data: SoilGrids 2.0, ISRIC - World Soil Information, CC BY 4.0
(https://files.isric.org/soilgrids/latest/data/, layer clay 0-5 cm, Q0.5).

- `clay_0-5cm_Q0.5.vrt`: the published layer VRT, cut to its header, the
  `ComplexSource` entries within two tiles of the window (in file order, not
  edited) and its closing tags.
- `ranges.json`, `ranges.bin.gz`: every byte range the file-server route asked
  the live file server for while building the window below (file, offset,
  length, the file's total length), and the bytes it was answered, in order.
- `footprint.json`: a footprint whose snapped window is the 8 km IGH window
  x -12,954,000..-12,946,000 m, y 5,222,000..5,230,000 m (32 x 32 native 250 m
  pixels at the corner of four published tiles), and that window.
- `wcs_clay_0-5cm_window.npy`: the same 32 x 32 pixels cut from a window ISRIC's
  WCS delivered on 2026-11-11 (x -13,017,000..-12,745,000, y
  5,177,000..5,387,000), Int16 g/kg x 10, its nodata written 0.

Recorded 2026-11-29 by `record_fixture.py` (here) against the live
file server. The tests serve only these ranges; any other request fails them.
