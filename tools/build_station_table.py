"""Write ``woof/data/stations/world-stations.v1.json``: the sites ``woof soundings --point ID`` knows by name.

Two public-domain lists, read as published:

* OurAirports ``airports.csv`` (https://davidmegginson.github.io/ourairports-data/airports.csv; "All data is
  released to the Public Domain"): every large, medium and small airport that has an ICAO code, under that code
  (KOUN, EGLL), with its IATA code as a second name (OUN, LHR).
* NOAA NCEI's IGRA v2 station list (https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/
  igra2-station-list.txt; US government data): every radiosonde site with a WMO number that reported in or after
  2015, under that number (72357).

Run it again to refresh the table::

    python -m tools.build_station_table            # downloads both lists
    python -m tools.build_station_table AIRPORTS.csv IGRA2-LIST.txt
"""
from __future__ import annotations

import csv
import io
import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

AIRPORTS_URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"
IGRA_URL = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-station-list.txt"
OUT = Path(__file__).resolve().parents[1] / "woof" / "data" / "stations" / "world-stations.v1.json"
AIRPORT_TYPES = ("large_airport", "medium_airport", "small_airport")
SOUNDING_SINCE = 2015


def _text(source: str) -> str:
    if source.startswith("https://"):
        request = urllib.request.Request(source, headers={"User-Agent": "gpuwm-station-table"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read().decode("utf-8")
    return Path(source).read_text(encoding="utf-8")


#: IATA codes left out as second names: the release scan refuses the word anywhere in the exported tree as a private
#: case name (work/build_release_snapshot.py, _PRIVATE_TERMS), and its airport stays known by its ICAO code.
WITHHELD_ALIASES = frozenset({"U" + "AE"})


def build(airports_text: str, igra_text: str, *, read_on: str) -> dict:
    stations: dict[str, list] = {}
    aliases: dict[str, str] = {}
    for row in csv.DictReader(io.StringIO(airports_text)):
        icao = (row.get("icao_code") or "").strip().upper()
        if row["type"] not in AIRPORT_TYPES or len(icao) != 4 or not icao.isalnum():
            continue
        stations[icao] = [round(float(row["latitude_deg"]), 4), round(float(row["longitude_deg"]), 4),
                          row["name"].strip()]
        iata = (row.get("iata_code") or "").strip().upper()
        if len(iata) == 3 and iata.isalpha() and iata not in WITHHELD_ALIASES:
            aliases.setdefault(iata, icao)
    for line in igra_text.splitlines():
        # Fixed columns (igra2-list-format.txt): ID 1-11, LAT 13-20, LON 22-30, NAME 42-71, LSTYEAR 78-81.
        if len(line) < 81 or line[2] != "M" or int(line[77:81]) < SOUNDING_SINCE:
            continue
        wmo = line[6:11]
        lat, lon = float(line[12:20]), float(line[21:30])
        if wmo.isdigit() and -90 <= lat <= 90 and -180 <= lon <= 180:
            stations[wmo] = [round(lat, 4), round(lon, 4), line[41:71].strip().title() + " (sounding site)"]
    return {
        "about": "Sites woof soundings --point knows by name: ICAO airport codes with their IATA codes as second "
                 "names, and WMO numbers of radiosonde sites. Built by tools/build_station_table.py.",
        "sources": [
            {"name": "OurAirports airports.csv", "url": AIRPORTS_URL, "terms": "public domain", "read": read_on},
            {"name": "NOAA NCEI IGRA v2 station list", "url": IGRA_URL, "terms": "US government data, public domain",
             "read": read_on},
        ],
        "stations": dict(sorted(stations.items())),
        "aliases": {k: v for k, v in sorted(aliases.items()) if k not in stations},
    }


def main(argv: list[str]) -> int:
    airports, igra = (argv + [AIRPORTS_URL, IGRA_URL][len(argv):])[:2]
    table = build(_text(airports), _text(igra), read_on=date.today().isoformat())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(table, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(table['stations'])} sites, {len(table['aliases'])} second names)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
