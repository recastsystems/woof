"""``woof fetch-geog``: download and stage the WPS_GEOG static tree.

The WRF static builder opens nine WPS_GEOG dataset directories by
default (:data:`woof.domain_wizard.GEOG_DATASETS`); until this command existed,
staging them was entirely manual.  ``fetch-geog`` downloads the dataset
tarballs, verifies every byte, extracts them into the standard layout,
and validates each dataset the same way ``woof doctor`` does (the
``index`` file must exist -- here it must also parse).

The pin table is wider than those nine: the MPAS static builder
(``rw_mpas_static``) also reads the Noah-MP soil products, which arrive
as one ``soilgrids`` archive holding seven dataset directories under a
common parent.  A pin declares such children in ``index_subdirs`` so
validation looks for the index where it actually is, which keeps a
multi-dataset product table work rather than a second code path.

WHICH DOOR needs a pin is a column of that table too
(:data:`GEOG_CONSUMERS`, and each pin's ``required_by``), not a branch
in the code that reads it.  ``wrf`` is the WRF static builder's nine;
``mesh`` is what ``woof mesh`` must open to write the static half of
its pair: six of those nine, the soil archive, and (since its default
became MPAS-A's own static in 2.9.0) the lake-free MODIS land use and
the USGS land use native ``init_atmosphere`` reads.  Every
reader -- the default fetch set, ``--datasets wrf``, and each of
``woof doctor``'s two completeness verdicts -- is that column read at
a different scope, so adding a dataset for a future door is a row and a
consumer name rather than a new code path.

The default set carries only permissively licensed sources.  Soil categories come from the SoilGrids250m
tiles (CC BY 4.0) in the ``soilgrids`` archive, and deep-soil temperature
from ``soiltemp_era5_1deg``, which is not downloaded at all: the finished
dataset, reduced from ERA5 by ``rw_zarr soiltemp-climatology``
(:data:`GEOG_PRODUCERS`), ships in this package and is copied into the root.  WPS's own defaults for those two fields, the
FAO-UNESCO soil tiles and ISLSCP-I's ``soiltemp_1deg``, and the BNU soil
pair WPS offers beside them are pins with a
``licence_hold``: fetched and selected by name only, with their terms
printed whenever they are.

The dust door ``chem-dust`` adds three upstream-only archives. They are
not in the mirror or mandatory bundle and are fetched only when selected:
their ``mirror_hold`` says why the mirror does not republish them.
The default fetch set stays the WRF and mesh set.

The soil archive is a REQUIRED download for the mesh door and no part
of a WRF-only install.  It is large (864 MB compressed, ~13 GB
unpacked) and the default fetch stages it anyway, because a tree the
installer called complete and ``woof mesh`` then refuses is worse than
a long download nobody was surprised by.  ``--datasets wrf`` is the
spelling for an operator who knows the mesh door is not theirs.

Two download sources serve byte-identical archives:

* ``hf`` -- a byte-for-byte mirror on Hugging Face
  (:data:`HF_MIRROR_BASE_URL`), a verbatim copy of the NCAR per-dataset
  tarballs republished for CDN bandwidth with attribution.  Every
  archive is verified against the size + SHA-256 pins in
  :data:`GEOG_ARCHIVES` before extraction.
* ``ncar`` (default) -- the upstream NCAR server (:data:`NCAR_BASE_URL`), a single
  host that can be slow.  NCAR publishes no checksums, so the same pins
  apply; they were computed from a TLS download from UCAR on
  2026-07-29, which is the accurate limit of first-download integrity for
  this source (see docs/public/DATA.md). If NCAR republishes an
  archive the pin mismatch refuses loudly. The native production route
  refuses ``--allow-upstream-drift`` because another dataset version
  would change the prepared fields.

The mirror carries every pinned archive except the licence-held ones
(FAO-UNESCO and BNU soil tiles, ISLSCP-I soiltemp_1deg) and the three
dust archives (``mirror_hold``). Source availability is declared per
archive; a request through the mirror uses the declared upstream source
for a dataset the mirror does not carry. When the host asked first refuses
or stops, the other one is asked for the same pin.

``--bundle`` fetches NCAR's single ``geog_high_res_mandatory.tar.gz``
(2.6 GB compressed, ~29 GB unpacked) instead of the per-dataset
tarballs and extracts only the requested datasets from it.  The bundle
exists only on NCAR.  The per-dataset route downloads half as many
bytes (~1.3 GB) and is the default.

Rust retries stalled or interrupted HTTP ranges during a transfer. A new
process restarts an incomplete object; explicit injected legacy transports
retain their recorded on-disk resume contract. A
complete verified archive or an already-valid dataset directory is
never re-downloaded, and every fetch appends to a local
``geog-fetch-manifest.json`` recording url/bytes/sha256 per archive for
future re-verification.

No case is named here; WPS_GEOG is a public static dataset, not a case.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
from pathlib import Path
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from woof import fetch_guard
from woof.timeline.ledger import span

GEOG_FETCH_MANIFEST_SCHEMA = "gpuwm-geog-fetch-manifest-v1"
GEOG_FETCH_MANIFEST_NAME = "geog-fetch-manifest.json"

#: The WPS_GEOG mirror (--source hf): a Hugging Face dataset repo holding the
#: NCAR per-dataset tarballs byte-for-byte (plus a MANIFEST.sha256
#: and provenance README).  Resolve URLs are plain HTTPS behind a CDN;
#: no account or hub library is needed to download.
HF_MIRROR_REPO = "deepguess/wps-geog-arwen"
HF_MIRROR_BASE_URL = (
    f"https://huggingface.co/datasets/{HF_MIRROR_REPO}/resolve/main")

#: Upstream: the NCAR WPS geographical-data server (single host; the
#: index page is get_sources_wps_geog.html).  No checksums published.
NCAR_BASE_URL = "https://www2.mmm.ucar.edu/wrf/src/wps_files"

#: Override the download base URL (private mirrors, tests).  The archive
#: filename is appended; the override wins over --source's base.
GEOG_URL_BASE_ENV = "WOOF_GEOG_URL_BASE"

GEOG_SOURCES = ("hf", "ncar")

#: The doors a pin can be required by.  A door a user can type, never a
#: builder's internal name: ``wrf`` is the WRF static path (``woof
#: prepare``/``woof go``, via ``rw-wps``) and ``mesh`` is ``woof
#: mesh``'s static half (``rw_mpas_static``).  A consumer name is also
#: accepted by ``--datasets``, so the scoping is selectable and not just
#: declarative.
GEOG_CONSUMER_WRF = "wrf"
GEOG_CONSUMER_MESH = "mesh"
GEOG_CONSUMER_CHEM_DUST = "chem-dust"
GEOG_CONSUMERS = (GEOG_CONSUMER_WRF, GEOG_CONSUMER_MESH, GEOG_CONSUMER_CHEM_DUST)


def default_geog_consumers() -> tuple[str, ...]:
    """Doors in a default install, derived from the pin scope and opt-in column."""
    return tuple(c for c in GEOG_CONSUMERS
                 if any(a.fetch_by_default and c in a.required_by for a in GEOG_ARCHIVES))

#: The line that sets up the geography a WRF-grid forecast needs: the
#: datasets the WRF static builder opens and HRRR's own soil texture, and
#: not the land-use pins only ``woof mesh`` reads.  Every place that tells a person to set the
#: tree up quotes this one line (the run door's missing-input refusal, the
#: web page's start buttons).
WRF_FETCH_COMMAND = f"woof fetch-geog --datasets {GEOG_CONSUMER_WRF}"

#: Subdirectory of the geog root that holds in-flight and verified
#: archives (kept only under --keep-archives after extraction).
ARCHIVE_SUBDIR = ".fetch-geog"

#: With --allow-upstream-drift, an unpinned NCAR archive is still
#: refused outside [pin/2, pin*2] -- wide enough for a republished
#: dataset, narrow enough to catch an error page or truncation.
DRIFT_SIZE_BAND = (0.5, 2.0)

_BLOCK_BYTES = 8 * 1024 * 1024
_USER_AGENT = "gpuwm-fetch-geog/1"
_TIMEOUT_S = 120


@dataclass(frozen=True)
class GeogArchive:
    """One WPS_GEOG dataset tarball, pinned by size and SHA-256.

    ``dataset`` is the extracted top-level directory name (equal to the
    entry in :data:`woof.domain_wizard.GEOG_DATASETS`); ``filename`` is
    the tarball name, identical on NCAR and the mirror.  The pins were
    computed from the NCAR bytes on 2026-07-29 (sizes independently
    confirmed against the server's Content-Length); the mirror serves
    the same bytes, so one pin covers both sources.
    ``extracted_bytes`` is the measured sum of member sizes -- sizing
    information for humans, not a verification bar.

    ``index_subdirs`` names the child directories that carry the WPS
    ``index`` when one archive ships several datasets under a common
    top-level directory.  Most archives are a single dataset and leave it
    empty, which keeps the index at ``<dataset>/index``.  Declaring the
    children here rather than special-casing an archive name is what lets
    a future multi-dataset product be table work instead of a new code
    path.

    ``in_mandatory_bundle`` records whether NCAR's single mandatory-fields
    bundle carries this dataset.  That is a measured fact about that one
    archive, so a pin whose presence in it nobody has verified says False
    and ``--bundle`` refuses the dataset up front instead of extracting
    nothing and calling it done.

    ``required_by`` names the doors that cannot open without this pin,
    from :data:`GEOG_CONSUMERS`.  It replaced a single ``optional`` flag,
    which could only say "somebody needs this" and "nobody does" -- and
    the archive nine-tenths of installs never open is the one the mesh
    door hard-requires, so that flag made ``woof doctor`` choose between
    demanding 13 GB of a WRF-only box and calling a tree complete that
    ``woof mesh`` refuses.  Scoped by consumer, each verdict reads its
    own column and both are right. ``optional_for`` names consumers that
    read a dataset only when a selected model option needs it. It does not
    change the consumer's mandatory geography set. ``staged_for`` names
    consumers whose ``--datasets`` selection brings the pin along although
    their builder opens without it, because a start that names no dataset
    reads it. Defect: an HRRR start on a projection of its own (every
    ``woof domain --source hrrr --point``) builds on HRRR's BNU soil
    texture, and the tree ``--datasets wrf`` staged -- the one command the
    web page names -- was refused by ``woof go`` for that pair.

    ``available_sources`` lists the hosts that carry these exact bytes.
    The first serves requests whose preferred host does not carry the file.

    ``producer`` names a row of :data:`GEOG_PRODUCERS` for a dataset
    reduced from a public source rather than downloaded as a tarball (no
    filename, no tarball pin).  The finished dataset is in this package
    (:data:`SHIPPED_GEOG`), so ``archive_bytes`` is 0.  ``licence_hold`` is non-empty for a dataset whose licence
    does not clear the public-package bar (permissive terms only on any
    default path; WPS_GEOG soil sources that are not permissive are held
    out of the default geog set): it is
    then never in the default fetch and never required by a door, only
    fetched or selected by name, and the text -- the source's own terms --
    is printed whenever it is staged or selected.

    ``mirror_hold`` is non-empty for an archive the mirror does not
    republish although no door holds it back: the source's terms do not
    allow redistribution, or no source or terms could be found (the licence
    check of each mirrored file, 2026-12-18).  Such a row lists NCAR as its
    only source.  Every other downloaded row lists ``hf``, and the publish
    preflight refuses a release while any of those is missing from the
    mirror (THE BREAKAGE THIS PREVENTS: on 18 Dec 2026 NCAR refused
    connections, and every fresh ``woof fetch-geog`` stopped on the six
    default archives the mirror had never carried).
    """

    dataset: str
    filename: str
    archive_bytes: int
    archive_sha256: str
    extracted_bytes: int
    index_subdirs: tuple[str, ...] = ()
    in_mandatory_bundle: bool = True
    required_by: tuple[str, ...] = (GEOG_CONSUMER_WRF,)
    optional_for: tuple[str, ...] = ()
    staged_for: tuple[str, ...] = ()
    available_sources: tuple[str, ...] = GEOG_SOURCES
    # Optional consumers must opt in without changing the default fetch bill.
    fetch_by_default: bool = True
    # None uses the invocation's source. Some upstream products are not mirrored.
    download_source: str | None = None
    pin_date: str = "2026-07-29"
    pin_host: str = "www2.mmm.ucar.edu"
    producer: str | None = None
    licence_hold: str = ""
    mirror_hold: str = ""
    # A container's children by door, for a door that reads fewer than all
    # of them: ``((consumer, (child, ...)), ...)``.  A door without a row
    # reads every child.  ``--datasets wrf`` stages only its own children
    # (two of soilgrids' seven, 1.9 of 13.1 GB) by byte range out of the
    # same pinned archive (:func:`parse_children`).
    children_for: tuple[tuple[str, tuple[str, ...]], ...] = ()


#: The terms of the WPS_GEOG sources held out of the default set, quoted
#: from the datasets' own documentation: the licence table carries the
#: source and licence lines; a source that is not permissive is said so and
#: held out of the default geog set.
FAO_DSMW_HOLD = (
    "STATSGO (USDA NRCS, public domain) inside CONUS + the FAO-UNESCO "
    "Digital Soil Map of the World elsewhere, whose notes (Version 3.6, "
    "Jan 2003, https://swat.tamu.edu/media/116411/notes.txt) say "
    "\"(C) FAO/UNESCO, 1995 All rights reserved worldwide\" and \"The user "
    "shall not reproduce for the benefit of third parties the data\" "
    "without permission from FAO's Publications Division: NOT PERMISSIVE, "
    "held out of the default geography; the default soil categories are "
    "SoilGrids250m (soilgrids/texture_top, texture_bot, CC BY 4.0)")
ISLSCP_SOILTEMP_HOLD = (
    "1-degree annual-mean 2 m air temperature from ISLSCP-I (ECMWF "
    "1987-88 analyses, adjusted to 1000 mb) per the Noah-MP TBOT READ_ME; "
    "the ISLSCP-I Vol. 4 record at CEDA "
    "(https://catalogue.ceda.ac.uk/uuid/b9c3effaab9fe9a2206b58af500f157d) "
    "states Permitted Use \"Unstated\" and NCAR states none: licence "
    "UNCLEAR, so not cleared and held out of the default geography; the "
    "default deep-soil temperature is soiltemp_era5_1deg (ERA5, Licence "
    "to Use Copernicus Products)")
BNU_SOIL_HOLD = (
    "16-category soil texture listed by NCAR with no source, citation or "
    "terms; its likely origin, Beijing Normal University's Global Soil "
    "Dataset for Earth System Modeling "
    "(http://globalchange.bnu.edu.cn/research/soilw, Shangguan et al. 2014), "
    "states no licence and is built partly on the FAO-UNESCO Soil Map of the "
    "World: licence UNCLEAR, so not cleared and held out of the default "
    "geography; the default soil categories are SoilGrids250m "
    "(soilgrids/texture_top, texture_bot, CC BY 4.0)")
#: Why the mirror does not republish the dust archives (checked 2026-12-18).
#: The clay and sand fractions are the 5-minute FAO-SMW particle-size data
#: (LeGrand et al. 2019, GMD 12, 131, Sect. 3.2: "originally derived from
#: the global Food and Agriculture Organization digital Soil Map of the
#: World"), whose terms forbid reproducing the data for third parties.
FAO_DUST_MIRROR_HOLD = (
    "5-arc-minute soil particle-size fraction derived from the FAO-UNESCO "
    "Digital Soil Map of the World (LeGrand et al. 2019, GMD 12, 131), "
    "\"(C) FAO/UNESCO, 1995 All rights reserved worldwide\": not "
    "republished on the mirror; fetched from NCAR")
EROD_MIRROR_HOLD = (
    "GOCART dust source function (Ginoux et al. 2001) listed by NCAR with "
    "no producer, inputs or terms: licence UNCLEAR, not republished on the "
    "mirror; fetched from NCAR")


@dataclass(frozen=True)
class GeogProducer:
    """A WPS_GEOG dataset built from a public source by a native command.

    ``command`` is the ``rw_zarr`` subcommand, ``request`` the JSON it
    reads (sources, reduction constants); ``licence`` and ``attribution``
    travel into the dataset's ``PROVENANCE.json`` and the fetch manifest.
    ``read_bytes`` is what building it again reads over the network.
    """

    command: str
    request: dict
    source: str
    licence: str
    attribution: str
    read_bytes: int = 0


#: Finished :data:`GEOG_PRODUCERS` datasets, one folder each. THE BREAKAGE THIS PREVENTS: every fresh
#: ``woof fetch-geog`` read 459 MB of ERA5 to write the same two 69 kB tiles.
SHIPPED_GEOG = Path(__file__).resolve().parent / "data" / "geog"


#: Deep-soil temperature, SOILTEMP: ERA5's 1990-2019 hourly climatology
#: (WeatherBench 2's conservative 512x256 copy on Google Cloud, keyless),
#: averaged over every hour and day (day 366 weighted 7/30, the leap days
#: in 1990-2019) and reduced to sea level with the 0.0065 K/m lapse rate
#: WRF's TMN = SOILTEMP - 0.0065 * HGT undoes -- the reduction the
#: ISLSCP-I field it replaces carries.  Same 1-degree layout as
#: soiltemp_1deg, so every reader of that dataset reads this one.
GEOG_PRODUCERS: dict[str, GeogProducer] = {
    "era5-annual-t2m-sea-level": GeogProducer(
        command="soiltemp-climatology",
        request={
            "schema": "arwen.geog-soiltemp-climatology.request.v1",
            "climatology_store": (
                "https://storage.googleapis.com/weatherbench2/datasets/"
                "era5-hourly-climatology/"
                "1990-2019_6h_512x256_equiangular_conservative.zarr"),
            "temperature": "2m_temperature",
            "temperature_units": "K",
            "static_store": (
                "https://storage.googleapis.com/weatherbench2/datasets/era5/"
                "1959-2022-6h-512x256_equiangular_conservative.zarr"),
            "geopotential": "geopotential_at_surface",
            "land_sea_mask": "land_sea_mask",
            "lapse_rate_k_per_m": 0.0065,
            "gravity_m_s2": 9.80665,
            "leap_day_weight": 7.0 / 30.0,
            "land_fraction_min": 0.001,
            "description": ("Annual mean 2 m air temperature reduced to sea "
                            "level, ERA5 1990-2019 climatology (Copernicus "
                            "Climate Change Service)"),
        },
        source=("ERA5 hourly climatology 1990-2019 (WeatherBench 2, Google "
                "Cloud public bucket gs://weatherbench2)"),
        licence=("Licence to Use Copernicus Products (https://cds.climate."
                 "copernicus.eu/licences/licence-to-use-copernicus-products): "
                 "free, worldwide, commercial use allowed, attribution "
                 "required"),
        attribution=("Contains modified Copernicus Climate Change Service "
                     "information 2026 (ERA5, Hersbach et al. 2020, "
                     "doi:10.1002/qj.3803), 1990-2019 climatology as "
                     "processed by WeatherBench 2 (Rasp et al. 2024, "
                     "doi:10.1029/2023MS004019). Neither the European "
                     "Commission nor ECMWF is responsible for any use of "
                     "this information."),
        # The 2 m temperature cube's 13 chunks on GCS, measured 2026-10-21.
        read_bytes=459_000_000),
}


#: The directories the WRF static builder's ``default`` selection opens,
#: relative to the geog root (woof/static/build.py ``_DEFAULT_GEOG_DIRS``;
#: a test binds the two, and their owning pins to the ``wrf`` column).
#: Soil categories and deep-soil temperature are the permissive ones
#: (2026-10-21): SoilGrids250m tiles inside ``soilgrids`` and the ERA5
#: climatology fetch-geog builds.
WRF_DEFAULT_GEOG_DIRS = (
    "topo_gmted2010_30s", "modis_landuse_20class_30s_with_lakes",
    "soilgrids/texture_top", "soilgrids/texture_bot", "greenfrac_fpar_modis",
    "lai_modis_10m", "albedo_modis", "maxsnowalb_modis", "soiltemp_era5_1deg",
)

#: Both doors need this pin; only the WRF static builder does; only the
#: mesh one does.  Spelled out here so each row's scoping reads as a
#: column of the table rather than as an argument list.
_WRF_AND_MESH = (GEOG_CONSUMER_WRF, GEOG_CONSUMER_MESH)
_WRF_ONLY = (GEOG_CONSUMER_WRF,)
_MESH_ONLY = (GEOG_CONSUMER_MESH,)

#: The pin inventory, with opt-in consumers after the default rows.
#: A test binds the ``wrf``-scoped names to
#: woof.domain_wizard.GEOG_DATASETS and the ``mesh``-scoped ones to
#: woof.rustwx_static.REQUIRED_GEOG_DATASETS through the child
#: declarations, so neither column can drift from the builder it speaks
#: for.
GEOG_ARCHIVES: tuple[GeogArchive, ...] = (
    GeogArchive(
        "topo_gmted2010_30s", "topo_gmted2010_30s.tar.bz2", 182721518,
        "20e02ef61b16c8d66753db8f1ede0edc0ac74e6e1b87961cdbdc483040ff22d7",
        1884949355, required_by=_WRF_AND_MESH),
    # The WRF static builder's land use. The mesh door's native default
    # reads the two rows after the soil archive, but `rw_mpas_static
    # --legacy-static` opens this one, and the static builder woof hex
    # 0.4.0 ships refuses an archive without it ("missing 1 dataset(s) a
    # static needs"). Scoped WRF-only in 2.9.0, `woof fetch-geog
    # --datasets mesh` -- the line hex's own refusal prints -- staged an
    # archive every hex point mesh then refused (2.9.1, 32 MB).
    GeogArchive(
        "modis_landuse_20class_30s_with_lakes",
        "modis_landuse_20class_30s_with_lakes.tar.bz2", 32532921,
        "fe052cc1000638c32ac7191c779ad070efae458ff0751bc4aa2a716e38bec578",
        933120358, required_by=_WRF_AND_MESH),
    GeogArchive(
        "greenfrac_fpar_modis", "greenfrac_fpar_modis.tar.bz2", 990624380,
        "a31d44c7b0c3dfcbaf933b3c30b4c6e52762a3451cf4e1951d7b49f3751b4d03",
        11197440257, required_by=_WRF_AND_MESH),
    GeogArchive(
        "lai_modis_10m", "lai_modis_10m.tar.bz2", 2604794,
        "7dfe8e2a7c48c085c8d180ffda993ce878b3c054ed7e5c185414c1993b913ebf",
        30863207, required_by=_WRF_ONLY),
    GeogArchive(
        "albedo_modis", "albedo_modis.tar.bz2", 77919797,
        "cf0d3df8e6b07a2dc7222a0cbc023205a991859395292dc6161597faf02f8e6f",
        628316651, required_by=_WRF_AND_MESH),
    GeogArchive(
        "maxsnowalb_modis", "maxsnowalb_modis.tar.bz2", 4446019,
        "eca29b1707e184c942eb8f1bfdbafbb4e6650cb97c15784c293fda39e24c1371",
        52359972, required_by=_WRF_AND_MESH),
    # The default deep-soil temperature, reduced from ERA5 (GEOG_PRODUCERS)
    # in soiltemp_1deg's exact layout: two 69 kB tiles, their index and
    # PROVENANCE.json, copied from this package (SHIPPED_GEOG).
    GeogArchive(
        "soiltemp_era5_1deg", "", 0, "", 143_000,
        in_mandatory_bundle=False, required_by=_WRF_AND_MESH,
        available_sources=GEOG_SOURCES, pin_date="2026-10-21",
        pin_host="storage.googleapis.com",
        producer="era5-annual-t2m-sea-level"),
    # The Noah-MP soil products.  One upstream archive carries seven
    # dataset directories, each with its own WPS index, so the pin
    # declares the children rather than assuming an index at the top.
    # rw_mpas_static reads soilcomp for --soilcomp and texture_layer1..4
    # for --soilcl1..4; texture_top and texture_bot are the surface and
    # bottom composites that ship alongside them.  Since 2026-10-21 the
    # WRF static builder's default soil categories are texture_top and
    # texture_bot (permissive, replacing the FAO-based soiltype_*_30s
    # tiles), so both doors require this row.  For the mesh door it was
    # always REQUIRED -- the one static writer emits the five
    # soil-composition variables and cannot invent them.
    # Pinned from a TLS download from UCAR on 2026-08-23, the same way
    # and from the same host as the nine above.  Unlike them it carries
    # terms of its own: NCAR generated the tiles from ISRIC's SoilGrids250m,
    # which is CC BY 4.0 and needs its credit wherever the archive is
    # redistributed (NOTICE; tools/publish_geog_mirror.py writes it onto
    # the mirror's page).
    GeogArchive(
        "soilgrids", "soilgrids.tar.bz2", 864090244,
        "3d42737a68a52a2be10281f0505c6cb6c05c03707e9382b3a823495afc7937bb",
        13138518107,
        ("soilcomp", "texture_top", "texture_bot",
         "texture_layer1", "texture_layer2",
         "texture_layer3", "texture_layer4"),
        in_mandatory_bundle=False, required_by=_WRF_AND_MESH,
        # The WRF static builder reads the soil categories only: 31.7 MB of
        # the 864 MB archive, 1.9 GB of the 13.1 GB it unpacks to.
        children_for=((GEOG_CONSUMER_WRF, ("texture_top", "texture_bot")),)),
    # The mesh door's native static (2.9.0 default) reads land use exactly
    # as MPAS-A v8.4.2 init_atmosphere does: MODIFIED_IGBP_MODIS_NOAH from
    # the 20-class archive WITHOUT lakes (a lake is water, category 17;
    # mpas_init_atm_static.F:403), and the gravity-wave-drag statistics over
    # the USGS 30 s water mask (mpas_init_atm_gwd.F). Neither is verified in
    # the mandatory bundle; both are on the mirror since 2026-12-18. Pinned
    # from official TLS downloads on 2026-10-14 (sizes equal the server's
    # Content-Length).
    GeogArchive(
        "modis_landuse_20class_30s", "modis_landuse_20class_30s.tar.bz2",
        32334661,
        "b21ca154d1038ec271abaa1be2fd38a0cd055b8a4ddfaab520719478ac48d326",
        933120348, in_mandatory_bundle=False, required_by=_MESH_ONLY,
        pin_date="2026-10-14"),
    GeogArchive(
        "landuse_30s", "landuse_30s.tar.bz2", 20988479,
        "143cd195ae91f64011a43eae52ca00228709672c6a2ba614cb437eeb4cd41160",
        933120263, in_mandatory_bundle=False, required_by=_MESH_ONLY,
        pin_date="2026-10-14"),
    # CLM lake physics reads depth only when sf_lake_physics=1. This NCAR
    # archive is outside the mandatory bundle; the mirror carries it.
    # Pinned from the official TLS download on 2026-10-03.
    GeogArchive(
        "lake_depth", "lake_depth.tar.bz2", 2425674,
        "7f016173f4999e67d9757bddb9e80f1b1f3794bfe820fd78b215eb599d59fd76",
        1884949370, in_mandatory_bundle=False,
        required_by=(), optional_for=_WRF_ONLY),
    # GSL terrain drag reads all twenty children together. Verified from
    # the official TLS archive on 2026-10-12; optional to the baseline.
    # In the default fetch because the packaged CONUS HRRR recipe
    # (woof/data/recipes/hrrr_v4_gsd41.toml, gwd_opt = 3) reads it.
    # Defect (2.9.3 door 6): it was fetch_by_default=False, so `woof setup
    # --with-geog` staged a tree `woof go` then refused for that recipe
    # ("missing geography indexes ... orogwd3_10m/conls/index").  14 MB.
    GeogArchive(
        "orogwd3_10m", "orogwd3_10m.tar.bz2", 14957055,
        "0ffb24427670e4114a8a64dc7106c260152e35ad0f3176e1da4149ed9eb10c84",
        93319204,
        tuple(f"{stat}{scale}" for scale in ("ls", "ss")
              for stat in ("con", "var", "oa1", "oa2", "oa3", "oa4",
                           "ol1", "ol2", "ol3", "ol4")),
        in_mandatory_bundle=False, required_by=(), optional_for=_WRF_ONLY,
        fetch_by_default=True, pin_date="2026-10-12"),
    # TLS pins measured 2026-09-30 on www2.mmm.ucar.edu. These products
    # are absent from the mandatory bundle, and the mirror does not
    # republish them (mirror_hold: FAO-derived soil fractions; a source
    # function with no stated producer or terms).
    GeogArchive("erod", "erod.tar.bz2", 131569,
        "a508b15bc7bc85ba3c34bdf01f0e8c0c582666bd739331333d289a5772edccd7",
        6221082, in_mandatory_bundle=False,
        required_by=(GEOG_CONSUMER_CHEM_DUST,), fetch_by_default=False,
        download_source="ncar", available_sources=("ncar",), pin_date="2026-09-30",
        mirror_hold=EROD_MIRROR_HOLD),
    GeogArchive("clayfrac_5m", "clayfrac_5m.tar.bz2", 443388,
        "9475bcc76119474ff4fe36215b7101c478d381097904d7c9b5e56a121470c2da",
        20250288, in_mandatory_bundle=False,
        required_by=(GEOG_CONSUMER_CHEM_DUST,), fetch_by_default=False,
        download_source="ncar", available_sources=("ncar",), pin_date="2026-09-30",
        mirror_hold=FAO_DUST_MIRROR_HOLD),
    GeogArchive("sandfrac_5m", "sandfrac_5m.tar.bz2", 462249,
        "53e169f64237d1ade90bd40813e40181e0da640413cc27c32ce093d2c3444815",
        20250288, in_mandatory_bundle=False,
        required_by=(GEOG_CONSUMER_CHEM_DUST,), fetch_by_default=False,
        download_source="ncar", available_sources=("ncar",), pin_date="2026-09-30",
        mirror_hold=FAO_DUST_MIRROR_HOLD),
    # Held out of the default geography (licence, not physics): the FAO-
    # based soil categories and the ISLSCP-I deep-soil temperature WPS
    # ships as its defaults.  Selectable by name only -- geog_data_res
    # '30s' (WPS's own selector for these soil tiles) or 'islscp_soiltemp'
    # for the WRF builder, --soilcat-data STATSGO / --soiltemp-data ISLSCP
    # for the mesh door -- and fetched from NCAR, never from the mirror.
    # Pins and bundle membership as measured 2026-07-29.
    GeogArchive(
        "soiltype_top_30s", "soiltype_top_30s.tar.bz2", 1639561,
        "6d45d93cc0d14ac4019f1a2857e56fb1fbc860f135e12d89fc0a569278242315",
        933120270, required_by=(), optional_for=_WRF_AND_MESH,
        available_sources=("ncar",), fetch_by_default=False,
        download_source="ncar", licence_hold=FAO_DSMW_HOLD),
    GeogArchive(
        "soiltype_bot_30s", "soiltype_bot_30s.tar.bz2", 1919818,
        "818febf2d141a46152f0990877e3ca15fd23a61961d978f71f5fdd0ea80bb335",
        933120273, required_by=(), optional_for=_WRF_ONLY,
        available_sources=("ncar",), fetch_by_default=False,
        download_source="ncar", licence_hold=FAO_DSMW_HOLD),
    GeogArchive(
        "soiltemp_1deg", "soiltemp_1deg.tar.bz2", 31057,
        "c407c0b1d9d864ff49708fa3b6ba2f17078535ccfc05a944024ad052e5f914d4",
        138645, required_by=(), optional_for=_WRF_AND_MESH,
        available_sources=("ncar",), fetch_by_default=False,
        download_source="ncar", licence_hold=ISLSCP_SOILTEMP_HOLD),
    # Alternative 30 arc-second, 16-category soil textures selected by
    # geog_data_res=bnu_soil_30s. No one states their licence, so they are
    # fetched by name only. Pinned from official TLS downloads.
    GeogArchive(
        "bnu_soiltype_top", "bnu_soiltype_top.tar.bz2", 8198836,
        "7a7eb86d585c3dc6b32297f1ea4622d929aacadc70f16e14e0193a06f233038a",
        933120270, in_mandatory_bundle=False, required_by=(),
        optional_for=_WRF_ONLY, available_sources=("ncar",), fetch_by_default=False,
        download_source="ncar", licence_hold=BNU_SOIL_HOLD),
    GeogArchive(
        "bnu_soiltype_bot", "bnu_soiltype_bot.tar.bz2", 8078617,
        "49306298749e3ed2a6172dfe7af0023a5be0e9f5f5230a2cfd6421ebce3e81b1",
        933120273, in_mandatory_bundle=False, required_by=(),
        optional_for=_WRF_ONLY, available_sources=("ncar",), fetch_by_default=False,
        download_source="ncar", licence_hold=BNU_SOIL_HOLD),
    # 30 arc-second MODIS LAI selected by geog_data_res = 'modis_lai' (WPS
    # GEOGRID.TBL.ARW's rel_path for that token; the operational HRRR
    # namelist names it).  The token was admitted with no pin, so a namelist
    # naming it imported and then stopped at the missing dataset.  Not in
    # the mandatory bundle (on the mirror since 2026-12-18); pinned from the
    # official TLS download on 2026-10-15 (sha256 of the bytes, extracted
    # size the sum of member sizes).
    GeogArchive(
        "lai_modis_30s", "lai_modis_30s.tar.bz2", 749633975,
        "b8188f06717767d5ed8898e5afb3a9b8b5ad46b888a530177f161ef3623acf75",
        11197440254, in_mandatory_bundle=False,
        required_by=(), optional_for=_WRF_ONLY,
        fetch_by_default=False, pin_date="2026-10-15"),
    # The native MPAS static path's other selectors (rw_mpas_static,
    # MPAS-A v8.4.2 mpas_init_atm_static.F): --topo-data GTOPO30,
    # --landuse-data MODIFIED_IGBP_MODIS_NOAH_15s, and the NCEP vegetation,
    # albedo and snow-albedo choices, each read by its native directory name.
    # The two land-use archives the native DEFAULT reads are required rows
    # above; these are read only when a namelist or flag selects them, so
    # they are optional for the mesh door and not in the default fetch.
    # None was fetchable before 2.9.0, so selecting one stopped at "WPS_GEOG
    # index ... is unreadable". Not in the mandatory bundle; on the mirror
    # since 2026-12-18, NCAR the fallback. Pinned from the official TLS
    # downloads on 2026-10-14 (sha256 of the bytes, extracted size the sum
    # of member sizes).
    GeogArchive(
        "topo_30s", "topo_30s.tar.bz2", 167515986,
        "c4ce6bac221767e7946fe3e544a97c1fa5b10cc0c5ee02d9fee5319ddc12a51b",
        1884949330, in_mandatory_bundle=False,
        required_by=(), optional_for=_MESH_ONLY,
        fetch_by_default=False, pin_date="2026-10-14"),
    # Also the WRF static builder's land use where a namelist.wps names
    # geog_data_res = 'modis_15s' (WPS GEOGRID.TBL.ARW's rel_path for that
    # token; the operational HRRR namelist names it).
    GeogArchive(
        "modis_landuse_20class_15s", "modis_landuse_20class_15s.tar.bz2", 65224208,
        "9dd85b97221062c9a69ece3fe1dfd964702d516c35ff25cdc06c16aea6411028",
        3732480347, in_mandatory_bundle=False,
        required_by=(), optional_for=_WRF_AND_MESH,
        fetch_by_default=False, pin_date="2026-10-14"),
    GeogArchive(
        "greenfrac", "greenfrac.tar.bz2", 2377411,
        "38f4d78f386094d73bb384d7bdce99cf5dffb4231b245b6dad8d847fd2a38079",
        37861126, in_mandatory_bundle=False,
        required_by=(), optional_for=_MESH_ONLY,
        fetch_by_default=False, pin_date="2026-10-14"),
    GeogArchive(
        "albedo_ncep", "albedo_ncep.tar.bz2", 2074979,
        "d13ad7b44ffaadaf9fab8a731eb0cc9f1db0a2a03e4254a4a3dbe6c7a4d54461",
        37861126, in_mandatory_bundle=False,
        required_by=(), optional_for=_MESH_ONLY,
        fetch_by_default=False, pin_date="2026-10-14"),
    GeogArchive(
        "maxsnowalb", "maxsnowalb.tar.bz2", 8886,
        "62267cec1ea4b2b6868d646a27911bf097527e602abfc06c4ce006f1c86d6d1c",
        69404, in_mandatory_bundle=False,
        required_by=(), optional_for=_MESH_ONLY,
        fetch_by_default=False, pin_date="2026-10-14"),
    # The other two orographic drag statistics, GEOGRID.TBL.ARW's
    # ``default`` rows (woof/static/orographic.py): orogwd_10m carries
    # VAR/CON/OA1-4/OL1-4 for gwd_opt 1 and 3, varsso_10m the small-scale
    # VAR_SSO.  A run that selects orographic drag reads them (the CONUS
    # HRRR recipe's gwd_opt = 3 and WOOF Global's default suite read
    # orogwd_10m beside orogwd3_10m), so the default fetch stages them or
    # a fresh machine's default run refuses for want of the statistics.
    # On the mirror since 2026-12-18 (NCAR the fallback); pinned from TLS
    # downloads from UCAR on 2026-10-06 (development branch).
    GeogArchive(
        "orogwd_10m", "orogwd_10m.tar.bz2", 3332672,
        "0e8c292c901e5148cb80849dc154d19cc885393658c5725741da597859777e5c",
        46658851,
        ("con", "oa1", "oa2", "oa3", "oa4", "ol1", "ol2", "ol3", "ol4", "var"),
        in_mandatory_bundle=False, required_by=(), optional_for=_WRF_ONLY,
        fetch_by_default=True, pin_date="2026-10-06"),
    GeogArchive(
        "varsso_10m", "varsso_10m.tar.bz2", 783440,
        "a2420ea9698a30afdb46a82a0c13961ca17603fb11a4e657c973cf2dff95c727",
        6221332, in_mandatory_bundle=False, required_by=(),
        optional_for=_WRF_ONLY,
        fetch_by_default=True, pin_date="2026-10-06"),
)

#: NCAR's "highest resolution mandatory fields" bundle: the fallback
#: when the per-dataset tarballs are unavailable.  NCAR-only.
MANDATORY_BUNDLE_FILENAME = "geog_high_res_mandatory.tar.gz"
MANDATORY_BUNDLE_BYTES = 2772782816
MANDATORY_BUNDLE_SHA256 = \
    "89b026b9db0a03c0c995e53b4a1d99663af1f6bda21b3b34c3c2c07386da5493"
#: Datasets of the nine that the bundle actually contains (verified by
#: walking the archive on 2026-07-29: 22,783 files, 30.7 GB unpacked,
#: everything nested under one WPS_GEOG/ directory the extractor
#: strips).  A requested dataset outside this set cannot be served by
#: --bundle and refuses up front.
MANDATORY_BUNDLE_DATASETS: frozenset[str] = frozenset(
    archive.dataset for archive in GEOG_ARCHIVES
    if archive.in_mandatory_bundle)


class GeogFetchError(RuntimeError):
    """An operational fetch failure with its remedy in the message."""


class GeogResumeRefused(GeogFetchError):
    """A resume the server answered at another offset.

    The partial file is kept untouched for the user to move aside, so the
    fallback to another source does not run: it would restart the same
    file and overwrite the partial the message promises is kept.
    """


def geog_datasets() -> tuple[str, ...]:
    """Every dataset ``fetch-geog`` can stage, in canonical order."""
    return tuple(archive.dataset for archive in GEOG_ARCHIVES)


def datasets_required_by(consumer: str) -> tuple[str, ...]:
    """The pins ``consumer``'s door cannot open without, in table order.

    The scoped answer replaced a single "required set" that had to be
    true for every door at once.  There is no such set: the WRF static
    builder never opens the soil container and the mesh static builder
    hard-requires it, so one list could only overstate one door's needs
    or understate the other's.  ``woof doctor`` asks per consumer and
    reports two verdicts that do not contradict each other.
    """

    if consumer not in GEOG_CONSUMERS:
        raise ValueError(f"unknown geography consumer {consumer!r}; "
                         f"expected one of {', '.join(GEOG_CONSUMERS)}")
    return tuple(archive.dataset for archive in GEOG_ARCHIVES
                 if consumer in archive.required_by)


def datasets_staged_for(consumer: str) -> tuple[str, ...]:
    """What ``--datasets CONSUMER`` stages: the door's own set and the pins
    its default starts read besides (``staged_for``), in table order."""

    required = datasets_required_by(consumer)
    return tuple(archive.dataset for archive in GEOG_ARCHIVES
                 if archive.dataset in required
                 or consumer in archive.staged_for)


def packaged_recipe_datasets() -> tuple[str, ...]:
    """Pins the packaged recipes' terrain-drag options read, in table order.

    The recipes under ``woof/data/recipes`` select ``gwd_opt`` and
    ``topo_wind`` in ``[shared]`` or per ``[[domain]]``; each selection
    reads orographic datasets that no consumer column requires.  ``woof
    doctor`` checks these so it agrees with ``woof go``'s geography
    refusal on a default tree (defect: doctor said "all 9 WRF datasets
    indexed" while go refused the packaged CONUS HRRR recipe for
    orogwd3_10m).  Empty where the recipes or the static package are not
    installed (the preprocessing-only wheel).
    """

    import tomllib
    recipes = sorted((Path(__file__).parent / "data" / "recipes").glob("*.toml"))
    try:
        from woof.static.orographic import (orographic_paths,
                                             required_static_fields)
    except ImportError:
        return ()
    required: set[str] = set()
    for recipe in recipes:
        raw = tomllib.loads(recipe.read_text(encoding="utf-8-sig"))
        shared = raw.get("shared", {})
        for table in [shared, *raw.get("domain", [])]:
            names = required_static_fields(
                int(table.get("topo_wind", shared.get("topo_wind", 0)) or 0),
                int(table.get("gwd_opt", shared.get("gwd_opt", 0)) or 0))
            if names:
                required.update(path.as_posix() for path in
                                orographic_paths(names, Path(".")).values())
    owners = archive_names_for_paths(required)
    return tuple(a.dataset for a in GEOG_ARCHIVES if a.dataset in owners)


def size_phrase(datasets: tuple[str, ...] | None = None, *,
                consumers: tuple[str, ...] | None = None) -> str:
    """``'~2.2 GB compressed, ~30 GB unpacked'`` for a set of pins.

    ``None`` means the default fetch set. Decimal
    GB, matching every other published size in this product.

    Published because three surfaces quote these numbers before the
    first byte moves -- ``woof setup --with-geog``, the notice printed
    when setup skips the tree, and ``woof doctor``'s remedy -- and all
    three carried the figure as a literal.  Adding a pin left every one
    of them understating the download by most of its size, in the exact
    place a reader is deciding whether to start it.
    """

    chosen = (tuple(a for a in GEOG_ARCHIVES if a.fetch_by_default) if datasets is None
              else tuple(archive_for(name) for name in datasets))
    # ``consumers``: what those doors stage of a container (part_sizes).
    sizes = [part_sizes(archive.dataset, children_needed(archive.dataset, consumers)
                        if consumers else None) for archive in chosen]
    compressed = sum(size[0] for size in sizes) / 1e9
    unpacked = sum(size[1] for size in sizes) / 1e9
    return (f"~{compressed:.1f} GB compressed, "
            f"~{unpacked:.0f} GB unpacked")


def archive_for(dataset: str) -> GeogArchive:
    for archive in GEOG_ARCHIVES:
        if archive.dataset == dataset:
            return archive
    raise ValueError(f"unknown WPS_GEOG dataset {dataset!r}")


def parse_datasets(raw: str) -> tuple[str, ...]:
    """Parse ``--datasets`` into dataset names, in canonical order.

    ``default`` selects fetch_by_default rows; ``all`` selects every pin.
    Other spellings are a consumer name from
    :data:`GEOG_CONSUMERS` standing for that door's whole set, and an
    explicit comma list.  They mix, and duplicates collapse.

    ``--datasets wrf`` is the subset spelling for an operator who knows
    the mesh door is not theirs and does not want the rest of the default
    set (``fetch-geog --help`` states both sizes from the table).  It is a
    selector over the scoping column rather than a ``--skip`` flag,
    because a flag would have to be re-argued for every future door and
    this stays a row in the table.
    """

    known = geog_datasets()
    if raw.strip().lower() == "default":
        return tuple(a.dataset for a in GEOG_ARCHIVES if a.fetch_by_default)
    if raw.strip().lower() == "all":
        return known
    requested = [part.strip() for part in raw.split(",") if part.strip()]
    if not requested:
        raise ValueError("--datasets must be 'all', a consumer name "
                         f"({', '.join(GEOG_CONSUMERS)}), or a "
                         "comma-separated list of dataset names")
    picked: set[str] = set()
    unknown: list[str] = []
    for name in requested:
        if name in GEOG_CONSUMERS:
            picked.update(datasets_staged_for(name))
        elif name in known:
            picked.add(name)
        else:
            unknown.append(name)
    if unknown:
        raise ValueError(
            f"unknown dataset(s) {', '.join(sorted(set(unknown)))}; expected "
            f"'all', a consumer name ({', '.join(GEOG_CONSUMERS)}), or names "
            f"from: {', '.join(known)}")
    return tuple(name for name in known if name in picked)


def children_needed(dataset: str, consumers) -> tuple[str, ...]:
    """The child folders of ``dataset`` that ``consumers``' doors read, in table order.

    ``()`` for a dataset without children.  A door with no row in
    ``children_for`` reads every child.
    """

    archive = archive_for(dataset)
    if not archive.index_subdirs:
        return ()
    rows = dict(archive.children_for)
    wanted: set[str] = set()
    for consumer in consumers:
        wanted.update(rows.get(consumer, archive.index_subdirs))
    return tuple(child for child in archive.index_subdirs if child in wanted)


def _child_members(archive: GeogArchive, children) -> list[str] | None:
    """The archive members under ``children``, or None when only the whole archive will do.

    None for a dataset without children, for all of them, and for an
    archive this package carries no block table of (woof.geog_area).
    """

    if not children or not archive.index_subdirs or set(archive.index_subdirs) <= set(children):
        return None
    from woof import geog_area
    tiles = geog_area.table(archive.filename)
    if tiles is None:
        return None
    return [name for name in tiles.members
            if len(parts := name.split("/")) > 2 and parts[1] in children]


def part_sizes(dataset: str, children=None) -> tuple[int, int]:
    """``(download, unpacked)`` bytes of ``dataset``, or of only ``children`` of it."""

    archive = archive_for(dataset)
    members = _child_members(archive, children)
    if members is None:
        return archive.archive_bytes, archive.extracted_bytes
    from woof import geog_area
    tiles = geog_area.table(archive.filename)
    return (geog_area.download_bytes(tiles, members),
            sum(tiles.members[name][1] for name in members))


def parse_children(raw: str) -> dict[str, tuple[str, ...]]:
    """``{dataset: children}`` for the containers ``--datasets raw`` stages only part of.

    THE BREAKAGE THIS PREVENTS: ``--datasets wrf``, the regional setup,
    downloaded the 864 MB soilgrids archive and unpacked all seven of its
    folders, 13.1 GB, where the WRF static builder reads two of them
    (texture_top and texture_bot, 1.9 GB, 31.7 MB by byte range).

    Only a request made of door names stages part of a container.  A
    dataset named outright, ``default`` and ``all`` stage all of it, and so
    does a door set that together reads every child (``wrf,mesh``).
    """

    doors = [part.strip() for part in raw.split(",") if part.strip()]
    if not doors or not all(door in GEOG_CONSUMERS for door in doors):
        return {}
    subsets = {}
    for dataset in parse_datasets(raw):
        children = children_needed(dataset, doors)
        if _child_members(archive_for(dataset), children) is not None:
            subsets[dataset] = children
    return subsets


def resolve_source(source: str | None, bundle: bool) -> str:
    """Concrete source for one invocation; ``--bundle`` is NCAR-only."""

    if source is not None and source not in GEOG_SOURCES:
        raise ValueError(f"unknown --source {source!r}; expected one of "
                         f"{GEOG_SOURCES}")
    if bundle:
        if source == "hf":
            raise ValueError(
                "--bundle is served by NCAR only (the mirror republishes "
                "the per-dataset tarballs); drop --bundle or use "
                "--source ncar")
        return "ncar"
    return source if source is not None else "ncar"


@dataclass(frozen=True)
class MirrorPin:
    """One pinned file woof reads from the mirror: its path in the mirror
    repository, the pin, and the table row that names it."""

    path: str
    archive_bytes: int
    archive_sha256: str
    table: str
    name: str


#: The data tables whose rows may name the mirror, beside GEOG_ARCHIVES.
MIRROR_URL_TABLES = (
    "data/table_sources.v1.toml",
    "data/static_sources/pinned-files.v1.toml",
    "data/static_sources/static-sources.v1.toml",
)


def _mirror_path(url: str) -> str | None:
    prefix = HF_MIRROR_BASE_URL + "/"
    return url[len(prefix):] if isinstance(url, str) and url.startswith(prefix) else None


def mirror_pins() -> tuple[MirrorPin, ...]:
    """Every pinned file a woof row reads from the mirror, one per path.

    The GEOG_ARCHIVES rows that list ``hf``, and every row of the table,
    pinned-file and static-source tables with a URL on the mirror.  The
    publisher (tools/publish_geog_mirror.py) republishes exactly these and
    the publish preflight refuses a release while one is missing.  THE
    BREAKAGE THIS PREVENTS (2026-12-18): twelve such URLs (the WRF aerosol
    climatology, the Thompson tables, the 100 m land cover) answered 404 for
    months, so `woof fetch-tables --wif` had NCAR as its only source and
    stopped when NCAR refused connections.
    """

    import tomllib

    pins: list[MirrorPin] = [
        MirrorPin(a.filename, a.archive_bytes, a.archive_sha256,
                  "geog_assets.GEOG_ARCHIVES", a.dataset)
        for a in GEOG_ARCHIVES
        if a.producer is None and a.filename and "hf" in a.available_sources]
    here = Path(__file__).resolve().parent
    for table in MIRROR_URL_TABLES:
        doc = tomllib.loads((here / table).read_text(encoding="utf-8"))
        for row in doc.get("source", []):
            for url in [row.get("url")] + list(row.get("mirrors", [])):
                path = _mirror_path(url)
                if path:
                    pins.append(MirrorPin(path, int(row["bytes"]), row["sha256"],
                                          table, row.get("filename", "")))
        for row in doc.get("file", []):
            for source in row.get("source", []):
                path = _mirror_path(source.get("url"))
                if path:
                    pins.append(MirrorPin(path, int(row["bytes"]), row["sha256"],
                                          table, row.get("file_name", "")))
    unique: dict[str, MirrorPin] = {}
    for pin in pins:
        first = unique.setdefault(pin.path, pin)
        if (first.archive_bytes, first.archive_sha256) != (
                pin.archive_bytes, pin.archive_sha256):
            raise ValueError(f"{pin.path}: two rows pin it differently "
                             f"({first.table}, {pin.table})")
    return tuple(unique.values())


def archive_url(filename: str, source: str) -> str:
    """Download URL for ``filename`` from ``source`` (env override wins)."""

    override = os.environ.get(GEOG_URL_BASE_ENV)
    if override and override.strip():
        return f"{override.strip().rstrip('/')}/{filename}"
    if source == "hf":
        return f"{HF_MIRROR_BASE_URL}/{filename}"
    if source == "ncar":
        return f"{NCAR_BASE_URL}/{filename}"
    raise ValueError(f"unknown source {source!r}")


#: The ``--geog-root`` help every door that prepares static fields shows.
GEOG_ROOT_HELP = ("override the geography tree (default: the config's "
                  "[case_data].geog_root or [static].geog_root, "
                  "otherwise the staged WPS_GEOG tree)")


def add_geog_root_argument(parser, *, help: str = GEOG_ROOT_HELP):
    """Add the shared ``--geog-root DIR`` option to a door's parser.

    One definition for the doors that prepare static fields, so their
    spelling, type and default cannot drift.  Breakage (2.9.4 landing,
    test host 2026-10-20): ``woof earth2`` had no ``--geog-root`` while
    ``woof go`` had one, so an Earth-2 nest could only read the default
    tree.
    """

    return parser.add_argument("--geog-root", type=Path, default=None,
                               metavar="DIR", help=help)


#: The variable that names one WPS_GEOG archive for every command.
WPS_GEOG_ENV = "GPUWM_WPS_GEOG"


def default_geog_root() -> Path:
    """The root fetch-geog stages into when ``--root`` is not given.

    ``$GPUWM_WPS_GEOG`` when it is set, otherwise
    ``$GPUWM_CASE_DATA_ROOT/WPS_GEOG`` -- the default ``geog_root`` in
    wizard-emitted configs and the path ``woof doctor`` checks -- with
    the same unset-variable fallback as every other case-data path
    (:func:`woof.case_data.case_data_root`).

    THE BREAKAGE THE VARIABLE PREVENTS (ArWen Global 0.4.0 second-account
    walk, 22 Nov 2026): on a shared host the second account exported
    ``GPUWM_WPS_GEOG`` at the archive the first account staged, which
    ``woof mesh``, gpuwm-global's statics and the static door already
    read, and ``woof fetch-geog`` ignored it and staged a second copy
    into that account's home: 2.7 GB fetched, 32 GB on disk.  The one
    variable now moves the default every reader and the stager share.
    """

    override = (os.environ.get(WPS_GEOG_ENV) or "").strip()
    if override:
        return Path(override).expanduser()

    from woof.case_data import case_data_root

    return case_data_root() / "WPS_GEOG"


def default_geog_root_reason() -> str:
    """Which setting chose :func:`default_geog_root`, for the line that
    names the root."""

    if (os.environ.get(WPS_GEOG_ENV) or "").strip():
        return f"${WPS_GEOG_ENV} chose it"
    return (f"the $GPUWM_CASE_DATA_ROOT/WPS_GEOG default every other command "
            f"reads; set ${WPS_GEOG_ENV} to use an archive that is already "
            "on this host")


def geog_root_from_tables(raw, *, base_dir: Path) -> Path:
    """The saved geography root, independent of the forcing source."""
    from woof.case_data import expand_path_variables

    value = raw.get("case_data", {}).get("geog_root")
    if value is None:
        value = raw.get("static", {}).get("geog_root")
    if value is None:
        return default_geog_root()
    if not isinstance(value, str) or not value.strip():
        raise ValueError("geog_root must be a non-empty path string")
    path = Path(expand_path_variables(value, "geog_root", str(base_dir))).expanduser()
    return (base_dir / path).resolve() if not path.is_absolute() else path.resolve()


def config_geog_root(config: Path) -> Path:
    """Resolve a configuration's geography root beside its TOML file."""
    import tomllib

    config = Path(config).resolve()
    raw = tomllib.loads(config.read_text(encoding="utf-8-sig"))
    return geog_root_from_tables(raw, base_dir=config.parent)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    return _rw_asset("hash", input=path)["sha256"]


def dataset_corpus(root: Path, dataset: str) -> tuple[int, int]:
    """``(regular file count, total bytes)`` of one installed dataset.

    A cheap stat walk: the tile trees run to gigabytes, so re-hashing
    them at every use is not a bar anybody would leave switched on.
    """

    files = 0
    total = 0
    for path in (root / dataset).rglob("*"):
        if path.is_file():
            files += 1
            total += path.stat().st_size
    return files, total


def installed_receipt(root: Path, dataset: str) -> dict | None:
    """What the local manifest says was installed for ``dataset``.

    Returns the ``{"files": n, "bytes": n}`` entry recorded when the
    dataset was extracted, or ``None`` when no manifest claims it (an
    install from before this receipt existed, or a directory some other
    tool staged).
    """

    manifest = _load_manifest(root)
    for entry in manifest.get("archives", {}).values():
        if not isinstance(entry, dict):
            continue
        datasets = entry.get("datasets")
        if not isinstance(datasets, dict):
            continue
        recorded = datasets.get(dataset)
        if (isinstance(recorded, dict)
                and isinstance(recorded.get("files"), int)
                and isinstance(recorded.get("bytes"), int)):
            return recorded
    return None


def validate_dataset_dir(root: Path, dataset: str, *,
                         check_receipt: bool = True,
                         children: tuple[str, ...] | None = None) -> tuple[bool, str]:
    """(ok, detail) for one staged dataset directory.

    The bar is doctor's own -- the directory exists and carries its WPS
    ``index`` file -- plus the index must actually parse
    (:func:`woof.static.geog.parse_index`), so a zero-byte or truncated
    index cannot pass, and it must declare a projection the reader can
    resolve (:func:`woof.static.geog.unsupported_projection_detail`),
    so a tree of projected tiles is named here rather than at dataset
    construction inside a run.

    And, when the local manifest recorded what was installed, the tile
    corpus must still match that receipt.  Index-only validation was the
    whole bar until now, which meant a directory whose *tiles* were
    corrupt, truncated, deleted or added to was classified valid beside
    an intact ``index`` and reused indefinitely -- fetch returned zero
    work and never looked at the manifest.  Comparing the file count and
    total byte count against the extraction receipt catches missing,
    extra and short tiles for the cost of a stat walk.  It does not
    catch a same-size mutation of a tile's contents: that needs a full
    content digest of a multi-gigabyte tree, which is a deliberate
    verification mode rather than something to run on every command.

    ``check_receipt=False`` asks for the historical index-only bar, for
    callers validating a tree they have just staged themselves.

    ``children`` judges only those folders of a container (a door that
    reads part of it, :func:`children_needed`); None judges every one.
    """

    directory = root / dataset
    if not directory.is_dir():
        return False, f"{directory} does not exist"
    try:
        subdirs = archive_for(dataset).index_subdirs
    except ValueError:
        subdirs = ()
    if children is not None and subdirs:
        subdirs = tuple(child for child in subdirs if child in children)
    # A single-dataset archive carries one index at the top; a container
    # archive carries one per declared child.  Every index named here has
    # to pass, so a container missing one child is a finding, not a pass
    # earned by its siblings.
    for index in ([directory / "index"] if not subdirs
                  else [directory / name / "index" for name in subdirs]):
        if not index.is_file():
            return False, f"{index.parent} lacks its WPS `index` file"
        try:
            from woof.static.geog import (parse_index,
                                           unsupported_projection_detail)
            parsed = parse_index(index)
            # parse_index defaults absent keys to None; a truncated or
            # foreign file "parses" vacuously, so require the fields no
            # real WPS index omits, and a decodable word size.
            absent = [key for key in ("dx", "dy", "known_lat", "known_lon",
                                      "wordsize", "tile_x", "tile_y")
                      if getattr(parsed, key) is None]
            if absent:
                return False, (f"{index} lacks required WPS index key(s): "
                               + ", ".join(absent))
            parsed.dtype  # noqa: B018 -- raises on an undecodable wordsize
            # A tree whose index declares a projection the reader cannot
            # resolve parses perfectly and is unreadable.  Name it here,
            # at the inventory every fetch door already consults, so it
            # is named before anything downloads or builds rather than
            # at dataset construction inside a run.  Same predicate the
            # reader raises on, so the two doors cannot disagree.
            projection_detail = unsupported_projection_detail(
                parsed.projection)
            if projection_detail is not None:
                return False, f"{index}: {projection_detail}"
        except Exception as error:  # any parse failure is the finding
            return False, f"{index} does not parse as a WPS index: {error}"
    if not check_receipt:
        return True, f"{directory} present, index parses"
    receipt = installed_receipt(root, dataset)
    if receipt is None:
        return True, (f"{directory} present, index parses (no local "
                      f"{GEOG_FETCH_MANIFEST_NAME} entry to check the "
                      "tile corpus against)")
    files, total = dataset_corpus(root, dataset)
    if (files, total) != (receipt["files"], receipt["bytes"]):
        return False, (
            f"{directory} no longer matches what "
            f"{GEOG_FETCH_MANIFEST_NAME} records was installed: "
            f"{files} files / {total:,} B on disk, "
            f"{receipt['files']} files / {receipt['bytes']:,} B recorded "
            "(a tile is missing, truncated, or added)")
    return True, (f"{directory} present, index parses, {files} tiles / "
                  f"{total:,} B match the recorded install")


def _quarantine(path: Path, progress, label: str) -> Path:
    """Move a refused file aside (never deleted, never reused).

    The name is proven free first: ``.rejected-<time_ns>`` on its own
    collides inside a clock tick, and ``os.replace`` onto the collision
    destroys the older evidence.
    """

    aside = fetch_guard.quarantine(path)
    progress(f"fetch-geog {label}: moved rejected file aside to "
             f"{aside.name}")
    return aside


# ---------------------------------------------------------------------------
# Download (resumable)
# ---------------------------------------------------------------------------

def _default_urlopen(request: Request):
    return urlopen(request, timeout=_TIMEOUT_S)


#: Sidecar recording which object a partial archive is a prefix OF.
_RESUME_SIDECAR_SUFFIX = ".fetch-resume.json"


def _resume_sidecar(dest: Path) -> Path:
    return dest.with_name(dest.name + _RESUME_SIDECAR_SUFFIX)


def _resume_identity(response, url: str) -> dict:
    headers = getattr(response, "headers", None)
    getter = headers.get if headers is not None else (lambda _key: None)
    return {
        "url": url,
        "etag": getter("ETag"),
        "last_modified": getter("Last-Modified"),
    }


def _partial_note(dest: Path, sidecar: Path, *, strict_size: bool) -> str:
    """What a failed transfer leaves, in the terms the next run acts on.

    Mirrors :func:`download_archive`'s own resume rule: a partial is
    resumed when a resume record binds it, or on the pinned path, where
    the exact size and SHA-256 pin catches any mixture; otherwise the
    next run sets it aside and starts again.  The old text promised a
    resume after every failure, including ones that left nothing on disk.
    """

    try:
        size = dest.stat().st_size
    except OSError:
        size = 0
    if size <= 0:
        return "nothing was downloaded, so a re-run starts from the beginning"
    if strict_size or sidecar.is_file():
        return (f"the partial file ({size:,} B) is kept and a re-run "
                "resumes from it")
    return (f"the partial file ({size:,} B) has no resume record, so a "
            "re-run sets it aside and downloads it from the start")


def _content_range_start(value: str) -> int | None:
    """The first byte a ``206`` says it is sending, or None."""

    text = (value or "").strip()
    if not text.lower().startswith("bytes "):
        return None
    span = text[6:].split("/", 1)[0].strip()
    first = span.split("-", 1)[0].strip()
    try:
        return int(first)
    except ValueError:
        return None


def _rw_asset(kind: str, *, on_progress=None, **options) -> dict:
    """Drive the existing Rust bridge; no transport or hashing in Python."""
    from woof.rustwx_fetch import find_fetch_bin, fetch_remedy, probe_fetch_bin, _run
    binary = find_fetch_bin()
    if binary is None:
        raise GeogFetchError("rw_fetch is missing; static downloads cannot be "
                             "verified and published through Rust. " + fetch_remedy())
    ok, evidence = probe_fetch_bin(binary)
    if not ok:
        raise GeogFetchError(evidence)
    command = [os.fspath(binary), kind]
    for name, value in options.items():
        command.extend(["--" + name.replace("_", "-"), str(value)])
    try:
        return _run(command, what=kind, on_progress=on_progress)
    except (RuntimeError, OSError) as error:
        raise GeogFetchError(str(error)) from error


def download_archive(url: str, dest: Path, *, expected_bytes: int,
                     progress, label: str, strict_size: bool = True,
                     urlopen_fn=_default_urlopen,
                     report_every_bytes: int | None = None,
                     expected_sha256: str | None = None,
                     offset: int | None = None) -> dict | None:
    """Default transport: bounded Rust range GETs with an in-stream pin.

    ``offset`` takes only the ``expected_bytes`` that start there in a longer
    file; the pin is then theirs."""
    # Retain the explicit injected legacy transport for pre-existing callers.
    # Production callers always supply the hash and use the Rust door.
    if urlopen_fn is not _default_urlopen:
        return _download_archive_serial(
            url, dest, expected_bytes=expected_bytes, progress=progress,
            label=label, strict_size=strict_size, urlopen_fn=urlopen_fn,
            report_every_bytes=report_every_bytes)
    if not strict_size:
        raise GeogFetchError(f"{label}: --allow-upstream-drift is refused by "
                             "the pinned static transport; unpinned geography "
                             "would change the prepared fields under the same dataset version")
    if expected_sha256 is None:
        raise GeogFetchError(f"{label}: no SHA-256 pin was supplied; "
                             "unverified geography would change the prepared run")
    if dest.exists():
        try:
            return _rw_asset("hash", input=dest, bytes=expected_bytes,
                             sha256=expected_sha256)
        except GeogFetchError:
            _quarantine(dest, progress, label)
    with span("prep.geog.fetch", attrs={"bytes": expected_bytes,
                                       "datasets": [label]}):
        try:
            record = _rw_asset("asset", url=url, output=dest,
                               bytes=expected_bytes, sha256=expected_sha256,
                               **({} if offset is None else {"offset": offset}),
                               on_progress=lambda received, total: progress(
                                   f"fetch-geog {label}: {received:,} of {total or expected_bytes:,} B"))
        except GeogFetchError as error:
            raise GeogFetchError(f"{label}: {url}: {error}") from error
    progress(f"fetch-geog {label}: pin-verified {record['bytes']:,} B through rw_fetch")
    return record


def _download_archive_serial(url: str, dest: Path, *, expected_bytes: int,
                     progress, label: str, strict_size: bool = True,
                     urlopen_fn=_default_urlopen,
                     report_every_bytes: int | None = None) -> None:
    """Download ``url`` to ``dest`` with Range resume and a size bar.

    ``report_every_bytes`` adds a progress line each time the file grows
    past another multiple of it (a single file of a gigabyte or more is
    minutes of silence otherwise); ``None`` keeps the start and end lines
    only.

    A ``dest`` left by an interrupted run resumes from its byte count
    (both NCAR and the mirror serve ranges).  A server that ignores the
    Range header restarts cleanly.  With ``strict_size`` (the pinned
    path) the final size must equal ``expected_bytes`` -- a mismatch
    refuses and quarantines rather than handing a short file to the
    hash check with a confusing story.  ``--allow-upstream-drift``
    turns ``strict_size`` off, deferring to the verify step's sanity
    band (a republished archive rarely keeps its byte count).

    Resume is bound to an *object*, not just to a byte count.  A partial
    file used to be resumed from its length alone: nothing checked that
    the bytes about to be appended came from the same URL, the same
    version, or even the requested offset, so a republished or
    reconfigured upstream could produce a chimera stitched out of two
    generations.  The exact pin normally catches that; under
    ``--allow-upstream-drift`` -- where the size band *is* the whole
    integrity policy -- a same-size chimera passed.  Now the first
    response's identity (URL, ``ETag``, ``Last-Modified``) is recorded
    in a sidecar, a resume must match it and is sent with ``If-Range``,
    and a ``206`` whose ``Content-Range`` does not start at the
    requested offset is refused.  A mismatch restarts from zero after
    setting the partial aside; nothing is deleted.
    """

    offset = dest.stat().st_size if dest.exists() else 0
    sidecar = _resume_sidecar(dest)
    recorded: dict = {}
    if offset:
        try:
            loaded = json.loads(sidecar.read_text(encoding="utf-8"))
            recorded = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            recorded = {}
        bound_to_another = bool(recorded) and recorded.get("url") != url
        # A partial with no record at all is either a pre-1.1.3 resume
        # or something else's file.  On the pinned path the exact
        # size+SHA-256 pin is a complete integrity policy and catches any
        # mixture, so such a partial is still worth resuming.  Under
        # --allow-upstream-drift there is no pin -- the size band IS the
        # policy, and a same-size chimera passes it -- so an unbound
        # partial has to start again.
        unbound_and_unpinned = not recorded and not strict_size
        if bound_to_another or unbound_and_unpinned:
            progress(
                f"fetch-geog {label}: the partial archive on disk is not a "
                f"recorded prefix of {url} "
                + (f"(it was recorded against {recorded.get('url')!r})"
                   if bound_to_another else
                   "(no resume record, and --allow-upstream-drift has no "
                   "pin to catch a mixed archive)")
                + "; setting it aside and downloading from the start")
            _quarantine(dest, progress, label)
            sidecar.unlink(missing_ok=True)
            offset = 0
            recorded = {}
    if strict_size and offset > expected_bytes:
        _quarantine(dest, progress, label)
        sidecar.unlink(missing_ok=True)
        offset = 0
        recorded = {}
    if strict_size and offset == expected_bytes:
        return
    headers = {"User-Agent": _USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
        validator = recorded.get("etag") or recorded.get("last_modified")
        if validator:
            # If the object changed, the server answers 200 with the whole
            # new body and the restart below is taken -- which is exactly
            # the outcome wanted, decided by the origin rather than
            # guessed at here.
            headers["If-Range"] = validator
        progress(f"fetch-geog {label}: resuming at "
                 f"{offset / (1024 * 1024):.1f} MiB")
    request = Request(url, headers=headers)
    started = time.perf_counter()
    try:
        with urlopen_fn(request) as response:
            status = getattr(response, "status", 200)
            if offset and status == 206:
                response_headers = getattr(response, "headers", None)
                raw_range = ("" if response_headers is None
                             else response_headers.get("Content-Range") or "")
                start = _content_range_start(raw_range)
                if start != offset:
                    raise GeogResumeRefused(
                        f"{label}: resume asked for bytes {offset}- and the "
                        f"server answered 206 with Content-Range "
                        f"{raw_range!r}, which does not start there; the "
                        "partial file is kept and untouched -- move it "
                        "aside and re-run to download from the start")
            mode = "ab" if (offset and status == 206) else "wb"
            if offset and status != 206:
                progress(f"fetch-geog {label}: server ignored the resume "
                         "range (or the object changed); restarting the "
                         "download")
                recorded = {}
            if not recorded:
                try:
                    fetch_guard.atomic_write_text(
                        sidecar,
                        json.dumps(_resume_identity(response, url),
                                   indent=2, sort_keys=True) + "\n",
                        tag="geog")
                except OSError as error:
                    raise fetch_guard.LocalWriteFailed(
                        sidecar, error) from error
            on_bytes = None
            if report_every_bytes:
                base = offset if mode == "ab" else 0
                said = {"step": base // report_every_bytes}

                def on_bytes(written: int) -> None:
                    total = base + written
                    step = total // report_every_bytes
                    if step > said["step"]:
                        said["step"] = step
                        progress(
                            f"fetch-geog {label}: {total / 2**20:,.0f} of "
                            f"{expected_bytes / 2**20:,.0f} MiB "
                            f"({100.0 * total / expected_bytes:.0f}%)")
            fetch_guard.receive(response, dest, mode,
                                block_bytes=_BLOCK_BYTES, on_bytes=on_bytes)
    except fetch_guard.LocalWriteFailed as failure:
        # Caught before the network handlers below: a folder Windows
        # will not write into used to be reported as "download failed
        # from https://huggingface.co/...; the partial file is kept and a
        # re-run resumes" when nothing had been written, the mirror was
        # fine and every re-run failed the same way.
        raise GeogFetchError(fetch_guard.local_write_refusal(
            label, failure.path, failure.error,
            _partial_note(dest, sidecar, strict_size=strict_size))
        ) from failure.error
    except HTTPError as error:
        hint = ""
        # HF answers 401 for a repo that does not exist (or is private
        # to anonymous callers), 404 for a missing file in a live repo.
        if error.code in (401, 403, 404) and "huggingface.co" in url:
            hint = ("  (the mirror archive is absent -- if the mirror "
                    "repo is not published yet, use --source ncar)")
        raise GeogFetchError(
            f"{label}: HTTP {error.code} from {url}{hint}; "
            + _partial_note(dest, sidecar, strict_size=strict_size)
        ) from error
    except (URLError, OSError, TimeoutError) as error:
        raise GeogFetchError(
            f"{label}: download failed from {url}: {error}; "
            + _partial_note(dest, sidecar, strict_size=strict_size)
        ) from error
    size = dest.stat().st_size
    if strict_size and size != expected_bytes:
        _quarantine(dest, progress, label)
        sidecar.unlink(missing_ok=True)
        raise GeogFetchError(
            f"{label}: downloaded {size:,} B from {url}, expected "
            f"{expected_bytes:,} B; the file was moved aside -- re-run "
            "to fetch fresh (if this repeats, the upstream archive has "
            "changed; see --allow-upstream-drift)")
    # The archive is whole: the resume record has nothing left to bind.
    sidecar.unlink(missing_ok=True)
    seconds = time.perf_counter() - started
    rate = (size - offset) / (1024 * 1024) / seconds if seconds > 0 else 0.0
    progress(f"fetch-geog {label}: {dest.name} {size:,} B in "
             f"{seconds:.1f} s ({rate:.1f} MiB/s)")


def verify_archive(dest: Path, *, expected_sha256: str, expected_bytes: int,
                   source: str, allow_drift: bool, progress,
                   label: str) -> tuple[str, bool]:
    """(observed sha256, pinned?) for a completely downloaded archive.

    Pinned means the bytes match the packaged pin.  A mismatch refuses
    (quarantining the file) unless ``--allow-upstream-drift`` was given
    for an NCAR download whose size stays inside
    :data:`DRIFT_SIZE_BAND`; the mirror is our own publication, so
    drift there is corruption by definition and is never acceptable.
    """

    observed = sha256_file(dest)
    if observed == expected_sha256:
        return observed, True
    if source == "ncar" and allow_drift:
        size = dest.stat().st_size
        low = int(expected_bytes * DRIFT_SIZE_BAND[0])
        high = int(expected_bytes * DRIFT_SIZE_BAND[1])
        if not low <= size <= high:
            _quarantine(dest, progress, label)
            raise GeogFetchError(
                f"{label}: --allow-upstream-drift refused: {size:,} B is "
                f"outside the sanity band [{low:,}, {high:,}] around the "
                "pinned size -- that is an error page or truncation, not "
                "a republished dataset")
        progress(f"fetch-geog {label}: WARNING: accepting UNPINNED bytes "
                 f"under --allow-upstream-drift (sha256 {observed[:12]}..., "
                 f"pin {expected_sha256[:12]}...); recorded as unpinned in "
                 f"{GEOG_FETCH_MANIFEST_NAME}")
        return observed, False
    _quarantine(dest, progress, label)
    if source == "hf":
        raise GeogFetchError(
            f"{label}: sha256 {observed[:12]}... does not match the pin "
            f"{expected_sha256[:12]}... -- the mirror serves exactly the "
            "pinned bytes, so this is a corrupted transfer; the file was "
            "moved aside, re-run to fetch fresh")
    raise GeogFetchError(
        f"{label}: sha256 {observed[:12]}... does not match the pin "
        f"{expected_sha256[:12]}... computed from NCAR's bytes on "
        "2026-07-29.  Either the transfer corrupted (re-run fetches "
        "fresh; the mismatched file was moved aside) or NCAR republished "
        "the archive.  --source hf serves the pinned bytes; "
        "--allow-upstream-drift accepts NCAR's new bytes and records "
        "them as unpinned")


# ---------------------------------------------------------------------------
# Extraction (safe members only, staged then atomically placed)
# ---------------------------------------------------------------------------

def _safe_member(member: tarfile.TarInfo, datasets: tuple[str, ...],
                 archive_name: str) -> tuple[str, str] | None:
    """(dataset, relative path to extract) for a member, or None to skip.

    Only plain files and directories whose paths are relative, ``..``
    free, and rooted in a requested dataset directory are extracted;
    anything else (symlink, device, absolute path, traversal) is
    refused loudly -- these archives contain nothing of the sort, so
    their presence means a corrupted or hostile archive.

    The per-dataset tarballs carry their dataset directory at the top
    level (``soiltemp_1deg/index``); the mandatory bundle nests
    everything under one ``WPS_GEOG/`` directory
    (``WPS_GEOG/soiltemp_1deg/index`` -- verified by walking the
    archive).  Both shapes land identically: the extracted path always
    starts at the dataset directory.
    """

    name = member.name
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if name.startswith(("/", "\\")) or ".." in parts or ":" in name:
        raise GeogFetchError(
            f"{archive_name} contains an unsafe member path {name!r}; "
            "refusing to extract")
    if not parts:
        return None
    if not (member.isfile() or member.isdir()):
        raise GeogFetchError(
            f"{archive_name} contains a non-regular member {name!r} "
            f"(type {member.type!r}); refusing to extract")
    # NCAR packed the mandatory bundle on macOS: it carries AppleDouble
    # ``._*`` sidecars (212 B resource-fork remnants) beside every
    # directory and tile.  They are not data; skipping them makes the
    # bundle and per-dataset routes produce byte-identical trees.
    if parts[-1].startswith("._") or parts[-1] == ".DS_Store":
        return None
    if parts[0] in datasets:
        return parts[0], "/".join(parts)
    if len(parts) > 1 and parts[0] == "WPS_GEOG" and parts[1] in datasets:
        return parts[1], "/".join(parts[1:])
    return None


def _extraction_staging(root: Path) -> Path:
    """The folder one extraction stages into, beside what it publishes.

    Compact for the reason :func:`woof.fetch_guard._staging_path` is:
    every staged tile sits one folder deeper than where it lands, and the
    old ``.fetch-geog-extract-<time_ns>`` put the deepest WRF tile 101
    characters below the geography folder against 61 once published.
    """

    return root / f"{ARCHIVE_SUBDIR}-{fetch_guard._staging_token()}"


def extract_datasets(archive: Path, root: Path, datasets: tuple[str, ...],
                     *, progress, label: str) -> dict[str, dict]:
    """Native codec and safe Rust tar reader, then validated atomic rename."""
    tmp = _extraction_staging(root)
    with span("prep.geog.unpack", attrs={"bytes": archive.stat().st_size,
                                        "datasets": list(datasets)}):
        try:
            counts = _rw_asset("unpack", input=archive, output=tmp,
                               datasets=",".join(datasets))
            for dataset in datasets:
                ok, detail = validate_dataset_dir(tmp, dataset, check_receipt=False)
                if not ok:
                    raise GeogFetchError(f"{label}: {detail}; incomplete tiles must not be published")
            for dataset in datasets:
                final = root / dataset
                if final.exists():
                    _quarantine(final, progress, label)
                os.replace(tmp / dataset, final)
                progress(f"fetch-geog {label}: staged {final} ({counts[dataset]['bytes']:,} B)")
            return counts
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)


def _extract_datasets_serial(archive: Path, root: Path, datasets: tuple[str, ...],
                     *, progress, label: str) -> dict[str, dict]:
    """Extract ``datasets`` from ``archive`` into ``root``.

    Members stream into a temporary directory beside the target; each
    completed dataset must carry a parsing ``index`` before it is
    renamed into place, so ``root`` never holds a half-extracted or
    index-less dataset directory.  Returns per-dataset
    ``{"files": n, "bytes": n}``.

    A write this computer refuses (a folder too deep for Windows, a full
    disk) removes the half-extracted staging tree, keeps the verified
    archive, and says which path failed and by how many characters.
    """

    tmp = _extraction_staging(root)
    counts: dict[str, dict] = {name: {"files": 0, "bytes": 0}
                               for name in datasets}
    started = time.perf_counter()
    try:
        try:
            tmp.mkdir(parents=True)
        except OSError as error:
            raise fetch_guard.LocalWriteFailed(tmp, error) from error
        with tarfile.open(archive, "r:*") as tar:
            for member in tar:
                placed = _safe_member(member, datasets, archive.name)
                if placed is None:
                    continue
                dataset, relative = placed
                target = tmp / relative
                if member.isdir():
                    try:
                        target.mkdir(parents=True, exist_ok=True)
                    except OSError as error:
                        raise fetch_guard.LocalWriteFailed(
                            target, error) from error
                    continue
                source = tar.extractfile(member)
                if source is None:
                    raise GeogFetchError(
                        f"{archive.name}: unreadable member {member.name}")
                # Only the writes are this computer's; a read that fails
                # is the archive, and keeps reaching its own handling.
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    sink = target.open("wb")
                except OSError as error:
                    source.close()
                    raise fetch_guard.LocalWriteFailed(
                        target, error) from error
                with source, sink:
                    while block := source.read(_BLOCK_BYTES):
                        try:
                            sink.write(block)
                        except OSError as error:
                            raise fetch_guard.LocalWriteFailed(
                                target, error) from error
                counts[dataset]["files"] += 1
                counts[dataset]["bytes"] += member.size
    except tarfile.TarError as error:
        raise GeogFetchError(
            f"{label}: {archive.name} failed to extract: {error} -- "
            "the archive is corrupt; move it aside and re-run") from error
    except fetch_guard.LocalWriteFailed as failure:
        # The half-extracted tree is this run's own and worth nothing;
        # left behind, every retry would add another beside it.
        shutil.rmtree(tmp, ignore_errors=True)
        raise GeogFetchError(fetch_guard.local_write_refusal(
            label, failure.path, failure.error,
            f"the verified archive is kept at {archive}")
        ) from failure.error

    for dataset in datasets:
        staged = tmp / dataset
        # Index-only here on purpose: this tree was just written by this
        # process and no receipt describes it yet -- the corpus check
        # belongs to the reuse path, against the receipt published below.
        ok, detail = validate_dataset_dir(tmp, dataset, check_receipt=False)
        if not ok:
            raise GeogFetchError(
                f"{label}: extracted dataset failed validation: {detail} "
                f"(staged under {tmp}, left for inspection)")
        final = root / dataset
        if final.exists():
            _quarantine(final, progress, label)
        os.replace(staged, final)
        progress(f"fetch-geog {label}: staged {final} "
                 f"({counts[dataset]['files']} files, "
                 f"{counts[dataset]['bytes']:,} B) in "
                 f"{time.perf_counter() - started:.1f} s")
    try:
        tmp.rmdir()  # only ever empty on success
    except OSError:
        pass
    return counts


# ---------------------------------------------------------------------------
# Local manifest
# ---------------------------------------------------------------------------

def _load_manifest(root: Path) -> dict:
    path = root / GEOG_FETCH_MANIFEST_NAME
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (isinstance(payload, dict)
                    and payload.get("schema") == GEOG_FETCH_MANIFEST_SCHEMA
                    and isinstance(payload.get("archives"), dict)):
                return payload
        except (ValueError, UnicodeDecodeError, OSError):
            pass
    return {"schema": GEOG_FETCH_MANIFEST_SCHEMA, "archives": {}}


def _write_manifest(root: Path, payload: dict) -> Path:
    payload["updated"] = datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")
    return fetch_guard.atomic_write_text(
        root / GEOG_FETCH_MANIFEST_NAME,
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        tag="geog")


def publish_archive_entry(root: Path, filename: str, entry: dict) -> Path:
    """Record one installed archive in the manifest, immediately.

    Two defects closed at once, and both need the read to happen here
    rather than at the start of the run.

    *Provenance survived nothing.*  Entries used to accumulate in memory
    and be published once, after every archive, and the verified archive
    was normally deleted before that.  A kill between the directory
    install and the final write lost the only record of where those
    tiles came from -- and the rerun classified the directory valid and
    returned before it could rebuild the entry.  Publishing per archive
    means the receipt is never further behind the disk than one archive.

    *Concurrent fetches lost each other's updates.*  Two processes each
    loaded the manifest at startup and each replaced it with its own
    version, so whichever finished last dropped the other's datasets
    while both directories sat installed and unrecorded.  Re-reading the
    canonical manifest here, under the geog-root lock, merges instead.
    """

    with fetch_guard.hold("fetch-geog", root):
        manifest = _load_manifest(root)
        manifest["archives"][filename] = entry
        return _write_manifest(root, manifest)


PRODUCED_PROVENANCE_NAME = "PROVENANCE.json"
PRODUCED_PROVENANCE_SCHEMA = "arwen.geog-produced-dataset.v1"


def _published(root: Path, dataset: str, provenance: dict):
    """The fetch engine's ``(manifest key, entry, None, label, 1)`` for a dataset now in place."""
    files, total = dataset_corpus(root, dataset)
    entry = {key: provenance[key] for key in ("producer", "source", "licence", "attribution", "request", "sha256")}
    entry |= {"datasets": {dataset: {"files": files, "bytes": total}},
              "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    return f"produced:{dataset}", entry, None, dataset, 1


def stage_shipped_dataset(root: Path, dataset: str, *, progress=print):
    """Copy the finished dataset this package carries into ``root``; None when the package has none.

    Its ``PROVENANCE.json`` names the source, licence, attribution and tile hashes; every file is checked against
    those hashes before the folder is renamed into place."""
    shipped = SHIPPED_GEOG / dataset
    if not (shipped / PRODUCED_PROVENANCE_NAME).is_file():
        return None
    provenance = json.loads((shipped / PRODUCED_PROVENANCE_NAME).read_text(encoding="utf-8"))
    work = root / ARCHIVE_SUBDIR / f"{dataset}.produce"
    shutil.rmtree(work, ignore_errors=True)
    copied = work / dataset
    copied.mkdir(parents=True)
    for name in (*provenance["sha256"], PRODUCED_PROVENANCE_NAME):
        shutil.copyfile(shipped / name, copied / name)
    for name, digest in provenance["sha256"].items():
        if sha256_file(copied / name) != digest:
            raise GeogFetchError(f"{shipped / name} does not match its recorded sha256; reinstall woof")
    target = root / dataset
    if target.exists():
        _quarantine(target, progress, dataset)
    os.replace(copied, target)
    shutil.rmtree(work, ignore_errors=True)
    progress(f"fetch-geog {dataset}: copied from this package ({provenance['source']})")
    return _published(root, dataset, provenance)


def produce_dataset(root: Path, dataset: str, *, progress=print):
    """Build a :data:`GEOG_PRODUCERS` dataset into ``root`` from its source.

    Only for ``--rebuild-soil-temperature``, or a package without the finished copy
    (:func:`stage_shipped_dataset`).

    The native reader (``rw_zarr <command>``) reads the public source,
    reduces it and writes the WPS tiles and index; this function only
    writes its request, relays its progress, records its receipt with the
    source's licence and attribution in ``<dataset>/PROVENANCE.json`` (the
    WPS readers open tiles by name, so the extra file is inert), and
    moves the finished directory into place in one rename.  Returns the
    ``(manifest key, entry, None, label, 1)`` tuple the fetch engine
    publishes, so the dataset is receipted and re-validated exactly like
    a downloaded one.
    """

    import subprocess

    from woof.zarr_bridge import resolve_zarr_bin

    archive = archive_for(dataset)
    producer = GEOG_PRODUCERS[archive.producer]
    work = root / ARCHIVE_SUBDIR / f"{dataset}.produce"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    request_path = work / "request.json"
    request_path.write_text(json.dumps(producer.request, indent=2,
                                       sort_keys=True) + "\n",
                            encoding="utf-8")
    built = work / dataset
    executable = resolve_zarr_bin()
    progress(f"fetch-geog {dataset}: building from {producer.source}; "
             f"{producer.licence}")
    started = time.monotonic()
    process = subprocess.Popen(
        [os.fspath(executable), producer.command, os.fspath(request_path),
         os.fspath(built)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    tail: list[str] = []
    assert process.stderr is not None and process.stdout is not None
    for line in process.stderr:
        line = line.rstrip()
        tail = (tail + [line])[-20:]
        progress(f"fetch-geog {dataset}: {line}")
    stdout = process.stdout.read()
    if process.wait():
        raise GeogFetchError(f"building {dataset} failed: "
                             + " | ".join(tail))
    receipt = json.loads(stdout)
    if receipt.get("schema") != "arwen.geog-soiltemp-climatology.v1":
        raise GeogFetchError(f"building {dataset}: the native reader "
                             "returned an unknown receipt schema")
    produced_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tiles = {path.name: sha256_file(path) for path in sorted(built.iterdir())}
    provenance = {
        "schema": PRODUCED_PROVENANCE_SCHEMA, "dataset": dataset,
        "producer": archive.producer, "source": producer.source,
        "licence": producer.licence, "attribution": producer.attribution,
        "request": producer.request, "receipt": receipt,
        "sha256": tiles, "produced_at": produced_at,
        "wall_s": round(time.monotonic() - started, 1),
    }
    (built / PRODUCED_PROVENANCE_NAME).write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    target = root / dataset
    if target.exists():
        _quarantine(target, progress, dataset)
    os.replace(built, target)
    shutil.rmtree(work, ignore_errors=True)
    out = receipt.get("output", {})
    progress(f"fetch-geog {dataset}: built in {provenance['wall_s']} s, "
             f"{out.get('land_cells')} land cells, "
             f"{out.get('min_k', 0):.2f}..{out.get('max_k', 0):.2f} K")
    return _published(root, dataset, provenance)


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------

def _print_listing(datasets: tuple[str, ...], source: str,
                   root: Path, *, explain: bool = False,
                   children: dict[str, tuple[str, ...]] | None = None) -> None:
    # The total is what a fetch of this root would DOWNLOAD, so it sums
    # the datasets marked "needed" and nothing else -- the same skip
    # decision fetch_geog takes.  It used to sum every requested dataset
    # whether staged or not, so a fully staged root listed seven "staged"
    # rows and then ended "total 1.21 GiB download": a figure for a
    # download that would not happen.
    total_archive = 0
    total_extracted = 0
    needed = 0
    print(f"fetch-geog: root {root}")
    print(f"fetch-geog: source {source} "
          f"({archive_url('<archive>', source)})")
    for name in datasets:
        archive = archive_for(name)
        part = (children or {}).get(name)
        download, unpacked = part_sizes(name, part)
        ok, _ = validate_dataset_dir(root, name, children=part)
        if not ok:
            needed += 1
            total_archive += download
            total_extracted += unpacked
        state = "staged" if ok else "needed"
        if archive.producer:
            producer = GEOG_PRODUCERS[archive.producer]
            print(f"  {state}  {name}: in this package, no download; from {producer.source}; {producer.licence}")
            continue
        # The host the fetch itself will use (stage_one's choice), so the
        # plan names the URL the download will actually open.
        actual_source = archive.download_source or (
            source if source in archive.available_sources
            else archive.available_sources[0])
        source_note = (f"; {actual_source} only, absent from mirror"
                       if actual_source != source else f"; source {source}")
        what = (f"{', '.join(part)} of {archive.filename}, by byte range" if part
                else archive.filename)
        print(f"  {state}  {name}: {what} "
              f"{download / (1024 * 1024):.1f} MiB "
              f"(~{unpacked / (1024 * 1024):.0f} MiB "
              f"unpacked){source_note}")
        if archive.licence_hold:
            print(f"           held out of the default geography: "
                  f"{archive.licence_hold}")
        if explain:
            needed_by = ", ".join(archive.required_by) or "no door by default"
            optional = (f"; optional for {', '.join(archive.optional_for)}"
                        if archive.optional_for else "")
            print(f"           required by: {needed_by}{optional}"
                  f"; from {archive_url(archive.filename, actual_source)}")
    if not needed:
        print(f"fetch-geog: all {len(datasets)} requested dataset(s) are "
              "staged; nothing to download")
        return
    # Each total carries the decimal GB figure beside the GiB one: --help
    # states sizes in GB (size_phrase), and the same bytes read as two
    # different numbers on two surfaces of one command.
    print(f"fetch-geog: total {total_archive / (1024 ** 3):.2f} GiB "
          f"download ({total_archive / 1e9:.2f} GB), "
          f"~{total_extracted / (1024 ** 3):.1f} GiB unpacked "
          f"({total_extracted / 1e9:.1f} GB) "
          f"for the {needed} of {len(datasets)} dataset(s) still needed; "
          f"bundle alternative {MANDATORY_BUNDLE_BYTES / (1024 ** 3):.2f} "
          f"GiB download ({MANDATORY_BUNDLE_BYTES / 1e9:.2f} GB) "
          "(--bundle, NCAR only)")


def _human_size(n: int) -> str:
    """``4096`` -> ``'4.0 KiB'``; adaptive binary units, one decimal."""
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.0f} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")  # pragma: no cover


def _bytes_label(n: int) -> str:
    """Exact bytes first (they match Content-Length sums), human after."""
    exact = f"{n:,} B"
    return exact if n < 1024 else f"{exact} (~{_human_size(n)})"


def _share_with_root_group(folder: Path, root: Path) -> None:
    """Give ``folder`` the group write and setgid bits a shared ``root`` has.

    A geography root shared through a group (DATA.md, "A host shared by
    several accounts") is group-writable; the download folder fetch-geog
    makes inside it under umask 022 was not, so the next account of the
    group could not stage a dataset there.  Only the folder's owner can
    change its mode, and a folder of another account is left as it is (the
    check before any download names it).  No-op on Windows.
    """

    if os.name != "posix":
        return
    try:
        root_mode = root.stat().st_mode
        info = folder.stat()
        if not root_mode & 0o020 or info.st_uid != os.geteuid():
            return
        wanted = info.st_mode | 0o070 | (root_mode & 0o2000)
        if wanted != info.st_mode:
            folder.chmod(wanted & 0o7777)
    except OSError:
        return


def fetch_geog(*, root: Path, datasets: tuple[str, ...], source: str,
               bundle: bool = False, keep_archives: bool = False,
               allow_drift: bool = False, rebuild: bool = False, progress=print,
               urlopen_fn=_default_urlopen,
               children: dict[str, tuple[str, ...]] | None = None) -> int:
    """Stage ``datasets`` under ``root``; the fetch-geog engine.

    Returns the count of datasets newly staged (0 = everything was
    already present and valid).  ``rebuild`` builds each produced dataset
    from its source again, staged or not, instead of copying the package's.
    ``children`` (:func:`parse_children`) stages only those folders of a
    container, by byte range.

    One writer per geog root: the classification, the archive
    downloads, the extractions and every manifest publication run under
    an exclusive OS lock, so two concurrent ``fetch-geog`` runs cannot
    quarantine each other's freshly installed directories or race on the
    same archive path.
    """

    root.mkdir(parents=True, exist_ok=True)
    with fetch_guard.hold("fetch-geog", root, progress=progress):
        return _fetch_geog_locked(
            root=root, datasets=datasets, source=source, bundle=bundle,
            keep_archives=keep_archives, allow_drift=allow_drift, rebuild=rebuild,
            progress=progress, urlopen_fn=urlopen_fn, children=children)


# GMTED EAST OF 180.  The WPS_GEOG GMTED2010 30" terrain stores 0 m on land
# in the strip east of 180 degrees (tile column 21601-22800, 180 to 190 E):
# all of Taveuni east of the line (1,127 pixels; Vanua Levu just west of it
# reaches 870 m), and land in the Lau group, Tonga, the Aleutians, Chukotka
# and the Chatham Islands.  Every static built from the tiles -- the WRF
# route, the MPAS/hex route, the gravity-wave-drag statistics -- had a flat
# island there.  The repair is a table, not a code path per reader: each such
# pixel (MODIS 20-class land, GMTED 0 m) gets the mean Copernicus GLO-30 height
# of its 30" cell, from a shipped patch (data/geog_repairs, built by
# tools/build_gmted_e180_patch.py), written into the tiles once per geography
# root, so every reader of the tiles reads the island.  Same-size rewrite: the
# install receipt's file and byte counts still hold.  GPUWM_GEOG_SEAM_REPAIR=off
# reads the tiles as stored (WPS geogrid parity), as for the land-use seam.
GMTED_DATASET = "topo_gmted2010_30s"
GMTED_E180_PATCH = Path(__file__).resolve().parent / "data" / "geog_repairs" / "gmted2010_e180_glo30.npz"
GMTED_E180_MARK = ".topo_gmted2010_30s.e180-glo30-v1"


def repair_gmted_east_of_180(root: Path, *, progress=print) -> int:
    """Write the GMTED EAST OF 180 patch into ``root``'s GMTED tiles, once.

    Returns the number of terrain pixels written (0 when already repaired, off,
    absent, or the tiles are not the layout the patch was made for)."""
    import numpy as np

    directory = root / GMTED_DATASET
    mark = root / GMTED_E180_MARK
    if os.environ.get("GPUWM_GEOG_SEAM_REPAIR", "").strip().lower() in ("off", "0", "no", "false"):
        return 0
    if mark.is_file() or not (directory / "index").is_file() or not GMTED_E180_PATCH.is_file():
        return 0
    from woof.static.geog import parse_index
    idx = parse_index(directory / "index")
    layout = (idx.wordsize == 2 and idx.tile_x == 1200 and idx.tile_y == 1200
              and abs(idx.dx - 1 / 120) < 1e-7 and abs(idx.dy - 1 / 120) < 1e-7
              and abs(idx.known_lon - 0.004166667) < 1e-6 and abs(idx.known_lat + 89.99583) < 1e-5
              and (idx.known_x, idx.known_y) == (1.0, 1.0))
    if not layout:
        progress(f"fetch-geog {GMTED_DATASET}: not the 43200 x 21600 layout from 0 E the east-of-180 "
                 "repair was made for; read as stored")
        return 0
    patch = np.load(GMTED_E180_PATCH)
    xs, ys, hs = patch["x"].astype(np.int64), patch["y"].astype(np.int64), patch["h"].astype(np.int16)
    b = int(idx.tile_bdr or 0)
    side = (1200 + 2 * b)
    dtype = (">" if idx.endian != "little" else "<") + "i2"
    written = 0
    # every tile whose interior or border holds a patched pixel
    tiles: dict[tuple[int, int], list[int]] = {}
    for i, (x, y) in enumerate(zip(xs, ys)):
        for tx in {(x - 1 - d) // 1200 for d in (-b, 0, b)}:
            for ty in {(y - 1 - d) // 1200 for d in (-b, 0, b)}:
                c, r = x - (tx * 1200 + 1) + b, y - (ty * 1200 + 1) + b
                if 0 <= c < side and 0 <= r < side:
                    tiles.setdefault((tx, ty), []).append(i)
    for (tx, ty), idxs in sorted(tiles.items()):
        name = f"{tx * 1200 + 1:05d}-{tx * 1200 + 1200:05d}.{ty * 1200 + 1:05d}-{ty * 1200 + 1200:05d}"
        path = directory / name
        if not path.is_file() or path.stat().st_size != side * side * 2:
            continue
        a = np.fromfile(path, dtype).reshape(side, side)
        sel = np.asarray(idxs)
        c = xs[sel] - (tx * 1200 + 1) + b
        r = ys[sel] - (ty * 1200 + 1) + b
        change = a[r, c] == 0              # only what the source stored as 0 m
        if not change.any():
            continue
        a[r[change], c[change]] = hs[sel][change]
        part = path.with_name(path.name + ".e180-part")
        a.astype(dtype).tofile(part)
        os.replace(part, path)
        written += int(change.sum())
    mark.write_text(json.dumps({"patch": GMTED_E180_PATCH.name, "pixels": int(xs.size), "written": written,
                                "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}) + "\n")
    progress(f"fetch-geog {GMTED_DATASET}: east of 180 degrees, {written} land pixels stored as 0 m now carry "
             "their Copernicus GLO-30 height (Taveuni, Lau, Tonga, the Aleutians, Chukotka; "
             "GPUWM_GEOG_SEAM_REPAIR=off reads the tiles as stored)")
    return written


def _fetch_geog_locked(*, root: Path, datasets: tuple[str, ...], source: str,
                       bundle: bool, keep_archives: bool, allow_drift: bool,
                       progress, urlopen_fn, rebuild: bool = False,
                       children: dict[str, tuple[str, ...]] | None = None) -> int:
    """The fetch-geog engine, with the geog-root lock already held."""

    children = {} if bundle else dict(children or {})
    needed: list[str] = []
    for name in datasets:
        ok, detail = validate_dataset_dir(root, name, children=children.get(name))
        if ok and not (rebuild and archive_for(name).producer):
            progress(f"fetch-geog {name}: {detail} -- skipped")
        else:
            needed.append(name)
    if not needed:
        if GMTED_DATASET in datasets:
            try:
                repair_gmted_east_of_180(root, progress=progress)
            except OSError as error:
                # A shared archive another account staged and this one
                # may only read (its modes, or a read-only mount): the
                # readers still read it as it is.
                if error.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
                    raise
                progress(f"fetch-geog {GMTED_DATASET}: the east-of-180 repair "
                         f"is not written, because this account cannot write "
                         f"{root}; the next fetch-geog by its owner writes it")
        progress(f"fetch-geog: all {len(datasets)} requested datasets "
                 f"already staged and valid at {root}")
        return 0
    if not os.access(root, os.W_OK):
        # A refusal with its remedy, before any download, rather than a
        # PermissionError traceback after one.
        raise ValueError(
            f"{root} lacks {', '.join(needed)} (missing or not verified), and "
            f"this account cannot write there.  Ask the folder's owner to run "
            f"woof fetch-geog with {WPS_GEOG_ENV} (or --root) naming it, or "
            f"set {WPS_GEOG_ENV} or --root to a folder this account can write")
    archive_dir = root / ARCHIVE_SUBDIR
    if archive_dir.is_dir() and not os.access(archive_dir, os.W_OK | os.X_OK):
        # The breakage (3.0.6 user confirmation, 24 Nov 2026): an account in
        # the group that may write a shared archive passed the check above,
        # then stopped with a raw "Permission denied" creating its download
        # in the download folder another account had made under umask 022.
        raise ValueError(
            f"{root} lacks {', '.join(needed)} (missing or not verified), and "
            f"this account cannot write its download folder {archive_dir}, "
            f"which another account made.  Ask the folder's owner to run "
            f"woof fetch-geog with {WPS_GEOG_ENV} (or --root) naming {root}, "
            f"or to let the group write {archive_dir} (chmod g+w), or set "
            f"{WPS_GEOG_ENV} or --root to a folder this account can write")

    for name in needed:
        if archive_for(name).licence_hold:
            progress(f"fetch-geog {name}: held out of the default "
                     f"geography -- {archive_for(name).licence_hold}")
    produced = tuple(name for name in needed if archive_for(name).producer)
    if bundle:
        outside = sorted(set(needed) - MANDATORY_BUNDLE_DATASETS
                         - set(produced))
        if outside:
            raise ValueError(
                f"--bundle cannot serve {', '.join(outside)}: the "
                "mandatory bundle does not contain them; use the "
                "per-dataset route (drop --bundle)")

    # The whole bill, announced before the first byte moves.  `woof
    # setup --with-geog` promises "the size is printed before anything
    # downloads", and the engine both entry points share is the only
    # place that can keep that promise for `woof fetch-geog` too --
    # the first field run watched 16 GB arrive with sizes printed only
    # as each dataset landed.  Covers exactly the datasets that still
    # need staging (the ones above were skipped as already valid);
    # under --bundle the download is the one bundle archive however few
    # datasets are extracted from it.
    download = (MANDATORY_BUNDLE_BYTES if bundle and set(needed) - set(produced) else
                sum(part_sizes(name, children.get(name))[0] for name in needed))
    if rebuild:
        download += sum(GEOG_PRODUCERS[archive_for(name).producer].read_bytes for name in produced)
    unpacked = sum(part_sizes(name, children.get(name))[1] for name in needed)
    progress(f"fetch-geog: {len(needed)} of {len(datasets)} requested "
             f"datasets need staging: {_bytes_label(download)} download, "
             f"~{_human_size(unpacked)} unpacked")

    archive_dir.mkdir(parents=True, exist_ok=True)
    _share_with_root_group(archive_dir, root)
    staged = 0

    def run_archive(filename: str, expected_bytes: int,
                    expected_sha256: str, targets: tuple[str, ...],
                    label: str, actual_source: str = source):
        url = archive_url(filename, actual_source)
        dest = archive_dir / filename
        if dest.exists() and dest.stat().st_size == expected_bytes \
                and sha256_file(dest) == expected_sha256:
            progress(f"fetch-geog {label}: {filename} already downloaded "
                     "and pin-verified -- reusing")
            observed, pinned = expected_sha256, True
        else:
            # Every source of one archive, in order: the mirror serves the
            # NCAR archive's pinned bytes, so when it refuses or stops the
            # same pin is asked of NCAR (and a stopped Rust download
            # resumes there).  An explicit base URL is the only source.
            tries = [actual_source]
            served_by = next((item.available_sources for item in GEOG_ARCHIVES
                              if item.filename == filename), ())
            if not (os.environ.get(GEOG_URL_BASE_ENV) or "").strip():
                # Recast WOOF asks NCAR first, so the mirror is the second source of an archive it carries: on
                # 18 Dec 2026 NCAR refused connections, and a fresh install's `woof fetch-geog` stopped there.
                # --allow-upstream-drift asks for NCAR's own bytes, so it stays with NCAR.
                other = {"hf": "ncar", "ncar": "" if allow_drift else "hf"}.get(actual_source, "")
                if other in served_by:
                    tries.append(other)
            failures = []
            for index, try_source in enumerate(tries):
                url = archive_url(filename, try_source)
                try:
                    record = download_archive(
                        url, dest, expected_bytes=expected_bytes,
                        progress=progress, label=label,
                        strict_size=not (allow_drift and try_source == "ncar"),
                        urlopen_fn=urlopen_fn,
                        expected_sha256=expected_sha256)
                except GeogResumeRefused:
                    raise
                except (GeogFetchError, OSError) as error:
                    failures.append(f"[{index + 1}] {url} -> "
                                    + " ".join(str(error).split())[:300])
                    if index + 1 < len(tries):
                        progress(f"fetch-geog {label}: {url} failed; asking "
                                 f"{archive_url(filename, tries[index + 1])}")
                    continue
                actual_source = try_source
                break
            else:
                raise GeogFetchError(
                    f"{label}: no source served {filename} "
                    f"({expected_bytes:,} bytes, SHA-256 {expected_sha256}): "
                    + "; ".join(failures)
                    + f".  To fix it by hand, put that archive at {dest} "
                    "(copied from a machine that has it) and run the same "
                    "command again: it is checked against the pin and used")
            if record is not None:
                observed, pinned = record["sha256"], True
            else:
                observed, pinned = verify_archive(
                dest, expected_sha256=expected_sha256,
                expected_bytes=expected_bytes, source=actual_source,
                allow_drift=allow_drift, progress=progress, label=label)
        extract = (extract_datasets if urlopen_fn is _default_urlopen
                   else _extract_datasets_serial)
        counts = extract(dest, root, targets,
                                  progress=progress, label=label)
        # Published NOW, before the verified archive is removed: the
        # receipt is the only record of where these tiles came from, and
        # holding it in memory until every archive finished meant a kill
        # in between lost it with nothing able to rebuild it.
        entry = {
            "url": url, "source": actual_source,
            "archive_bytes": dest.stat().st_size,
            "archive_sha256": observed, "pinned": pinned,
            "datasets": {target: counts[target] for target in targets},
            "fetched_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
        }
        return filename, entry, dest, label, len(targets)

    def publish_finished(result):
        nonlocal staged
        filename, entry, dest, label, count = result
        # The main thread owns the re-entrant root lock. Workers never reacquire it.
        publish_archive_entry(root, filename, entry)
        staged += count
        if dest is None:
            return
        if keep_archives:
            progress(f"fetch-geog {label}: kept archive {dest}")
        else:
            dest.unlink()
            progress(f"fetch-geog {label}: removed verified archive "
                     f"{dest.name} (--keep-archives retains it)")

    def stage_children(name, wanted, actual_source):
        # A door that reads part of a container gets that part: its members
        # by byte range out of the same pinned archive, each held to its
        # SHA-256 (woof.geog_area), published as one folder with a receipt
        # naming the children.  A later request for the rest finds them
        # missing and stages the whole archive over it.
        from woof import geog_area
        archive = archive_for(name)
        tiles = geog_area.table(archive.filename)
        members = _child_members(archive, wanted)
        sources = [actual_source, *(item for item in archive.available_sources if item != actual_source)]
        urls = [archive_url(archive.filename, item) for item in sources]
        download, unpacked = part_sizes(name, wanted)
        progress(f"fetch-geog {name}: {', '.join(wanted)}, the {len(wanted)} of its "
                 f"{len(archive.index_subdirs)} folders this door reads: {_bytes_label(download)} "
                 f"by byte range, ~{_human_size(unpacked)} unpacked (--datasets {name} stages all of them)")
        tmp = _extraction_staging(root)
        final = root / name
        try:
            geog_area.fetch_members(tiles, members, tmp, urls,
                                    opener=urlopen if urlopen_fn is _default_urlopen else urlopen_fn)
            ok, detail = validate_dataset_dir(tmp, name, check_receipt=False, children=wanted)
            if not ok:
                raise GeogFetchError(f"fetch-geog {name}: {detail}; incomplete tiles must not be published")
            if final.exists():
                _quarantine(final, progress, name)
            os.replace(tmp / name, final)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
        files, total = dataset_corpus(root, name)
        progress(f"fetch-geog {name}: staged {final} ({files} files, {total:,} B)")
        entry = {
            "url": urls[0], "source": actual_source,
            "archive_bytes": archive.archive_bytes,
            "archive_sha256": archive.archive_sha256, "pinned": True,
            "byte_ranges": True,
            "datasets": {name: {"files": files, "bytes": total, "children": list(wanted)}},
            "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        return archive.filename, entry, None, name, 1

    def stage_produced(name):
        return ((None if rebuild else stage_shipped_dataset(root, name, progress=progress))
                or produce_dataset(root, name, progress=progress))

    if bundle:
        for name in produced:
            publish_finished(stage_produced(name))
        downloaded = tuple(name for name in needed if name not in produced)
        if downloaded:
            publish_finished(run_archive(
                MANDATORY_BUNDLE_FILENAME, MANDATORY_BUNDLE_BYTES,
                MANDATORY_BUNDLE_SHA256, downloaded, "bundle"))
    else:
        def stage_one(name):
            archive = archive_for(name)
            if archive.producer:
                return stage_produced(name)
            actual_source = (source if source in archive.available_sources
                             else archive.available_sources[0])
            if actual_source != source:
                progress(f"fetch-geog {name}: unavailable on {source}; "
                         f"using {actual_source}")
            if name in children:
                return stage_children(name, children[name], actual_source)
            return run_archive(archive.filename, archive.archive_bytes,
                        archive.archive_sha256, (name,), name, actual_source)
        # Four codecs and four bounded network pools. No unbounded CPU fanout.
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(stage_one, name) for name in needed]
            failure = None
            for future in as_completed(futures):
                try:
                    publish_finished(future.result())
                except Exception as error:
                    failure = failure or error
            if failure is not None:
                raise failure

    failures = []
    for name in datasets:
        ok, detail = validate_dataset_dir(root, name, children=children.get(name))
        if not ok:
            failures.append(detail)
    if failures:
        raise GeogFetchError(
            "post-stage validation failed:\n  " + "\n  ".join(failures))
    if GMTED_DATASET in datasets:
        if GMTED_DATASET in needed:
            (root / GMTED_E180_MARK).unlink(missing_ok=True)    # freshly extracted tiles: repair them again
        repair_gmted_east_of_180(root, progress=progress)
    progress(f"fetch-geog: {staged} dataset(s) staged; all "
             f"{len(datasets)} requested datasets valid at {root} "
             "(each carries its parsing WPS `index`); `woof doctor` "
             "re-checks the full estate")
    return staged


def archive_names_for_paths(required) -> set[str]:
    """Resolve dataset children using the archive table's container metadata.

    Defect: a static reader asks for a child dataset directory, while the
    fetcher stages its whole container. Comparing those names directly refused
    a supported full-physics recipe before any input preparation.
    """
    owners = {archive.dataset: archive.dataset for archive in GEOG_ARCHIVES}
    for archive in GEOG_ARCHIVES:
        for child in archive.index_subdirs:
            owners[f"{archive.dataset}/{child}"] = archive.dataset
    missing = set(required) - set(owners)
    if missing:
        raise GeogFetchError(f"selected datasets {sorted(missing)} have no archive pins; fetching another resolution would change the static fields")
    return {owners[name] for name in required}


def geography_for_run(config_path: Path, *, footprints: bool = False) -> dict:
    """Read the same selectors and grid applicability as the static builder.

    ``paths`` names the dataset folders themselves (two children of the soil
    archive, not its seven).  ``footprints`` adds what woof.geog_area fetches
    tiles by: ``grids`` by domain id, and ``domains_reading``, the domains over
    whose ground each folder is read.  A nest that moves reads over its
    nearest parent that does not: its statics are cut from one corridor there.

    A complete published source supplies the unchanged default legend metadata.
    Partial sources retain the entire baseline because the builder builds it all.
    """
    from woof.case_data import optional_case_data_from_tables
    from woof.experiment import load_experiment
    from woof.static.build import (GeogSelection, _DEFAULT_GEOG_DIRS, _BASE_STATIC_FIELDS,
)
    from woof.static.external_source import (off_grid_tokens, served_names,
                                             source_window, takes_soil_cells)
    from woof.static.projection import grids_from_wps_namelist, grids_from_projection_config
    from woof.static.highres_production import resolve_static_highres
    from woof.wps_domain_ids import domain_ids_from_wps_text
    from types import SimpleNamespace
    import tomllib

    config_path = Path(config_path).resolve()
    raw = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
    data = optional_case_data_from_tables(raw, source=str(config_path), base_dir=config_path.parent)
    fetch = raw.get("fetch", {})
    carrier = resolve_static_highres(raw, source=str(fetch.get("source") or "configuration"), base_dir=config_path.parent)
    experiment = load_experiment(config_path)
    # `woof go` hands its preparation the WPS twin beside the configuration
    # when one is there (woof.companion_domains.configuration_wps_namelist),
    # so its geog_data_res is what the run builds.  Defect: this reader
    # ignored the twin and named the default datasets, so fetch-geog
    # --config staged the wrong land use and LAI for an imported
    # operational namelist (modis_15s, modis_lai) and go's preflight passed
    # a tree its preparation then could not build from.
    beside = config_path.with_name(f"{config_path.stem}.namelist.wps")
    if data is None and beside.is_file():
        data = SimpleNamespace(geog_root=Path("."), wps_namelist=beside,
                               static_highres=carrier)
    if data is not None:
        data = SimpleNamespace(geog_root=data.geog_root, wps_namelist=data.wps_namelist,
                               static_highres=carrier)
        grids = grids_from_wps_namelist(data.wps_namelist)
        ids = domain_ids_from_wps_text(Path(data.wps_namelist).read_text(encoding="utf-8-sig"), len(grids))
    else:
        # The run door emits default WPS selectors for a declarative experiment.
        grids = grids_from_projection_config(experiment)
        ids = [domain.grid_id for domain in experiment.domains]
    domains = {domain.grid_id: domain for domain in experiment.domains}
    required, statics, soils = set(), set(), set()
    reading: dict[str, set[int]] = {}
    binding: dict[str, set[int]] = {}
    for domain_id, grid in zip(ids, grids):
        before, required = required, set()
        if data is not None:
            selection = GeogSelection.from_case_data(data, domain_id=domain_id, own_recipe=False)
        else:
            from dataclasses import replace
            from woof.static.external_source import static_source_for
            selection = replace(GeogSelection.fallback(Path(".")), static_source=static_source_for(carrier))
        source = selection.static_source
        served = frozenset()
        if source is not None:
            if source_window(source, grid) is not None:
                served = served_names(source)
                statics.add(source.row.id)
            else:
                if (takes_soil_cells(source)
                        and selection.resolution_tokens == ("default",)):
                    soils.add(source.row.id)
                # A native source's child can rebuild from different WPS
                # datasets. Resolve its row's recipe exactly as build_static
                # does, before fetch-geog stages or go checks those datasets.
                #
                # Defect (2026-10-24, WOOF HRRR 3 km/1 km runs): this plan
                # named the default inventory, go's preflight passed, and
                # preparation then refused at the 1 km nest for the recipe's
                # datasets, which `fetch-geog --config` never staged.
                tokens = (off_grid_tokens(source, grid)
                          if selection.resolution_tokens == ("default",) else None)
                selection = selection.with_off_grid_tokens(tokens)
        # A nested run's catalog check (hrrr_native_static.verified_static_catalog)
        # binds the index of every dataset each domain selects, a root its source
        # serves included, though that root reads none of their tiles.
        for role in _DEFAULT_GEOG_DIRS:
            binding.setdefault(getattr(selection, role), set()).add(domain_id)
        if _BASE_STATIC_FIELDS <= served:
            from woof.static.geog import DEFAULT_LANDUSE_ATTRS as _DEFAULT_LANDUSE_ATTRS
            attrs = source.row.attrs_map
            keys = ("MMINLU", "ISWATER", "ISLAKE", "ISICE", "ISURBAN", "NUM_LAND_CAT")
            if (selection.landuse != _DEFAULT_GEOG_DIRS["landuse"]
                    or any(attrs.get(key) != _DEFAULT_LANDUSE_ATTRS[key] for key in keys)):
                required.add(selection.landuse)
        else:
            required.update(getattr(selection, role) for role in _DEFAULT_GEOG_DIRS)
        cfg = domains[domain_id].run
        if getattr(cfg, "sf_lake_physics", 0) and "LAKE_DEPTH" not in served:
            required.add("lake_depth")
        from woof.static.orographic import (GWDO_480_TOPO_DATASET, orographic_paths,
                                             required_static_fields_for)
        drag = tuple(name for name in required_static_fields_for(cfg) if name not in served)
        if "ELVMAX" in drag:
            required.add(GWDO_480_TOPO_DATASET)
        if drag:
            paths = orographic_paths(drag, selection.root, selection.resolution_tokens)
            required.update(path.relative_to(selection.root).as_posix() for path in paths.values())
            required.add(selection.landuse)
        for name in required:
            reading.setdefault(name, set()).add(domain_id)
        required |= before
    folders = sorted(required)
    required = archive_names_for_paths(required)
    datasets = [a.dataset for a in GEOG_ARCHIVES if a.dataset in required]
    from woof.static.external_source import static_source_row
    soils -= statics  # The whole file holds its soil block.
    more = {}
    if footprints:
        from woof.core.nest_reach import mover_reach

        def ground(domain_id):
            while (parent := getattr(domains[domain_id], "parent_id", None)) in domains and parent != domain_id \
                    and mover_reach(experiment, domain_id) is not None:
                domain_id = parent
            return domain_id
        more = {"grids": dict(zip(ids, grids)),
                "domains_reading": {name: sorted({ground(i) for i in where}) for name, where in reading.items()},
                "domains_binding_index": {name: sorted(where) for name, where in binding.items()}}
    return {"datasets": datasets, "paths": folders, "static_sources": sorted(statics), **more,
            "static_soil": sorted(soils),
            "archive_bytes": sum(archive_for(name).archive_bytes for name in datasets),
            "static_bytes": (sum(static_source_row(name).bytes for name in statics)
                             + sum(static_source_row(name).soil_cells_bytes for name in soils))}


#: The table that marks an ArWen Global experiment (gpuwm-global).
GLOBAL_CONFIG_TABLE = "arwen_global"


def resolve_run_config(value) -> Path:
    """The configuration ``--config`` names: a path, or a shipped name.

    A path that exists always wins.  Otherwise, when gpuwm-global is
    installed, a bare name of one of its shipped experiments resolves to
    that file, as every ``gpuwm-global`` command resolves it
    (:func:`woof.next_doors.resolve_shipped_config`, which reads the
    package's shipped folder as data and imports none of its code).  The
    breakage it prevents: ``woof fetch-geog --config
    arwen_global_gdas_t255_native_sl_si_24h`` exited 2 with "no such file
    or folder" (gpuwm 3.0.5).  A name nothing resolves comes back as
    given, so the read names the missing file as before.
    """

    path = Path(value).expanduser()
    if path.exists():
        return path
    from woof.next_doors import resolve_shipped_config

    shipped = resolve_shipped_config(value)
    return path if shipped is None else shipped


def is_global_config(raw: dict) -> bool:
    """Whether a parsed TOML is an ArWen Global experiment."""

    return isinstance(raw.get(GLOBAL_CONFIG_TABLE), dict)


def _names_orographic_drag(table) -> bool:
    """Whether any ``orographic_drag`` in the config is switched on."""

    if isinstance(table, dict):
        for key, value in table.items():
            if key == "orographic_drag" and str(value).strip().lower() not in (
                    "", "none", "off", "false"):
                return True
            if _names_orographic_drag(value):
                return True
    elif isinstance(table, list):
        return any(_names_orographic_drag(item) for item in table)
    return False


def geography_for_global_run(config_path: Path, raw: dict) -> dict:
    """The WPS_GEOG datasets an ArWen Global experiment's statics read.

    The same selection ``gpuwm-global statics`` makes: the nine land
    roles of :class:`woof.static.build.GeogSelection` at the config's
    ``[statics] geog_data_res`` (``default`` when unset), plus
    ``orogwd_10m`` when the config runs orographic drag, which reads the
    sub-grid orography cache built from it.  A config whose statics are
    synthetic reads no archive and needs nothing.  Real statics are the
    default for an analysis start, as in gpuwm-global.
    """

    from woof.static.build import GeogSelection, _DEFAULT_GEOG_DIRS

    statics = raw.get("statics") if isinstance(raw.get("statics"), dict) else {}
    initial = raw.get("initial") if isinstance(raw.get("initial"), dict) else {}
    default_source = "real" if initial.get("mode") == "analysis" else "synthetic"
    source = str(statics.get("source", default_source)).strip().lower()
    datasets: list[str] = []
    if source == "real":
        # The nine land roles of GeogSelection, the same nine gpuwm-global's
        # statics read (its GEOG_ROLES, 0.3.0 and 0.4.0).
        roles = tuple(_DEFAULT_GEOG_DIRS)
        tokens = str(statics.get("geog_data_res", "default")).strip() or "default"
        selection = GeogSelection.from_tokens(Path("."), tokens)
        required = {getattr(selection, role) for role in roles}
        if _names_orographic_drag(raw):
            required.add("orogwd_10m")
        required = archive_names_for_paths(required)
        datasets = [a.dataset for a in GEOG_ARCHIVES if a.dataset in required]
    return {"model": "ArWen Global", "statics_source": source,
            "datasets": datasets, "static_sources": [],
            "archive_bytes": sum(archive_for(name).archive_bytes
                                 for name in datasets),
            "static_bytes": 0}


def global_config_geog_root(raw: dict) -> Path:
    """Where an ArWen Global config's statics look for WPS_GEOG.

    ``[statics] geog_root`` when the config names one (read from the
    folder the command runs in, as gpuwm-global reads it), otherwise
    :func:`default_geog_root`, the first place gpuwm-global looks after
    ``$GPUWM_WPS_GEOG``.
    """

    statics = raw.get("statics") if isinstance(raw.get("statics"), dict) else {}
    named = statics.get("geog_root")
    if named:
        return Path(str(named)).expanduser()
    return default_geog_root()


def _print_only(args) -> bool:
    """``--list`` and ``--explain`` print the plan and touch nothing.

    Defect (hex global run, 2026-10-16): ``--explain`` is the CLI-wide
    "say why" modifier, and fetch-geog ignored it, so ``woof fetch-geog
    --explain`` started a 13 GB download for a reader who asked what it
    would do.  On this command both flags mean: print, no network, no
    writes -- on the --config, --static-source and dataset paths alike.
    """
    from woof.explain import explain_enabled

    return bool(getattr(args, "list", False)) or explain_enabled(args)


def _fetch_tiles(config_path: Path, plan: dict, root: Path, print_only: bool) -> int:
    """``fetch-geog --config --tiles``: the tiles under this experiment's domains, as ``woof go`` fetches them."""
    from woof import geog_area
    root.mkdir(parents=True, exist_ok=True)
    if print_only:
        print(json.dumps({**plan, "reads_from": str(geog_area.run_tree(root, config_path)),
                          "summary": geog_area.fetch_note(root, config_path)}, indent=2))
        return 0
    tree = geog_area.stage_for_run(root, config_path)
    from woof.static.external_source import fetch_soil_cells, fetch_static_source
    for source_id in plan["static_sources"]:
        fetch_static_source(source_id, tree)
    for source_id in plan["static_soil"]:
        fetch_soil_cells(source_id, tree)
    return 0


def fetch_geog_main(args) -> int:
    from woof.explain import explain_enabled

    print_only = _print_only(args)
    config_path = getattr(args, "config", None)
    tiles = getattr(args, "tiles", False)
    if tiles and (config_path is None or args.bundle):
        raise GeogFetchError("--tiles goes with --config FILE, and not with --bundle")
    if config_path is not None:
        import tomllib

        config_path = resolve_run_config(config_path)
        raw = tomllib.loads(Path(config_path).read_text(encoding="utf-8-sig"))
        if tiles and (is_global_config(raw) or "case_data" in raw):
            raise GeogFetchError("--tiles is for the runs woof go prepares; an ArWen Global experiment and a "
                                 "configuration with [case_data] read whole datasets: leave --tiles out")
        if is_global_config(raw):
            plan = geography_for_global_run(Path(config_path), raw)
            root = (Path(args.root) if args.root is not None
                    else global_config_geog_root(raw))
            print(f"fetch-geog: {config_path} is an ArWen Global experiment; "
                  f"its statics read {len(plan['datasets'])} dataset(s) "
                  f"under {root}", file=sys.stderr)
            if not plan["datasets"]:
                print("fetch-geog: its statics are synthetic, so it reads no "
                      "geography and there is nothing to stage",
                      file=sys.stderr)
                if print_only:
                    print(json.dumps(plan, indent=2))
                return 0
        else:
            plan = geography_for_run(Path(config_path))
            root = Path(args.root) if args.root is not None else config_geog_root(Path(config_path))
            if tiles:
                return _fetch_tiles(Path(config_path), plan, root, print_only)
        if print_only:
            print(json.dumps(plan, indent=2))
            return 0
        root.mkdir(parents=True, exist_ok=True)
        from woof.static.external_source import fetch_soil_cells, fetch_static_source
        for source_id in plan["static_sources"]:
            fetch_static_source(source_id, root)
        for source_id in plan.get("static_soil", ()):
            fetch_soil_cells(source_id, root)
        fetch_geog(root=root, datasets=tuple(plan["datasets"]),
                   source=resolve_source(args.source, args.bundle),
                   bundle=args.bundle, keep_archives=args.keep_archives,
                   allow_drift=args.allow_upstream_drift)
        return 0
    static_source = getattr(args, "static_source", None)
    if static_source is not None:
        # A published static file a configuration names with [static]
        # source (woof.static.external_source), staged beside the
        # datasets under <root>/static_sources/<id>/.
        from woof.static.external_source import fetch_soil_cells, fetch_static_source
        root = Path(args.root) if args.root is not None else default_geog_root()
        soil_only = getattr(args, "soil_only", False)
        if print_only:
            from woof.static.external_source import static_source_row
            row = static_source_row(static_source)
            if soil_only and row.soil_cells is not None:
                print(f"fetch-geog: would stage the soil types of static source "
                      f"{row.id} ({row.soil_cells_bytes:,} B) from {row.url} into "
                      f"{root / 'static_sources' / row.id}; nothing fetched")
                return 0
            print(f"fetch-geog: would stage static source {row.id} "
                  f"({row.filename}, {row.bytes:,} B) from {row.url} "
                  f"into {root / 'static_sources' / row.id}; nothing fetched")
            return 0
        (fetch_soil_cells if soil_only else fetch_static_source)(static_source, root)
        return 0
    if getattr(args, "soil_only", False):
        raise GeogFetchError("--soil-only goes with --static-source ID")
    datasets = parse_datasets(args.datasets)
    children = parse_children(args.datasets)
    source = resolve_source(args.source, args.bundle)
    if args.root is not None:
        root = Path(args.root)
    else:
        root = default_geog_root()
        print(f"fetch-geog: --root not given; staging into {root} "
              f"({default_geog_root_reason()})")
    if print_only:
        _print_listing(datasets, source, root, explain=explain_enabled(args),
                       children=children)
        if explain_enabled(args):
            print("fetch-geog: --explain prints the plan only; nothing was "
                  "downloaded or written.  Run the same command without "
                  "--explain to stage it")
        return 0
    fetch_geog(root=root, datasets=datasets, source=source,
               bundle=args.bundle, keep_archives=args.keep_archives,
               allow_drift=args.allow_upstream_drift,
               rebuild=getattr(args, "rebuild_soil_temperature", False),
               children=children)
    return 0


def register_cli(subparsers) -> None:
    # Every size this help states is size_phrase() over the selection
    # parse_datasets() gives the fetch itself, in the decimal GB every
    # other published size uses.  The unpacked figure used to be the
    # literal "~16 GiB", which stopped being true the moment a pin was
    # added; then the '--datasets wrf' sentence stated only what that
    # selection leaves out ("about 5.4 GiB unpacked"), which read as the
    # size of the selection, where the fetch stages ~28 GB.
    defaults = parse_datasets("default")
    parser = subparsers.add_parser(
        "fetch-geog",
        help=f"download and stage the {len(defaults)} default WPS_GEOG static "
             f"datasets ({size_phrase(defaults)}), SHA-256-verified against "
             "the packaged pins, resumable, idempotent when everything is "
             "already staged")
    parser.add_argument(
        "--config", type=Path, default=None, metavar="FILE",
        help="resolve only the geography this experiment's domains read; includes selected published static sources. "
             "An ArWen Global experiment works too, by path or, with gpuwm-global installed, by its shipped name")
    parser.add_argument(
        "--tiles", action="store_true",
        help="with --config: fetch only the tiles under its domains, into <root>/regional, as woof go does by "
             "itself; for a computer that goes offline before the run")
    parser.add_argument(
        "--root", type=Path, default=None, metavar="DIR",
        help="geog root to stage into (default: $GPUWM_WPS_GEOG when set, "
             "else $GPUWM_CASE_DATA_ROOT/WPS_GEOG, exactly what woof doctor "
             "checks and wizard configs reference)")
    wrf_set = parse_datasets(GEOG_CONSUMER_WRF)
    wrf_count = len(wrf_set)
    # What '--datasets wrf' stages, and what it leaves out of the default
    # set: the same rows `fetch-geog --list` sums for the two selections.
    # It once said "~1.7 GiB" for the part left out, the mesh-only
    # land-use pins alone (3.0.6 two-account walk, 23 Nov 2026).
    skipped = tuple(name for name in defaults if name not in wrf_set)
    parser.add_argument(
        "--datasets", default="default", metavar="default|all|CONSUMER|NAME,NAME",
        help="which datasets to stage (default keeps the WRF and mesh set; "
             "chem-dust opts into the three upstream dust datasets; all selects every pin). A consumer name stands for one "
             f"door's whole set: '{GEOG_CONSUMER_WRF}' is the {wrf_count} "
             f"a regional forecast reads, HRRR's own soil texture included, '{GEOG_CONSUMER_MESH}' is what "
             "woof mesh needs for the static half of its pair.  Use "
             f"'--datasets {GEOG_CONSUMER_WRF}' to stage only those "
             f"{wrf_count} ({size_phrase(wrf_set, consumers=(GEOG_CONSUMER_WRF,))}) and leave out the "
             f"other {len(skipped)} of the default set "
             f"({size_phrase(skipped)}); --list prints the plan's own "
             "total for any selection")
    parser.add_argument(
        "--source", default=None, choices=GEOG_SOURCES,
        help="download host: 'ncar' (default) is the upstream NCAR "
             "server (no upstream checksums; the packaged pins are "
             "enforced); 'hf' is a byte-for-byte mirror of the same "
             "tarballs on Hugging Face (CDN bandwidth, pinned bytes)")
    parser.add_argument(
        "--bundle", action="store_true",
        help="fetch NCAR's single geog_high_res_mandatory.tar.gz "
             f"({MANDATORY_BUNDLE_BYTES / 1e9:.1f} GB) instead "
             "of the per-dataset tarballs and extract the requested "
             "datasets from it (fallback; NCAR only)")
    parser.add_argument(
        "--keep-archives", action="store_true",
        help="keep the verified tarballs under <root>/"
             f"{ARCHIVE_SUBDIR} after extraction (default: remove each "
             "one after its datasets validate)")
    read = GEOG_PRODUCERS[archive_for("soiltemp_era5_1deg").producer].read_bytes
    parser.add_argument(
        "--rebuild-soil-temperature", action="store_true",
        help="build soiltemp_era5_1deg from the ERA5 archive again "
             f"({read / 1e6:.0f} MB read) instead of copying the finished "
             "dataset this package carries; the tiles come out the same")
    parser.add_argument(
        "--allow-upstream-drift", action="store_true",
        help="legacy spelling; refused by the native production route "
             "because unpinned geography changes prepared fields under "
             "the same dataset version")
    parser.add_argument(
        "--static-source", default=None, metavar="ID",
        help="stage only the published static file of this static-source "
             "row (woof/data/static_sources/static-sources.v1.toml), the "
             "file a configuration names with [static] source; verified "
             "against the row's size and SHA-256 and staged under "
             "<root>/static_sources/<ID>/")
    parser.add_argument(
        "--soil-only", action="store_true",
        help="with --static-source, stage only the file's soil types, which a "
             "domain on another spacing or map projection reads")
    parser.add_argument(
        "--list", action="store_true",
        help="print the dataset/size/source table and per-dataset "
             "staged state, then exit without touching the network "
             "(--explain does the same and adds which door needs each "
             "dataset and its URL)")
    parser.set_defaults(func=fetch_geog_main)
    return parser


__all__ = [
    "GLOBAL_CONFIG_TABLE", "geography_for_global_run", "global_config_geog_root",
    "is_global_config", "resolve_run_config",
    "ARCHIVE_SUBDIR", "DRIFT_SIZE_BAND", "GEOG_ARCHIVES",
    "GEOG_CONSUMERS", "GEOG_CONSUMER_MESH", "GEOG_CONSUMER_WRF", "GEOG_CONSUMER_CHEM_DUST",
    "GEOG_FETCH_MANIFEST_NAME", "GEOG_FETCH_MANIFEST_SCHEMA",
    "GEOG_SOURCES", "GEOG_URL_BASE_ENV", "GeogArchive", "GeogFetchError",
    "HF_MIRROR_BASE_URL", "HF_MIRROR_REPO", "MANDATORY_BUNDLE_BYTES",
    "MIRROR_URL_TABLES", "MirrorPin", "mirror_pins",
    "MANDATORY_BUNDLE_DATASETS", "MANDATORY_BUNDLE_FILENAME",
    "MANDATORY_BUNDLE_SHA256", "NCAR_BASE_URL", "archive_for",
    "archive_url", "datasets_required_by", "datasets_staged_for", "default_geog_root", "default_geog_consumers",
    "download_archive", "extract_datasets", "fetch_geog", "fetch_geog_main",
    "geog_datasets", "packaged_recipe_datasets", "parse_datasets",
    "register_cli", "resolve_source",
    "sha256_file", "size_phrase", "validate_dataset_dir",
    "children_needed", "parse_children", "part_sizes",
    "WRF_FETCH_COMMAND",
]
