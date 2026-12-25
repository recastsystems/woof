"""Immutable source-family authorities shipped with the RW-WPS wheel.

A PACKAGED PROFILE is a source whose three declarative authorities -- the
``rw-wps.mapping.v1`` mapping, the composition contract, and the terrain
provenance document -- ship inside the wheel and are pinned here by
SHA-256.  Everything else about such a source is table data too: its row in
:mod:`woof.source_adapters` names the profile, and the front door reads
the profile rather than a per-source function.

Adding a model to this file is three JSON documents and one row of
:data:`_PACKAGED_PROFILES`.  That is the whole point: a source whose
mapping is shipped is not a code path.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


_AUTHORITY_ROOT = Path(__file__).with_name("authorities")

#: The three roles every packaged profile declares, in the order the front
#: door passes them.
PROFILE_ROLES = ("mapping", "composition", "provenance")


def _profile(
    stem: str,
    *,
    source_format: str,
    mapping: str,
    composition: str,
    provenance: str,
    data_role: str | None = None,
    provenance_role: str | None = None,
    composition_state: str = "composed",
    contributing_mappings: Mapping[str, Mapping[str, str]] | None = None,
    contributing_provenances: Mapping[str, Mapping[str, str]] | None = None,
    input_normalizer: str | None = None,
    normalization: str | None = None,
    mapping_stem: str | None = None,
) -> Mapping[str, object]:
    """One packaged profile: file names, byte pins, and its two roles.

    ``mapping_stem`` names a mapping another profile already ships, when two
    compositions read the same source through one mapping (an RRFS member
    with and without its companion's condensate).

    ``data_role``/``provenance_role`` repeat what the composition document
    declares in ``supplements.terrain_height`` (or, for a cross-source
    profile, on the binding that provides terrain); they are stated here
    as well because the front door has to spell them on the command line
    BEFORE anything opens the composition, and a role the caller guesses is
    a role that silently binds the wrong file.  They are checked against
    the composition at decode time by
    :func:`woof.mapped_composition.decode_composed_source`, which refuses
    on any difference -- so a wrong row here fails loudly, not quietly.

    ``composition_state`` is ``"composed"`` for a runnable profile.  An
    atmosphere-only source -- complete 3-D state, zero published land
    surface -- ships ``"pending_cross_source"`` instead: its composition
    document is an explicit PENDING declaration
    (:data:`woof.mapped_composition.PENDING_COMPOSITION_SCHEMA`) that
    refuses to load by naming the state the source does not publish, it
    supplies no terrain supplement, and therefore it has no roles.  A
    pending profile decodes and inspects through the mapped route; it
    does not initialize anything until the cross-source composition
    supplying the missing state lands.

    ``contributing_mappings`` is the CROSS-SOURCE slot: a composed profile
    whose composition declares ``field_sources`` bindings ships each
    contributing source's own mapping document as an additional pinned
    authority, keyed by the binding's ``mapping_role`` --
    ``{role: {"file": name, "sha256": digest}}``.  The front door passes
    each one as ``--contributing-mapping role=path`` so the prepared
    runner can hand ``contributing_mappings`` to the composed decode; the
    composition independently pins the same digest, so a wrong row here
    fails loudly at decode, not quietly.  Only a composed profile may
    declare the slot: a pending profile has no runnable composition to
    bind anything to.  Shipping the row is what lets the front door pass
    the donor table to the prepared runner without the caller supplying
    (or being able to substitute) one.
    """

    if composition_state not in {"composed", "pending_cross_source"}:
        raise ValueError(
            f"unknown composition_state {composition_state!r} for {stem}"
        )
    if (input_normalizer is None) != (normalization is None):
        raise ValueError(
            f"profile {stem} must declare an input normalizer NAME and the "
            "SHA-256 of the normalization document that defines it, or "
            "neither"
        )
    if input_normalizer is not None and composition_state != "composed":
        raise ValueError("an input normalizer requires a composed profile")
    roles_declared = data_role is not None and provenance_role is not None
    if composition_state == "composed" and not roles_declared:
        raise ValueError(
            f"composed profile {stem} must declare data_role and "
            "provenance_role; only a pending_cross_source profile has none"
        )
    if composition_state == "pending_cross_source" and (
        data_role is not None or provenance_role is not None
    ):
        raise ValueError(
            f"pending profile {stem} has no terrain supplement and "
            "therefore no roles to declare"
        )
    contributing: dict[str, Mapping[str, str]] = {}
    for role, pin in (contributing_mappings or {}).items():
        if composition_state != "composed":
            raise ValueError(
                f"profile {stem} declares a contributing mapping but is "
                "not composed; only a runnable composition binds donors"
            )
        if set(pin) != {"file", "sha256"}:
            raise ValueError(
                f"profile {stem} contributing mapping {role!r} must pin "
                "exactly a file name and its sha256"
            )
        contributing[str(role)] = MappingProxyType({
            "file": str(pin["file"]), "sha256": str(pin["sha256"]),
        })
    provenance_pins: dict[str, Mapping[str, str]] = {}
    for role, pin in (contributing_provenances or {}).items():
        if composition_state != "composed" or set(pin) != {"file", "sha256"}:
            raise ValueError(
                f"profile {stem} contributing provenance {role!r} needs a "
                "composed profile and exactly a file name and its sha256")
        provenance_pins[str(role)] = MappingProxyType({
            "file": str(pin["file"]), "sha256": str(pin["sha256"]),
        })
    return MappingProxyType({
        "source_format": source_format,
        "files": MappingProxyType({
            "mapping": f"{mapping_stem or stem}.mapping.json",
            "composition": f"{stem}.composition.json",
            "provenance": f"{stem}.provenance.json",
            **({"normalization": f"{stem}.normalization.json"}
               if input_normalizer else {}),
        }),
        "sha256": MappingProxyType({
            "mapping": mapping,
            "composition": composition,
            "provenance": provenance,
            **({"normalization": normalization} if input_normalizer else {}),
        }),
        "data_role": data_role,
        "provenance_role": provenance_role,
        "composition_state": composition_state,
        "contributing_mappings": MappingProxyType(contributing),
        **({"contributing_provenances": MappingProxyType(provenance_pins)}
           if provenance_pins else {}),
        # Absent for a profile whose source publishes bytes the mapped engine
        # already reads: their public declarations remain unchanged.
        **({"input_normalizer": input_normalizer} if input_normalizer else {}),
    })


_PACKAGED_PROFILES = MappingProxyType({
    "gefs-reforecast-grib2-v1": _profile(
        "rw-wps-gefs-reforecast-grib2", source_format="grib2",
        mapping="6e57f7838b4422aec9de32f7c6876cfdc1aec2c51eb88178ccedb39a46076279", composition="cc41cbac728e98b23a932eaf76676b04bc0cce405cfdc9b79fdd4554aef6f026", provenance="20bd3d3641cbade7948114b08cae950153173f28e464567c6b560cbfbcc9c45c",
        data_role="gefs_member_in_band_surface", provenance_role="gefs_member_in_band_surface_provenance",
        contributing_mappings={'land_mapping': {'file': 'rw-wps-gefs-retrospective-land.mapping.json', 'sha256': '0eca5cf1c748cf2a9aa1b329d40625139ed9be24540db5631e7ea4136fa88ae7'}, 'seaice_mapping': {'file': 'rw-wps-ncep-r1-seaice-netcdf.mapping.json', 'sha256': '00105b77d35be364de12a6fd174c5745f4bc506332e4da3412fcec11f78320db'}},
        contributing_provenances={'land_provenance': {'file': 'rw-wps-gefs-retrospective-land.provenance.json', 'sha256': 'e9660dffeb7f622f1d10162302f5694d9c40e44f8566bab12f426d12f1e8b4c3'}, 'seaice_provenance': {'file': 'rw-wps-ncep-r1-seaice-netcdf.provenance.json', 'sha256': '50313934795556e2bccbd3ed1f9e81d7c780fc8cb52abbc6ce4219b37f045266'}},
    ),

    "ecmwf-ens-open-grib2-v1": _profile(
        "rw-wps-ecmwf-ens-open-grib2",
        source_format="grib2",
        mapping="1e4d03877ff59f70553149c113419a6f0ee408ad5f37ecbe30801ad47c4e12f0",
        composition="098b2522ae6a59988cb6cfc6c70226900349b2417d6052acb85f05103e9606c7",
        provenance="e6127a3c9da1ba3834a529c135a177d3652d80bbb2c5c7ca68891e8c87d0bec3",
        data_role="ecmwf_open_data_in_band_surface",
        provenance_role="ecmwf_open_data_in_band_surface_provenance",
        # Sea ice: the ENS open data publishes thickness only, never a
        # concentration, so every member start had no sea ice anywhere.
        # The composition binds sea_ice_fraction to the same cycle's GFS
        # analysis ICEC (the route's declared gfs f000 donor), nearest
        # 0.25-degree cell, as ecmwf-open-data-oper-grib2-v1 does.
        contributing_mappings={
            "seaice_mapping": {
                "file": "rw-wps-earth2-gdas-donor.mapping.json",
                "sha256": "76e7aac0a3b7b5653faaeaac5b37cdf4d8e760cdb5d4f348cb8d0770a865f0f0",
            },
        },
        contributing_provenances={
            "seaice_provenance": {
                "file": "rw-wps-gfs-analysis-seaice-snow.provenance.json",
                "sha256": "6855b638fe87bccda387c961e607558671000bc3cda6e1683e7675981488d223",
            },
        },
    ),

    # Native global ICON carries its coordinates in separate GDT-101
    # CLAT/CLON records. Normalize before the existing mapped authority is
    # authored, never disguise its unstructured array as an embedded grid.
    # A173 moved the mapping and normalization digests: DWD posts every
    # field hourly to f078 (listed 2026-10-01 00Z), so both now declare the
    # publisher's 1 h spacing and take its whole multiples; 3 h stays the
    # default (the registry row and the route's default_cadence).  18 Dec
    # 2026 moved the normalization digest again: the document declares its
    # wind pairs (``vectors``) and drops the 88-degree and 180-degree window
    # envelope, which only the scalar wind average needed.
    "icon-global-grib2-v1": _profile(
        "rw-wps-icon-global-grib2",
        source_format="grib2",
        mapping="344201118eb609c6e11e47d0e7f6c471fe55640cf76ee22281913db4649cab36",
        composition="a75dc9deabf72d750eb5d3f333274ed85d2d190e69a09f5aaf08f5c44891604b",
        provenance="1770e4b1c4092d53db0ee5b18aa371465215c04325f4de2610f0d4f740eb0b09",
        data_role="icon_global_invariant_surface",
        provenance_role="icon_global_invariant_surface_provenance",
        input_normalizer="icon-gdt101-pressure-v1",
        normalization="ea9d4a508f42af4389422391d4654598054ca9f39c1d4ba411818bd867a8e0ce",
    ),
    # DWD's 2.2 km ICON-D2 on its native R19B07 mesh (542,040 cells), the
    # same GDT-101 normalization with its own mesh, ladder and cadence rows.
    # DWD also publishes a regular-lat-lon ICON-D2, but that product masks
    # the 17 % of its bounding box outside the model domain in every field,
    # and the mapped route validates each field over its whole extent, so
    # the native mesh is the product the route can read.  Selectors were
    # authored from real 2026-09-27 12Z bytes (grib_ls inventory).
    "icon-d2-grib2-v1": _profile(
        "rw-wps-icon-d2-grib2",
        source_format="grib2",
        mapping="7eaed618da19f5187ce2c230c41e557b9d68d85bfd2a9c5497c4ae2ebe3bf7be",
        composition="a4b05c684fee8db595ea2b16f4cb2ba8af807415af4e494b57f948061268e8a6",
        provenance="0241a993bd971863aed47e34fba254448f3c301f1f362a7ef7228701a4d58559",
        data_role="icon_d2_invariant_surface",
        provenance_role="icon_d2_invariant_surface_provenance",
        input_normalizer="icon-d2-gdt101-model-level-v1",
        normalization="765d2a7f3da6a0a8185e9cac61eac3e7170f3a154fc92460bf08afbcd153dd5c",
    ),
    "20crv3-member-grib2-v1": _profile(
        "rw-wps-20crv3-member-grib2",
        source_format="grib2",
        mapping="903bb0e526edf9bc64321020a610503b4e71be6576c6da36f5339e71520197b9",
        composition="aa4f3fac03c09e8461c5e6c5e04a6bed48b5ad477babc4c75e8dd10fd92fe7b2",
        provenance="d1248e1b091f59841757a98a024cbe2868cebc25308f4eb4f9608e2c1755f3b1",
        data_role="twentycrv3_in_band_surface",
        provenance_role="twentycrv3_in_band_surface_provenance",
    ),
    "20crv3-netcdf-v1": _profile(
        "rw-wps-20crv3-netcdf",
        source_format="netcdf",
        mapping="509573de6f01a64a8d71f72faa84089aafd2ce099db4c172eec214430fbfbb54",
        composition="2c243fe4c4dba1c8f47178f2be583f3a20148d54d77101ee3421d1824d10b1c5",
        provenance="28f6dfbb13b866ec336d0532fd731ffb2d49b4990c2f8a7204a70058339a99af",
        data_role="twentycrv3_netcdf_recovered_invariant",
        provenance_role="twentycrv3_netcdf_recovered_invariant_provenance",
    ),
    # A woof hex run as an ArWen parent: the export door's frames on a
    # regular lat-lon window (region-latlon: or global-mesh), decoded on
    # the parent's own MPAS model levels, as many as the frame carries (55
    # on the default suites, 59 on hrrrv5).  Terrain is in band (HGT in
    # every frame).
    "hex-history-netcdf-v1": _profile(
        "rw-wps-hex-history-netcdf",
        source_format="netcdf",
        mapping="12eb1754e6a40bae1352850ddd36528c0ade3919f29e4afd98be88c4060f93c6",
        composition="bbd2c5b52f13ee8f1ebfac8a138fd109ae883877d5d6fee3a5684172bec8d875",
        provenance="701358a08bbbefaf991af412431da9c2984123fa7d155ffbc1c661c34746aec9",
        data_role="hex_in_band_surface",
        provenance_role="hex_in_band_surface_provenance",
    ),
    # The same hex export from a run on a RUC land surface (the RRFS v2 and
    # hrrrv5 suites): its TSLB/SMOIS carry RUC's nine soil nodes, which the
    # composition samples at the Noah layer midpoints as the HRRR, RAP and
    # RRFS profiles do.  Chosen for a hex-global preparation by the frames'
    # own soil_layers_stag (PROFILE_VARIANTS below), never by the caller.
    "hex-history-ruc9-netcdf-v1": _profile(
        "rw-wps-hex-history-ruc9-netcdf",
        source_format="netcdf",
        mapping="1b337391df6ea4f1044a39feba74bdbd469317cba2adb7d808364dc140c4bda6",
        composition="4c8bdf3c1825d3822ce95728a475271d0b8efe07af6562f9112b5b4113e1799a",
        provenance="5c6a57df515684126fc4957ca783db1ed3a936693336aeda347dbab2e5817942",
        data_role="hex_in_band_surface",
        provenance_role="hex_in_band_surface_provenance",
    ),
    # HRRR's public pressure-level product (wrfprs), decoded through the
    # generic mapped route: the Lambert CONUS grid, grid-relative wind
    # rotation and nine-node RUC soil are all TABLE DATA in these three
    # documents.  Selectors were authored from real 2026-08-15 00Z bytes
    # through the converged grib-core inventory.  Cloud ice also lists
    # CICE (0/6/0), the identity HRRR published it under before HRRRv3
    # (July 2018), after CIMIXR (0/1/82), read from real 2017-01-19 00Z
    # bytes: with CIMIXR alone every earlier cycle was refused at
    # preparation for lacking cloud_ice_mixing_ratio.
    "hrrr-prs-grib2-v1": _profile(
        "rw-wps-hrrr-prs-grib2",
        source_format="grib2",
        mapping="d7d78b1008111be09b9e70f6c375852d6f696c608650cf66063dfab96a2e0776",
        composition="47aab54498092cf08c4d335c85cc11f6510a5b80de7d08b86d9ae021b19eed40",
        provenance="c7f2ea4142fe09c687f2b1ac0f4d4c462cb55398bfe5149fe9008d9d03ff2cc0",
        data_role="hrrr_prs_in_band_surface",
        provenance_role="hrrr_prs_in_band_surface_provenance",
        contributing_provenances={
            "vegetation_surface_provenance": {
                "file": "rw-wps-hrrr-surface-vegetation-grib2.provenance.json",
                "sha256": "af36e1c31cc24813294a9af015b894529f5b9f3beb6103b3ae593b677763f566",
            },
        },
        contributing_mappings={
            "vegetation_surface_mapping": {
                "file": "rw-wps-hrrr-surface-vegetation-grib2.mapping.json",
                "sha256": "2f650fe9c1fbc72549bd59111a48e982b2ee433365c75d464b7a7f4800cab094",
            },
        },
    ),
    # RAP's awp130bgrb product (13 km CONUS Lambert, 50 native hybrid
    # levels): the complete state, in-band terrain and the nine-node RUC
    # soil column in one file per valid time.
    "rap-native-grib2-v1": _profile(
        "rw-wps-rap-native-grib2", source_format="grib2",
        mapping="1023e2571006d3f836938ed56e0c52f995e131e2e0659c4694e7448483ac3cdb",
        composition="5e1191db5f310fef5e6f27af7a8268662785b0e10a1bee844d825931be0e7cc5",
        provenance="89ba6be652b95b99da759d1ae88d09235335f45b41117f767f48fcb228ac3c1c",
        data_role="rap_native_in_band_surface",
        provenance_role="rap_native_in_band_surface_provenance",
    ),
    # HRRR's wrfnat hybrid atmosphere at each valid time; terrain and the
    # nine-node soil column come from the same cycle's wrfprs analysis.
    "hrrr-native-grib2-v1": _profile(
        "rw-wps-hrrr-native-grib2", source_format="grib2",
        mapping="a4f70043fdf428e16c45d3cb54c7f677d79501c35325e3cdd1c4490a7357571b",
        composition="8e8725102f39b5df72ddd28396006ff83cdc52758bfb065bb4afd0341646525b",
        provenance="23f05eb17c5d3373c118df6d3ea84a97530f7e9c386bfae9ae37f34fffd44495",
        data_role="soil_surface_data",
        provenance_role="soil_surface_provenance",
        contributing_provenances={
            "vegetation_surface_provenance": {
                "file": "rw-wps-hrrr-surface-vegetation-grib2.provenance.json",
                "sha256": "af36e1c31cc24813294a9af015b894529f5b9f3beb6103b3ae593b677763f566",
            },
        },
        contributing_mappings={
            "soil_surface_mapping": {
                "file": "rw-wps-hrrr-prs-grib2.mapping.json",
                "sha256": "d7d78b1008111be09b9e70f6c375852d6f696c608650cf66063dfab96a2e0776",
            },
            "vegetation_surface_mapping": {
                "file": "rw-wps-hrrr-surface-vegetation-grib2.mapping.json",
                "sha256": "2f650fe9c1fbc72549bd59111a48e982b2ee433365c75d464b7a7f4800cab094",
            },
        },
    ),
    # RAP's wrfprs product on its own rotated lat-lon lattice (GDT 3.32769,
    # 953 x 834 at 0.121833 degrees, all of North America at 13 km): the
    # awip32 row's 39-level ladder, surface fields, in-band terrain and
    # nine-node RUC soil, with the rotated family carrying the grid and
    # the grid-relative wind rotation.  wrfprs publishes specific humidity
    # on every level (awip32 only RH), and the profile reads that record.
    "rap-wrfprs-grib2-v1": _profile(
        "rw-wps-rap-wrfprs-grib2", source_format="grib2",
        mapping="d7afb7b9f865440a35d8a2fa4c93d5a94edb6a00567cae7168d1900aee336169",
        composition="3acaffb6acb82d01ff778c629928d9ebf684622961a554bd0a719549bc1b825d",
        provenance="0b5fd7ba5305b0a170c5ea57fc53d9b05d6f998d204ef9fe4a5b1e9815aae746",
        data_role="rap_wrfprs_in_band_surface",
        provenance_role="rap_wrfprs_in_band_surface_provenance",
    ),
    # The same wrfprs objects with RAP's condensate (cloud, ice, rain, snow,
    # graupel on pressure levels) and 2 m relative humidity: the state form.
    "rap-wrfprs-state-grib2-v1": _profile(
        "rw-wps-rap-wrfprs-state-grib2", source_format="grib2",
        mapping="e87cce58138600ab614aa298f47c0f10d1e81c88ac4251d710e4a62b488605e1",
        composition="cac95e62b6f7d79adf76f85806442313e62fd74311c91add6b38e0cb0ecf1bbc",
        provenance="0b5fd7ba5305b0a170c5ea57fc53d9b05d6f998d204ef9fe4a5b1e9815aae746",
        data_role="rap_wrfprs_in_band_surface",
        provenance_role="rap_wrfprs_in_band_surface_provenance",
    ),
    # RAP's wrfnat product on the same rotated lattice: the rap-native
    # row's fifty hybrid levels, hydrometeors and aerosol numbers over
    # the whole North American domain.
    "rap-wrfnat-grib2-v1": _profile(
        "rw-wps-rap-wrfnat-grib2", source_format="grib2",
        mapping="0afcb9ba77779227ceb6bbf975fce9f6298aceec8e377fd7cbcdcd54f28e419a",
        composition="a22e253d5ae072f26d9383de5a439711b0a6005bc1147b3e5ab20e145d8382ef",
        provenance="b1732dd7d4a2bbaeaa545db11d0a2850a3f7cde10cf6a0fa503447f4f7924515",
        data_role="rap_wrfnat_in_band_surface",
        provenance_role="rap_wrfnat_in_band_surface_provenance",
    ),
    # RAP's awip32 product (AWIPS grid 221, 32 km Lambert, all of North
    # America): the one public RAP product that carries the complete
    # state in a single file per valid time -- 39 pressure levels
    # (byte-identical ladder to HRRR wrfprs), surface/2 m/10 m fields,
    # in-band terrain, LAND/ICEC, and the nine-node RUC soil column.
    # Selectors were authored from real 2026-08-16 00Z bytes through the
    # converged grib-core inventory.  Pressure-level humidity is RH, so
    # the mapping reuses the GFS profile's declared derivation; no new
    # engine capability was needed -- HRRR's Lambert grid family, wind
    # rotation and node soil carry every RAP-specific fact as table data.
    "rap-awip32-grib2-v1": _profile(
        "rw-wps-rap-awip32-grib2",
        source_format="grib2",
        mapping="016425746d256af4f422f19e94aaa56a4d5339c6fedfc507f6e4f1b548a84597",
        composition="bae76db6052e933906713d877b9029079357a45426ab52387acee0d9a11f385f",
        provenance="9d861f738b9ba72661130b9b174d969c8e134fbf11e191183fccc092a43a6abb",
        data_role="rap_awip32_in_band_surface",
        provenance_role="rap_awip32_in_band_surface_provenance",
    ),
    # HRRR Alaska wrfprs: HRRR's own pressure-level product on its 3 km
    # polar-stereographic Alaska grid (GDT 3.20), the hrrr-prs contract on
    # that grid with its own wrfsfc vegetation donor.
    "hrrr-ak-prs-grib2-v1": _profile(
        "rw-wps-hrrr-ak-prs-grib2",
        source_format="grib2",
        mapping="be0a271f55cf8e68cd50e887ff2725b4c2c459c308b5d30f7fcbc2b9d8de66fd",
        composition="3deb3e14b6a80de82224f5f044b6f9be08247cfe805258736ca5086687f1db7c",
        provenance="42e67a2e55b9cf46b8d4717b5eba7acceb1229f46ec8ccfa65f7a933679774af",
        data_role="hrrr_ak_prs_in_band_surface",
        provenance_role="hrrr_ak_prs_in_band_surface_provenance",
        contributing_provenances={
            "vegetation_surface_provenance": {
                "file": "rw-wps-hrrr-ak-surface-vegetation-grib2.provenance.json",
                "sha256": "fd0467ae52e1b019ab4d00b3a3b1695d1aa2fe0273f7242f16552c5f9fbe6dad",
            },
        },
        contributing_mappings={
            "vegetation_surface_mapping": {
                "file": "rw-wps-hrrr-ak-surface-vegetation-grib2.mapping.json",
                "sha256": "8fee71d933615abb2594c44cf2b4fe39e607a216d27d91778bccf60538fc2a7d",
            },
        },
    ),
    # NCEP's NAM analysis on AWIPS grid 218 (12 km Lambert, CONUS), the
    # 6-hourly analysis series research cases re-run from: 39 pressure
    # levels, the surface/2 m/10 m state, in-band terrain, LAND/ICEC and
    # the four-layer Noah soil column (the GFS layer records).  2 m
    # humidity is RH and rides the declared 2 m RH derivation.  Selectors
    # were read from real 2012-03-02 12Z bytes through grib2_inventory;
    # the files NCAR's archive renames .awphys00.tm00.grib2 from 2017-03-21
    # 12Z (complex packing, 396 messages) carry each of them once: read on
    # 2017-03-21 12Z, 2018-05-01, 2021-12-10, 2021-12-11 and 2025-03-14.
    "nam218-analysis-grib2-v1": _profile(
        "rw-wps-nam218-analysis-grib2",
        source_format="grib2",
        mapping="db17e1569824e04d28b0c6c87aa27ce8283b71bf09d8237e7d86ce01c6d8421b",
        composition="82207be7a71c503ccf298065c668c778b4a89780920edcb875dae3605a60914d",
        provenance="b4b9827b25a2fac309de68699b924b505f5f5f5eca5239287b99625ed9b4a6ec",
        data_role="nam218_in_band_surface",
        provenance_role="nam218_in_band_surface_provenance",
    ),
    # NAM 12 km forecasts (the `nam` source): the nam218 contract with a
    # 3 h boundary spacing; the awphys forecast files carry the analysis
    # files' records on the same grid.
    "nam218-forecast-grib2-v1": _profile(
        "rw-wps-nam218-forecast-grib2",
        source_format="grib2",
        mapping="6380ef442a7b51b85ab4f53877a076b6cc5bff57914e4820ac62b971ed0bee6a",
        composition="82207be7a71c503ccf298065c668c778b4a89780920edcb875dae3605a60914d",
        provenance="91dd9693aac8bfe9466c5f43a5912c9cef58c1dd7990e719f71e6f76010ec64d",
        data_role="nam218_in_band_surface",
        provenance_role="nam218_in_band_surface_provenance",
    ),
    # NCEP's North American Regional Reanalysis on AWIPS grid 221 (the RAP
    # awip32 grid, 32 km Lambert), GRIB1: 29 pressure levels, the surface,
    # 2 m and 10 m state and the four-layer Noah soil column, 3-hourly from
    # 1979.  Terrain and the land mask live only in NARR's fixed-field file,
    # bound as a static broadcast.  Winds are earth-relative (measured).
    "narr-221-grib1-v1": _profile(
        "rw-wps-narr-221-grib1",
        source_format="grib1",
        mapping="1d97c607b7abebd46b6712036ac561be216ad8a9e72b913cdb5c77cb3308fe66",
        composition="70008af8d99d9c5d628386d11186d50e8579adaca81992dc67b91e44f787a6be",
        provenance="670bc662b46547b4e3cd45f29625298a57ce62fb6b6f0fded0360157d993dc9d",
        data_role="narr_fixed_data",
        provenance_role="narr_fixed_provenance",
        contributing_mappings={
            "narr_fixed_mapping": {
                "file": "rw-wps-narr-fixed-grib1.mapping.json",
                "sha256": "ac2180e9c0e91939385f4c8abab75da48ced222a644437f590a3a80a12b955d1",
            },
        },
    ),
    # ECCC's GDPS (GEM global) 15 km regular lat-lon GRIB2 product on MSC
    # Datamart: 33 pressure levels, surface/2m/10m state, a single
    # 0-10 cm ISBA soil layer, and the once-per-cycle analysis
    # invariants (orography, land mask, ice analysis) declared through
    # the generic cycle-invariant/broadcast grammar.  Selectors were
    # authored from real 2026-08-16 00Z bytes through the converged
    # grib-core inventory.
    "gem-gdps-grib2-v1": _profile(
        "rw-wps-gem-gdps-grib2",
        source_format="grib2",
        mapping="3d0ced25560b1f590c326a4e0309eb29c6fd032c65ea2e498efe0f46e1b09b01",
        composition="2f1c6e6b9690a76fab1cd26b2d79d92eb16d5b83613f41a0816bdf92963c2dbf",
        provenance="823e07b38677e3c0c83da984637a4fda83d1eb09be2401cb4e0a9e433820de22",
        data_role="gdps_analysis_invariant_surface",
        provenance_role="gdps_analysis_invariant_surface_provenance",
    ),
    # ECCC's HRDPS (GEM continental 2.5 km) on MSC Datamart: the GDPS
    # field set on a ROTATED lat-lon lattice (GDT 3.1, declared in the
    # mapping's grid block, grid-relative winds rotated at decode), 28
    # pressure levels (1015..50 hPa), in-band terrain at every lead, the
    # land mask and ice analysis as analysis-lead invariants, the
    # published snow water equivalent and the single 0-10 cm soil layer.
    # Selectors were read from real 2026-10-28 12Z bytes.
    "gem-hrdps-grib2-v1": _profile(
        "rw-wps-gem-hrdps-grib2",
        source_format="grib2",
        mapping="43324015f7a4a04c4f0ca1e5e8ebbc43c96dc212d597bc6d56c9c8599ae41b65",
        composition="8da5a4f42ce632e20ec0550b5ddffe4d049786f6378a2f6d1bf278168604bfea",
        provenance="d16a0f90fbc165a7aca15294599c95326d9e62d0087356a0da024e56143bf954",
        data_role="hrdps_in_band_surface",
        provenance_role="hrdps_in_band_surface_provenance",
    ),
    # ECCC's RDPS (GEM regional 10 km): GDPS's 33-level field set and
    # analysis-lead invariants (orography, land mask, ice analysis) on a
    # rotated lat-lon lattice (GDT 3.1).  Selectors read from real
    # 2026-10-28 12Z bytes.
    "gem-rdps-grib2-v1": _profile(
        "rw-wps-gem-rdps-grib2",
        source_format="grib2",
        mapping="fa0263ccec0d64da7f13d22cb08e670a76aa0090af4baa8be2886a883c06b711",
        composition="6dd41fe302bf29e499a7faadd012808055d001537d1d053e2c259ee1fa0dfdc1",
        provenance="00493610974d7d6f26d256aa2c7ea199f4cc043a7b6d70fbacf3d7e7b01c5420",
        data_role="rdps_analysis_invariant_surface",
        provenance_role="rdps_analysis_invariant_surface_provenance",
    ),
    # ECMWF's AIFS single deterministic forecast (open data, 0.25-degree
    # GDT-0 GRIB2): the reduced AI-model field set as TABLE DATA.  The
    # north-to-south row order, the geopotential-to-metres terrain scale
    # and the two-layer ordinal (type 151) soil column are rows in these
    # documents.  The land mask and surface geopotential ride the step-0
    # object alone (the f012 object carries neither), so the mapping
    # declares both composition_bound and the composition binds them from
    # the SAME cycle's step-0 object through a fourth pinned authority,
    # the step-0 donor mapping (this table under its own name, the land
    # mask without a time binding), on the source_cycle_analysis_broadcast
    # clock: every lead of every window reads the cycle's own statics,
    # and the route table fetches that object beside a window starting
    # later.  Selectors were authored from real 2026-08-17 00Z bytes
    # through the converged grib-core inventory.  Earlier AIFS cycles
    # publish pressure-level geopotential and no geopotential height, so
    # the height field lists those records second, scaled to metres.
    "aifs-single-grib2-v1": _profile(
        "rw-wps-aifs-single-grib2",
        source_format="grib2",
        mapping="39d38e5150678e45252795475289b8f1feef2fc90a51dcb22bbd0eb7f9a41d34",
        composition="dcbd1b9ca4fb60544f969f6c495d9bde38cb93fd60673b737b298efa906a84e5",
        provenance="26e16197183f4d2b6dffc9c732b9d18933ae26118b40d61617663a1355557f2c",
        data_role="aifs_single_in_band_surface",
        provenance_role="aifs_single_in_band_surface_provenance",
        contributing_mappings={
            "aifs_single_step0_donor_mapping": {
                "file": "rw-wps-aifs-single-step0-donor.mapping.json",
                "sha256": (
                    "99adc3a8894c2d19ba37d6da6d53418a95dcf32c2b1094b86"
                    "e8ccd1feecb7b02"
                ),
            },
            # Sea ice: AIFS publishes no sea-ice field at any lead, so
            # every start had no sea ice anywhere.  The composition binds
            # sea_ice_fraction to the same cycle's GFS analysis ICEC (the
            # route's declared gfs f000 donor), nearest 0.25-degree cell.
            # AIFS publishes no snow on the ground either: its snow water is
            # that analysis's WEASD.
            "seaice_mapping": {
                "file": "rw-wps-earth2-gdas-donor.mapping.json",
                "sha256": "76e7aac0a3b7b5653faaeaac5b37cdf4d8e760cdb5d4f348cb8d0770a865f0f0",
            },
        },
        contributing_provenances={
            "seaice_provenance": {
                "file": "rw-wps-gfs-analysis-seaice-snow.provenance.json",
                "sha256": "6855b638fe87bccda387c961e607558671000bc3cda6e1683e7675981488d223",
            },
        },
    ),
    # ECMWF's open-data IFS oper product at 0.25 degrees: a plain global
    # GDT-0 latitude/longitude GRIB2 feed with 14 pressure levels,
    # in-band surface geopotential for terrain, and the four IFS soil
    # layers addressed by ordinal on fixed-surface type 151 (declared as
    # the composition's indexed selector_depth_binding).  Selectors were
    # authored from real 2026-08-16 00Z bytes through the converged
    # grib-core inventory.
    "ecmwf-open-data-oper-grib2-v1": _profile(
        "rw-wps-ecmwf-open-data-oper-grib2",
        source_format="grib2",
        mapping="dfef15665494a7decd1663cde5c3c4884518c3cee5070ce0051d30569a500265",
        composition="069b4f3c4afb516ad8f195c1e0c74c57c5a986c9785096c5a4f0c1e7ebd13f95",
        provenance="c574a07fb303620eab432eea89dad3e765ccd510d965f2b0734c4e278d435b8b",
        data_role="ecmwf_open_data_in_band_surface",
        provenance_role="ecmwf_open_data_in_band_surface_provenance",
        # Sea ice: ECMWF open data publishes thickness only, never a
        # concentration (0.25- and 0.1-degree indexes checked 2026-10-28),
        # so every IFS start had no sea ice anywhere.  The composition
        # binds sea_ice_fraction to the same cycle's GFS analysis ICEC (the
        # route's declared gfs f000 donor), nearest 0.25-degree cell.
        # Snow water: the files' own from the 2025-11-20 12Z cycle, that
        # analysis's WEASD for the cycles before it.
        contributing_mappings={
            "seaice_mapping": {
                "file": "rw-wps-earth2-gdas-donor.mapping.json",
                "sha256": "76e7aac0a3b7b5653faaeaac5b37cdf4d8e760cdb5d4f348cb8d0770a865f0f0",
            },
        },
        contributing_provenances={
            "seaice_provenance": {
                "file": "rw-wps-gfs-analysis-seaice-snow.provenance.json",
                "sha256": "6855b638fe87bccda387c961e607558671000bc3cda6e1683e7675981488d223",
            },
        },
    ),
    # NCEP's GDAS analysis-cycle pgrb2 at 0.25 degrees: record-for-record
    # the GFS pgrb2 catalogue (696/696 at f000, MEASURED), arriving at a
    # different acquisition path with analysis-cycle semantics -- hourly
    # f000..f009 only, ~+7 h latency.  The four Noah soil layers are
    # bound by their scaled type-106 depth pairs (the integer level key
    # collides between the first two layers), soil moisture is an NCEP
    # local-table row selected by octets, and the accuracy facts ride the
    # provenance document: even f000 is stamped a forecast in the bytes,
    # and the one analysis-stamped product has no land surface at all.
    # Selectors were authored from real 2026-08-17 06Z bytes through the
    # converged grib-core inventory.
    "gfs-pressure-grib2-v1": _profile(
        "rw-wps-gfs-pressure-grib2", source_format="grib2",
        mapping="8bae1d5e68f9aa7586841bff14750c2a9d279ec1a4a07ab6aa274bf4df305a8f",
        composition="821c95afc8ec03e455a89620949c3690155600d7d99824d1755c93ac420eb246",
        provenance="1f2cc7f3504befed0f1d511f209cf4c322757a109107966c6c35f7da7722459f",
        data_role="native_surface", provenance_role="native_surface_provenance",
    ),
    "hafs-pressure-grib2-v1": _profile(
        "rw-wps-hafs-pressure-grib2", source_format="grib2",
        mapping="78d3482bacda761f430690eed668ce6bf20c0d7586f8626cb6c7c39b03efc71e",
        composition="fe6e27a640e2b2f5f69439efbc65316d4b8b4c939743495e10a97e79e0001e72",
        provenance="04a3a2c333943fcbcd7096078d0f1949a87b7e1be0886d1a8fabfbc86b5913e6",
        data_role="native_surface", provenance_role="native_surface_provenance",
        contributing_mappings={"physical_analysis_surface_mapping": {
            "file": "rw-wps-earth2-gdas-donor.mapping.json",
            "sha256": "76e7aac0a3b7b5653faaeaac5b37cdf4d8e760cdb5d4f348cb8d0770a865f0f0"}},
        contributing_provenances={"physical_analysis_surface_provenance": {
            "file": "rw-wps-hafs-surface-donor.provenance.json", "sha256": "ef8b44c684bbcd36c8ecaccdfdee18c9ec35fdf5626746e5cd758a439d9f780e"}},
    ),
    "gdas-pgrb2-0p25-grib2-v1": _profile(
        "rw-wps-gdas-pgrb2-0p25-grib2",
        source_format="grib2",
        mapping="2711d2f7815ef66607b241ca0b063d4e8efe2ec7461fb0b6bb3cc273c422cb10",
        composition="7d57188638a53ecf8771ce4779c7923015cee519b63318f6dcd0982798abf75d",
        provenance="13105c86f74d247d8795c075458ccc87bea1de5f663d53b805a1765aaa07c5a6",
        data_role="gdas_pgrb2_in_band_surface",
        provenance_role="gdas_pgrb2_in_band_surface_provenance",
    ),
    # NCEP's AIGFS (GraphCast-based 0.25-degree global AI forecast): the
    # barest product in the catalog, and the first ATMOSPHERE-ONLY
    # profile -- six 3-D fields on 13 pressure levels plus 2 m/10 m/MSLP
    # state, and NO land surface of any kind.  Its composition role is
    # therefore the explicit PENDING declaration (loading it refuses by
    # naming the missing state), and the profile decodes/inspects without
    # initializing until the cross-source land-surface donor lands.  The
    # acquisition identity is part of the profile: operational bytes are
    # NOMADS-only and carry subCentre 0, while an S3 bucket serves a
    # DIFFERENT experimental run under identical filenames with
    # subCentre 2 -- every selector pins subcenter=0 so the imposter
    # refuses by name.  Selectors were authored from real 2026-08-17 00Z
    # bytes through the converged grib-core inventory.
    "aigfs-nomads-grib2-v1": _profile(
        "rw-wps-aigfs-nomads-grib2",
        source_format="grib2",
        mapping="0bb2fd3721a3feebf08eab3340331c6833e61afbbf6ed18313ae1187d5d3fcb9",
        composition="39953c876827616ee0142a26729a2d9813d062ca9350500e0d232a901cd00b41",
        provenance="7199ecd0f94c06d8c1d98829ebf66f24a78905ccc6cf52643aeba6e2f2979fad",
        composition_state="pending_cross_source",
    ),
    # NVIDIA Earth-2 model output (FourCastNet 3, SFNO, Pangu, Aurora,
    # FengWu, GraphCast, AIFS through earth2studio) as Earth2Studio's
    # NetCDF4Backend writes it: one variable per field and level, (time,
    # lead_time, lat, lon), no units in the file (the mapping's
    # producer_attributes carries Earth2Studio's lexicon).  The land
    # surface these models do not publish is borrowed from the ERA5
    # analysis at the forecast's initialization (ARCO, keyless) through the
    # cross-source composition, as the AIGFS hybrid borrows it from GDAS.
    # Authored from woof/authorities/earth2-models.v1.json by
    # tools/author_earth2_profile.py; proven on real FCN3 bytes 2026-10-19.
    "earth2-stormcast-hrrr-netcdf-v1": _profile(
        "rw-wps-earth2-stormcast-hrrr-netcdf",
        source_format="netcdf",
        mapping="2e6af9915e614fd7be957e609395f683a63911685e6ebcc13cf886eaf9c39099",
        composition="15f1aeea7d67238d1051e7f2281902249795ceb4825812e1f4351a45285a4e17",
        provenance="fd1bc9b8c483a1eae96a4dabcb2da2fd76b7e31a8563f07a5d8e2af1430a7a76",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-earth2-hrrr-native-donor.mapping.json",
                "sha256": "ae11ad9bf901080e4f91b24c02182491f8da2bde8e12853b2e4fe25b93b0a284",
            },
        },
    ),
    "earth2-stormcast-conus-hrrr-netcdf-v1": _profile(
        "rw-wps-earth2-stormcast-conus-hrrr-netcdf",
        source_format="netcdf",
        mapping="5cc05dbda0c4758b501d8447838b85b162cd800a995c3979bd73239fa5aa731d",
        composition="15f1aeea7d67238d1051e7f2281902249795ceb4825812e1f4351a45285a4e17",
        provenance="f79502c269ee0083dd2bddde3227c6f36653ad63fac72c672714c384f8690e15",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-earth2-hrrr-native-donor.mapping.json",
                "sha256": "ae11ad9bf901080e4f91b24c02182491f8da2bde8e12853b2e4fe25b93b0a284",
            },
        },
    ),
    "earth2-pl13-q-netcdf-v1": _profile(
        "rw-wps-earth2-pl13-q-netcdf",
        source_format="netcdf",
        mapping="ad404343d04cddca3043bb5fc2f5a576271c156938b04345e997903997b2e463",
        composition="bb20dfd16ec30d36f6fcb87f38d9b182475d30e329cfc3359cec7947ad32d974",
        provenance="d7669b42f26025394711fff48ffdf77ed55c394f8ee49401e96700672a5e88d3",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-era5-arco-netcdf-donor.mapping.json",
                "sha256": "0eb33d4f59f1ecc56a0413cf32510ec9511525ab12e6055bc62de59ef07ea687",
            },
        },
    ),
    "earth2-sparse-r-netcdf-v1": _profile(
        "rw-wps-earth2-sparse-r-netcdf",
        source_format="netcdf",
        mapping="1292f37366f4e72e5a33a5b093a5932db1558d7ae727fc6995ff92b02b2f18f4",
        composition="5ac10288a9bf8f6e0d924b555cc54ce36be9c877ee0d75d74a6e72b1df6865db",
        provenance="e943126d9d1a7ba720d081cd84479cacfd21a9ddee7770c7045f4866d2ce9faa",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-era5-arco-netcdf-donor.mapping.json",
                "sha256": "0eb33d4f59f1ecc56a0413cf32510ec9511525ab12e6055bc62de59ef07ea687",
            },
        },
    ),
    "earth2-pl13-q-gfs-netcdf-v1": _profile(
        "rw-wps-earth2-pl13-q-gfs-netcdf",
        source_format="netcdf",
        mapping="529d1817d577a401261ba540dcda640c57806ff240d5e65dc011a00d087ead76",
        composition="5c488572fa57247401da6f71d3aac2c35c0f07c66954933f9d18d3dfa16c56fa",
        provenance="2e0f1ee196bb021770fe65d3594e60c5e6327896086ec39d41a47755b74faa0f",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-earth2-gdas-donor.mapping.json",
                "sha256": "76e7aac0a3b7b5653faaeaac5b37cdf4d8e760cdb5d4f348cb8d0770a865f0f0",
            },
        },
    ),
    "earth2-pl13-q-ifs-netcdf-v1": _profile(
        "rw-wps-earth2-pl13-q-ifs-netcdf",
        source_format="netcdf",
        mapping="0272c36c71f4291535c32e609c1880860bb876a981540dabd848c1cc0b62a7c0",
        composition="04da808f42efb5639bf9320277f1393a59e79fa61b8b53f4d157edd0c5238997",
        provenance="c36ed78faf190fa64a74c56a96a0a824fd726e603c6d450cd49f4b5e4cc80404",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-earth2-ifs-donor.mapping.json",
                "sha256": "aff5b36bdda29f11afe745a0364600cd0be429d4a9e0caea6f4243b54412442e",
            },
            # Sea ice: ECMWF open data publishes no concentration; the IFS
            # donor's fetch route takes the same cycle's GFS analysis ICEC
            # (role seaice_data), bound to the nearest 0.25-degree cell.
            "seaice_mapping": {
                "file": "rw-wps-earth2-gdas-donor.mapping.json",
                "sha256": "76e7aac0a3b7b5653faaeaac5b37cdf4d8e760cdb5d4f348cb8d0770a865f0f0",
            },
        },
        contributing_provenances={
            "seaice_provenance": {
                "file": "rw-wps-gfs-analysis-seaice.provenance.json",
                "sha256": "2ced4ae3b2d6f8974fd9a259b97bf18483f972b41e66ff1b112b297468b0af64",
            },
        },
    ),
    "earth2-sparse-r-gfs-netcdf-v1": _profile(
        "rw-wps-earth2-sparse-r-gfs-netcdf",
        source_format="netcdf",
        mapping="fb30f85c61195eef812d1c6c090f2f899dcff19c3d3e65459005d3c6092c8731",
        composition="20300a1f506d9967f117f32ef0a37966fc3daf05b105dc3740ad29a9e15a32df",
        provenance="da211e1692e0cc5fe42314750f6d4e51b4e73ed3328cf453cc8e57a6e2c87d45",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-earth2-gdas-donor.mapping.json",
                "sha256": "76e7aac0a3b7b5653faaeaac5b37cdf4d8e760cdb5d4f348cb8d0770a865f0f0",
            },
        },
    ),
    "earth2-sparse-r-ifs-netcdf-v1": _profile(
        "rw-wps-earth2-sparse-r-ifs-netcdf",
        source_format="netcdf",
        mapping="b59f3ae92faf017a534477410406ef3a4e07df0a640fafcb8d7d1b41bea293d7",
        composition="a5c6c55bbb530844e50047abd414d6db553924b7f1bc93128bd5da2ed7fe03b4",
        provenance="6db4e0cc0dfd7acf8dbcc5098c7234b856c15416d85977c09e88343ff3cfbb1d",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-earth2-ifs-donor.mapping.json",
                "sha256": "aff5b36bdda29f11afe745a0364600cd0be429d4a9e0caea6f4243b54412442e",
            },
            # Sea ice: ECMWF open data publishes no concentration; the IFS
            # donor's fetch route takes the same cycle's GFS analysis ICEC
            # (role seaice_data), bound to the nearest 0.25-degree cell.
            "seaice_mapping": {
                "file": "rw-wps-earth2-gdas-donor.mapping.json",
                "sha256": "76e7aac0a3b7b5653faaeaac5b37cdf4d8e760cdb5d4f348cb8d0770a865f0f0",
            },
        },
        contributing_provenances={
            "seaice_provenance": {
                "file": "rw-wps-gfs-analysis-seaice.provenance.json",
                "sha256": "2ced4ae3b2d6f8974fd9a259b97bf18483f972b41e66ff1b112b297468b0af64",
            },
        },
    ),
    "earth2-pl13-rh-netcdf-v1": _profile(
        "rw-wps-earth2-pl13-rh-netcdf",
        source_format="netcdf",
        mapping="2d4b7312fcdd83b7cc62b3dd5f472d3fc94a5834a65ad69d2e85619fb328d273",
        composition="bb20dfd16ec30d36f6fcb87f38d9b182475d30e329cfc3359cec7947ad32d974",
        provenance="18bdf0efcec53e64d545f2ab967f33032e6acfc36035bbfd6a357d4797b3c50c",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-era5-arco-netcdf-donor.mapping.json",
                "sha256": "0eb33d4f59f1ecc56a0413cf32510ec9511525ab12e6055bc62de59ef07ea687",
            },
        },
    ),
    "earth2-pl13-rh-gfs-netcdf-v1": _profile(
        "rw-wps-earth2-pl13-rh-gfs-netcdf",
        source_format="netcdf",
        mapping="803da5b3f4a2dce4391591c6fe83aa5170cc94c003c1a5bf8bf20d41b2a0bad9",
        composition="5c488572fa57247401da6f71d3aac2c35c0f07c66954933f9d18d3dfa16c56fa",
        provenance="7bb015276a5419babe33c4aeb9019fdc80f53a81bdc977c6906d76965300348c",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-earth2-gdas-donor.mapping.json",
                "sha256": "76e7aac0a3b7b5653faaeaac5b37cdf4d8e760cdb5d4f348cb8d0770a865f0f0",
            },
        },
    ),
    "earth2-pl13-rh-ifs-netcdf-v1": _profile(
        "rw-wps-earth2-pl13-rh-ifs-netcdf",
        source_format="netcdf",
        mapping="d8805cbf80aab48dd3047a7cd9768c78e82b6315a328883c7a2e7b6840dae3b6",
        composition="04da808f42efb5639bf9320277f1393a59e79fa61b8b53f4d157edd0c5238997",
        provenance="a811349f4d226412b41203c0513fde35028773e4dd700d0860e33592f3159140",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-earth2-ifs-donor.mapping.json",
                "sha256": "aff5b36bdda29f11afe745a0364600cd0be429d4a9e0caea6f4243b54412442e",
            },
            # Sea ice: ECMWF open data publishes no concentration; the IFS
            # donor's fetch route takes the same cycle's GFS analysis ICEC
            # (role seaice_data), bound to the nearest 0.25-degree cell.
            "seaice_mapping": {
                "file": "rw-wps-earth2-gdas-donor.mapping.json",
                "sha256": "76e7aac0a3b7b5653faaeaac5b37cdf4d8e760cdb5d4f348cb8d0770a865f0f0",
            },
        },
        contributing_provenances={
            "seaice_provenance": {
                "file": "rw-wps-gfs-analysis-seaice.provenance.json",
                "sha256": "2ced4ae3b2d6f8974fd9a259b97bf18483f972b41e66ff1b112b297468b0af64",
            },
        },
    ),
    # The AIGFS HYBRID: the same operational NOMADS atmosphere (every
    # selector still pins subcenter=0 against the S3/EAGLE imposter) made
    # RUNNABLE by borrowing the six canonicals AIGFS does not publish --
    # terrain, land mask, skin temperature, 2 m humidity, and the
    # four-layer soil column -- from the SAME CYCLE's GFS 0.25-degree
    # analysis (its f000 posts before the first AIGFS lead; the GDAS file
    # of the cycle, taken until 3.0.19, posts three hours later) through the cross-source composition (field_sources,
    # source_cycle_analysis_broadcast clock).  Surface pressure, which
    # AIGFS does not publish either, is derived at every lead from its own
    # mean-sea-level pressure at the analysis terrain height, so the
    # column mass follows the forecast instead of holding the analysis
    # value.  The donor
    # decodes through its own mapping, shipped here as a fourth pinned
    # authority: the checked-in GFS pressure-level table with one
    # table-data change (2 m specific humidity DIRECTLY selected, because
    # a borrowed field must be directly selected in the donor).  Proven on
    # real 2026-08-17 00Z NOMADS + GDAS bytes.
    "aigfs-gdas-hybrid-grib2-v1": _profile(
        "rw-wps-aigfs-gdas-hybrid-grib2",
        source_format="grib2",
        mapping="a12cf1d8eb8453387d3f0c28e23c0d1626c0155d2d5938771d11f05978933c55",
        composition="a7d1a0ed760d8eecd93ac2b888b743e8d2ec04b20534fc07847fc6da41d357dd",
        provenance="d39f190c6a15f00a4671fc4a02b1d0fedbc2e68eab30dfa50be67748b3507113",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-gdas-pgrb2-donor.mapping.json",
                "sha256": (
                    "a335ac3d0fb92c634344aa447c9932e0cfb39095a2ca8b56"
                    "950d10121a334771"
                ),
            },
        },
    ),
    # One MEMBER of NCEP's GEFS v12 through the generic mapped route:
    # the 0.5-degree pgrb2a + pgrb2b pair of a single member.  The two
    # products' isobaric level sets are exactly disjoint (measured zero
    # overlap on every variable), so the mapping's 31-level ladder is
    # only satisfiable by both files of the SAME member; every selector
    # pins PDT 1, which is what refuses the geavg/gespr statistic files
    # (PDT 2) and the PDT-11 accumulation twins at the byte level.  The
    # four Noah soil layers split across the pair (0-0.1 m in pgrb2a,
    # the rest in pgrb2b) under the measured 66-percent ocean bitmap;
    # terrain is in band but migrates products (analysis: pgrb2a;
    # forecast steps: pgrb2b -- measured), so the terrain supplement is
    # the same a+b pair per valid time, proven invariant across the
    # window.  Which members exist and how their
    # bytes verify is the sibling members grammar below -- this profile
    # answers only how a verified member's FIELDS decode.  Selectors
    # were authored from real 2026-08-17 00Z bytes through the converged
    # grib-core inventory.
    "gefs-v11-flat-grib2-v1": _profile(
        "rw-wps-gefs-v11-flat-grib2",
        source_format="grib2",
        mapping="2d69d2afb27384a393c0880634c7a990e54e442d5d1b4df6f79ab1bc9536354f",
        composition="20b454f08f5a6a1995e9c3051cfd75c0f7a87948038794a7df5df9c96b554658",
        provenance="8659bf35897a1c35a01fce996f5ce5c5682701c2198944485bce3947baf03dd0",
        data_role="gefs_member_in_band_surface",
        provenance_role="gefs_member_in_band_surface_provenance",
    ),
    "gefs-v11-grib2-v1": _profile(
        "rw-wps-gefs-v11-grib2",
        source_format="grib2",
        mapping="d65f44aa8455771731c8aec4e5ed023e03663aad6bf4e4004c424e5aaf5ea95b",
        composition="65fa7756915f178d96ac67455f381caba3d466c2b33efe86eaeedf54d542a4fc",
        provenance="815a4bee91429d90d29a1a172f9e7e2e1479e7538cb3fa5e5c2fde0eb1b69739",
        data_role="gefs_member_in_band_surface",
        provenance_role="gefs_member_in_band_surface_provenance",
    ),
    "gefs-ensemble-grib2-v1": _profile(
        "rw-wps-gefs-ensemble-grib2",
        source_format="grib2",
        mapping="4464aaa05df2ac226f386f14b19cadda30eb792fff3af66060a0aedd5f5752e1",
        composition="f7db1f0399456334c86b4aad0a1591a3e1faf38fba190d7a439ce96fecebf529",
        provenance="5f7644c1cb68f06a347602d60b63443170c33973efa98e530c254a463f3fe154",
        data_role="gefs_member_in_band_surface",
        provenance_role="gefs_member_in_band_surface_provenance",
    ),
    # DWD open data's ICON-EU through the generic mapped route: the
    # 20-level pressure ladder, once-per-cycle invariant FR_LAND/HSURF, and
    # the TERRA soil column (temperature at nine depth nodes, water as
    # column-integrated mass over the eight layers whose midpoints are
    # those interior nodes).  Selectors were authored from real
    # 2026-08-17 00Z bytes through the converged grib-core inventory.
    # From 2026-12-01 DWD publishes ICON-EU on its native grid-62 mesh
    # only, so the profile is normalized first by the same GDT-101 stage
    # as ICON global; the remapped intermediates carry the regular-window
    # names and the same product sections, so the mapping, composition and
    # provenance documents read them as before.
    "icon-eu-regular-grib2-v1": _profile(
        "rw-wps-icon-eu-regular-grib2",
        source_format="grib2",
        mapping="bc5fb784c689a14e3e9704047781467051d9568c4c9c2c246f024350fb15a9b4",
        composition="8b6b4bb55c3fcb5db58ba7755138c9b91958e7f025ee2bff54ef6c153119b9a8",
        provenance="79ed94eee82ef0dc90b0e5b4ea79ce437f9006aa80d873bc297542002421fa57",
        data_role="icon_eu_invariant_surface",
        provenance_role="icon_eu_invariant_surface_provenance",
        input_normalizer="icon-eu-gdt101-pressure-v1",
        normalization="8e2f8a3fa9214a8ed9ff3f28a96ee63be286e4e699d127ac10ef87c6bb849cda",
        contributing_mappings={
            # Sea ice: DWD publishes none for ICON-EU; the fetch route takes the
            # ICEC of the newest GFS analysis at least three hours before the
            # start (role seaice_data), bound to the nearest 0.25-degree cell.
            "seaice_mapping": {
                "file": "rw-wps-earth2-gdas-donor.mapping.json",
                "sha256": "76e7aac0a3b7b5653faaeaac5b37cdf4d8e760cdb5d4f348cb8d0770a865f0f0",
            },
        },
        contributing_provenances={
            "seaice_provenance": {
                "file": "rw-wps-gfs-earlier-analysis-seaice.provenance.json",
                "sha256": "55ca6f280d36af50a0c89a477b50377cf0a81a30c0463f707ea098920bbef292",
            },
        },
    ),
    # NCEP's operational AI global ensemble member state (Project EAGLE,
    # 0.25-degree GDT-0 GRIB2, 13 pressure levels), completed by a
    # same-cycle physical analysis through the CROSS-SOURCE composition:
    # the member product publishes no soil, no land mask, no orography,
    # no skin temperature and no 2 m humidity, so the mapping declares
    # those six gaps composition_bound and the composition binds them to
    # the packaged donor mapping under source_cycle_analysis_broadcast.
    # Surface pressure is derived at every lead from the member's own
    # mean-sea-level pressure at the analysis terrain height: the NOMADS
    # sfc product carries no surface pressure, and the record the AWS
    # mirror appends sits on the AI model's own orography, not on the
    # terrain the composition pairs it with.
    # Every selector pins PDT 1 -- the individual-member template -- so
    # deterministic bytes and ensemble statistics refuse at the mapped
    # decode itself.  Member identity is verified separately by the
    # packaged rw-wps.members.v1 grammar (`woof-member-prep`).
    # Selectors were authored from real 2026-08-17 00Z bytes through the
    # extended grib-core inventory.
    "aigefs-member-hybrid-grib2-v1": _profile(
        "rw-wps-aigefs-member-hybrid-grib2",
        source_format="grib2",
        mapping="5fac59fa232d3f6b13c3affb9f216565cb579eaca0b309d1511e15a443c9dd0d",
        composition="b126517bafccde9c28ca3775162d02cf3f8bce79ffcb230c3a5b9bc7c91f1525",
        provenance="282a9f38a16d927d31e275b315126653ca085a65916f6504478f2126d9cebe8b",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-gdas-pgrb2-donor.mapping.json",
                "sha256": (
                    "a335ac3d0fb92c634344aa447c9932e0cfb39095a2ca8b56"
                    "950d10121a334771"
                ),
            },
        },
    ),
    # RRFS -- HRRR's operational successor, flowing today on the
    # noaa-rrfs-ops-pds bucket and NOMADS rrfs/v1.0.  The 3 km CONUS grid
    # is bit-for-bit HRRR's Lambert (measured from real bytes: every
    # geolocating octet identical), so the entire HRRR wrfprs machinery
    # carries it as table data.  What is RRFS's own is also table data:
    # the 45-level pressure ladder (2 hPa top, 70 hPa where HRRR has 75,
    # no 1013.2 hPa entry) and the split of the state across a
    # prslev/2dfld file PAIR -- prslev is pure upper air, so the terrain
    # supplement and every surface/soil selector resolve in the 2dfld
    # files, which the caller passes alongside.  Selectors were authored
    # from real prototype-cycle bytes (2026-08-12 00Z) and cross-checked
    # against the live operational cycle (2026-08-17 00Z) through the
    # converged grib-core inventory: 19 of 19 fields, exactly one record
    # each per valid time, pair disjoint.
    "rrfs-prslev-2dfld-state-grib2-v1": _profile(
        "rw-wps-rrfs-prslev-2dfld-state-grib2",
        source_format="grib2",
        mapping="1c2e099b455353321a4938a7b46318e17e634cd490aeb9644ac9b1a67b2dfac6",
        composition="b57bc35aa7d210fc51011164f0e4f826e1e9f8e0f348c930ccf0037bd923a41b",
        provenance="e364f22ec917bfd991ec3bb756aa49b697d03c7cd425d40a35501dd769f279de",
        data_role="rrfs_prslev_2dfld_in_band_surface",
        provenance_role="rrfs_prslev_2dfld_in_band_surface_provenance",
    ),
    "rrfs-prslev-2dfld-grib2-v1": _profile(
        "rw-wps-rrfs-prslev-2dfld-grib2",
        source_format="grib2",
        mapping="1e6acf49820a1a916fc9b87ace96e12081f855fb8e2922064c1fd1084314406d",
        composition="a632eae5203e92eeb4f6af5ee1fcfe2f24c1e03c7a5124f73a669fbb4e1ca6b1",
        provenance="e364f22ec917bfd991ec3bb756aa49b697d03c7cd425d40a35501dd769f279de",
        data_role="rrfs_prslev_2dfld_in_band_surface",
        provenance_role="rrfs_prslev_2dfld_in_band_surface_provenance",
    ),
    # One RRFS ensemble MEMBER from the public rrfsens subset, completed by
    # its DECLARED COMPANION: the deterministic prslev+2dfld pair of the
    # same cycle, decoded through the deterministic RRFS mapping above as
    # a pinned contributing authority.  The member subset stops at 250 hPa
    # and has no soil, skin temperature or land mask.  Every member field
    # pins product definition template 1, so the member's own decode never
    # mixes runs; the composition's companion row stacks the companion's
    # 14 levels above 250 hPa onto the member's columns and lends the land
    # state through the ordinary field_sources grammar.  The composition
    # receipt names which levels and fields came from which run.  Without
    # the companion's files there is no soil state and the model top sits
    # above the data, and the front door refuses with the row's words.
    "rrfs-ens-member-companion-grib2-v1": _profile(
        "rw-wps-rrfs-ens-member-companion-grib2",
        source_format="grib2",
        mapping="8f5d9a9a6e35899330b2938c2ee4897ed06973fe2b9929515de4c31e8474150e",
        composition="8cbf09e3507850a8a0eb99b10a1376c62600fb54b6788cbeed80f88e75de5c72",
        provenance="e1c3997fb2b0e24cfcc671347d3cd6aea68af7f39523e5bc86040a87102649e9",
        data_role="rrfs_ens_member_in_band_surface",
        provenance_role="rrfs_ens_member_in_band_surface_provenance",
        contributing_provenances={
            "rrfs_ens_companion_provenance": {
                "file": "rw-wps-rrfs-prslev-2dfld-grib2.provenance.json",
                "sha256": "e364f22ec917bfd991ec3bb756aa49b697d03c7cd425d40a35501dd769f279de",
            },
        },
        contributing_mappings={
            "rrfs_ens_companion_mapping": {
                "file": "rw-wps-rrfs-prslev-2dfld-grib2.mapping.json",
                "sha256": "1e6acf49820a1a916fc9b87ace96e12081f855fb8e2922064c1fd1084314406d",
            },
        },
    ),
    # The same member-with-companion contract on the three further domains
    # NOAA publishes members on (Alaska 3 km polar-stereographic, Hawaii and
    # Puerto Rico 2.5 km Mercator), each with the deterministic RRFS pair of
    # its own domain as companion.  Derived from the CONUS documents by
    # specs/rrfs-ens-domains.profile-spec.json: the grid and names differ,
    # the record contract does not.
    "rrfs-ens-ak-member-companion-grib2-v1": _profile(
        "rw-wps-rrfs-ens-member-companion-ak-grib2",
        source_format="grib2",
        mapping="0aacfddf12b5ef41875fc478626d077e995131bbfe5e1d86a11ae920973ea5ed",
        composition="5de254239c9c05f3cc81b7ff6ef1acc3b5743845ccf8a8f2862e5c5c8326beea",
        provenance="5f5a63f6866f91b0950bd22b7d2d9414400049b6f4b36870cce50aa6628a1c0e",
        data_role="rrfs_ens_member_in_band_surface",
        provenance_role="rrfs_ens_member_in_band_surface_provenance",
        contributing_provenances={
            "rrfs_ens_companion_provenance": {
                "file": "rw-wps-rrfs-prslev-2dfld-ak-grib2.provenance.json",
                "sha256": "ba273649f1b8efa2b21754aa5fd41159ab4bc06d5e25c9d6a94452ad5df2e2f2",
            },
        },
        contributing_mappings={
            "rrfs_ens_companion_mapping": {
                "file": "rw-wps-rrfs-prslev-2dfld-ak-grib2.mapping.json",
                "sha256": "aa3ac4a3196d30ecdabb4489056462a608efbb90969ef26def0ba840bdfcc225",
            },
        },
    ),
    "rrfs-ens-hi-member-companion-grib2-v1": _profile(
        "rw-wps-rrfs-ens-member-companion-hi-grib2",
        source_format="grib2",
        mapping="34fc29e51651c073686093284a4c04d75ef7d0b296bf7b75de39e2e7aa0097cf",
        composition="77f974e048a5496ccbf8ebb259fd048127ec8b5f2c0f96f9683e42b4ccb1261b",
        provenance="eb449444d7512c439ec09fc43ee7394619c0a373aec428875ce0abb8edf85e20",
        data_role="rrfs_ens_member_in_band_surface",
        provenance_role="rrfs_ens_member_in_band_surface_provenance",
        contributing_provenances={
            "rrfs_ens_companion_provenance": {
                "file": "rw-wps-rrfs-prslev-2dfld-hi-grib2.provenance.json",
                "sha256": "6b9eb5f845d408eb68f731a144f40d675c077731d1c94722cd368a64b679d655",
            },
        },
        contributing_mappings={
            "rrfs_ens_companion_mapping": {
                "file": "rw-wps-rrfs-prslev-2dfld-hi-grib2.mapping.json",
                "sha256": "3f9379de4f76fe7e9ec5828b3c838adab847632f7e25ca4425447c1dc95ccfa2",
            },
        },
    ),
    "rrfs-ens-pr-member-companion-grib2-v1": _profile(
        "rw-wps-rrfs-ens-member-companion-pr-grib2",
        source_format="grib2",
        mapping="a6248786cec14d4e093482ba2349a40477f59a41c98ea86f6a52a2fc8ce2d7b8",
        composition="19cac1a34e60d0d44b90ed7a2b6cdd14ea2559e8fede04a147e2ea0fb58ba5e8",
        provenance="f308a47edb3a29ed13ccf290ea73acc469c3d9936e92e680cd9ec82243f946cd",
        data_role="rrfs_ens_member_in_band_surface",
        provenance_role="rrfs_ens_member_in_band_surface_provenance",
        contributing_provenances={
            "rrfs_ens_companion_provenance": {
                "file": "rw-wps-rrfs-prslev-2dfld-pr-grib2.provenance.json",
                "sha256": "cef8a35648fdd4c08483e8022ed4e64de004a96d3849a696590728c7367ee9c0",
            },
        },
        contributing_mappings={
            "rrfs_ens_companion_mapping": {
                "file": "rw-wps-rrfs-prslev-2dfld-pr-grib2.mapping.json",
                "sha256": "bf06cb581545325c89fb27c89d36910145f858ed67802bef0879c34a92f30e01",
            },
        },
    ),
    # The same member and companion, with the companion's condensate lent:
    # the deterministic run's cloud water, ice, rain, snow and graupel are
    # taken level for level at every level of the composed column (the
    # member publishes none), read through the deterministic hex-state
    # mapping.  Opt-in: the member's own start stays dry as published.
    "rrfs-ens-member-companion-condensate-grib2-v1": _profile(
        "rw-wps-rrfs-ens-member-companion-condensate-grib2",
        source_format="grib2",
        mapping_stem="rw-wps-rrfs-ens-member-companion-grib2",
        mapping="8f5d9a9a6e35899330b2938c2ee4897ed06973fe2b9929515de4c31e8474150e",
        composition="0a74f44a5434ce16e4f839e5bec6644bb7cf974766ef445118d78bd9675e6b80",
        provenance="f4af7da7771441cae1d16401a253ccb718831c596a7080228e89c6f0f7826855",
        data_role="rrfs_ens_member_in_band_surface",
        provenance_role="rrfs_ens_member_in_band_surface_provenance",
        contributing_provenances={
            "rrfs_ens_companion_provenance": {
                "file": "rw-wps-rrfs-prslev-2dfld-state-grib2.provenance.json",
                "sha256": "e364f22ec917bfd991ec3bb756aa49b697d03c7cd425d40a35501dd769f279de",
            },
        },
        contributing_mappings={
            "rrfs_ens_companion_mapping": {
                "file": "rw-wps-rrfs-prslev-2dfld-state-grib2.mapping.json",
                "sha256": "1c2e099b455353321a4938a7b46318e17e634cd490aeb9644ac9b1a67b2dfac6",
            },
        },
    ),
    # The same lent condensate on Alaska, Hawaii and Puerto Rico: each member
    # takes the five from the deterministic RRFS of its own map (3.0.20).
    # Derived from the CONUS documents by specs/rrfs-ens-domains.profile-spec.json.
    "rrfs-ens-ak-member-companion-condensate-grib2-v1": _profile(
        "rw-wps-rrfs-ens-member-companion-condensate-ak-grib2",
        source_format="grib2",
        mapping_stem="rw-wps-rrfs-ens-member-companion-ak-grib2",
        mapping="0aacfddf12b5ef41875fc478626d077e995131bbfe5e1d86a11ae920973ea5ed",
        composition="3570a7b95fb138451488213cf50fe21b4fe938ddde579dfe4a0559c65ba0b78c",
        provenance="9681be4bf97bddb552ca2fc6a3120843d76da02f5722e64630836c06bbc79b3a",
        data_role="rrfs_ens_member_in_band_surface",
        provenance_role="rrfs_ens_member_in_band_surface_provenance",
        contributing_provenances={
            "rrfs_ens_companion_provenance": {
                "file": "rw-wps-rrfs-prslev-2dfld-ak-state-grib2.provenance.json",
                "sha256": "ba273649f1b8efa2b21754aa5fd41159ab4bc06d5e25c9d6a94452ad5df2e2f2",
            },
        },
        contributing_mappings={
            "rrfs_ens_companion_mapping": {
                "file": "rw-wps-rrfs-prslev-2dfld-ak-state-grib2.mapping.json",
                "sha256": "878742c69390c9fe532f5f28507fb5f723affb65ac21e0ad29e60638636a1c1a",
            },
        },
    ),
    "rrfs-ens-hi-member-companion-condensate-grib2-v1": _profile(
        "rw-wps-rrfs-ens-member-companion-condensate-hi-grib2",
        source_format="grib2",
        mapping_stem="rw-wps-rrfs-ens-member-companion-hi-grib2",
        mapping="34fc29e51651c073686093284a4c04d75ef7d0b296bf7b75de39e2e7aa0097cf",
        composition="785f0fc8caca8d5de690cccafb71b2be52cdfb2da4324e4cec688bb1d8888cae",
        provenance="536ff62c9396b233fc0b284fbc9a258a5ae8878c2f1217bad8f71d07b1c2ad47",
        data_role="rrfs_ens_member_in_band_surface",
        provenance_role="rrfs_ens_member_in_band_surface_provenance",
        contributing_provenances={
            "rrfs_ens_companion_provenance": {
                "file": "rw-wps-rrfs-prslev-2dfld-hi-state-grib2.provenance.json",
                "sha256": "6b9eb5f845d408eb68f731a144f40d675c077731d1c94722cd368a64b679d655",
            },
        },
        contributing_mappings={
            "rrfs_ens_companion_mapping": {
                "file": "rw-wps-rrfs-prslev-2dfld-hi-state-grib2.mapping.json",
                "sha256": "de5b404244ac2564d5a351beaa255b0da8999fe6cf516cf1c93ff5d295b6a723",
            },
        },
    ),
    "rrfs-ens-pr-member-companion-condensate-grib2-v1": _profile(
        "rw-wps-rrfs-ens-member-companion-condensate-pr-grib2",
        source_format="grib2",
        mapping_stem="rw-wps-rrfs-ens-member-companion-pr-grib2",
        mapping="a6248786cec14d4e093482ba2349a40477f59a41c98ea86f6a52a2fc8ce2d7b8",
        composition="d60d217f94f20472810e9ce3253b8fd60311cb4eae742e2e3ec0b4f50bc71a32",
        provenance="55ceb4c8695b9fab5ed180e9e6222fa9ce82eaecd4c5845ff667d89c39c99d6f",
        data_role="rrfs_ens_member_in_band_surface",
        provenance_role="rrfs_ens_member_in_band_surface_provenance",
        contributing_provenances={
            "rrfs_ens_companion_provenance": {
                "file": "rw-wps-rrfs-prslev-2dfld-pr-state-grib2.provenance.json",
                "sha256": "cef8a35648fdd4c08483e8022ed4e64de004a96d3849a696590728c7367ee9c0",
            },
        },
        contributing_mappings={
            "rrfs_ens_companion_mapping": {
                "file": "rw-wps-rrfs-prslev-2dfld-pr-state-grib2.mapping.json",
                "sha256": "933ea0a1506946b8f350c11a550592f54ffa14716bc926d1a9c9b5532c71b408",
            },
        },
    ),
    # ERA5 on its NATIVE 137 hybrid sigma-pressure model levels -- the
    # first shipped profile whose vertical coordinate is not a pressure
    # ladder.  The A/B interface coefficients ride IN BAND as the GRIB2
    # Section-4 coordinate-values (pv) octets, so nothing about this
    # source needs a per-model channel: the decode reads the 276 values
    # the producer wrote, materializes p = A + B*ps, and integrates
    # geopotential height hydrostatically from the borrowed terrain.
    # The model-level product publishes the prognostic atmosphere and
    # NOTHING else -- no soil, no land mask, no orography, no skin
    # temperature, no 2 m or 10 m diagnostics, and surface pressure only
    # as lnsp (which affine-only unit transforms cannot exponentiate) --
    # so the same-hour ERA5 pressure-level/single-level analysis is the
    # cross-source donor for all ten of those fields, decoded through
    # its own pinned mapping.  It also lends the water state the
    # pressure-level route reads from the same file -- sea surface
    # temperature, sea ice and the lake model's water and ice -- so the
    # two routes assemble the same water temperature from one donor
    # instead of this one giving every lake its skin temperature, and
    # the snow water equivalent, which this route otherwise started at
    # zero everywhere.
    # Proven on real 2026-05-30 CDS bytes: both
    # engines byte-identical on air_pressure and geopotential_height
    # (max ULP 0) and a preparation to rc 0 -- for a donor on the same
    # lattice as the atmosphere.  When the two CDS files sit on lattices
    # shifted by part of a cell (corners off the 0.25 lattice), the
    # donor is regridded by the native engine (bilinear, mask-aware,
    # nearest for the land mask; one donor step of edge allowance) and
    # the receipt says so (era5-137 grid mismatch, 2026-11-10).
    "era5-model-level-l137-grib2-v1": _profile(
        "rw-wps-era5-model-level-l137-grib2",
        source_format="grib2",
        mapping="905b9fc86df796ca4f45ba397e780d5a310ca39a8ea7e3f760d02c15cf1886d7",
        composition="56e212ee9724dae99406a424d6df43ee3cfedb15d76f7deff2e28a83788fa324",
        provenance="3c6477f94c1ab3428c5f3f1d6fb29c57ca9620dfecf41d600ca165df8609da7c",
        data_role="physical_analysis_surface_data",
        provenance_role="physical_analysis_surface_provenance",
        contributing_mappings={
            "physical_analysis_surface_mapping": {
                "file": "rw-wps-era5-plev-surface-donor.mapping.json",
                "sha256": (
                    "3077b7aab1939a836bd216c92f2cd72aaf6fc09bc8efb01fab0ce1e647d2910e"
                ),
            },
        },
    ),
})


#: Packaged ``rw-wps.members.v1`` documents: the ensemble member-
#: addressing grammars.  A members document is table data of the same
#: standing as a profile -- an ensemble source's member set, filename
#: patterns, byte-verification contract and statistic namespace are
#: rows in one JSON, pinned here by SHA-256, and adding an ensemble is
#: one document plus one row.  It is a separate table from
#: :data:`_PACKAGED_PROFILES` because the two answer different
#: questions (how to decode fields vs. which trajectory a file is), and
#: an ensemble can have a members grammar before its field mapping
#: exists -- which is exactly the state GEFS and AIGEFS ship in.
_PACKAGED_MEMBER_GRAMMARS = MappingProxyType({
    "rrfs-ops-subset-grib2-members-v1": MappingProxyType({
        "file": "rw-wps-rrfs-ops-subset-grib2.members.json",
        "sha256": "2924d472498e298b01cf3a34fe876a950803b1007be8a22e7b639c13a82ad217",
    }),
    "rrfs-ops-subset-ak-grib2-members-v1": MappingProxyType({
        "file": "rw-wps-rrfs-ops-subset-ak-grib2.members.json",
        "sha256": "288d6ba7a6bc895a6b38e8a13ae8322884f091a6928667d4fe595b517946501e",
    }),
    "rrfs-ops-subset-hi-grib2-members-v1": MappingProxyType({
        "file": "rw-wps-rrfs-ops-subset-hi-grib2.members.json",
        "sha256": "24d58b5234d5cd8befaa41f05de7b2de74342f44c09e70f01722d94f35805fc2",
    }),
    "rrfs-ops-subset-pr-grib2-members-v1": MappingProxyType({
        "file": "rw-wps-rrfs-ops-subset-pr-grib2.members.json",
        "sha256": "a52c9dbbcbb943308eb115122027c70ca81b4f2c5df7b6e4b3b709b93ca6d3d7",
    }),
    "ecmwf-ens-open-grib2-members-v1": MappingProxyType({
        "file": "rw-wps-ecmwf-ens-open-grib2.members.json",
        "sha256": "f5e3103d949b1851171bdad56e19203c2716170fa77c5003728324cda7104167",
    }),
    # NCEP GEFS v12, the 0.5-degree atmos pgrb2a/b (and 0.25-degree
    # pgrb2s) member files: 31 forecasts whose encoded ensemble size
    # says 30 (the octet excludes the control), whose control is flagged
    # low-resolution control (type 1), and whose mean/spread files
    # (geavg/gespr) share the member directories and filename pattern.
    # Every declared value was measured from real 2026-08-17 00Z bytes
    # through the extended grib-core inventory.
    "gefs-v11-flat-grib2-members-v1": MappingProxyType({
        "file": "rw-wps-gefs-v11-flat-grib2.members.json",
        "sha256": "c6eb2d709eb1be7641c41cedfeb43c2441918abd980ecde1931ff3882fc0cd5f",
    }),
    "gefs-reforecast-grib2-members-v1": MappingProxyType({'file': 'rw-wps-gefs-reforecast-grib2.members.json', 'sha256': 'fe51794a16335247b4b177fe6901ff5b8f66b94ebbde1e716407351a2ebaca10'}),
    "gefs-reforecast-weekly-grib2-members-v1": MappingProxyType({'file': 'rw-wps-gefs-reforecast-weekly-grib2.members.json', 'sha256': 'cf8668dff0ca704ac0382a24990212b91c236160a550a392d7c1d430203b3bd1'}),
    "gefs-v11-grib2-members-v1": MappingProxyType({
        "file": "rw-wps-gefs-v11-grib2.members.json",
        "sha256": "cd18697dffe60a37ec7cd968460eb51595286c63e6add20f465076be334aa593",
    }),
    "gefs-ensemble-grib2-members-v1": MappingProxyType({
        "file": "rw-wps-gefs-ensemble-grib2.members.json",
        "sha256": (
            "7342f58bb0c01c5c8a6b051a7d7619245a2f48743e3760cbfcff64de28f6ca7c"
        ),
    }),
    # NCEP AIGEFS (Project EAGLE), the operational AI global ensemble:
    # 31 members whose member identity is a PATH component (every leaf
    # filename is byte-identical across members), whose encoded ensemble
    # size says 31 (control included -- the opposite octet convention
    # from GEFS), and whose control carries NO control flag
    # (typeOfEnsembleForecast like every perturbed member: 6 as NOMADS
    # serves it, 3 in the AWS mirror's rewritten copy;
    # perturbationNumber == 0 is the only discriminator), and whose
    # mirror serves part of its archive under another writer's octets
    # (declared per class as rewrites).  Every declared value was
    # measured from real bytes through the extended grib-core inventory.
    "aigefs-ensemble-grib2-members-v1": MappingProxyType({
        "file": "rw-wps-aigefs-ensemble-grib2.members.json",
        "sha256": (
            "7d8237d0ad3d5010380527beaeea9ea8f68c3b4154a37bb4394dc0e71d21795c"
        ),
    }),
})


def packaged_member_grammar_ids() -> tuple[str, ...]:
    """Every packaged members document this distribution ships, sorted."""

    return tuple(sorted(_PACKAGED_MEMBER_GRAMMARS))


def packaged_member_grammar_sha256(grammar_id: str) -> str:
    """One members document's immutable SHA-256, without touching disk."""

    return str(_member_grammar_row(grammar_id)["sha256"])


def _member_grammar_row(grammar_id: str) -> Mapping[str, object]:
    try:
        return _PACKAGED_MEMBER_GRAMMARS[grammar_id]
    except KeyError:
        raise KeyError(
            f"unknown packaged member grammar {grammar_id!r}; this "
            f"distribution ships {sorted(_PACKAGED_MEMBER_GRAMMARS)}"
        ) from None


def packaged_member_grammar(grammar_id: str) -> Path:
    """Resolve and byte-verify one packaged members document."""

    row = _member_grammar_row(grammar_id)
    path = (_AUTHORITY_ROOT / str(row["file"])).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"packaged member grammar {grammar_id} is missing: {path}")
    observed = hashlib.sha256(path.read_bytes()).hexdigest()
    if observed != row["sha256"]:
        raise RuntimeError(
            f"packaged member grammar {grammar_id} hash differs: "
            f"expected {row['sha256']}, got {observed}")
    return path


#: The physical field contract of a NATIVE preparation implementation: the
#: units, target-grid dimensions, vector basis and source operation of every
#: array its physical store carries, its vertical coordinate, the evidence
#: it must be given, and the sentences it refuses with.  A mapped source
#: needs no row here, because its contract is read from its own packaged
#: mapping.  These two were Python tables in one module per source; they
#: are documents now, pinned by SHA-256 like every other authority and read
#: by one module (:mod:`woof.ensemble.physical_fields`), so an
#: implementation with the same capabilities is one document plus one row.
_PACKAGED_PHYSICAL_CONTRACTS = MappingProxyType({
    "gfs-pgrb2-0p25-physical-fields-v1": MappingProxyType({
        "file": "rw-wps-gfs-pgrb2-0p25.physical-fields.json",
        "sha256": "ad9622d505b598581d1cfa62f2f5735dd7914f2f7f1be23799a193b88130aeb2",
    }),
    "hrrr-f00-f12-physical-fields-v1": MappingProxyType({
        "file": "rw-wps-hrrr-f00-f12.physical-fields.json",
        "sha256": "80358e88924cbf4920a4a7f85cd7ce7b852be8749e77218c4a9c26c3eb4be8e9",
    }),
})


def packaged_physical_contract_ids() -> tuple[str, ...]:
    """Every packaged physical field contract this distribution ships, sorted."""

    return tuple(sorted(_PACKAGED_PHYSICAL_CONTRACTS))


def _physical_contract_row(contract_id: str) -> Mapping[str, object]:
    try:
        return _PACKAGED_PHYSICAL_CONTRACTS[contract_id]
    except KeyError:
        raise KeyError(
            f"unknown packaged physical field contract {contract_id!r}; this "
            f"distribution ships {sorted(_PACKAGED_PHYSICAL_CONTRACTS)}"
        ) from None


def packaged_physical_contract_sha256(contract_id: str) -> str:
    """One physical field contract's immutable SHA-256, without touching disk."""

    return str(_physical_contract_row(contract_id)["sha256"])


def packaged_physical_contract(contract_id: str) -> Path:
    """Resolve and byte-verify one packaged physical field contract."""

    row = _physical_contract_row(contract_id)
    path = (_AUTHORITY_ROOT / str(row["file"])).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"packaged physical field contract {contract_id} is missing: {path}")
    observed = hashlib.sha256(path.read_bytes()).hexdigest()
    if observed != row["sha256"]:
        raise RuntimeError(
            f"packaged physical field contract {contract_id} hash differs: "
            f"expected {row['sha256']}, got {observed}")
    return path


def packaged_normalizer_ids() -> tuple[str, ...]:
    """Every input normalizer this distribution ships, sorted."""

    return tuple(sorted(
        str(row["input_normalizer"]) for row in _PACKAGED_PROFILES.values()
        if row.get("input_normalizer")))


def _normalizer_profile(name: str) -> str:
    for profile_id, row in _PACKAGED_PROFILES.items():
        if row.get("input_normalizer") == name:
            return profile_id
    raise KeyError(
        f"unknown packaged input normalizer {name!r}; this distribution "
        f"ships {list(packaged_normalizer_ids())}"
    )


def packaged_normalization(name: str) -> Path:
    """Resolve and byte-verify one packaged normalization document.

    The argument is the NORMALIZER NAME a profile declares, not a path: a
    name this distribution does not ship never becomes a file read.
    """

    profile_id = _normalizer_profile(name)
    profile = _PACKAGED_PROFILES[profile_id]
    file_name = profile["files"]["normalization"]      # type: ignore[index]
    expected = profile["sha256"]["normalization"]      # type: ignore[index]
    path = (_AUTHORITY_ROOT / str(file_name)).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"packaged {profile_id} normalization authority is missing: {path}")
    observed = hashlib.sha256(path.read_bytes()).hexdigest()
    if observed != expected:
        raise RuntimeError(
            f"packaged {profile_id} normalization authority hash differs: "
            f"expected {expected}, got {observed}")
    return path


def packaged_profile(profile_id: str) -> Mapping[str, object]:
    """The declaration for one packaged profile, or a useful refusal."""

    try:
        return _PACKAGED_PROFILES[profile_id]
    except KeyError:
        raise KeyError(
            f"unknown packaged source profile {profile_id!r}; this "
            f"distribution ships {sorted(_PACKAGED_PROFILES)}"
        ) from None


def packaged_profile_ids() -> tuple[str, ...]:
    """Every packaged profile this distribution ships, sorted."""

    return tuple(sorted(_PACKAGED_PROFILES))


def packaged_authorities(profile_id: str) -> Mapping[str, Path]:
    """Resolve and byte-verify one packaged profile's three authorities."""

    profile = packaged_profile(profile_id)
    names: Mapping[str, str] = profile["files"]        # type: ignore[assignment]
    expected: Mapping[str, str] = profile["sha256"]    # type: ignore[assignment]
    resolved: dict[str, Path] = {}
    for role in PROFILE_ROLES:
        path = (_AUTHORITY_ROOT / names[role]).resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"packaged {profile_id} {role} authority is missing: {path}"
            )
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != expected[role]:
            raise RuntimeError(
                f"packaged {profile_id} {role} authority hash differs: "
                f"expected {expected[role]}, got {observed}"
            )
        resolved[role] = path
    return MappingProxyType(resolved)


#: Parsing is cached by the verified bytes, never by mutable filesystem times.
_COMPOSITIONS: dict[str, tuple[str, Mapping[str, object]]] = {}


def packaged_composition(profile_id: str) -> Mapping[str, object]:
    """Verify every authority and parse the exact verified composition bytes."""
    profile = packaged_profile(profile_id)
    names = profile["files"]
    expected = profile["sha256"]
    composition = None
    for role in PROFILE_ROLES:
        path = (_AUTHORITY_ROOT / names[role]).resolve()
        data = path.read_bytes()
        observed = hashlib.sha256(data).hexdigest()
        if observed != expected[role]:
            raise RuntimeError(f"packaged {profile_id} {role} authority hash differs: "
                               f"expected {expected[role]}, got {observed}")
        if role == "composition":
            composition = data
    digest = hashlib.sha256(composition).hexdigest()
    cached = _COMPOSITIONS.get(profile_id)
    if cached is None or cached[0] != digest:
        _COMPOSITIONS[profile_id] = (digest, MappingProxyType(json.loads(composition)))
    return _COMPOSITIONS[profile_id][1]


def packaged_contributing_mappings(profile_id: str) -> Mapping[str, Path]:
    """Resolve and byte-verify one profile's contributing mapping documents.

    Empty for a profile whose composition declares no ``field_sources``
    bindings.  Each returned path is the packaged donor mapping the front
    door must pass as ``--contributing-mapping role=path``; the bytes are
    verified against the profile pin here, and the composition's own
    pinned digest re-verifies them at decode.
    """

    profile = packaged_profile(profile_id)
    declared: Mapping[str, Mapping[str, str]] = (
        profile["contributing_mappings"])    # type: ignore[assignment]
    resolved: dict[str, Path] = {}
    for role, pin in declared.items():
        path = (_AUTHORITY_ROOT / pin["file"]).resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"packaged {profile_id} contributing mapping {role!r} is "
                f"missing: {path}"
            )
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != pin["sha256"]:
            raise RuntimeError(
                f"packaged {profile_id} contributing mapping {role!r} hash "
                f"differs: expected {pin['sha256']}, got {observed}"
            )
        resolved[role] = path
    return MappingProxyType(resolved)


def packaged_provenance_files(profile_id: str) -> Mapping[str, Path]:
    """The pinned provenance document of every composition role.

    A contributor can carry its own evidence without aliasing another
    authority file. Undeclared contributors retain the primary evidence.
    """
    profile = packaged_profile(profile_id)
    primary = packaged_authorities(profile_id)["provenance"]
    composition = packaged_composition(profile_id)
    roles = {str(profile["provenance_role"]), *(
        str(binding["provenance_role"])
        for binding in composition.get("field_sources", {}).values())}
    declared = profile.get("contributing_provenances", {})
    if set(declared) - roles:
        raise ValueError("packaged contributing provenance names a role the composition does not use")
    result = {}
    for role in sorted(roles):
        pin = declared.get(role)
        if pin is None:
            result[role] = primary
            continue
        path = (_AUTHORITY_ROOT / pin["file"]).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]:
            raise RuntimeError(
                f"packaged {profile_id} provenance {role!r} hash differs; "
                "other evidence must not be attributed to the contributor")
        result[role] = path
    return MappingProxyType(result)


def packaged_authority_sha256(profile_id: str) -> Mapping[str, str]:
    """One profile's immutable SHA-256 contract, without touching disk."""

    return packaged_profile(profile_id)["sha256"]   # type: ignore[return-value]


#: Packaged profiles a source's profile hands its preparation to when the
#: source's own files say they are laid out another way.  One source can
#: write more than one layout: a woof hex export carries the soil column
#: of the land surface its run used, Noah's four layers or RUC's nine
#: nodes, under one source id.  Each variant is a full profile of its own
#: (three pinned documents); the front door picks the one whose layered
#: soil selectors the first input file satisfies, and the forecast runner
#: accepts a preparation bound to any of them by its composition pin.
#: THE BREAKAGE THIS PREVENTS (a recorded run, 2026-11-10): an
#: ArWen downscale of a hex run on the RRFS v2 suite was refused at prep,
#: "soil_temperature selector layer_value=10.0 matches 0 entries of
#: 'soil_layers_stag' ([0.0, 0.5, 3.0, 7.5, ...])", because the only
#: hex-history profile named Noah's layers.
PROFILE_VARIANTS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "hex-history-netcdf-v1": ("hex-history-ruc9-netcdf-v1",),
})


def packaged_profile_family(profile_id: str) -> tuple[str, ...]:
    """The profile and its layout variants, the profile itself first."""

    return (profile_id, *PROFILE_VARIANTS.get(profile_id, ()))


def packaged_variant_for_composition(profile_id: str, composition_sha256: str) -> str:
    """The member of ``profile_id``'s family whose composition is pinned at
    ``composition_sha256``; ``profile_id`` itself when none is (its own
    checks then refuse the preparation as before)."""

    for member in packaged_profile_family(profile_id):
        if packaged_authority_sha256(member)["composition"] == composition_sha256:
            return member
    return profile_id


def _layer_selectors(profile_id: str) -> dict[str, set[float]]:
    """``{layer_dimension: {layer_value, ...}}`` over the profile's soil column."""

    composition = json.loads(packaged_authorities(profile_id)["composition"].read_text(encoding="utf-8"))
    soil = composition.get("soil_layers") or {}
    wanted: dict[str, set[float]] = {}
    for row in [*soil.get("source_layers", ()), *soil.get("source_nodes", ())]:
        for selector in (row.get("selectors") or {}).values():
            if isinstance(selector, Mapping) and "layer_value" in selector and "layer_dimension" in selector:
                wanted.setdefault(str(selector["layer_dimension"]), set()).add(float(selector["layer_value"]))
    return wanted


def packaged_variant_for_inputs(profile_id: str, files) -> str:
    """The member of ``profile_id``'s family whose layered soil selectors the
    first readable input file answers exactly: every value it names is on the
    file's layer coordinate, and the coordinate holds no other.  ``profile_id``
    when it has no variants, no file can be read yet, or none matches (its own
    decode then refuses with the coordinate it found)."""

    family = packaged_profile_family(profile_id)
    if len(family) == 1:
        return profile_id
    first = next((Path(f) for f in files or () if Path(f).is_file()), None)
    if first is None:
        return profile_id
    # The layer coordinates are decoded in Rust like every other NetCDF read
    # (woof.netcdf_bridge).  A file the bridge cannot read -- or no bridge
    # -- leaves the profile as named, and its own decode refuses with why.
    from woof.netcdf_bridge import Dataset, NetcdfBridgeMissing, NetcdfDecodeError
    try:
        from woof.io.netcdf_serialization import netcdf4_session  # one thread in HDF5 at a time
        with netcdf4_session(), Dataset(first) as dataset:
            names = [name for name in dataset.variables if name in dataset.dimensions]
            dataset.prefetch(names)
            coordinates = {name: {float(v) for v in dataset.variables[name][:].ravel().tolist()}
                           for name in names}
    except (OSError, KeyError, ValueError, TypeError,
            NetcdfBridgeMissing, NetcdfDecodeError):
        return profile_id
    for member in family:
        wanted = _layer_selectors(member)
        if wanted and all(coordinates.get(dim) == values for dim, values in wanted.items()):
            return member
    return profile_id


def packaged_contributing_sha256(profile_id: str) -> Mapping[str, str]:
    """The contributing-mapping pin table, without touching the filesystem."""

    profile = packaged_profile(profile_id)
    declared: Mapping[str, Mapping[str, str]] = (
        profile["contributing_mappings"])       # type: ignore[assignment]
    return MappingProxyType({
        role: str(row["sha256"]) for role, row in declared.items()
    })


def packaged_contributing_provenance_sha256(profile_id: str) -> Mapping[str, str]:
    """The contributor provenance pin table, without touching the filesystem.

    Keyed by composition provenance role: exactly the roles whose own
    document :func:`woof.initial_source.decode_initial_analysis` retains as
    ``<role>.json`` evidence beside the primary provenance.  Empty for a
    profile whose contributors all carry the primary provenance document.
    """

    profile = packaged_profile(profile_id)
    primary = profile["files"]["provenance"]            # type: ignore[index]
    declared: Mapping[str, Mapping[str, str]] = profile.get(
        "contributing_provenances", {})                 # type: ignore[assignment]
    return MappingProxyType({
        role: str(row["sha256"]) for role, row in declared.items()
        if row["file"] != primary
    })


def twentycrv3_authorities() -> Mapping[str, Path]:
    """Resolve and byte-verify the exact packaged 20CRv3 GRIB2 authorities."""

    return packaged_authorities("20crv3-member-grib2-v1")


def twentycrv3_authority_sha256() -> Mapping[str, str]:
    """Return the immutable SHA-256 contract without touching the filesystem."""

    return packaged_authority_sha256("20crv3-member-grib2-v1")


#: The GFS WPS Vtable `woof adapt` documents as its worked example.
#:
#: It lived in `configs/`, which is not a package, so the wheel did not
#: carry it and a pip user following the documented adapt flow was told
#: to pass a file their install did not have.  It ships beside the
#: 20CRv3 authorities now, under the same recursive package-data glob
#: and the same byte contract, because it is the same kind of thing: an
#: immutable input a front door reads, not a config anyone edits.
_GFS_VTABLE_NAME = "Vtable.GFS.rw-wps"
#: Re-pinned 2026-07-30 to the committed bytes: 9e391880... -> ec8e615b...
#:
#: The old value was this file's CRLF form.  It is not a JSON file, so
#: the per-path ``woof/authorities/*.json text eol=lf`` rule did not
#: cover it, and on a Windows clone (git-for-Windows defaults
#: core.autocrlf=true) it materialized with CRLF -- which is the
#: checkout the constant was taken from, and the wheel that was built
#: from it.  The same file on Linux, and in the object database, is LF,
#: so this gate could only ever have been true on one platform: the
#: byte contract it exists to enforce was itself platform-dependent.
#:
#: The repository now declares ``* -text``, so every checkout gets the
#: committed bytes and this is the one hash for all of them.  Nothing
#: was widened: the file is unchanged, the check is unchanged, and the
#: constant now names what the file actually is.
_GFS_VTABLE_SHA256 = (
    "ec8e615ba724b3ddf114c4c199a81083b3a17b4e1705055ec016f1769144090e")


def packaged_gfs_vtable() -> Path:
    """Resolve and byte-verify the packaged GFS WPS Vtable."""

    path = (_AUTHORITY_ROOT / _GFS_VTABLE_NAME).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"packaged GFS Vtable is missing: {path}")
    observed = hashlib.sha256(path.read_bytes()).hexdigest()
    if observed != _GFS_VTABLE_SHA256:
        raise RuntimeError(
            f"packaged GFS Vtable hash differs: expected "
            f"{_GFS_VTABLE_SHA256}, got {observed}")
    return path


def packaged_gfs_vtable_sha256() -> str:
    """The immutable SHA-256 contract, without touching the filesystem."""

    return _GFS_VTABLE_SHA256


#: The mapping target key that widens ``boundary_interval_seconds`` from
#: the one spacing a series must have to the finest one it may have.
BOUNDARY_MULTIPLES_KEY = "accept_boundary_interval_multiples"


def boundary_interval_refusal(target: Mapping[str, object], seconds: int,
                              *, subject: str = "mapped cadence") -> str | None:
    """Why a mapping target refuses a uniform boundary interval, or None.

    ``boundary_interval_seconds`` names the publisher's own spacing.  A
    target that also declares :data:`BOUNDARY_MULTIPLES_KEY` takes a
    uniform series at any whole multiple of that spacing: every valid
    time in such a series is one the publisher wrote, and no mapped field
    depends on the spacing, because the mapping grammar has no
    time-window statistic to bind one to.  Without the key the declared
    spacing is the only one the target takes, which is what every
    mapping that does not declare it keeps.

    ONE function for the decode's frame check, the direct export's
    contract check and the doors that write a cadence, so a cadence one
    of them accepts cannot be refused by another.
    """

    declared = target.get("boundary_interval_seconds")
    if target.get(BOUNDARY_MULTIPLES_KEY) is True:
        declared = int(declared)
        if seconds > 0 and seconds % declared == 0:
            return None
        return (f"{subject} {seconds} seconds is not a whole multiple of "
                f"the {declared} seconds the target contract declares")
    if declared is not None and int(declared) == seconds:
        return None
    return f"{subject} {seconds} seconds differs from target contract {declared!r}"


def boundary_interval_takes(target: Mapping[str, object]) -> str:
    """The spacings a mapping target takes, as a refusal sentence says them.

    Read by every door that refuses a cadence on a preparation's behalf,
    so each says what :func:`boundary_interval_refusal` decides.
    """

    spacing_h = int(target["boundary_interval_seconds"]) / 3600
    if target.get(BOUNDARY_MULTIPLES_KEY) is True:
        return f"any whole multiple of {spacing_h:g} h"
    return f"{spacing_h:g} h and no other spacing"


#: Parsed mapping targets, keyed by profile and the verified bytes' digest.
_TARGETS: dict[str, tuple[str, Mapping[str, object]]] = {}


def packaged_mapping_target(profile_id: str) -> Mapping[str, object]:
    """One packaged profile's verified mapping ``target`` contract."""

    path = packaged_authorities(profile_id)["mapping"]
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    cached = _TARGETS.get(profile_id)
    if cached is None or cached[0] != digest:
        target = json.loads(data).get("target")
        if not isinstance(target, dict):
            raise RuntimeError(
                f"packaged {profile_id} mapping declares no target contract")
        _TARGETS[profile_id] = (digest, MappingProxyType(target))
    return _TARGETS[profile_id][1]


#: Mapping ``target`` keys that decide which requests a mapping admits and
#: nothing it decodes, each with its reason.  A preparation copies the
#: mapping it ran into its evidence and binds that document's digest
#: everywhere (manifest, composition receipt, cache identity), so when a
#: release adds or changes one of these keys every earlier preparation's
#: digest stops matching the packaged pin although its frames are the
#: same bytes (A166: A159 added the first key below to ten mappings).
#:
#: - :data:`BOUNDARY_MULTIPLES_KEY`: which uniform boundary spacings a
#:   series may have.  Frames are decoded one valid time at a time by the
#:   same ``fields`` table, and the mapping grammar has no time-window
#:   statistic, so a frame does not depend on it; the spacing a
#:   preparation was made at is still held to the packaged target by
#:   :func:`bound_mapping_refusal`.
#: - ``boundary_interval_seconds``: the spacing those multiples count
#:   from (A173 moved icon-global's from 3 h to the 1 h DWD posts).  For
#:   the same reason it decides which series are admitted and no frame:
#:   a frame is one valid time, and a preparation's own spacing is held to
#:   the packaged target, so a 3 h icon-global preparation made before
#:   A173 is still icon-global's.
#:
#: A key joins this set only with the reason it cannot change a frame.
ADMISSION_ONLY_TARGET_KEYS = frozenset({BOUNDARY_MULTIPLES_KEY,
                                        "boundary_interval_seconds"})

#: Mapping ``grid`` keys that decide which files are admitted and nothing
#: decoded, on the same rule:
#:
#: - ``published_first_points``: other encodings of the declared first
#:   grid point that a publisher writes for the same grid (HRRRv1's
#:   millidegree corner, 2.8.9).  A record matching one is admitted as the
#:   declared grid; the frame header and every array come from the
#:   declared ``parameters``, so a preparation made before the key existed
#:   holds the same frames.
ADMISSION_ONLY_GRID_KEYS = frozenset({"published_first_points"})

#: Mapping ``fields.<name>`` keys of the same kind:
#:
#: - ``repeated_record``: which of two messages a publisher wrote for one
#:   record the field reads (HRRRv1's repeated HGT, 2.8.9).  Without it a
#:   repeat is refused, so every frame a preparation decoded before the
#:   key existed had no repeat, and the key reads it the same way.
ADMISSION_ONLY_FIELD_KEYS = frozenset({"repeated_record"})


def mapping_decode_identity(document: Mapping[str, object]) -> str:
    """SHA-256 of a mapping document without its admission-only keys.

    Canonical JSON of the parsed document (sorted keys, no whitespace), so
    two documents with this digest equal parse to the same fields,
    derivations, grid and target, which is everything the engine decodes
    from; only :data:`ADMISSION_ONLY_TARGET_KEYS`,
    :data:`ADMISSION_ONLY_GRID_KEYS` and :data:`ADMISSION_ONLY_FIELD_KEYS`
    are left out.
    """

    stripped = dict(document)
    target = stripped.get("target")
    if isinstance(target, Mapping):
        stripped["target"] = {key: value for key, value in target.items()
                              if key not in ADMISSION_ONLY_TARGET_KEYS}
    grid = stripped.get("grid")
    if isinstance(grid, Mapping):
        stripped["grid"] = {key: value for key, value in grid.items()
                            if key not in ADMISSION_ONLY_GRID_KEYS}
    fields = stripped.get("fields")
    if isinstance(fields, Mapping):
        stripped["fields"] = {
            name: ({key: value for key, value in field.items()
                    if key not in ADMISSION_ONLY_FIELD_KEYS}
                   if isinstance(field, Mapping) else field)
            for name, field in fields.items()}
    canonical = json.dumps(stripped, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


#: Packaged mappings' decode identities, keyed by profile and pinned digest.
_DECODE_IDENTITIES: dict[str, tuple[str, str]] = {}


def _packaged_mapping_decode_identity(profile_id: str) -> str:
    pinned = packaged_authority_sha256(profile_id)["mapping"]
    cached = _DECODE_IDENTITIES.get(profile_id)
    if cached is None or cached[0] != pinned:
        path = packaged_authorities(profile_id)["mapping"]
        _DECODE_IDENTITIES[profile_id] = (
            pinned, mapping_decode_identity(json.loads(path.read_bytes())))
    return _DECODE_IDENTITIES[profile_id][1]


def bound_mapping_refusal(profile_id: str, bound: bytes, *,
                          spacings_seconds=()) -> str | None:
    """Why a preparation's bound mapping is not this profile's, or None.

    ``bound`` is the mapping document a preparation copied into its
    evidence.  The packaged bytes resolve.  A document that differs from
    the packaged one only in :data:`ADMISSION_ONLY_TARGET_KEYS` resolves
    too, when every boundary spacing the preparation was made at
    (``spacings_seconds``) is one the packaged target takes: its frames
    are the packaged mapping's frames.  Anything else is refused, because
    a frame the packaged mapping would not decode is not this profile's
    preparation.
    """

    pinned = packaged_authority_sha256(profile_id)["mapping"]
    digest = hashlib.sha256(bound).hexdigest()
    if digest == pinned:
        # The packaged bytes: the decode held the series to this very
        # target when it ran.
        return None
    try:
        document = json.loads(bound)
    except (UnicodeError, ValueError):
        return f"its mapping ({digest}) is not a JSON document"
    if (not isinstance(document, dict)
            or mapping_decode_identity(document)
            != _packaged_mapping_decode_identity(profile_id)):
        return (f"its mapping ({digest}) decodes differently from the "
                f"packaged one ({pinned})")
    target = packaged_mapping_target(profile_id)
    for seconds in sorted(set(spacings_seconds)):
        reason = boundary_interval_refusal(
            target, int(seconds), subject="its boundary spacing")
        if reason is not None:
            return reason
    return None


__all__ = [
    "ADMISSION_ONLY_FIELD_KEYS", "ADMISSION_ONLY_GRID_KEYS",
    "ADMISSION_ONLY_TARGET_KEYS",
    "bound_mapping_refusal",
    "mapping_decode_identity",
    "BOUNDARY_MULTIPLES_KEY", "boundary_interval_refusal",
    "boundary_interval_takes", "packaged_mapping_target",
    "PROFILE_ROLES", "packaged_authorities", "packaged_authority_sha256",
    "packaged_normalization", "packaged_normalizer_ids",
    "packaged_composition",
    "packaged_contributing_mappings", "packaged_contributing_sha256",
    "packaged_gfs_vtable", "packaged_gfs_vtable_sha256",
    "packaged_member_grammar", "packaged_member_grammar_ids",
    "packaged_member_grammar_sha256",
    "packaged_physical_contract", "packaged_physical_contract_ids",
    "packaged_physical_contract_sha256", "packaged_profile",
    "packaged_profile_ids", "twentycrv3_authorities",
    "twentycrv3_authority_sha256",
]
