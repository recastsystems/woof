# The storm physics, the default under 10 km

Wherever the finest spacing is under 10 km, a run that names no physics set runs `--physics-suite convection_permitting --physics-mode correct --physics-profile hrrr-like-aerosol`, from every source and on every command: regions, zoom globes, storm-following runs, corridors, countries, nested regions and `forecast` itself. The profile adds aerosol-aware Thompson and gives MYNN's cloud to the radiation. It keeps MPAS's own MYNN settings. The rule is two rows, by spacing alone, in `data/profiles/physics-default.v1.json`. Until 0.7.13 it applied only to cold starts from GFS, so the same region from HRRR, RRFS or ECMWF ran without it, and a 3 km zoom globe from GFS ran GFS v17.

The promotion follows three regional warm-season cases: Vermont 2023-07-08, Plains 2024-05-06 and Southeast 2023-06-14. The aerosol profile improved FSS in 27/27 comparisons, CSI in 8/9 and area error in 7/9. This is evidence for those three GFS starts, not HRRR equivalence.

Cold initialization forwards the profile to the existing verified monthly WIF initializer. It prepares `nc`, `nifa` and `nwfa`, records the profile and WIF hash in the init provenance, and refuses an unavailable climatology. Cached regional and moving cold inputs without that profile preparation are rebuilt. Native soil donors remain separate from meteorology decoding and reach the existing categorical relative-wetness remap. Later limited-area boundary hours do not request an analysis-only land donor. A region or corridor cut from a parent run's own state keeps the aerosol the parent carried, and takes the climatology's where it carried none. The current donor table supports analysis-time cold initialization only.

A named set wins: `--physics-suite convection_permitting` keeps the native suite; `--physics-mode exact` keeps the native proof configuration. Their argument lists, namelists and configuration receipts are tested against the state before the profile became a default. One option (`--physics KEY=VALUE`, `--convection SCHEME`) is laid over the set and changes nothing else. The optional `hrrr-like` profile with additional MYNN changes remains separately selectable.

The region, globe, country and ensemble commands take these choices as they are, for example `--physics-mode exact`. For a moving case, put them in `physics_args` or pass the moving run's forecast arguments. Runtime physics receipts name `hex_physics_profile`; regional and zoom plans also name the selected profile.

The categorical cold-soil remap ships in the same release.

Retained regressions are named follow-ups, all owned by the **hex physics lead**:

| Follow-up | Retained regression | Required follow-up evidence |
| --- | --- | --- |
| `HEX-PHYS-VERMONT-40-CSI` | Vermont 40 dBZ CSI falls from 0.004 to 0 | Diagnose missed strong echoes against the retained three-case score and sheets; document any fix on the same scoring window. |
| `HEX-PHYS-18Z-LH-BIAS` | Plains and Southeast retain 18Z latent-heat bias | Diagnose land/cloud contributions against the retained 18Z flux table and document a corrected flux comparison. |

These are retained limitations, not passing gates or completed fixes. Source: the three-case evaluation table and its verdict. The same-card performance landing receipt is recorded in `regional-gfs-landing-receipt.md`.

The Plains onset, once a follow-up here (`HEX-PHYS-PLAINS-ONSET`, "strong-echo onset moves from 17Z to 18Z"), is not a
regression of the profile. From the same GFS start (2024-05-06 12Z, 3 km, 500 km region), the first 40 dBZ over 200 km2
in the dryline box (-103 to -98.7 E, 32 to 40 N) came at 1845Z with the native `convection_permitting` suite and 1830Z
to 1900Z with the profile; MRMS has it at 1730Z. The native suite's earlier onset over the whole region was storms in
southeast Oklahoma and north Texas (32 to 35.5 N, -98.7 to -93 E: 50 km2 at 1730Z), where MRMS has no 40 dBZ before
21Z. The lateness comes from the GFS start: on one 300 km region with the same physics, a GFS start reached 200 and 1000
km2 of 40 dBZ at 1700Z and 1945Z, a HRRR start at 1615Z and 1815Z, against MRMS's 1615Z and 1845Z. The GFS start was
0.7 to 1.0 C drier in 2 m dew point at 12Z to 14Z over 50 stations. A region inside HRRR's grid starts from HRRR unless
`--source` names another, so a plain run of this day starts from HRRR. The HRRR start overdraws the echo: its areas
over 20, 30 and 40 dBZ, summed over the nine hours, are 2.4, 2.5 and 2.8 times MRMS's (the GFS start's 1.2, 1.0 and 1.1).
