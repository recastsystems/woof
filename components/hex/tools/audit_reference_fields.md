# Comparing native forecast files

This experimental offline tool reads pairs of flat NetCDF files with one
forecast time per file. Install NumPy and netCDF4 in the analysis environment.
Supply one CSV row for each expected pair, including absent files. Use the
same start, mesh, levels, clock, physics, precision and rank layout when
testing for equality. Record any departure separately.

```
suite,hour,stream,reference,candidate
mesoscale_reference,1,diag,cpu/diag.2024-05-21_01.00.00.nc,gpu/diag.2024-05-21_01.00.00.nc
```

Run from the tree directory.

```
python tools/audit_reference_fields.py pairs.csv fields.csv
python -m pytest -q --noconftest tests/test_audit_reference_fields.py
```

The audit checks all root variables. It requires the same type and ordered
dimensions, disables scaling and masking, and compares stored values including
fill words. It writes one row per field with a count of different bit patterns
and a maximum absolute error in stored units. `S1` counts bytes and has no
numerical maximum. Indices start at zero and follow the NetCDF dimension order.
A signed-zero difference counts even though its absolute error is zero.
If a difference includes a nonfinite value, the maximum reads
`nonfinite`. A one-sided field or file has its own status with no
numerical bound. The unit columns carry the original labels for review.
Attributes, physical unit conversions, compression and container layout are
outside this comparison.

A complete match exits with status zero. Any different, missing or unsupported
row fails the check. Check the exit status and the number of input pairs.
The tool cannot detect a missing pair that was never listed in the manifest.
