"""The gfs_v17 start's source rows: one file per source owner (contract: GFS-V17-EVERY-SOURCE CONTRACT.md).

Each file defines ``ROWS = {source_id: woof.hex.gfs_v17_builder.Row(...)}``.  The ``gfs_v17_start`` column of
``data/init-sources.v1.json`` names the file of each source; :func:`woof.hex.gfs_v17_builder.row_for` imports it.
"""
