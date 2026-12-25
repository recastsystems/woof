"""`woof href`, `woof hiresw` and `woof sref`: the retired NCEP suite as commands (experimental, opt-in)."""
from __future__ import annotations


def register_cli(sub):
    from woof.ncep_suite import href, hiresw, sref

    parser = sub.add_parser("href", help="Write HREF v3-style CONUS ensemble products from HRRR, RRFS and your own members "
                                         "(experimental)")
    href.add_arguments(parser)
    parser.set_defaults(func=href.cli_main)
    parser = sub.add_parser("hiresw", help="Run a HiresW ARW domain and write NOAA-shaped product files (experimental)")
    hiresw.add_arguments(parser)
    parser.set_defaults(func=hiresw.cli_main)
    parser = sub.add_parser("sref", help="Run the SREF ARW members and write the grid 212 ensemble files (experimental)")
    sref.add_arguments(parser)
    parser.set_defaults(func=sref.cli_main)
