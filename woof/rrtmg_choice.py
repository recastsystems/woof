"""Which RRTMG runs for a WRF namelist's radiation 4, and what each costs.

Radiation 4 runs WRF's own RRTMG on every door that reads a WRF namelist;
``--rrtmg-variant rte-rrtmgp`` asks for RTE+RRTMGP.  Named breakage: the
choice was offered with no word of what it buys, and the one timing on
record predated RRTMG's present kernels.
"""

#: What one radiation call costs with each scheme, from ``woof run
#: --benchmark --wrfinput`` on the same 12 km WRF input (251 x 201 x 50,
#: radt = 12, one hour, 3.0.20's kernels, each run alone on its card): the
#: steps that call radiation less the median step, five calls each
#: (docs/public/PHYSICS.md, "Which RRTMG").
RRTMG_CALL_SECONDS = {"rrtmg_legacy": 0.16, "rte-rrtmgp": 0.05}

RRTMG_SPEED = (
    "RTE+RRTMGP's radiation call costs about a third of RRTMG's "
    f"({RRTMG_CALL_SECONDS['rte-rrtmgp']:g} s against "
    f"{RRTMG_CALL_SECONDS['rrtmg_legacy']:g} s on a 251 x 201 x 50 grid)")

#: The --rrtmg-variant help of every door that takes a WRF namelist.
RRTMG_VARIANT_HELP = (
    "which scheme runs where the namelist asks for radiation 4 (RRTMG): "
    "rrtmg_legacy, the default, is WRF's own RRTMG; rte-rrtmgp is the newer "
    f"RTE+RRTMGP, whose fluxes differ from WRF's. {RRTMG_SPEED}")
