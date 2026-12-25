"""Registry fields the chosen physics never computes, so a file would hold their zeros as if they were weather.

MPAS and NOAA's fork list them in the default streams whatever the namelist selects.  Outside exact mode the default
streams leave them out; a run that names its own streams file gets every field it lists, and a line that names the ones
no part of the run computes.  Fields a switch can form without changing the forecast are not here: the streams switch
them on (interval_maxima, do_diag_dbz).
"""
#: (fields, whether these options compute them, why not)
ROWS = (
    (('lcl', 'lfc'), lambda options: False,
     'neither MPAS-A nor the NOAA fork computes them; CAPE, CIN and the profiles they come from are written'),
    (('t_oml', 't_oml_initial', 't_oml_200m_initial', 'h_oml', 'h_oml_initial', 'hu_oml', 'hv_oml'),
     lambda options: bool(options.get('config_oml1d')), 'the ocean mixed layer is off (config_oml1d)'),
    (('maxmf_dd', 'maxwidth_dd', 'maxtkeprod_dd', 'cldtop_cooling', 'ent_eff'),
     lambda options: int(options.get('config_mynn_edmf_dd') or 0) > 0,
     'the boundary-layer downdraft plumes are off (config_mynn_edmf_dd)'),
    (('vis', 'aod550', 'aod3d', 'aod3d_smoke', 'PM2_5', 'PM10', 'aero_emis_for_enhmix'),
     lambda options: str(options.get('config_smoke_scheme') or 'off').strip() == 'on',
     'the smoke and dust scheme is off (config_smoke_scheme)'),
)


def unformed(config):
    """{field: why this run computes no value for it}; empty in exact mode, which writes native's list, and without a suite."""
    if config is None or getattr(config, 'mode', None) == 'exact':
        return {}
    return {name: why for names, formed, why in ROWS if not formed(config.options) for name in names}


def notice(config, streams):
    """The line a run prints when its own streams file lists such fields (None: it lists none)."""
    from .streams_output_v842 import STATE_STREAMS
    reasons, listed = unformed(config), {}
    for stream in streams:
        if 'output' in stream.directions and 'input' not in stream.directions and stream.name not in STATE_STREAMS:
            for name in stream.fields:
                if name in reasons:
                    listed.setdefault(reasons[name], {}).setdefault(name)
    if not listed:
        return None
    return 'streams: written, but not computed by this run: ' + '; '.join(
        f'{", ".join(names)} ({why})' for why, names in listed.items())
