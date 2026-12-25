"""Physics profiles: a native MPAS suite plus the choices a profile row adds (``experimental_profiles``).

``hrrr-like-aerosol`` is the default under 10 km (woof.hex.physics_default). Native suites and exact mode are unchanged."""
import json
from dataclasses import replace
from ..physics_suites import load_table
from .radshared_v842 import icloud_bl_enabled


def resolve_profile(name, mode):
    if name is None:
        return None
    rows = load_table().get('experimental_profiles', {})
    if name not in rows:
        raise ValueError(f'unknown physics profile {name!r}; choices: {", ".join(rows)}')
    row = rows[name]
    if mode != row['mode']:
        raise ValueError(f'physics profile {name!r} requires mode {row["mode"]}; exact MPAS is unchanged')
    return row


def finish_profile(name, row, config, init=None, named=()):
    """``config`` with the profile's extensions, laid under the options the run named.

    ``named``: the option names (``config_*``) the run gave itself. Each keeps its value; a profile part that a named
    choice leaves no use for goes with it: the aerosol fields with another microphysics, the boundary-layer cloud with
    another boundary layer, the fine-cell convection limit with a named convection scheme.

    THE BREAKAGE THIS PREVENTS (0.7.14): any option beside the profile was refused ("unsupported selector overrides"),
    so the doors dropped the whole profile to accept one option, and a region asked for without mountain drag also lost
    its aerosol microphysics.
    """
    if config is None:
        raise ValueError('physics profile requires an MPAS route')
    from .resident_v842 import RESIDENT_SCHEMES, TARGET
    expected = dict(TARGET, **row['resident_selectors'])
    changed = {k: config.selectors.get(k) for k, v in expected.items() if config.selectors.get(k) != v}
    wrong = {k: v for k, v in changed.items() if v not in (None, 'off', *RESIDENT_SCHEMES.get(k, ()))}
    if wrong:
        raise ValueError(f'physics profile {name!r} cannot take {wrong}: MPAS physics runs these on the GPU: '
                         + '; '.join(f'{k}: {", ".join(RESIDENT_SCHEMES.get(k, ()))}' for k in wrong))
    if any(str(config.backends[k]) != 'hex-cuda' for k in config.selectors if config.active(k)):
        raise ValueError('physics profiles require the CUDA resident route')
    if init is not None and 'microphysics' not in changed:
        from netCDF4 import Dataset
        from ..netcdf_lock import NETCDF
        with NETCDF, Dataset(init) as ds:
            missing = set(row['required_init_fields']) - set(ds.variables)
            if missing:
                raise ValueError(f'physics profile {name!r} needs prepared init fields {sorted(missing)}; '
                                 'prepare aerosol climatology with initialize_species; no synthetic fallback')
    extensions = dict(row['extensions'])
    if 'pbl' in changed or not config.active('pbl'):
        extensions.pop('config_hex_icloud_bl', None)
    if 'config_convection_scheme' in {str(key).casefold() for key in named} or not config.active('convection'):
        extensions.pop('config_hex_convection_off_below_m', None)
    # Every option is an MPAS configuration of the native pools, so the changes travel as JSON text, not a dict.
    # THE BREAKAGE THIS PREVENTS: a dict here stopped every forecast that named another microphysics or boundary layer
    # beside the profile at its first step (unsupported MPAS config type).
    options = dict(config.options, **extensions, hex_physics_profile=name,
                   **({'hex_physics_profile_changes': json.dumps(changed, sort_keys=True)} if changed else {}))
    icloud_bl_enabled(options)
    return replace(config, options=options)
