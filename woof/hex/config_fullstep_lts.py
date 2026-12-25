"""Separate full-step policy. No imports or allocations on the fixed route."""
from dataclasses import dataclass
import math

from .errors import ConfigurationRefusal


@dataclass(frozen=True)
class FullStepLtsConfig:
    fullstep_local_timestep: bool = False
    fullstep_lts_mode: str = 'shadow'
    # The census ladder of the shadow.  The forecast door and the active
    # executor default the top rate to 8 (drivers/fullstep_lts_forecast_v841.py
    # names the breakage: earlier full-physics runs at top rate 16 went non-finite
    # at 6 to 11 h; cause not found).  The earlier reason for 8, the rate-16/8
    # interface instability of the dry dynamics, is retired: the matched
    # interface flux of cuda_fullstep_lts_active removed it (2026-10-12).
    fullstep_lts_max_rate: int = 16
    fullstep_lts_buffer_rings: int = 2
    fullstep_lts_target_transport: float = 0.90
    fullstep_lts_target_advection: float = 0.95
    fullstep_lts_target_acoustic: float = 0.70
    fullstep_lts_target_mixing: float = 0.50
    fullstep_lts_max_retries: int = 4

    @property
    def rates(self):
        return tuple(r for r in (1, 2, 4, 8, 16) if r <= self.fullstep_lts_max_rate)


def take_door_mode(arguments):
    """``--fullstep-local-timestep`` with no ``--fullstep-lts-mode`` runs local time stepping (``active``).

    THE BREAKAGE IT PREVENTS (0.7.13 and earlier): the switch alone meant ``shadow``, which steps every column at the
    fixed step and only counts what could have been saved: a run that asked for the speed option got none of it, and
    its default step was moved onto a class clock no class used (4 s to 3.75 s on the 800 m mesh, slower than leaving
    the switch out). ``--fullstep-lts-mode shadow`` still measures."""
    if getattr(arguments, 'fullstep_local_timestep', False) and getattr(arguments, 'fullstep_lts_mode', None) is None:
        arguments.fullstep_lts_mode = 'active'
    return arguments


def top_rate_warning(arguments):
    """The line a run with a top rate of 16 or 32 prints before it starts, or None.

    THE BREAKAGE IT PREVENTS: 16 and 32 were offered beside 8 with no word, and on the 48-3 km mesh every run with
    physics at 16 went non-finite between hour 6 and hour 11 (docs/fullstep-local-timestep.md): a night's run lost.
    On 0.7.15 that case ran 15 h at 16 with ArWen physics, with the classes' scalar passes and without them: the stop
    does not reproduce there, and its cause is not found."""
    rate = getattr(arguments, 'fullstep_lts_max_rate', None)
    if (not getattr(arguments, 'fullstep_local_timestep', False) or not rate or int(rate) <= 8
            or getattr(arguments, 'fullstep_lts_mode', None) == 'shadow'):
        return None
    return (f"WARNING --fullstep-lts-max-rate {int(rate)} is experimental: earlier runs with physics at 16 on the "
            "48-3 km mesh went non-finite between forecast hours 6 and 11, cause not found; this release ran that "
            "case 15 h at 16. 8, the default, ran it 24 h. Keep checkpoints (--checkpoint-hours) if you run it.")


def validate_fullstep_lts_request(request):
    """Validate sibling policy and refuse unimplemented active execution."""
    policy = FullStepLtsConfig(**{
        name: field.default if getattr(request, name, field.default) is None else getattr(request, name, field.default)
        for name, field in FullStepLtsConfig.__dataclass_fields__.items()
    })
    defaults = FullStepLtsConfig()
    def refuse(knob, reason):
        raise ConfigurationRefusal(knob, getattr(policy, knob), reason,
                                   '--no-fullstep-local-timestep')
    if type(policy.fullstep_local_timestep) is not bool:
        refuse('fullstep_local_timestep', 'the enable switch must be Boolean')
    if not policy.fullstep_local_timestep:
        if policy != defaults:
            refuse('fullstep_local_timestep', 'the requested LTS policy would be ignored')
        return policy
    if type(policy.fullstep_lts_max_rate) is not int or policy.fullstep_lts_max_rate not in (1, 2, 4, 8, 16, 32):
        refuse('fullstep_lts_max_rate', 'only dyadic rates 1,2,4,8,16,32 have nested interval coverage')
    if policy.fullstep_lts_max_rate == 32 and policy.fullstep_lts_mode != 'active':
        refuse('fullstep_lts_max_rate', 'the shadow census ladder and its macro plan stop at rate 16; a '
               'rate-32 column would be counted in no class')
    if type(policy.fullstep_lts_buffer_rings) is not int or policy.fullstep_lts_buffer_rings != 2:
        refuse('fullstep_lts_buffer_rings', 'this admission policy requires two simultaneous neighbor-minimum passes')
    for name, cap in [('transport', .90), ('advection', .95), ('acoustic', .70), ('mixing', .50)]:
        knob = 'fullstep_lts_target_' + name
        value = getattr(policy, knob)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= cap:
            refuse(knob, f'a finite positive target no larger than {cap} is required')
    if type(policy.fullstep_lts_max_retries) is not int or policy.fullstep_lts_max_retries != 4:
        refuse('fullstep_lts_max_retries', 'the bounded macro recovery contract permits four retries')
    if policy.fullstep_lts_mode not in ('shadow', 'active'):
        refuse('fullstep_lts_mode', 'mode must be shadow or active')
    if getattr(request, 'local_timestep', False) or getattr(request, 'adaptive_timestep', False):
        refuse('fullstep_local_timestep', 'the acoustic attachment/global adaptive controller owns a different flux and clock schedule; the two schedules cannot describe the same accepted interval')
    from . import mpas_defaults
    from .fullstep_lts_classes import lts_acoustic_substeps
    order = getattr(request, 'time_integration_order', None)
    order = mpas_defaults.DEFAULT_TIME_INTEGRATION_ORDER if order is None else order
    substeps = getattr(request, 'acoustic_substeps', None)
    substeps = mpas_defaults.DEFAULT_ACOUSTIC_SUBSTEPS if substeps is None else substeps
    splits = getattr(request, 'dynamics_splits', None)
    splits = 3 if splits is None else splits
    if (order, splits) != (2, 3) or not getattr(request, 'monotonic', True):
        refuse('fullstep_local_timestep', 'this full-step interface is specified for RK2/split3 with an even number of acoustic sub-steps and monotonic FCT; the requested schedule has different accepted flux weights or bounds')
    try:
        lts_acoustic_substeps(substeps)
    except ValueError as error:
        refuse('fullstep_local_timestep', f'acoustic_substeps={substeps!r}: {error}')
    # Retired 2026-10-11: active mode refused here because column physics had
    # no per-class clock.  Each class now owns a column backend sealed at its
    # own step (woof.hex.drivers.fullstep_lts_forecast_v841), which carries
    # the refusals that remain (events off the coarsest class step).
    # Each class has its own boundary runtime and checkpoint state.
    # Several cards of one host are carried since the
    # multi-card stage (woof.hex.fullstep_lts_blocks, cuda_fullstep_lts_multi).
    return policy
