"""Which column-physics backend a configuration selects, as table work.

The port owns no parameterization arithmetic.  Every physics column runs
through a woof column-batch seam, and until now there was exactly one: the
frozen ``woof.core.mpas_column_batch.run_mpas_column_batch``, bound by
:mod:`woof.hex.cuda_arwen_physics_v841` and byte-pinned by that adapter's
sixteen-file ``ARWEN_SOURCE_MANIFEST``.

Adding a second physics variant must not be a second code path through the
first.  ``mpas_column_batch.py`` is one of the sixteen files the production
adapter pins by SHA-256, so a dispatch arm inside it moves bytes that the
execution anchors are keyed to and forces a re-mint campaign.  This module is
therefore the TABLE the variants plug into: a backend is a ROW naming the
adapter module, the batch module it binds, the scalar registry it integrates,
and the anchor configuration class its evidence is filed under.  Adding a
variant is one row; the frozen row's bytes never move.

THE BREAKAGE THIS PREVENTS, and why the table refuses a rebind.  A registry
whose rows can be replaced is a registry where importing a module changes what
the DEFAULT configuration runs.  The default row here is the frozen lane, and
:func:`register_backend_row` refuses any name already present -- so no
optional module, however imported, can rebind ``wsm6_column`` to something
else, and ``tests/test_physics_backend_rows.py`` measures that the default
row resolves identically before and after every row provider is loaded.

WHERE FURTHER ROWS COME FROM.  A row whose implementation is not part of this
distribution is contributed by another installed distribution through the
``woof.hex.rows`` entry-point group (:data:`ROW_ENTRY_POINT_GROUP`).  The
table never names a provider: an install with no such distribution resolves
exactly the frozen row, and one with a provider resolves its rows too.

WHAT A ROW DOES NOT DO.  A row does not admit a run.  Admission is the
existing machinery -- :mod:`woof.hex.dt_admission` for the physics cadences,
:mod:`woof.hex.timestep_admission` for stability,
:mod:`woof.hex.device_admission` for the card,
:mod:`woof.hex.cuda_backend.arch_admission` for the architecture.  Whether a
row's configuration class holds anchors is a record, never a refusal
(retired 2026-10-10).
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import inspect
from types import MappingProxyType
from typing import Any, Mapping

from .errors import ConfigurationRefusal


__all__ = [
    "DEFAULT_BACKEND",
    "FROZEN_WSM6_COLUMN_ROW",
    "IN_TREE_ROWS",
    "MYNN_RUC_GSL_COLUMN_ROW",
    "ROW_ENTRY_POINT_GROUP",
    "row_provider_failures",
    "PhysicsBackendRow",
    "registered_backend_names",
    "register_backend_row",
    "register_synthesized_row",
    "resolve_backend",
    "synthesized_row_names",
]


#: The name of the row every configuration in this tree selects today.  It is
#: a constant rather than "whatever was registered first": a default that is
#: an accident of import order is not a default.
DEFAULT_BACKEND = "wsm6_column"


@dataclass(frozen=True, slots=True)
class PhysicsBackendRow:
    """One column-physics backend, named by its table row.

    ``driven_scalar_names`` is the LEADING block of the model's scalar array
    -- the species a lateral-boundary stream is allowed to drive.
    ``appended_scalar_names`` sits strictly after it and is never driven at
    the boundary; see :meth:`model_scalar_names`.
    """

    #: The capability this row names.  Never a case name, a programme, a site
    #: or a customer (project law): a row is what the physics DOES.
    name: str
    #: The hex adapter module that binds the batch and owns the call contract.
    adapter_module: str
    #: The woof module published as this row's column-batch seam.
    batch_module: str
    #: The callable in ``batch_module`` that constructs the seam.
    batch_entrypoint: str
    #: The species a boundary stream may drive, in model array order.
    driven_scalar_names: tuple[str, ...]
    #: Species carried after the driven block and never driven at the rings.
    appended_scalar_names: tuple[str, ...]
    #: The key this row's dt/execution anchors are filed under.  Two rows
    #: sharing a key would let one quote the other's measurements.
    anchor_configuration_class: str
    #: Whether that class holds any earned anchor at all.
    anchored: bool
    #: What earning them takes.  Required when ``anchored`` is False.
    unanchored_remedy: str
    #: True when this row's implementation is deliberately excluded from the
    #: published distribution, so a public install cannot resolve it.
    excluded_from_distribution: bool = False

    def __post_init__(self) -> None:
        if not self.name or self.name != self.name.strip().lower():
            raise ValueError(
                "a backend row name is a lowercase capability name with no "
                f"surrounding space, got {self.name!r}"
            )
        overlap = sorted(
            set(self.driven_scalar_names) & set(self.appended_scalar_names)
        )
        if overlap:
            raise ValueError(
                f"row {self.name!r} lists {overlap} as both driven and "
                "appended; a species is one or the other, and the boundary "
                "law reads the driven block by POSITION"
            )
        names = self.model_scalar_names()
        if len(set(names)) != len(names):
            raise ValueError(
                f"row {self.name!r} repeats a scalar name: {names}"
            )
        if not self.anchored and not self.unanchored_remedy.strip():
            raise ValueError(
                f"row {self.name!r} holds no anchor and names no remedy; a "
                "refusal that does not say what would lift it is a dead end"
            )

    def model_scalar_names(self) -> tuple[str, ...]:
        """The model's scalar array order: driven block, then appended."""

        return tuple(self.driven_scalar_names) + tuple(self.appended_scalar_names)

    # require_anchored() is RETIRED (2026-10-10): it refused a backend row
    # whose configuration class held no anchor, and nothing called it.  The
    # ``anchored`` field is a record a receipt may carry, never a gate.

    def build_column_backend(
        self,
        *,
        constructor: Any,
        prep_geometry: Any,
        kernel_cache: Any,
        gwdo_static: Any = None,
        gwdo_kernel_cache: Any = None,
        checkout: Any = None,
        cell_area_m2: Any = None,
        seam_options: Mapping[str, Any] | None = None,
        rollback_snapshot: bool | None = None,
    ) -> Any:
        """Construct this row's column-physics backend -- ONE call site for
        every row.

        A provider publishes ``build_column_backend(row, **kwargs)`` on its
        adapter module and receives everything, the per-column cell area
        and the seam options included.  The frozen adapter publishes its
        class instead, and a row naming it constructs that class with the
        production keyword set alone: the frozen batch weighs nothing by
        cell area and carries no point source, so either extra is refused
        by name rather than accepted and never read.
        """

        module = self.load_adapter()
        builder = getattr(module, "build_column_backend", None)
        base = {
            "constructor": constructor,
            "prep_geometry": prep_geometry,
            "kernel_cache": kernel_cache,
            "gwdo_static": gwdo_static,
            "gwdo_kernel_cache": gwdo_kernel_cache,
        }
        if builder is not None:
            extra = {}
            if rollback_snapshot is not None:
                # Forwarded only to a builder that names the knob: a provider
                # written before it existed keeps its exact call.
                if "rollback_snapshot" in inspect.signature(builder).parameters:
                    extra["rollback_snapshot"] = bool(rollback_snapshot)
            return builder(
                self,
                **base,
                checkout=checkout,
                cell_area_m2=cell_area_m2,
                seam_options=seam_options,
                **extra,
            )
        extras = [
            name
            for name, value in (
                ("cell_area_m2", cell_area_m2),
                ("seam_options", seam_options),
            )
            if value is not None and (name != "seam_options" or len(value))
        ]
        if extras:
            raise ConfigurationRefusal(
                "physics_backend",
                self.name,
                (
                    f"row {self.name!r} binds the frozen column batch, which "
                    "weighs nothing by cell area and carries no point "
                    f"source; {extras} would be accepted and never read, "
                    "which is configuration the run does not have.  A "
                    "point source needs a row whose adapter carries one"
                ),
                f"a row whose adapter publishes build_column_backend, or no {extras}",
            )
        cls = getattr(module, "PersistentTwoPhaseCudaPhysicsBackendV841", None)
        if cls is None:
            raise ConfigurationRefusal(
                "physics_backend",
                self.name,
                (
                    f"row {self.name!r} names adapter module "
                    f"{self.adapter_module!r}, which publishes neither "
                    "build_column_backend nor "
                    "PersistentTwoPhaseCudaPhysicsBackendV841; there is "
                    "nothing to construct"
                ),
                "an adapter module publishing one of the two",
            )
        if rollback_snapshot is not None:
            return cls(**base, arwen_checkout=checkout,
                       rollback_snapshot=bool(rollback_snapshot))
        return cls(**base, arwen_checkout=checkout)

    def load_adapter(self):
        """Import this row's adapter module, or refuse by name."""

        try:
            return importlib.import_module(self.adapter_module)
        except ImportError as error:
            raise ConfigurationRefusal(
                "physics_backend",
                self.name,
                (
                    f"row {self.name!r} names adapter module "
                    f"{self.adapter_module!r}, which this installation does "
                    "not carry"
                    + (
                        ".  That module is deliberately excluded from the "
                        "published distribution, so this row is reachable "
                        "only from a source checkout that carries it"
                        if self.excluded_from_distribution
                        else ""
                    )
                    + f" ({error})"
                ),
                f"an installation carrying {self.adapter_module!r}",
            ) from error


#: The frozen lane.  Everything about it is a statement of what is already
#: true at this tip -- ``cuda_arwen_physics_v841`` binds
#: ``woof.core.mpas_column_batch.run_mpas_column_batch`` and refuses any
#: scalar order other than ``WSM6_SCALAR_NAMES`` -- restated here as a row so
#: that "which backend does this configuration select" has ONE answer surface
#: instead of being implicit in an import.
FROZEN_WSM6_COLUMN_ROW = PhysicsBackendRow(
    name=DEFAULT_BACKEND,
    adapter_module="woof.hex.cuda_arwen_physics_v841",
    batch_module="woof.core.mpas_column_batch",
    batch_entrypoint="run_mpas_column_batch",
    driven_scalar_names=("qv", "qc", "qr", "qi", "qs", "qg"),
    appended_scalar_names=(),
    anchor_configuration_class="v841-arwen-column-wsm6",
    anchored=True,
    unanchored_remedy="",
)


#: WOOF's selectable column suite, as a second in-tree row.  Its adapter is
#: part of this distribution and its batch is the engine's
#: ``woof.core.mpas_column_suite`` (an engine without that module refuses
#: the row by name at load).  The profile it builds with -- which scheme
#: fills each slot -- is the ``mynn-ruc-gsl`` row of
#: ``data/profiles/physics-suites.v1.json``.  Its species block is
#: aerosol-aware Thompson's eleven scalars, of which the boundary stream
#: drives the six masses and, where the stream carries them, the three
#: hydrometeor numbers (see the Thompson row below); the aerosol moments ride
#: the transport and the limiter like every scalar and are left to the
#: physics at the rings.  It holds no earned anchor yet: the remedy names
#: what earns one.
MYNN_RUC_GSL_COLUMN_ROW = PhysicsBackendRow(
    name="mynn_ruc_gsl_column",
    adapter_module="woof.hex.cuda_suite_physics_v841",
    batch_module="woof.core.mpas_column_suite",
    batch_entrypoint="run_mpas_column_suite",
    driven_scalar_names=("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc"),
    appended_scalar_names=("nwfa", "nifa"),
    anchor_configuration_class="v841-column-suite-mynn-ruc-gsl",
    anchored=False,
    unanchored_remedy=(
        "Earn it with this row's own 1, 2 and 4 card byte identity on a "
        "registered mesh and a scored forecast against MRMS and ASOS beside "
        "the frozen row."
    ),
)


#: Aerosol-aware Thompson (mp=28) on the SAME frozen engine batch and pin
#: (woof.hex.thompson_column).  Anchored by the registry's own rule, as the
#: P3 row is: anchors key on (dt, cumulus) and the card, not microphysics.
THOMPSON_AERO_COLUMN_ROW = PhysicsBackendRow(
    name="thompson_aero_column",
    adapter_module="woof.hex.thompson_column",
    batch_module="woof.core.mpas_column_batch",
    batch_entrypoint="run_mpas_column_batch",
    # The boundary drives the six masses and, when every boundary file
    # carries them, the three hydrometeor numbers.  The door drives the
    # contiguous PREFIX of this block that the stream supplies
    # (select_lbc_scalar_names), so an MPAS/GFS LBC stream (lbc_qv..lbc_qg,
    # no ni/nr/nc) drives the six masses exactly as before, while a region
    # cut from a kept hex parent (woof.hex.nest_boundary, which writes
    # lbc_ni/lbc_nr/lbc_nc carried or diagnosed by woof.hex.handover_numbers)
    # drives its numbers with its masses.  THE BREAKAGE THIS PREVENTS
    # (init-from-any-run proof, 2026-10-24): masses driven in at the rings
    # with no number are sized at Thompson's limits.  The aerosol numbers
    # stay appended (left to the physics at the rings); the array order
    # (driven, then appended) is still the engine's eleven.
    driven_scalar_names=("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc"),
    appended_scalar_names=("nwfa", "nifa"),
    anchor_configuration_class="v841-arwen-column-thompson-aero",
    anchored=True,
    unanchored_remedy="",
)


_ROWS: dict[str, PhysicsBackendRow] = {
    FROZEN_WSM6_COLUMN_ROW.name: FROZEN_WSM6_COLUMN_ROW,
    THOMPSON_AERO_COLUMN_ROW.name: THOMPSON_AERO_COLUMN_ROW,
    MYNN_RUC_GSL_COLUMN_ROW.name: MYNN_RUC_GSL_COLUMN_ROW,
}

#: The rows this distribution carries itself.  Every other row came from an
#: installed provider (``woof.hex.rows``); a check that is about providers
#: reads the difference.
IN_TREE_ROWS = frozenset(_ROWS)

#: The entry-point group through which another installed distribution
#: contributes rows.  A row whose implementation is not part of this
#: distribution cannot be declared here as data -- the data would ship and the
#: implementation would not -- so the provider owns its own row and announces
#: itself in its own metadata::
#:
#:     [project.entry-points."woof.hex.rows"]
#:     my_rows = "my_package.rows"            # a module that registers on import
#:     more_rows = "my_package.rows:rows"     # or a callable returning rows
#:
#: An install with no entry point in the group is the ordinary public install
#: and resolves the frozen row only.
ROW_ENTRY_POINT_GROUP = "woof.hex.rows"

_providers_loaded = False

#: ``(entry point, error)`` for every provider that was declared and did not
#: load.  Kept so a refusal for an unknown row can say a provider that might
#: have carried it is broken, rather than implying it was never installed.
_provider_failures: list[tuple[str, str]] = []


def row_provider_failures() -> tuple[tuple[str, str], ...]:
    """The declared row providers that failed to load, and why."""

    _load_providers()
    return tuple(_provider_failures)


def _load_providers() -> None:
    global _providers_loaded
    if _providers_loaded:
        return
    # Set first: a provider that imports this module back must not recurse.
    _providers_loaded = True
    from importlib.metadata import entry_points

    for point in entry_points(group=ROW_ENTRY_POINT_GROUP):
        try:
            loaded = point.load()
            if callable(loaded):
                for row in loaded() or ():
                    register_backend_row(row)
        except Exception as error:  # a declared provider that is broken
            _provider_failures.append((f"{point.name} = {point.value}", f"{type(error).__name__}: {error}"))


def register_backend_row(row: PhysicsBackendRow) -> PhysicsBackendRow:
    """Add one row.  A name already present is REFUSED, never replaced.

    THE BREAKAGE THIS PREVENTS: a replaceable row means importing a module
    changes which batch the DEFAULT configuration runs, silently and by import
    order.  The frozen lane's bytes are pinned by execution anchors; what
    selects it must be equally unmovable.
    """

    if not isinstance(row, PhysicsBackendRow):
        raise TypeError("a backend row must be a PhysicsBackendRow")
    existing = _ROWS.get(row.name)
    if existing is not None:
        if existing == row:
            return existing
        raise ConfigurationRefusal(
            "physics_backend",
            row.name,
            (
                f"a backend row named {row.name!r} is already registered and "
                "rows are not replaceable; rebinding one would change which "
                "column-batch seam an existing configuration runs, by import "
                "order rather than by decision"
            ),
            "a new row name, or a decision of record that retires the registered row",
        )
    _ROWS[row.name] = row
    return row


#: Rows woof.hex.physics_suites derives for a column-suite selection no
#: profile names.  Kept apart from the registry proper: they are not names a
#: user selects (the suite and its overrides are), not providers, and never
#: listed as either; ``resolve_backend`` finds them so the door and the
#: driver resolve the same derived row.
_SYNTHESIZED_ROWS: dict[str, PhysicsBackendRow] = {}


def register_synthesized_row(row: PhysicsBackendRow) -> PhysicsBackendRow:
    """Add one derived row; refused if the name is a registered row or was
    derived before with different content (same rule as the registry)."""

    if not isinstance(row, PhysicsBackendRow):
        raise TypeError("a backend row must be a PhysicsBackendRow")
    if row.name in _ROWS:
        raise ConfigurationRefusal(
            "physics_backend", row.name,
            "a derived row may not take a registered row's name; it would "
            "rebind what that name runs",
            "a derived row name outside the registry",
        )
    existing = _SYNTHESIZED_ROWS.get(row.name)
    if existing is not None and existing != row:
        raise ConfigurationRefusal(
            "physics_backend", row.name,
            "a derived row of this name exists with other content",
            "the same derivation, or a new name",
        )
    _SYNTHESIZED_ROWS[row.name] = row
    return row


def synthesized_row_names() -> tuple[str, ...]:
    return tuple(sorted(_SYNTHESIZED_ROWS))


def synthesized_rows() -> Mapping[str, PhysicsBackendRow]:
    """The rows :func:`register_synthesized_row` added in this process, by name, in registration order."""

    return MappingProxyType(dict(_SYNTHESIZED_ROWS))


def registered_backend_names() -> tuple[str, ...]:
    """Every row this installation can resolve, sorted."""

    _load_providers()
    return tuple(sorted(_ROWS))


def resolve_backend(name: str = DEFAULT_BACKEND) -> PhysicsBackendRow:
    """The row a configuration selects, or a refusal naming what exists."""

    key = str(name).strip().lower()
    row = _ROWS.get(key) or _SYNTHESIZED_ROWS.get(key)
    if row is not None:
        return row
    _load_providers()
    row = _ROWS.get(key)
    if row is not None:
        return row
    broken = ""
    if _provider_failures:
        broken = (
            f"  {len(_provider_failures)} declared row provider(s) in "
            f"{ROW_ENTRY_POINT_GROUP!r} failed to load: "
            + "; ".join(f"{name} ({error})" for name, error in _provider_failures)
        )
    raise ConfigurationRefusal(
        "physics_backend",
        name,
        (
            "no column-physics backend row carries that name in this "
            f"installation.  Registered: {sorted(_ROWS)}{broken}"
        ),
        f"physics_backend in {sorted(_ROWS)}",
    )


def backend_rows() -> Mapping[str, PhysicsBackendRow]:
    """A read-only view of every resolvable row."""

    _load_providers()
    return MappingProxyType(dict(_ROWS))
