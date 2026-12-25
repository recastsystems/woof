"""Declarations for optional native fields; decoding remains in Rust.

Paths are explicit GRIB collections, each of which may contain several source
times. The source manifest owns the bytes; the decoder owns time, quantity,
units and projected-grid selection. No neighboring file is discovered here.
"""
from pathlib import Path


def supplement_bindings(values, *, base: Path | None = None):
    bindings = []
    seen = set()
    for value in values or ():
        role, separator, raw_path = str(value).partition("=")
        if separator != "=" or role != "PMSL" or not raw_path:
            raise ValueError(
                "native --supplement requires PMSL=GRIB; PMSL is mean-sea-level "
                "pressure in Pa selected from the donor's GRIB metadata")
        path = Path(raw_path)
        if base is not None and not path.is_absolute():
            path = base / path
        path = path.resolve()
        if (role, path) in seen:
            raise ValueError(f"duplicate {role} donor path: {path}")
        if any(character in str(path) for character in "\t\r\n"):
            raise ValueError("native donor paths cannot contain tabs or newlines")
        seen.add((role, path))
        bindings.append((role, path))
    return tuple(bindings)


def series_supplement_suffix(values):
    return "".join(f"\t{role}={path}" for role, path in supplement_bindings(values))


def gate_supplement_fields(gate):
    fields = tuple(gate.get("supplement_fields", "").split(","))
    if fields == ("",):
        return ()
    if (fields != ("PMSL",)
            or gate.get("supplement_units") != "PMSL=Pa"
            or gate.get("supplement_alignment") != "exact_primary_grid_and_source_time"):
        raise ValueError("native supplemental field declaration has invalid units or alignment")
    return fields


def gate_soil_surface_fields(gate):
    """The optional surface payloads declared by the native soil decoder."""
    fields = tuple(gate.get("optional_soil_surface_fields", "").split(","))
    if fields == ("",):
        return ()
    if (fields != ("VEGFRA",)
            or gate.get("optional_soil_surface_units") != "VEGFRA=percent"):
        raise ValueError("native optional soil surface fields have invalid units")
    return fields


#: The optional surface fields a native bridge may publish from the
#: atmosphere file, with the unit its gate must declare for each
#: (tools/grib1_bridge hrrr_grib2_bridge.rs OPTIONAL_SURFACE_SPECS).
OPTIONAL_SURFACE_FIELDS = {"PBLH": "m", "LCDC": "%", "MCDC": "%", "HCDC": "%"}


def gate_optional_surface_fields(gate):
    """The optional surface payloads the native atmosphere decoder declared.

    The PBL height and cloud cover the cycle carried; a gate that names
    anything else or another unit is refused, so a payload is never read
    under a meaning the decoder did not write it with.
    """
    fields = tuple(gate.get("optional_surface_fields", "").split(","))
    if fields == ("",):
        return ()
    units = ",".join(f"{name}={OPTIONAL_SURFACE_FIELDS.get(name)}" for name in fields)
    if (any(name not in OPTIONAL_SURFACE_FIELDS for name in fields)
            or len(set(fields)) != len(fields)
            or gate.get("optional_surface_units") != units):
        raise ValueError(
            "native optional surface fields must be "
            + ", ".join(f"{name} in {unit}" for name, unit in OPTIONAL_SURFACE_FIELDS.items()) + "; got "
            f"{gate.get('optional_surface_fields')!r} with units "
            f"{gate.get('optional_surface_units')!r}")
    return fields


def gate_leaf_water(gate):
    """``("CNWAT",)`` where the first hour of the bridge holds the water on the leaves, else ``()``.

    Only a start reads it, so a later hour may lack the file; no count of an hour's payloads includes it.
    """
    declared = gate.get("leaf_water")
    if declared not in (None, "CNWAT=kg m-2"):
        raise ValueError(f"native leaf water must be CNWAT in kg m-2; got {declared!r}")
    return () if declared is None else ("CNWAT",)


#: The optional hybrid-level fields a native bridge may publish, with the
#: unit its gate must declare for each (tools/grib1_bridge
#: hrrr_grib2_bridge.rs OPTIONAL_HYBRID_SPECS).
OPTIONAL_HYBRID_FIELDS = {"QNWFA": "kg-1", "QNIFA": "kg-1"}


def gate_optional_hybrid_fields(gate):
    """The optional hybrid-level payloads the native decoder declared.

    The analyzed aerosol number pair, read whole or not at all; a gate
    that names anything else, half the pair or another unit is refused.
    """
    fields = tuple(gate.get("optional_hybrid_fields", "").split(","))
    if fields == ("",):
        return ()
    units = ",".join(f"{name}={OPTIONAL_HYBRID_FIELDS.get(name)}" for name in fields)
    if (fields != tuple(OPTIONAL_HYBRID_FIELDS)
            or gate.get("optional_hybrid_units") != units):
        raise ValueError(
            "native optional hybrid fields must be the QNWFA,QNIFA pair in kg-1")
    return fields


def gate_withheld_optional_hybrid_fields(gate):
    """The optional hybrid fields the source published but the decoder withheld.

    ``{name: reason}`` for the analyzed aerosol pair when a GRIB2 bitmap
    masks points of one of its records (tools/grib1_bridge
    hrrr_grib2_bridge.rs ``masked_optional_pair``): no fill policy for
    masked points exists, so the pair is not read and the gate says why.
    Empty when nothing was withheld.  A gate that both declares and
    withholds the pair, names anything but the whole pair, or gives no
    reason is refused: a receipt that cannot say what was read would let
    a run requesting the analyzed pair be refused, or admitted, for the
    wrong reason.
    """
    names = tuple(gate.get("optional_hybrid_withheld", "").split(","))
    reason = gate.get("optional_hybrid_withheld_reason", "")
    if names == ("",):
        if reason:
            raise ValueError(
                "native gate gives a withholding reason but withholds no field")
        return {}
    if names != tuple(OPTIONAL_HYBRID_FIELDS) or not reason.strip():
        raise ValueError(
            "native withheld optional hybrid fields must be the QNWFA,QNIFA "
            "pair with its reason")
    if gate.get("optional_hybrid_fields"):
        raise ValueError(
            "native gate both declares and withholds the QNWFA,QNIFA pair")
    return {name: reason for name in names}


def verify_supplement_receipt(receipt):
    """Recheck external donor bytes before sealing their decoded publication."""
    import hashlib
    verified = set()
    for binding in (receipt or {}).get("supplement_bindings", ()):
        path = Path(binding["path"])
        expected = binding["sha256"]
        if (path, expected) in verified:
            continue
        with path.open("rb") as stream:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
        if observed != expected:
            raise ValueError(f"PMSL donor changed before publication: {path}")
        verified.add((path, expected))


def native_pressure_policy(namelist_input, declared_case=None):
    """Resolve the same explicit pressure choice before and during preparation."""
    from woof.case_data import preparation_case_policy
    from woof.namelist_import import parse_namelist
    setting = parse_namelist(namelist_input).get("domains", {}).get("sfcp_to_sfcp")
    if setting is not None and len(setting) != 1:
        raise ValueError("native preparation requires one boolean sfcp_to_sfcp namelist entry")
    return preparation_case_policy(
        declared_case, sfcp_to_sfcp=None if setting is None else setting[0])


def require_native_pressure_field(policy, *, bindings=(), bridge_root=None):
    """Reject an absent required quantity before static/decode/init work.

    A sealed bridge supplies its existing field declaration; it does not need
    another donor flag. Its payload authority is checked by the sealed loader.
    """
    if policy["sfcp_to_sfcp"] or bindings:
        return
    if bridge_root is not None:
        from .hrrr import _read_gate
        if "PMSL" in gate_supplement_fields(_read_gate(Path(bridge_root))):
            return
    raise ValueError(
        "sfcp_to_sfcp=false requires analyzed PMSL (mean-sea-level pressure in Pa). "
        "Add --supplement PMSL=GRIB and bind that donor in the source SHA256SUMS, "
        "or use a sealed bridge already carrying PMSL.")
