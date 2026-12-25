"""The sim stage accepts a cross-source packaged preparation's receipt.

The mapped-evidence certificate pins the exact top-level inventory of the
composition receipt.  A cross-source preparation's receipt carries one
more key -- ``contributing_sources`` -- and its terrain alignment is the
cross-source binding receipt, not the exact-subset supplement receipt, so
a validator written for single-source profiles refuses the bundle its own
prep stage just published.  These tests hold the extended certificate:
the extra key is accepted exactly when the PACKAGED composition declares
``field_sources`` (never by sniffing the receipt), the terrain data role
comes from the terrain-carrying binding, and every contributing source's
mapping hash must equal the packaged contributing-mapping pin.

The fixture proof and input manifest are the REAL artifacts published by
``woof prep --source aigefs`` on staged 2026-08-17 00Z member bytes
(committed under ``tests/data/aigefs_member_hybrid``), so the shapes
asserted here are shapes the prep stage actually writes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from woof import prepared_single_domain_forecast as runner
from woof.mapped_source import _sha256
from woof.source_authorities import packaged_authorities

ROOT = Path(__file__).parents[1]
FIXTURES = ROOT / "tests" / "data" / "aigefs_member_hybrid"
PROFILE_SOURCE = "aigefs"
PROFILE_ID = "aigefs-member-hybrid-grib2-v1"
# Exact 0cd2d5981 config bytes sealed by proof.json. Later demo edits are
# not this retained preparation; both original digests remain unchanged.
EXPERIMENT_CONFIG = FIXTURES / "aigefs_member_demo.toml"
WPS_NAMELIST = FIXTURES / "aigefs_member_demo.namelist.wps"


def _canonical_hash(payload: dict) -> str:
    content = dict(payload)
    content.pop("proof_content_sha256", None)
    return hashlib.sha256(
        runner._canonical(content).encode("utf-8")).hexdigest()


def _on_shipped_authorities(prepared, proof, manifest, profile_id):
    """The retained receipts, naming the packaged documents as shipped now.

    The preparations are older than the documents: the GFS table's mapping
    since names its relative humidity's saturation curve and HRRR's the sphere
    its cells lie on, and the GDAS lender since lends its ice thickness too.
    Digests move, and a field lent since joins the lists of borrowed fields.
    """

    evidence = prepared / "source-evidence"
    authorities = packaged_authorities(profile_id)
    composition = json.loads(Path(authorities["composition"]).read_text(encoding="utf-8"))
    receipt = proof["source_composition"]
    moved = {}
    for role in ("mapping", "composition"):
        shutil.copy2(authorities[role], evidence / f"{role}.json")
        moved[receipt[role]["sha256"]] = _sha256(evidence / f"{role}.json")
    pins = [row["mapping_sha256"] for row in composition["field_sources"].values()]
    for entry, row in zip(receipt["contributing_sources"], composition["field_sources"].values(), strict=True):
        for listed in (entry, entry["alignment"], receipt["alignment"]):
            if "terrain_height" in row["fields"] and "sea_ice_fraction" in listed["fields"]:
                listed["fields"] = sorted({*listed["fields"], "sea_ice_thickness"} & set(row["fields"]))
        for alignment in (entry["alignment"], receipt["alignment"]):
            digests = alignment.get("field_subset_sha256", {})
            if "sea_ice_thickness" in row["fields"] and "sea_ice_fraction" in digests:
                digests["sea_ice_thickness"] = digests["sea_ice_fraction"]
    for entry, pin in zip(receipt["contributing_sources"], pins, strict=True):
        moved[entry["mapping"]["sha256"]] = pin
        packaged = Path(authorities.get("provenance") or "none")
        if Path(entry.get("provenance", {}).get("path", "")).name == packaged.name:      # it lists the borrowed fields too
            moved[entry["provenance"]["sha256"]] = _sha256(packaged)
            for record in manifest["provenance"].values():
                if record["sha256"] == entry["provenance"]["sha256"]:
                    record["bytes"] = packaged.stat().st_size
    def move(document):
        text = json.dumps(document)
        for old, new in moved.items():
            text = text.replace(old, new)
        return json.loads(text)
    proof, manifest = move(proof), move(manifest)
    path = evidence / "input-manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
    receipt = proof["source_composition"]
    receipt["input_manifest"]["sha256"] = _sha256(path)
    content = dict(receipt)
    content.pop("receipt_content_sha256")
    receipt["receipt_content_sha256"] = hashlib.sha256(
        runner._canonical(content).encode("utf-8")).hexdigest()
    proof["proof_content_sha256"] = _canonical_hash(proof)
    return proof, manifest


@pytest.fixture()
def prepared_tree(tmp_path):
    """A prepared root carrying the real evidence and the real proof."""

    prepared = tmp_path / "prepared"
    evidence = prepared / "source-evidence"
    evidence.mkdir(parents=True)
    authorities = packaged_authorities(PROFILE_ID)
    shutil.copy2(authorities["mapping"], evidence / "mapping.json")
    shutil.copy2(authorities["composition"], evidence / "composition.json")
    shutil.copy2(
        authorities["provenance"],
        evidence / "provenance-physical-analysis-surface.json")
    shutil.copy2(
        FIXTURES / "input-manifest.json", evidence / "input-manifest.json")
    proof = json.loads(
        (FIXTURES / "proof.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (FIXTURES / "input-manifest.json").read_text(encoding="utf-8"))
    return prepared, *_on_shipped_authorities(prepared, proof, manifest, PROFILE_ID)


def _validate(prepared, proof, manifest):
    return runner._validate_packaged_mapped_evidence(
        prepared_root=prepared,
        proof=proof,
        manifest=manifest,
        manifest_sha256=_sha256(
            prepared / "source-evidence" / "input-manifest.json"),
        experiment_config=EXPERIMENT_CONFIG,
        wps_namelist=WPS_NAMELIST,
        source=PROFILE_SOURCE,
    )


def test_the_real_cross_source_proof_passes_the_certificate(prepared_tree):
    prepared, proof, manifest = prepared_tree
    _validate(prepared, proof, manifest)


def test_the_real_cross_source_seal_accepts_preparation_telemetry(prepared_tree):
    """Current worker/stage receipts can complete a real mapped proof.

    A live preparation reached the final model step, then this validator
    rejected its seal for carrying the two measurements the writer added.
    The proof still binds their content and refuses unknown top-level keys.
    """
    prepared, proof, manifest = prepared_tree
    proof = copy.deepcopy(proof)
    proof["preparation_parallelism"] = {"effective_workers": 8}
    proof["forcing_stage_timings"] = [
        {"forcing_index": 0, "horizontal_seconds": 1.25, "total_seconds": 2.5}]
    proof["proof_content_sha256"] = _canonical_hash(proof)
    _validate(prepared, proof, manifest)

    proof["preparation_parallelism"]["effective_workers"] = 4
    with pytest.raises(ValueError, match="proof content hash is stale"):
        _validate(prepared, proof, manifest)
    proof["preparation_parallelisms"] = proof.pop("preparation_parallelism")
    proof["proof_content_sha256"] = _canonical_hash(proof)
    with pytest.raises(ValueError, match="top-level inventory differs"):
        _validate(prepared, proof, manifest)


def test_a_receipt_without_its_contributing_sources_refuses(prepared_tree):
    """The packaged composition declares bindings, so a receipt that
    names no contributing source is a receipt for some other decode."""

    prepared, proof, manifest = prepared_tree
    proof = copy.deepcopy(proof)
    receipt = proof["source_composition"]
    del receipt["contributing_sources"]
    content = dict(receipt)
    content.pop("receipt_content_sha256")
    receipt["receipt_content_sha256"] = hashlib.sha256(
        runner._canonical(content).encode("utf-8")).hexdigest()
    proof["proof_content_sha256"] = _canonical_hash(proof)
    with pytest.raises(ValueError, match="contributing"):
        _validate(prepared, proof, manifest)


def test_a_donor_mapping_off_the_packaged_pin_refuses(prepared_tree):
    prepared, proof, manifest = prepared_tree
    proof = copy.deepcopy(proof)
    receipt = proof["source_composition"]
    entry = receipt["contributing_sources"][0]
    entry["mapping"]["sha256"] = "0" * 64
    content = dict(receipt)
    content.pop("receipt_content_sha256")
    receipt["receipt_content_sha256"] = hashlib.sha256(
        runner._canonical(content).encode("utf-8")).hexdigest()
    proof["proof_content_sha256"] = _canonical_hash(proof)
    with pytest.raises(ValueError, match="contributing"):
        _validate(prepared, proof, manifest)


def test_a_failed_binding_alignment_refuses(prepared_tree):
    prepared, proof, manifest = prepared_tree
    proof = copy.deepcopy(proof)
    receipt = proof["source_composition"]
    receipt["alignment"]["status"] = "FAIL"
    receipt["contributing_sources"][0]["alignment"]["status"] = "FAIL"
    content = dict(receipt)
    content.pop("receipt_content_sha256")
    receipt["receipt_content_sha256"] = hashlib.sha256(
        runner._canonical(content).encode("utf-8")).hexdigest()
    proof["proof_content_sha256"] = _canonical_hash(proof)
    with pytest.raises(ValueError, match="alignment"):
        _validate(prepared, proof, manifest)


@pytest.mark.parametrize("tamper", [None, "mapping", "data", "provenance"])
def test_real_cross_source_receipt_also_binds_caller_authored_authorities(prepared_tree, tamper):
    """The retained real producer receipt is also valid under an accurate generic identity."""
    prepared, proof, manifest = prepared_tree
    proof, manifest = copy.deepcopy(proof), copy.deepcopy(manifest)
    receipt = proof["source_composition"]
    for role in ("mapping", "composition"):
        path = prepared / "source-evidence" / (role + ".json")
        authority = json.loads(path.read_text(encoding="utf-8"))
        authority["name"] = "caller-authored-" + role
        path.write_text(json.dumps(authority, sort_keys=True) + "\n", encoding="utf-8")
        manifest[role + "_sha256"] = _sha256(path)
        receipt[role]["sha256"] = _sha256(path)
    manifest_path = prepared / "source-evidence" / "input-manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
    receipt["input_manifest"]["sha256"] = _sha256(manifest_path)
    if tamper:
        entry = receipt["contributing_sources"][0]
        record = entry["data"][0] if tamper == "data" else entry[tamper]
        record["sha256"] = "0" * 64
    content = dict(receipt)
    content.pop("receipt_content_sha256")
    receipt["receipt_content_sha256"] = hashlib.sha256(runner._canonical(content).encode()).hexdigest()
    proof["proof_content_sha256"] = _canonical_hash(proof)
    def validate():
        runner._manifest_file_specs("mapped", manifest, None, proof)
        return runner._validate_packaged_mapped_evidence(
            prepared_root=prepared, proof=proof, manifest=manifest,
            manifest_sha256=_sha256(manifest_path), source="mapped",
            experiment_config=EXPERIMENT_CONFIG, wps_namelist=WPS_NAMELIST)
    if tamper:
        with pytest.raises(ValueError, match="contributing"):
            validate()
    else:
        paths, authority, member = validate()
        assert authority["mapping_sha256"] == manifest["mapping_sha256"]
        assert member is None


@pytest.mark.parametrize("tamper", [None, "donor_alignment", "donor_mapping", "terrain_alignment"])
def test_real_vegetation_only_binding_keeps_independent_terrain_certificate(tmp_path, tamper):
    """Real preparation has a vegetation donor and an in-band terrain source.

    The terrain alignment remains the primary source's certificate; the
    donor still has to pass its own alignment and mapping checks. This
    metadata deck contains no raw input or prepared numerical arrays.
    """
    fixture = ROOT / "tests" / "data" / "hrrr_prs_vegetation"
    prepared = tmp_path / "prepared"
    shutil.copytree(fixture / "source-evidence", prepared / "source-evidence")
    proof = json.loads((fixture / "proof.json").read_text(encoding="utf-8"))
    manifest_path = prepared / "source-evidence" / "input-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    proof, manifest = _on_shipped_authorities(prepared, proof, manifest, "hrrr-prs-grib2-v1")
    composition = json.loads((prepared / "source-evidence" / "composition.json").read_text(encoding="utf-8"))
    assert composition["field_sources"]
    assert all("terrain_height" not in binding["fields"]
               for binding in composition["field_sources"].values())
    receipt = proof["source_composition"]
    if tamper == "donor_alignment":
        receipt["contributing_sources"][0]["alignment"]["status"] = "FAIL"
    elif tamper == "donor_mapping":
        receipt["contributing_sources"][0]["mapping"]["sha256"] = "0" * 64
    elif tamper == "terrain_alignment":
        receipt["alignment"]["status"] = "FAIL"
    if tamper:
        content = dict(receipt)
        content.pop("receipt_content_sha256")
        receipt["receipt_content_sha256"] = hashlib.sha256(
            runner._canonical(content).encode("utf-8")).hexdigest()
        proof["proof_content_sha256"] = _canonical_hash(proof)

    def validate():
        return runner._validate_packaged_mapped_evidence(
            prepared_root=prepared, proof=proof, manifest=manifest,
            manifest_sha256=_sha256(manifest_path), source="hrrr-prs",
            experiment_config=fixture / "configs" / "off-base.toml",
            wps_namelist=fixture / "configs" / "off-base.namelist.wps")

    if tamper:
        with pytest.raises(ValueError, match="contributing|alignment"):
            validate()
    else:
        paths, authority, member = validate()
        assert paths["mapped_composition"].is_file()
        assert authority["composition_sha256"] == manifest["composition_sha256"]
        assert member is None
