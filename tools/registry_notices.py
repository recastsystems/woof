"""Write the shared Cargo source index with python tools/registry_notices.py."""
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[1]
INDEX = "licenses/RUST-REGISTRY.txt"
REGISTRY = "tools/rustwx/vendor/crates-io"


def render(root=ROOT):
    lines = [
        "Shared Cargo source registry",
        "============================",
        "",
        "One row per package directory under " + REGISTRY + ".",
        "The grant column follows the manifest with the elections in NOTICE. A dash",
        "means no separately named text was found at the package root. See NOTICE",
        "and the product notices for terms, credits and binary distributions.",
        "",
        "Directory | Package | Version | Grant or licence path | Applicable root licence and notice files",
    ]
    for folder in sorted((root / REGISTRY).iterdir()):
        if not folder.is_dir():
            continue
        package = tomllib.loads((folder / "Cargo.toml").read_text(encoding="utf-8"))["package"]
        grant = package.get("license") or package.get("license-file")
        if not grant and folder.name == "wrf-core" and package["name"] == "wrf-core":
            grant = "project source (see NOTICE, Vendored Rust crates)"
        election = {"r-efi": "MIT", "self_cell": "Apache-2.0"}.get(package["name"])
        if election:
            if election not in grant.split(" OR "):
                raise ValueError(f"{folder.name} no longer offers {election}")
            grant = election + " (elected)"
        if not isinstance(grant, str) or not grant.strip():
            raise ValueError(f"{folder.name} needs a licence review")
        names = sorted(p.name for p in folder.iterdir() if p.is_file() and
                       p.name.lower().startswith(("licen", "copying", "unlicense", "copyright", "notice")))
        if package["name"] == "self_cell":
            # Only the Apache terms apply to this distribution.
            if "LICENSE-APACHE" not in names:
                raise ValueError(f"{folder.name} is missing the elected licence text")
            names = ["LICENSE-APACHE"]
        lines.append(" | ".join((folder.name, package["name"], package["version"], grant, ", ".join(names) or "-")))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (ROOT / INDEX).write_text(render(), encoding="utf-8", newline="\n")
