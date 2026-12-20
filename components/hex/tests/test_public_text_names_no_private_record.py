"""Public text names no private record.

THE BREAKAGE IT PREVENTS (0.7.2 candidate): woof/hex/hrrr_surface_carry.py cited a private record by its label in the
docstring of a public module. Shipped code and documents state the case and its numbers, not where a private record
keeps them. The label pattern starts at a word boundary, so a name such as cuda13-toolkit is not
taken for one."""
import pathlib
import re

TREE = pathlib.Path(__file__).resolve().parents[1]
PRIVATE_RECORD = re.compile(r"private (DA|data-assimilation) notes|\bda[0-9]+-[a-z]+", re.IGNORECASE)


def test_shipped_text_cites_no_private_record():
    named = []
    for root in ("src", "docs"):
        for path in (TREE / root).rglob("*"):
            if path.suffix in {".py", ".md", ".json", ".txt", ".toml", ".yaml", ".yml"} and path.is_file():
                for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                    if PRIVATE_RECORD.search(line):
                        named.append(f"{path.relative_to(TREE)}:{number}")
    for name in ("README.md", "CHANGELOG.md"):
        path = TREE / name
        if path.is_file():
            for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                if PRIVATE_RECORD.search(line):
                    named.append(f"{name}:{number}")
    assert not named, named


def test_source_and_renderer_patches_have_no_recorded_job_identifiers():
    """An old job key in a renderer patch also reaches the source archive."""
    pattern = re.compile(rb"run_[0-9a-f]{16}", re.I)
    assert not [p.relative_to(TREE) for folder in ("src", "docs") for p in (TREE / folder).rglob("*")
                if p.suffix in {".py", ".json", ".patch"} and p.is_file() and pattern.search(p.read_bytes())]
