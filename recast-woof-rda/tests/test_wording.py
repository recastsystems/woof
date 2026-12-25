"""Style guard: limits are stated as plain facts, so words that announce instead of stating, and
marketing words, are refused in every text file of the package (source, tests, recipes, docs, packaging),
case-insensitive. Documents carry no exclamation marks.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
THIS_FILE = Path(__file__).resolve()

TEXT_SUFFIXES = {".py", ".md", ".toml", ".yaml", ".yml", ".json", ".txt", ".cfg", ".ini", ".sh"}
TEXT_NAMES = {".gitignore", "LICENSE", "NOTICE"}
#: licenses and bridges are copied in by a build: the texts of other projects and the native programs
SKIP_DIRS = {".git", "licenses", "bridges", "__pycache__", "build", "dist", "venv", "node_modules", ".pytest_cache"}

# Words that announce instead of stating, and marketing words.
BANNED = {
    "honest": r"\bhonest(ly|y)?\b",
    "disclosure": r"\bdisclos(e|ed|es|ing|ure|ures)\b",
    "transparency": r"\btransparen(cy|t|tly)\b",
    "caveat": r"\bcaveats?\b",
    "candid": r"\bcandid(ly)?\b",
    "frankly": r"\bfrankly\b",
    "to be clear": r"\bto be clear\b",
    "brutal": r"\bbrutal(ly)?\b",
    "flagship": r"\bflagship\b",
    "breakthrough": r"\bbreakthroughs?\b",
    "state of the art": r"\bstate[- ]of[- ]the[- ]art\b",
    "world class": r"\bworld[- ]class\b",
    "blazing": r"\bblazing(ly)?\b",
    "sweeps (as a win)": r"\bclean sweep\b|\bsweeps (all|every|the board)\b",
    "crushes": r"\bcrush(es|ed|ing)?\b",
    "dominates": r"\bdominat(e|es|ed|ing)\b",
    "beats": r"\bbeats?\b",
    "win tally": r"\b\d+\s*(/|of)\s*\d+\s+wins?\b",
    "golden": r"\bgolden\b",
    "showcase": r"\bshowcase\b",
    "bulletproof": r"\bbulletproof\b",
    "full adjoint claim": r"full[- ]hrrrv5 adjoint|full[- ]model adjoint|true full[- ]model",
}

def _text_files():
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file() or p.resolve() == THIS_FILE:
            continue
        rel = p.relative_to(REPO_ROOT)
        if any(part in SKIP_DIRS or part.endswith(".egg-info") or (part.startswith(".") and part != ".gitignore")
               for part in rel.parts):
            continue
        if p.suffix in TEXT_SUFFIXES or p.name in TEXT_NAMES:
            yield rel.as_posix(), p.read_text(encoding="utf-8", errors="replace")


def _scan(patterns):
    hits = []
    compiled = {k: re.compile(v, re.IGNORECASE) for k, v in patterns.items()}
    for rel, text in _text_files():
        for n, line in enumerate(text.splitlines(), 1):
            for label, rx in compiled.items():
                if rx.search(line):
                    hits.append(f"{rel}:{n}: {label}: {line.strip()[:120]}")
    return hits


def test_scan_sees_the_tree():
    files = [rel for rel, _ in _text_files()]
    assert "README.md" in files and "pyproject.toml" in files
    assert any(f.startswith("woof_rda/engines/fourdvar/") for f in files)
    assert any(f.startswith("woof_rda/engines/fast/") for f in files)


def test_no_banned_words():
    hits = _scan(BANNED)
    assert hits == [], "banned words found:\n" + "\n".join(hits)


def test_no_exclamation_marks_in_docs():
    hits = []
    for rel, text in _text_files():
        if rel.endswith(".md"):
            for n, line in enumerate(text.splitlines(), 1):
                if re.search(r"!(?!\[)(?!=)", line):
                    hits.append(f"{rel}:{n}: {line.strip()[:120]}")
    assert hits == [], "exclamation marks in docs:\n" + "\n".join(hits)


def test_patterns_catch_what_they_should():
    samples = {
        "Honest Physics Table": BANNED["honest"],
        "Scope and caveats": BANNED["caveat"],
        "a flagship SKU": BANNED["flagship"],
    }
    for text, rx in samples.items():
        assert re.search(rx, text, re.IGNORECASE), text
    # Ordinary code and prose must not trip the patterns.
    clean = ["return keys", "float v2 = z0 * field[i2]", "mpas_v841_fast_gather", "TEMPO v3.2.5", "radar sweeps"]
    for text in clean:
        for rx in BANNED.values():
            assert not re.search(rx, text, re.IGNORECASE), (text, rx)
