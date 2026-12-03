"""The release description, the CHANGELOG, the derivative door table and the card-family refusals name cards by
family, compute capability and memory class, never by product name.

THE BREAKAGE THIS PREVENTS: the package description (README.md, the wheel's METADATA), the CHANGELOG and the door
table quoted product names of the cards the figures were read on (the release audit's shipped-content scan counted
302 such lines in the wheel), and the private seal scan had no pattern for them, so it passed.
"""
import json
import re
from pathlib import Path

from woof.hex.ad import rows

ROOT = Path(__file__).resolve().parents[1]
PRODUCT = re.compile(r"\b(?:GeForce|Quadro|Tesla|RTX\s?(?:PRO\s)?(?:A?\d{3,4}|PRO)|[GH]H?[12]00|GB[23]00|B[123]00|"
                     r"A(?:10|30|40|100)\b|L4\b|L40S?|T4\b|MI\d{3}X?|Jetson|DGX)")
SHIPPED_TEXT = ("README.md", "CHANGELOG.md", "../../woof/hex/data/ad-doors.v1.json")


def test_release_text_names_no_card_product():
    hits = []
    for rel in SHIPPED_TEXT:
        for n, line in enumerate((ROOT / rel).read_text(encoding="utf-8").splitlines(), 1):
            hits += [f"{rel}:{n}: {m.group(0)}" for m in PRODUCT.finditer(line)]
    assert hits == []


def test_the_release_description_names_no_kernel_set_by_its_asset_label():
    # the kernel sets' labels are asset identifiers (archive names and paths); the release text describes a set instead
    pins = json.loads((ROOT / "../../woof/hex/data/ad-assets.json").read_text(encoding="utf-8"))["assets"]
    labels = {hold.rstrip("/").rsplit("/", 1)[-1] for row in pins.values() if row.get("kind") == "ad-kset"
              for hold in row["holds"]}
    assert labels
    for rel in ("README.md", "CHANGELOG.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert [label for label in labels if label in text] == [], rel


def test_the_door_table_still_parses():
    assert json.loads((ROOT / "../../woof/hex/data/ad-doors.v1.json").read_text(encoding="utf-8"))


def test_refusal_words_name_family_capability_and_memory_only():
    words = rows.runs_on_words("hrrrv5-q3.96.38278.n40.60w91.30", ["sm_120"], 96_600, "sm_89")
    assert "Blackwell cards of compute capability 12.0" in words
    assert "an Ada Lovelace card (compute capability 8.9)" in words
    assert words.endswith("for example a 96 GB card")
    for arch in rows.CARD_FAMILIES:
        assert not PRODUCT.search(rows.family_words(arch)), arch
