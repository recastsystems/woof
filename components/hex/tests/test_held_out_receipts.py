"""A gate names the folder of held-out receipts with WOOF_HEX_EVIDENCE, and the receipt checks run instead of skipping.

THE BREAKAGE THIS PREVENTS (the 0.7.14 gate): the gate tested the public export, which leaves evidence/ out on
purpose, so 60 checks of the card-type, card-memory, time-step and regional tables against their measurements
skipped with "this tree does not carry the measurement receipts".  CPU, files in tmp_path only.
"""
from __future__ import annotations

import conftest


def _tree(tmp_path, monkeypatch):
    receipts = tmp_path / "tree" / "evidence"
    receipts.mkdir(parents=True)
    (receipts / conftest.RECEIPT_POINTER).write_text("pointer\n", encoding="utf-8")
    held = tmp_path / "held"
    (held / "sm86-tier-20260825").mkdir(parents=True)
    (held / "sm86-tier-20260825" / "RECEIPT.md").write_text("receipt\n", encoding="utf-8")
    (held / conftest.RECEIPT_POINTER).write_text("the folder's own pointer\n", encoding="utf-8")
    monkeypatch.setattr(conftest, "RECEIPTS", receipts)
    return receipts, held


def test_a_named_folder_makes_the_tree_carry_its_receipts_for_the_session(tmp_path, monkeypatch):
    receipts, held = _tree(tmp_path, monkeypatch)
    monkeypatch.delenv(conftest.RECEIPTS_ENVIRONMENT, raising=False)
    conftest._link_held_out_receipts()
    assert not conftest.receipts_carried()           # without the word: the held-out record, a skip

    monkeypatch.setenv(conftest.RECEIPTS_ENVIRONMENT, str(held))
    conftest._link_held_out_receipts()
    assert conftest.receipts_carried()
    assert (receipts / "sm86-tier-20260825" / "RECEIPT.md").read_text(encoding="utf-8") == "receipt\n"
    assert (receipts / conftest.RECEIPT_POINTER).read_text(encoding="utf-8") == "pointer\n"   # the tree's own kept
    conftest._link_held_out_receipts()                 # a worker after the controller: no error

    conftest._unlink_held_out_receipts()
    assert not conftest.receipts_carried()
    assert sorted(p.name for p in receipts.iterdir()) == [conftest.RECEIPT_POINTER]
    assert (held / "sm86-tier-20260825" / "RECEIPT.md").is_file()      # the folder itself is untouched


def test_a_receipt_the_tree_carries_is_never_replaced(tmp_path, monkeypatch):
    receipts, held = _tree(tmp_path, monkeypatch)
    (receipts / "sm86-tier-20260825").mkdir()
    (receipts / "sm86-tier-20260825" / "RECEIPT.md").write_text("the tree's own\n", encoding="utf-8")
    monkeypatch.setenv(conftest.RECEIPTS_ENVIRONMENT, str(held))
    conftest._link_held_out_receipts()
    assert (receipts / "sm86-tier-20260825" / "RECEIPT.md").read_text(encoding="utf-8") == "the tree's own\n"
    conftest._unlink_held_out_receipts()
    assert (receipts / "sm86-tier-20260825").is_dir()
