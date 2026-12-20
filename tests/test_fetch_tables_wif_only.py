"""`woof fetch-tables --wif-only` stages the WIF dataset (it implies --wif) and leaves the coefficient tables alone.

THE BREAKAGE (published gpuwm 3.0.14, 9 Dec 2026): --wif-only without --wif staged nothing and exited 0."""
from types import SimpleNamespace

from woof import table_assets


def test_wif_only_stages_the_wif_dataset_and_nothing_else(monkeypatch):
    calls = []
    monkeypatch.setattr(table_assets, "stage_wif_dataset", lambda source, root: calls.append(("wif", source, root)) or 0)
    monkeypatch.setattr(table_assets, "stage_classic_tables", lambda args: calls.append(("classic",)) or 0)
    code = table_assets.fetch_tables_main(SimpleNamespace(wif_only=True))
    assert code == 0
    assert calls == [("wif", None, None)]


def test_wif_with_wif_only_is_unchanged(monkeypatch):
    calls = []
    monkeypatch.setattr(table_assets, "stage_wif_dataset", lambda source, root: calls.append("wif") or 0)
    monkeypatch.setattr(table_assets, "stage_classic_tables", lambda args: calls.append("classic") or 0)
    assert table_assets.fetch_tables_main(SimpleNamespace(wif=True, wif_only=True)) == 0
    assert calls == ["wif"]
