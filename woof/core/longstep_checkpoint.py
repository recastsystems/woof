"""Restart serialization bridge for opt-in storm-scale long-step switches.

When all storm-scale switches are OFF (the default), ``checkpoint_payload``
returns ``(None, {})`` so checkpoints remain 100% byte-identical to stock.
"""
from __future__ import annotations

from woof.core import multirate, sparse_radiation


def checkpoint_payload(state, driver) -> tuple[dict | None, dict[str, object]]:
    meta: dict[str, object] = {}
    arrays: dict[str, object] = {}

    if driver is not None and sparse_radiation.sparse_radiation_enabled():
        sr_meta, sr_arrs = sparse_radiation.checkpoint_payload(driver)
        if sr_meta is not None:
            meta["sparse_radiation"] = sr_meta
            arrays.update(sr_arrs)

    if driver is not None and multirate.pbl_steps() > 1:
        pbl_meta, pbl_arrs = multirate.pbl_checkpoint_payload(driver)
        if pbl_meta is not None:
            meta["mr_pbl"] = pbl_meta
            arrays.update(pbl_arrs)

    if state is not None and multirate.mp_steps() > 1:
        mp_meta, mp_arrs = multirate.mp_checkpoint_payload(state)
        if mp_meta is not None:
            meta["mr_mp"] = mp_meta
            arrays.update(mp_arrs)

    if not meta:
        return None, {}
    return meta, arrays


def restore_payload(state, driver, meta: dict | None, stored: dict, asarray) -> None:
    if not meta:
        return
    if driver is not None and "sparse_radiation" in meta:
        sparse_radiation.restore_payload(driver, meta["sparse_radiation"], stored, asarray)
    if driver is not None and "mr_pbl" in meta:
        multirate.pbl_restore_payload(driver, meta["mr_pbl"], stored, asarray)
    if state is not None and "mr_mp" in meta:
        multirate.mp_restore_payload(state, meta["mr_mp"], stored, asarray)
