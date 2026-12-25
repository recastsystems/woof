"""Run totals of a forecast that empties its precipitation buckets (``bucket_mm``).

woof.core.misc_buckets runs WRF's buckets: it takes ``bucket_mm`` off RAINC and RAINNC and counts it in I_RAINC and
I_RAINNC. This module is the way back, for everything that reads a run total.
"""
from __future__ import annotations

import numpy as np

#: The two amounts in mm: their history name and slot, and the counter beside each.
MM = {'RAINC': 'I_RAINC', 'RAINNC': 'I_RAINNC'}
MM_SLOTS = {'cu_rainc': 'i_rainc', 'mp_rainnc': 'i_rainnc'}

# The rain that fell is amount + counter * bucket_mm. Everything that reads a run total takes it from the
# functions below (the Rust readers from rustwx_calc::buckets).
# WHAT BREAKAGE THIS PREVENTS: the readers summed RAINC + RAINNC alone, so where a run had emptied a bucket its
# maps, receipts and ensemble products lost that rain, the heaviest first.

def whole(amount, counts, bucket_mm):
    """The run total of one amount, host or card; `amount` itself where the run empties no bucket."""
    if amount is None or counts is None or bucket_mm is None or not bucket_mm > 0:
        return amount
    return amount + counts.astype(amount.dtype) * amount.dtype.type(bucket_mm)

def size_of(state):
    """The bucket size of a live state (set where its counters are allocated), or None."""
    return getattr(state, '_bucket_mm', None)

def whole_of(state, name, amount):
    """:func:`whole` of the state's own ``rainc`` or ``rainnc``."""
    mm = size_of(state)
    if mm is None:
        return amount
    return whole(amount, state.existing_scratch('i_' + name.lower()), mm)

def physics_total(state, name, amount):
    """The run total a diagnostic or a fire step sums; under strict numerics WRF's own, the emptied amount alone."""
    if amount is None or size_of(state) is None:
        return amount
    from woof.numerics import is_strict
    return amount if is_strict() else whole_of(state, name, amount)

def refill(name, amount, counts, bucket_mm):
    """:func:`whole` for planes read from a file, where the size may be missing.

    Counters that are all zero change nothing. A bucket that was emptied and a file that does not say its size is
    refused, never a smaller total.
    """
    counts = np.asarray(counts)
    if not np.any(counts):
        return amount
    if bucket_mm is None or not np.isfinite(bucket_mm) or not bucket_mm > 0:
        raise ValueError(f'{name} was emptied into {MM[name]} and the file has no positive BUCKET_MM, '
                         'so its total cannot be rebuilt')
    amount = np.asarray(amount)
    return amount + counts.reshape(amount.shape).astype(amount.dtype) * amount.dtype.type(bucket_mm)

def refill_dataset(dataset, name, amount, record=0):
    """:func:`refill` with the counter and BUCKET_MM of an open history (netCDF4 or woof.netcdf_bridge)."""
    counter = MM.get(name)
    if counter is None or counter not in dataset.variables:
        return amount
    size = getattr(dataset, 'BUCKET_MM', None)
    return refill(name, amount, dataset.variables[counter][record],
                  None if size is None else float(np.asarray(size).reshape(-1)[0]))

def refill_file(path, name, amount, record=0):
    """:func:`refill_dataset` for a reader that holds only the file's path."""
    if path is None or name not in MM:
        return amount
    from woof.netcdf_bridge import open_dataset
    with open_dataset(path) as dataset:
        return refill_dataset(dataset, name, amount, record)

def nest_size(run):
    """The bucket size nest exchange works in, or None: no buckets, or strict numerics.

    WRF hands an emptied amount and its counter between grids separately (the mean of the amounts, the middle cell's
    counter), which is off by whole buckets wherever neighbouring cells were emptied a different number of times.
    Default numerics exchange the rain that fell and split it again; strict keeps WRF's.
    """
    mm = getattr(run, 'bucket_mm', -1.)
    if not mm > 0:
        return None
    from woof.numerics import is_strict
    return None if is_strict() else float(mm)

def split(total, bucket_mm):
    """A run total as ``(amount, counter)`` with the amount inside one bucket."""
    xp = np
    if not isinstance(total, np.ndarray):
        import cupy as xp
    counts = xp.maximum(xp.floor(total / total.dtype.type(bucket_mm)), 0)
    return total - counts * total.dtype.type(bucket_mm), counts.astype(np.int32)

def fold(values, run):
    """A captured nest's slots with its emptied rain back in the amounts and its counters at zero.

    A nest that moves shifts, archives and seeds its precipitation amounts; folded, those are the rain that fell and
    no cell of the new footprint is left with another cell's counter.
    """
    mm = nest_size(run)
    if mm is None:
        return values
    values = dict(values)
    for slot, counter in MM_SLOTS.items():
        if values.get(slot) is not None and values.get(counter) is not None:
            values[slot] = whole(values[slot], values[counter], mm)
            values[counter] = values[counter] * 0
    return values
