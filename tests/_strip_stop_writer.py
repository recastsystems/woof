"""A parent strip writer that exits without cleanup, run in a spawned process.

A spawned child imports only the module that holds its target. Kept apart
from test_parent_strip, whose imports reach `from conftest import ...`
through test_offline_child: once an earlier test has imported
woof.prepared_domain_tree_forecast (which puts the repository root ahead of
tests/ on sys.path), the child found the root conftest.py and died on an
ImportError instead of writing the strip.
"""
import os

from woof import offline_child as oc
from woof import parent_strip as ps


def write_history(writer, contract, indices):
    for number in indices:
        with oc._ParentHistory(contract.frames[number].path) as data:
            writer.capture({n: oc._read_record(data, n) for n, *_ in writer.layout},
                           number * writer.stride)


def stop_writer(directory, cfg, placement, paths, binding):
    contract = oc.validate_parent_history(
        paths, max_boundary_interval_seconds=300., physics_binding=binding)
    # Bypass context managers, interpreter shutdown and worker cleanup.
    writer = ps._Writer(directory, cfg, placement, 5, contract.start_time, 0, 60)
    write_history(writer, contract, range(3))
    for future in writer.pending:
        future.result(timeout=10)
    os._exit(17)
