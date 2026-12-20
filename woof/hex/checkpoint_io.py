"""Publish complete forecast checkpoints at their discoverable filename."""
from datetime import datetime, timedelta
import os
from pathlib import Path
import pickle


def checkpoint_time(schedule, step):
    """Read the forecast clock without inserting a history event or draining its buckets."""
    if step in schedule["valid_times"]:
        return schedule["valid_times"][step]
    start = datetime.strptime(schedule["start_time"], "%Y-%m-%d_%H:%M:%S")
    instant = start + timedelta(seconds=step * schedule["dt_seconds"])
    if instant.microsecond:
        raise ValueError("checkpoint time must resolve to a whole second")
    return instant.strftime("%Y-%m-%d_%H:%M:%S")


def write_checkpoint(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("xb") as stream:
        pickle.dump(payload, stream, protocol=5)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
