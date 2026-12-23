"""One name for one weather station, whatever file it comes from."""
from typing import Any


def station_key(name: Any) -> str:
    """An airport stands in the files as KMCO and as MCO; both give MCO."""
    s = str(name).strip().upper()
    return s[1:] if len(s) == 4 and s[0] == "K" and s[1:].isalnum() else s
