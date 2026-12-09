"""The tape's TEMPO constants cross a rank boundary on matched channels."""
import importlib.util
from pathlib import Path

SPLITTER = Path(__file__).resolve().parents[1] / "../../woof/hex/ad/record/tools/split_plan.py"
spec = importlib.util.spec_from_file_location("split_tempo", SPLITTER)
splitter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(splitter)


def test_table_transfer_tracks_the_reader_and_refreshes_after_a_write():
    table = {"allocation": 7, "offset": 256}
    clear = {"kind": "clear", "destination": table, "bytes": 4*1024*1024 + 8}
    copy = {"kind": "device_copy", "destination": {**table, "offset": 300}, "bytes": 64}
    def read(rank):
        arg = {"kind": "device", "target": table}
        return {"kind": "kernel", "function": "tempo_warp_steps", "rank": rank, "arguments": [arg]*9}
    steps = {"step_01": [clear, copy, read(0), read(2), read(2), read(1)],
             "step_02": [read(1), copy, read(1)]}
    pairs = splitter.tempo_blob_transfers(steps, {7: 0}, {7: {1,2}}, lambda op: op["rank"], 111)
    assert list(pairs) == [("step_01", 3), ("step_01", 5), ("step_02", 2)]
    for index, (loc, receiver) in enumerate(zip(pairs, (2, 1, 1))):
        transfers = pairs[loc]
        for chunk, (offset,size) in enumerate([(256,4*1024*1024),(256+4*1024*1024,8)]):
            send_rank, send = transfers[2*chunk]
            recv_rank, recv = transfers[2*chunk+1]
            assert (send_rank,send["peer"],recv_rank,recv["peer"]) == (0,receiver,receiver,0)
            assert send["channel"] == recv["channel"] == 111+2*index+chunk
            assert send["source"] == recv["destination"] == {**table,"offset":offset}
            assert send["bytes"] == recv["bytes"] == size
