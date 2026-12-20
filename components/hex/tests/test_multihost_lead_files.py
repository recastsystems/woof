"""A joined host gets the files its ranks read by path that only the lead wrote (woof hex 0.7.6: every joined rank
refused gfs_v17 at construct, "... companion file (<physics-init>.gfs_v17.nc); none was given")."""
from collections import deque

from woof.hex.drivers import samehost_rank_group_v841 as group


class Pipe:
    def __init__(self):
        self.items = deque()

    def send(self, item):
        self.items.append(item)

    def recv(self):
        return self.items.popleft()


def test_the_gfs_v17_companion_is_a_lead_only_file(tmp_path):
    init = tmp_path / "run.physics-init.nc"
    init.write_bytes(b"x")
    (tmp_path / "run.physics-init.nc.gfs_v17.nc").write_bytes(b"companion")
    (tmp_path / "run.physics-init.nc.gfs_v17_start.json").write_text("{}")
    files = group.lead_only_files({"surface_init_path": str(init)})
    assert [p.rsplit("/", 1)[-1] for p in files] == ["run.physics-init.nc.gfs_v17.nc",
                                                     "run.physics-init.nc.gfs_v17_start.json"]
    assert group.lead_only_files({"surface_init_path": None}) == []


def test_files_reach_the_joined_host_at_the_same_path(tmp_path, monkeypatch):
    monkeypatch.setattr(group, "FILE_CHUNK_BYTES", 7)
    lead = tmp_path / "lead" / "run.physics-init.nc.gfs_v17.nc"
    lead.parent.mkdir()
    payload = bytes(range(256)) * 3
    lead.write_bytes(payload)
    pipe = Pipe()
    group.send_files(pipe, [str(lead)])
    target = tmp_path / "joined" / "run.physics-init.nc.gfs_v17.nc"
    written = group.receive_files(pipe, [{"path": str(target), "bytes": len(payload)}])
    assert written == [str(target)] and target.read_bytes() == payload and not pipe.items
