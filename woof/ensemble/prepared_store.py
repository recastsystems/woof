"""A store of prepared ensemble members, filled ahead of an order (EXPERIMENTAL, opt-in).

``woof go CONFIG --roster R --prepare-only --prepared-store DIR`` publishes
every member the recipe door prepares into ``DIR/<key>/``, once per
preparation binding.  A later ``woof go CONFIG --roster R --prepared-store
DIR`` restores each member whose key is in the store into its own member
folder and prepares only the rest.  The forecast preflight then checks every
restored bundle's authority and content hashes exactly as it checks a
member prepared in this run, so a restored member is the same prepared input
as one prepared here, byte for byte.

What a key binds (:func:`store_key`): the member's preparation binding
(:func:`woof.ensemble.member_variants.preparation_binding_parts`: its source
trajectory, the whole member configuration except ``[ensemble]``, and its
physics tail) and the recipe door's preparation context (the preparation
code's digest, the run's WPS namelist, the geography root and the posting
policy).  A member anomaly is bound by what it is (donor store digest,
member, sign, scale, times), not by the folder its declaration was written
in, so a preparer and an order in different folders share keys.  A store
prepared by another engine build, another geography root or another grid
has other keys, and the order prepares those members itself.

Restore modes: ``copy`` (default) leaves the store as it was, so one store
serves many orders; ``move`` renames the entry into the run folder (a box
that downloaded this order's entries to its own disk spends no second copy).

Without ``--prepared-store`` nothing here runs and every door is unchanged.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ENTRY_SCHEMA = "gpuwm.prepared-store-entry.v1"
KEY_SCHEMA = "gpuwm.prepared-store-key.v1"
ENTRY_NAME = "store-entry.json"
PREPARED = "prepared"
SIDE = "side"
MODES = ("copy", "move")
#: Files copied at once on a restore: one prepared member is a few hundred
#: files of 1 MB to 1 GB, and a single stream leaves a box's NVMe idle.
COPY_STREAMS = 8


class StoreRefusal(ValueError):
    """A store option this door will not take, by name."""


class EntryDamaged(RuntimeError):
    """An entry whose files are not the files it lists."""


def add_arguments(parser):
    parser.add_argument("--prepared-store", type=Path, default=None, metavar="DIR",
                        help="EXPERIMENTAL (recipe and roster ensembles): with --prepare-only, publish each "
                             "prepared member into DIR once per preparation binding; without it, restore every "
                             "member DIR holds and prepare only the rest")
    parser.add_argument("--prepared-store-restore", choices=MODES, default=None,
                        help="how a restored member leaves the store: copy (default; the store is unchanged) "
                             "or move (the entry is renamed into this run; for a store staged for one order)")


def refuse_outside_recipe(args):
    """The store is the recipe door's: refuse it, by name, on every other route."""
    if getattr(args, "prepared_store", None) is not None or getattr(args, "prepared_store_restore", None):
        raise StoreRefusal("--prepared-store is read by the recipe and roster ensemble door only "
                           "(--roster, --recipe or an [ensemble] recipe); this launch prepares one run. "
                           "Next: drop --prepared-store, or use --prepared-root for one prepared run")


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _portable_document(document: dict) -> dict:
    """The member document with its folder-bound words replaced by what they name."""
    portable = deepcopy(document)
    fetch = portable.get("fetch")
    if isinstance(fetch, dict) and fetch.get("anomaly"):
        from woof.ensemble import roster
        identity = roster.anomaly_identity(fetch["anomaly"])
        fetch["anomaly"] = {key: identity[key] for key in
                            ("schema", "donor_store_sha256", "member", "sign", "scale", "at")}
    return portable


def store_key(trajectory_identity: str, member_config: Path, experiment, context_sha256: str) -> str:
    """The key one prepared member is published and found under (see the module text)."""
    import tomllib
    from woof.ensemble.member_variants import preparation_binding_parts
    document = tomllib.loads(Path(member_config).read_text(encoding="utf-8"))
    binding = preparation_binding_parts(trajectory_identity, _portable_document(document),
                                        experiment=experiment)
    return hashlib.sha256(_canonical({"schema": KEY_SCHEMA, "binding": binding.key,
                                      "context": context_sha256})).hexdigest()


def _files(root: Path) -> list[dict]:
    rows = []
    for directory, folders, names in os.walk(root):
        folders.sort()
        for name in sorted(names):
            path = Path(directory) / name
            rows.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size})
    return rows


def _place(source: Path, target: Path, *, link: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if link:
        try:
            os.link(source, target)
            return
        except OSError as error:
            if error.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOTSUP):
                raise
    shutil.copyfile(source, target)


def _copy_tree(source: Path, target: Path, rows: list[dict], *, link: bool = False) -> None:
    for directory, folders, _ in os.walk(source):
        for folder in folders:
            (target / Path(directory, folder).relative_to(source)).mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=COPY_STREAMS, thread_name_prefix="prepared-store") as pool:
        list(pool.map(lambda row: _place(source / row["path"], target / row["path"], link=link), rows))


def _relative_inside(path: Path, root: Path) -> str | None:
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return None


class PreparedStore:
    """One store folder, as the recipe door reads and writes it."""

    def __init__(self, root: Path, *, mode: str = "copy", context_sha256: str, log=print):
        if mode not in MODES:
            raise StoreRefusal(f"--prepared-store-restore {mode!r}: choose one of {', '.join(MODES)}")
        self.root = Path(root).resolve()
        self.mode = mode
        self.context = context_sha256
        self.log = log

    # -- reading
    def entry(self, key: str) -> dict | None:
        path = self.root / key / ENTRY_NAME
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if document.get("schema") != ENTRY_SCHEMA or document.get("key") != key \
                or document.get("preparation_context_sha256") != self.context:
            return None
        return document

    def _result(self, base: Path, document: dict) -> dict:
        def at(relative):
            return None if relative is None else str(base / relative)
        return {"prepared_root": at(document["prepared_root"]),
                "experiment_config": at(document["experiment_config"]),
                "wps_namelist": at(document["wps_namelist"])}

    def _check(self, base: Path, document: dict) -> None:
        for row in document["files"]:
            path = base / row["path"]
            try:
                size = path.stat().st_size
            except OSError:
                raise EntryDamaged(f"{path} is missing") from None
            if size != row["bytes"]:
                raise EntryDamaged(f"{path} holds {size} bytes; the entry lists {row['bytes']}")

    def find(self, key: str) -> dict | None:
        """The stored member, read in place (no copy): for a preparer that finds it already published."""
        document = self.entry(key)
        if document is None:
            return None
        base = self.root / key
        try:
            self._check(base, document)
        except EntryDamaged as error:
            self.log(f"prepared store: entry {key[:12]} is damaged ({error}); it is prepared again")
            return None
        return {**self._result(base, document), "prepared_store": {
            "key": key, "store": str(self.root), "mode": "in-place", "seconds": 0.0,
            "bytes": document["bytes"], "files": len(document["files"])}}

    def restore(self, key: str, directory: Path) -> dict | None:
        """Restore entry ``key`` into ``directory/restored`` and name its inputs there; None if absent.

        A damaged entry (a file missing or of another size) is said and
        skipped, so the member is prepared as if the store did not hold it.
        """
        document = self.entry(key)
        if document is None:
            return None
        started = time.monotonic()
        source = self.root / key
        target = Path(directory) / "restored"
        try:
            self._check(source, document)
            if target.exists():
                shutil.rmtree(target)
            moved = False
            if self.mode == "move":
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.replace(source, target)
                    moved = True
                except OSError as error:
                    if error.errno != errno.EXDEV:
                        raise
            if not moved:
                _copy_tree(source, target, document["files"])
                if self.mode == "move":
                    shutil.rmtree(source, ignore_errors=True)
            self._check(target, document)
        except EntryDamaged as error:
            self.log(f"prepared store: entry {key[:12]} is damaged ({error}); this member is prepared here")
            shutil.rmtree(target, ignore_errors=True)
            return None
        seconds = round(time.monotonic() - started, 3)
        return {**self._result(target, document), "prepared_store": {
            "key": key, "store": str(self.root), "mode": "move" if moved else "copy", "seconds": seconds,
            "bytes": document["bytes"], "files": len(document["files"]),
            "prepared_at": document.get("created_at"),
            "preparation_elapsed_seconds": document.get("preparation_elapsed_seconds")}}

    # -- writing
    def publish(self, key: str, result: dict, *, member: dict, elapsed: float | None = None) -> dict:
        """Publish one prepared member under ``key`` (already there: kept as it is). Returns its entry."""
        existing = self.entry(key)
        if existing is not None:
            try:
                self._check(self.root / key, existing)
                return existing
            except EntryDamaged:
                shutil.rmtree(self.root / key, ignore_errors=True)
        prepared = Path(result["prepared_root"]).resolve()
        partial = self.root / f".partial-{key}-{os.getpid()}"
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        started = time.monotonic()
        try:
            rows = _files(prepared)
            # Linked where the store shares the run's disk (an entry is never
            # written again), copied where it does not.
            _copy_tree(prepared, partial / PREPARED, rows, link=True)
            names = {}
            for name in ("experiment_config", "wps_namelist"):
                value = result.get(name)
                if value is None:
                    names[name] = None
                    continue
                inside = _relative_inside(Path(value), prepared)
                if inside is not None:
                    names[name] = f"{PREPARED}/{inside}"
                    continue
                relative = f"{SIDE}/{name}/{Path(value).name}"
                _place(Path(value), partial / relative, link=False)
                names[name] = relative
            from woof import __version__
            files = [{"path": f"{PREPARED}/{row['path']}", "bytes": row["bytes"]} for row in rows]
            files += [{"path": names[name], "bytes": (partial / names[name]).stat().st_size}
                      for name in ("experiment_config", "wps_namelist")
                      if names[name] is not None and names[name].startswith(SIDE)]
            document = {"schema": ENTRY_SCHEMA, "key": key, "preparation_context_sha256": self.context,
                        "prepared_root": PREPARED, **names, "files": files,
                        "bytes": sum(row["bytes"] for row in files),
                        "member": member, "engine": __version__,
                        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "preparation_elapsed_seconds": elapsed,
                        "publish_seconds": round(time.monotonic() - started, 3)}
            (partial / ENTRY_NAME).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n",
                                              encoding="utf-8")
            try:
                os.replace(partial, self.root / key)
            except OSError:
                # Another preparer published this key first: keep theirs.
                if self.entry(key) is None:
                    raise
        finally:
            shutil.rmtree(partial, ignore_errors=True)
        return self.entry(key) or document


def check_arguments(args) -> None:
    """Refuse a malformed store request before the run folder is claimed."""
    root = getattr(args, "prepared_store", None)
    mode = getattr(args, "prepared_store_restore", None)
    if root is None:
        if mode:
            raise StoreRefusal("--prepared-store-restore takes a --prepared-store")
        return None
    if getattr(args, "prepare_only", False) and mode:
        raise StoreRefusal("--prepared-store-restore is how an order takes members out of the store; "
                           "a --prepare-only launch publishes into it")
    if not getattr(args, "prepare_only", False) and not Path(root).is_dir():
        raise StoreRefusal(f"--prepared-store {root} is not a folder; a --prepare-only launch with the same "
                           "flag fills it")


def open_store(args, context_sha256: str, *, log=print) -> PreparedStore | None:
    """The run's store (its folder made for a preparer), or None without ``--prepared-store``."""
    check_arguments(args)
    root = getattr(args, "prepared_store", None)
    if root is None:
        return None
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    return PreparedStore(root, mode=getattr(args, "prepared_store_restore", None) or "copy",
                         context_sha256=context_sha256, log=log)


__all__ = ["ENTRY_SCHEMA", "KEY_SCHEMA", "PreparedStore", "StoreRefusal", "EntryDamaged", "add_arguments",
           "refuse_outside_recipe", "check_arguments", "open_store", "store_key"]
