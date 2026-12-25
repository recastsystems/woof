"""What every front door does with :mod:`woof.provenance`: say it, or refuse.

:mod:`woof.provenance` answers *which tree is executing*.  It judges
nothing and prints nothing, deliberately -- it is the instrument.  This
module is the POLICY built on it, and it is exactly three sentences
long:

1. **Announce.**  Every front door prints the one-line form at start and
   records :func:`receipt_block` in whatever receipt it already writes.
   A run whose output nobody can trace to a tree is how this project
   spent eight days executing a branch that had diverged 2,370 commits
   earlier with nothing anywhere announcing it.

2. **Refuse a version that contradicts its own source.**  Two numbers
   describing one tree that disagree is not a cosmetic defect: it is the
   shape of "a user reports plots labelled 1.6.2 while believing they
   installed 1.8", and nothing in the product could adjudicate it.
   :func:`version_identity_refusal`.

3. **Refuse a renderer bridge this tree did not build and did not ask
   for.**  :func:`renderer_bridge_refusal`, which is the real fix for
   the bridge being gated on EXISTENCE: ``rustwx.find_renderer()``
   returns the first candidate that is a file, and its last candidate is
   the shared staging directory ``~/.woof/bridges`` -- which belongs to
   no tree at all.  Measured on the reference box while this was
   written: a worktree at ``faa1ce286db8`` (1.8.7) with no local build
   resolved the shared staging copy of ``rw_wrfbatch.exe``, whose
   embedded ``GPUWM_BRIDGE_SOURCE_REV`` is ``6a3cbaaf051a`` -- the
   1.6.0 release-prep commit.  Three minor releases of product catalog
   silently substituted into a 1.8.7 run, which is how a render produced
   153 products where the matching engine produced 168.

WHAT MUST NOT REFUSE
--------------------
A refusal that fires on a normal install is worse than the defect it
guards, so every gate here is written to be *unanswerable-means-silent*:

* A plain ``pip install recast-woof`` wheel: its code and its metadata were
  written together by pip, so the version question has one answer and
  cannot disagree; it has no git anywhere, no vendored Rust workspace,
  and its renderer can only ever come from the staging directory.  Both
  gates pass without printing a word.
* A source tree nobody installed: ``woof.__version__`` accurately reports
  ``0+unknown``, and an accurate "I do not know" is not a contradicting
  claim.  No refusal.
* A checkout whose renderer is built in its own ``tools/rustwx/target``:
  the binary is inside the executing tree by construction.  No refusal,
  and no bytes are read to establish it.
* A checkout that NAMES its renderer through ``WOOF_RW_WRFBATCH``:
  explicit configuration is a declaration.  The verdict is recorded in
  the receipt; nothing is refused.

Only the silent fall-through refuses -- the case where nobody chose the
binary that ran.

The refusals are composed with :func:`woof.explain.layered` and raised
as ``ValueError``, which is the convention every front door in this
package already prints as one sentence at exit 2 (see
``woof.cli.main``'s refusal boundary).  The voice is the
nocturnal-radiation guard's: name what was refused, name the remedy, and
put the mechanism in the ``--explain`` half.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from woof import own_folders
from woof.explain import layered
from woof.provenance import UNKNOWN_VERSION, Provenance, resolve

#: Set to ``0`` to suppress the startup banner.  The banner goes to
#: stderr, so a piped stdout (JSON reports, the run-plan event stream,
#: ``--show-capabilities``) is already clean; this exists for the caller
#: who wants a silent log, and for the test that pins the quiet form.
BANNER_ENV = "WOOF_PROVENANCE_BANNER"

#: Front doors that must never be blocked by a provenance refusal:
#: they are the commands a reader runs *because* the install is
#: confusing.  ``woof version`` exists to report exactly the
#: disagreement below; ``doctor`` reports it as a check; ``report``
#: packages it for someone else to read; ``update`` prints the command
#: that fixes it.  A gate that refuses its own diagnostic is a trap.
#: ``bench`` reads a finished run's own receipts, the version that ran
#: included, and executes nothing of this install.
DIAGNOSTIC_COMMANDS = frozenset({
    "version", "doctor", "report", "update", "cases", "bench"})

#: The schema of :func:`receipt_block`.  Versioned because receipts
#: embed it, exactly like ``gpuwm-provenance-v1`` inside it.
RECEIPT_SCHEMA = "gpuwm-provenance-receipt-v1"


# ---------------------------------------------------------------------------
# The truthful version
# ---------------------------------------------------------------------------

def executing_version(prov: Provenance | None = None) -> str:
    """The version of the code that is RUNNING, not the version claimed.

    ``woof.__version__`` falls back to asking distribution metadata BY
    NAME when no distribution provides its code, so such a process
    still receives a confident number from some other ``.dist-info``.
    Anything stamped onto an artifact has to prefer the code's own
    declaration over that borrowed one, because the stamp is what a
    reader quotes back months later when they ask why two runs differ.

    The order is "closest to the bytes first":

    1. the version the CODE declares -- ``pyproject.toml`` in a source
       tree or an editable install, and for a wheel the metadata pip
       wrote beside the code it installed (there is no second
       declaration in a wheel, and saying so is accurate);
    2. failing that, the metadata of the distribution that actually
       provides this package;
    3. failing that, whatever ``woof.__version__`` produced -- but only
       when provenance did not find it BORROWED;
    4. :data:`woof.provenance.UNKNOWN_VERSION`, which is the accurate
       answer and the one this project already ships for an uninstalled
       tree.
    """

    prov = resolve() if prov is None else prov
    if prov.code_version:
        return str(prov.code_version)
    if prov.metadata_version:
        return str(prov.metadata_version)
    if prov.reported_version and not prov.metadata_is_borrowed:
        return str(prov.reported_version)
    return UNKNOWN_VERSION


def receipt_block(prov: Provenance | None = None) -> dict:
    """The provenance block a receipt embeds.

    :meth:`woof.provenance.Provenance.as_dict` plus three derived
    fields a reader of the receipt should not have to re-derive.
    Everything is JSON-safe; nothing here can raise.

    ``consistent`` and ``version_identity_refused`` are deliberately
    two fields rather than one, because they answer different
    questions and this run is a live example of them differing.  The
    resolver calls a BORROWED version inconsistent even when its digits
    happen to be right -- correctly: the number describes a different
    install.  The GATE still lets that run, because nothing about it is
    wrong.  Collapsing the two would either make a receipt claim an
    install was clean when its version was on loan, or make it claim a
    refusal that never happened.
    """

    prov = resolve() if prov is None else prov
    block = prov.as_dict()
    block["schema"] = RECEIPT_SCHEMA
    block["provenance_schema"] = prov.as_dict()["schema"]
    block["executing_version"] = executing_version(prov)
    block["consistent"] = bool(prov.is_consistent)
    block["version_identity_refused"] = (
        version_identity_refusal(prov) is not None)
    return block


# ---------------------------------------------------------------------------
# Refusal (a): the version contradicts the source it claims to describe
# ---------------------------------------------------------------------------

def version_identity_refusal(prov: Provenance | None = None) -> str | None:
    """Why this install's two version claims cannot both be true, or None.

    The comparison is between:

    * what this process REPORTS -- ``woof.__version__``, which is what
      reaches every receipt, every stamped artifact, and every sentence
      a user quotes; and
    * what the running CODE DECLARES -- ``[project].version`` of the
      ``pyproject.toml`` beside the package, which is the only version
      written down by hand in a source tree.

    Both must be known, and the reported one must not be the accurate
    ``0+unknown`` sentinel.  That exemption is essential: a plain
    ``git clone`` with nothing installed reports ``0+unknown`` against a
    tree that declares 1.8.7, and refusing THAT would refuse the
    project's own development flow over a non-defect.

    A wheel cannot reach this refusal at all: it ships no
    ``pyproject.toml``, so its "declaration" IS its metadata (see
    :func:`woof.provenance.describe_provenance`) and the two are equal
    by construction.

    What DOES reach it is the failure this program was opened for: an
    editable install whose ``.dist-info`` says one release while the
    tree it points at has been moved to another.  That is the shape of
    the field report -- plots labelled 1.6.2 from a tree the reader
    believed was 1.8 -- and until now nothing in the product compared
    the two numbers at all.
    """

    prov = resolve() if prov is None else prov
    claimed = prov.reported_version or prov.metadata_version
    declared = prov.code_version
    if not claimed or not declared:
        return None
    if claimed == UNKNOWN_VERSION or claimed == declared:
        return None

    where = prov.code_version_source or f"{prov.source_root}/pyproject.toml"
    if prov.metadata_is_borrowed:
        # No distribution provides this code, yet a number arrived
        # anyway.  Naming the borrowing is the whole remedy: the reader
        # has to know the number describes somebody else's tree.
        action = (
            f"this process reports woof {claimed!r}, but NO installed "
            f"distribution provides the code it is running "
            f"({prov.package_path}) -- that number was read out of "
            f"another install's metadata, while the tree actually "
            f"executing declares {declared!r} in {where}.  Run the "
            f"installed copy, or bind this tree to its own metadata "
            f"with: pip install -e {prov.source_root}")
        why = (
            "woof.__version__ reads the distribution whose files provide "
            "the imported package, and when none does, the first "
            "DISTRIBUTION NAMED 'woof' (or 'rw-wps') on the path.  That "
            "is a different tree, yet the call still succeeds and still "
            "returns a confident number, which then travels into every "
            "receipt and every stamped artifact this run writes.  It is "
            "at its most dangerous when the digits happen to match, which "
            "is why the check is on provenance rather than on digits, and "
            "why it only refuses when they DIFFER -- a borrowed number "
            "that agrees is recorded in the receipt and allowed to run.")
    else:
        action = (
            f"the distribution providing this code "
            f"({prov.distribution_name} {prov.metadata_version!r}) and the "
            f"source tree it points at ({where}, {declared!r}) name "
            f"different releases, so nothing can say which one is "
            f"executing.  Re-bind them with: pip install -e "
            f"{prov.source_root}")
        why = (
            "An editable install's .pth entry shadows every wheel pip "
            "writes, so `pip install --upgrade recast-woof` reports success, "
            "rewrites the .dist-info, and leaves the old source tree "
            "serving every import.  The metadata then describes a "
            "release that is not running.  Every receipt this run would "
            "write, and every version a user would quote back, comes "
            "from that metadata -- which is how a reader ends up holding "
            "products labelled with a release they never executed.")
    return layered(f"REFUSING: version identity is ambiguous -- {action}", why)


#: Top-level packages the woof distribution ships beside ``woof`` whose
#: code runs inside its forecasts.  They must come from the same release.
COMPANION_PACKAGES = ("tilestream",)

_PYPROJECT_FIELD = r"""^\s*{field}\s*=\s*["']([^"']+)["']"""


def _companion_root(name: str) -> Path | None:
    """The directory holding the ``name`` package as this process resolves it."""

    import importlib.util

    module = sys.modules.get(name)
    origin = getattr(module, "__file__", None) if module is not None else None
    if origin is None:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            return None
        origin = getattr(spec, "origin", None) if spec is not None else None
    if not origin or origin in ("namespace", "built-in", "frozen"):
        return None
    try:
        root = Path(origin).resolve().parent.parent
    except OSError:
        return None
    # An install keeps its companions in woof/_own (woof.own_folders); the
    # root they belong to is the one that holds that woof.
    return root.parent.parent if root.name == own_folders.FOLDER else root


def _release_at(root: Path, package: str) -> str | None:
    """The woof release that ``root`` holds ``package`` for, or None.

    A source tree: the ``[project].version`` of its ``pyproject.toml`` when
    that names woof.  An installed root (``site-packages``): the
    ``recast_woof-*.dist-info`` whose RECORD lists ``<package>/__init__.py``,
    there or in ``woof/_own``.
    Anything else cannot be answered, and an unanswerable question is
    silent here like every gate in this module.
    """

    import re

    try:
        text = (root / "pyproject.toml").read_text(encoding="utf-8",
                                                   errors="replace")
    except OSError:
        text = None
    if text is not None:
        name = re.search(_PYPROJECT_FIELD.format(field="name"), text, re.M)
        version = re.search(_PYPROJECT_FIELD.format(field="version"), text,
                            re.M)
        if name and name.group(1).strip().lower() == "recast-woof" and version:
            return version.group(1).strip()
        return None
    wanted = {f"{package}/__init__.py", f"woof/{own_folders.FOLDER}/{package}/__init__.py"}
    try:
        records = sorted(root.glob("recast_woof-*.dist-info"))
    except OSError:
        return None
    for info in records:
        try:
            record = (info / "RECORD").read_text(encoding="utf-8",
                                                 errors="replace")
        except OSError:
            continue
        if any(line.split(",", 1)[0] in wanted
               for line in record.splitlines()):
            return info.name[len("recast_woof-"):-len(".dist-info")]
    return None


def companion_identity_refusal(prov: Provenance | None = None) -> str | None:
    """Why a companion package of another release would run, or None.

    Breakage it prevents (2026-10-05): a box lane venv layered over a base
    venv that held the 2.8.5 wheel ran woof from the 2.8.6 source but
    imported ``tilestream`` from the base ``site-packages``.  The run
    refused a two-rank swint split that 2.8.6 tilestream handles (it
    gathers the swint grids per rank), and the refusal was reported as an
    engine defect.  Silent when both come from one root, when the other
    root's release cannot be read, or when the two releases agree.
    """

    prov = resolve() if prov is None else prov
    ours = executing_version(prov)
    if ours == UNKNOWN_VERSION:
        return None
    gpuwm_root = _companion_root("woof")
    for name in COMPANION_PACKAGES:
        root = _companion_root(name)
        if root is None or gpuwm_root is None or root == gpuwm_root:
            continue
        theirs = _release_at(root, name)
        if theirs is None or theirs == ours:
            continue
        action = (
            f"woof {ours!r} is running from {gpuwm_root}, but `import "
            f"{name}` resolves to woof {theirs!r} in {root}.  Put this "
            f"tree first (PYTHONPATH={gpuwm_root}) or remove the other "
            f"install from this environment.")
        why = (
            f"{name} ships inside the woof distribution and runs inside "
            f"its forecasts (tiling, multi-card ranks, streamed state).  A "
            f"venv layered over a base venv that holds an older woof "
            f"wheel finds the base copy on sys.path ahead of an editable "
            f"finder, so the product runs one release's {name} under "
            f"another release's woof and reports that release's "
            f"refusals and results as this one's.")
        return layered(f"REFUSING: mixed releases -- {action}", why)
    return None


def require_consistent_version(command: str,
                               prov: Provenance | None = None) -> None:
    """Raise the version refusal, unless ``command`` is a diagnostic.

    ``command`` is the front door's own name (``run``, ``render``,
    ``rw-wps``, ...).  The members of :data:`DIAGNOSTIC_COMMANDS` are
    exempt on purpose -- they are what a reader runs to understand the
    refusal, and blocking them would leave no way out of it.
    """

    if command in DIAGNOSTIC_COMMANDS:
        return
    refusal = version_identity_refusal(prov)
    if refusal is None:
        refusal = companion_identity_refusal(prov)
    if refusal is not None:
        raise ValueError(refusal)


# ---------------------------------------------------------------------------
# The shared config load: where every front door inherits refusal (a)
# ---------------------------------------------------------------------------

def borrowed_version_origin() -> str | None:
    """Which install supplied the number ``woof.__version__`` reports.

    Only meaningful when provenance found the version BORROWED: the
    resolver proved no distribution provides the executing code, yet a
    number arrived anyway, so it came from the first distribution on the
    path answering to one of the package's published names.  This asks
    the exact question ``woof/__init__.py`` asked --
    :func:`gpuwm.version_distribution` -- and names where THAT answer
    lives, so the warning can say whose number is being worn.  Never
    raises; ``None`` means the origin could not be named, and the warning
    degrades to saying so.
    """

    try:
        from woof import DISTRIBUTION_NAME, version_distribution

        dist = version_distribution()
    except Exception:                                   # noqa: BLE001
        return None
    if dist is None:
        return None
    from woof.provenance import direct_url

    info = direct_url(dist)
    editable = bool(info.get("dir_info", {}).get("editable", False))
    url = info.get("url") if editable else None
    location: str | None = None
    try:
        location = str(Path(dist.locate_file("")).resolve())
    except Exception:                                   # noqa: BLE001
        location = None
    try:
        name = str(dist.metadata["Name"] or DISTRIBUTION_NAME)
    except Exception:                                   # noqa: BLE001
        name = DISTRIBUTION_NAME
    try:
        named = f"{name} {str(dist.metadata['Version'])!r}"
    except Exception:                                   # noqa: BLE001
        named = name
    if url:
        suffix = f" (metadata in {location})" if location else ""
        return f"the editable install of {named} declared at {url}{suffix}"
    if location:
        return f"the installed {named} metadata in {location}"
    return f"an installed distribution named {named}"


#: One borrowed-version warning per process, like the banner: the
#: wizard's candidate loop loads dozens of configs, and a warning per
#: load would train readers to skip it.
_BORROWED_WARNED = False


def warn_borrowed_version(prov: Provenance | None = None, *,
                          stream=None) -> str | None:
    """One non-fatal line when the running code wears a borrowed number.

    BORROWED-and-agreeing is the state of every worktree beside an
    editable install -- 260 of them on the reference box -- so it must
    NEVER refuse: a refusal here bricks development.  But it is worth
    exactly one line, because the agreement is luck rather than binding,
    and the line names which install the number actually came from so a
    reader knows whose claim their receipts are wearing.

    Returns the line whenever the state warrants one -- even when the
    once-per-process latch or :data:`BANNER_ENV` ``=0`` kept it off the
    stream -- and ``None`` when there is nothing to warn about.  A
    borrowed number that DISAGREES is refusal (a)'s case and returns
    ``None`` here: a warning under a refusal would be a second, softer
    spelling of it.
    """

    global _BORROWED_WARNED
    prov = resolve() if prov is None else prov
    if not prov.metadata_is_borrowed:
        return None
    if version_identity_refusal(prov) is not None:
        return None
    origin = borrowed_version_origin() or (
        "distribution metadata found elsewhere on this interpreter's path")
    line = (f"provenance: WARNING -- woof {prov.reported_version!r} is a "
            f"borrowed version: it came from {origin}, which does not "
            f"provide the code executing at {prov.source_root}; the "
            f"numbers agree, so the run continues")
    if not _BORROWED_WARNED and banner_enabled():
        _BORROWED_WARNED = True
        target = sys.stderr if stream is None else stream
        try:
            print(line, file=target, flush=True)
        except Exception:                               # noqa: BLE001
            # A warning must never be the reason a run dies.
            pass
    return line


def require_version_identity(source: str,
                             prov: Provenance | None = None) -> None:
    """Refusal (a) plus the borrowed warning, at the shared config load.

    ``woof.experiment.build_experiment`` calls this beside the
    nocturnal-radiation guard -- the one load every front door shares
    (run/go/check, both prepared runners, the DA drivers, the wizard's
    candidate loop) -- so a door nobody remembered to wire still
    inherits the policy.  Same seam, same voice, same prefix: the
    refusal names the config that was loading when it fired, then both
    versions, both locations, and the remedy.

    The diagnostic doors need no exemption here: none of ``version``,
    ``doctor``, ``report`` or ``update`` loads an experiment config, so
    the way out of the refusal stays open even when it fires everywhere
    else.
    """

    prov = resolve() if prov is None else prov
    refusal = version_identity_refusal(prov)
    if refusal is not None:
        raise ValueError(f"experiment config {source}: {refusal}")
    warn_borrowed_version(prov)


# ---------------------------------------------------------------------------
# Refusal (b): a renderer bridge from a tree that is not this one
# ---------------------------------------------------------------------------

#: Verdicts :func:`bridge_tree_match` can return.  Every one is a pass
#: except ``foreign``, the only verdict that refuses.
BRIDGE_VERDICTS = (
    "absent",        # nothing resolved; the caller's own error path owns it
    "in-tree",       # the binary lives inside the executing source root
    "in-package",    # the binary lives inside the installed wheel's package
    "declared",      # the caller named it through the environment override
    "stamp-matches",  # built from the exact commit this tree is on
    "unanswerable",  # no tree to match against (a wheel, or no git)
    "foreign",       # discovered silently, and from another tree
)


@dataclass(frozen=True)
class BridgeMatch:
    """Whether the renderer that would run belongs to the engine's tree."""

    bridge: str | None
    verdict: str
    matched: bool
    engine_commit: str | None
    bridge_source_rev: str | None
    basis: str

    def as_dict(self) -> dict:
        """JSON-safe, for the render receipt."""

        return {
            "bridge": self.bridge,
            "verdict": self.verdict,
            "matched": self.matched,
            "engine_commit": self.engine_commit,
            "bridge_source_rev": self.bridge_source_rev,
            "basis": self.basis,
        }


def _declared_bridge(env_var: str) -> Path | None:
    """The path the caller explicitly named, resolved, or None."""

    named = os.environ.get(env_var)
    if not named:
        return None
    try:
        return Path(named).resolve()
    except (OSError, ValueError):
        return None


def bridge_tree_match(bridge, *, env_var: str,
                      prov: Provenance | None = None) -> BridgeMatch:
    """Does ``bridge`` belong to the tree that is about to invoke it?

    Answered in the cheapest decisive order, and every step that cannot
    decide hands back a PASS rather than a suspicion:

    1. ``bridge is None`` -- nothing resolved.  Not this gate's business;
       the caller already has a "not built" message with a build
       one-liner in it.
    2. The binary is inside the executing source root.  That is what
       ``tools/rustwx/target/release`` and ``<root>/libexec/bridges``
       both are, and no bytes need reading to establish it.  An
       installed wheel has no source root: the directory it imports
       from is ``site-packages``, which every other installed package
       shares.  The renderer came with it, in the ``recast-woof-rda`` this
       ``woof`` pins (:func:`woof.bridges.packaged_bridge_dir`), so a
       binary there is ``in-package`` and that package is named.
    3. ``env_var`` names this exact file.  Explicit configuration is a
       declaration; the project already treats this variable that way
       (``rustwx.find_renderer`` makes an override naming a MISSING file
       a hard error rather than a fall-through).
    4. There is no tree to match against -- an installed wheel, or a
       source tree with no git identity (an unpacked sdist, a tarball, a
       vendored copy).  Unanswerable, therefore silent.  This is the
       path every ordinary ``pip install`` takes.
    5. The binary carries exactly one ``GPUWM_BRIDGE_SOURCE_REV`` stamp
       equal to this checkout's HEAD.  The stamp is the project's own
       existing proof of "built from this commit" -- the release cut
       verifies bundles with it (``woof.bridge_assets
       .verify_source_revision``) -- so run time reuses that standard
       rather than inventing a second one.
    6. Otherwise the binary was discovered silently and came from
       somewhere else.  ``foreign``.
    """

    prov = resolve() if prov is None else prov
    if bridge is None:
        return BridgeMatch(None, "absent", False, None, None,
                           "no renderer resolved")
    try:
        bridge_path = Path(bridge).resolve()
    except (OSError, ValueError):
        bridge_path = Path(bridge)
    engine_commit = (prov.git or {}).get("commit_full")

    try:
        if prov.install_kind == "wheel":
            # A wheel's "source root" is the site-packages directory it
            # was installed into, not a tree.  The in-tree wording read
            # "inside the executing source root .../site-packages" on
            # every pip install, which names a checkout that does not
            # exist.  The directory that holds the binary is the one
            # named: the installed recast-woof-rda's, at the version woof
            # pins.
            from woof.bridges import packaged_bridge_dir

            package_root = packaged_bridge_dir()
            if bridge_path.is_relative_to(package_root):
                return BridgeMatch(
                    str(bridge_path), "in-package", True, engine_commit,
                    None,
                    f"the renderer is inside the recast-woof-rda package this "
                    f"woof installed, {package_root}")
        else:
            source_root = Path(prov.source_root)
            if bridge_path == source_root or bridge_path.is_relative_to(
                    source_root):
                return BridgeMatch(
                    str(bridge_path), "in-tree", True, engine_commit, None,
                    f"the renderer is inside the executing source root "
                    f"{source_root}")
    except (OSError, ValueError):
        pass

    declared = _declared_bridge(env_var)
    if declared is not None and declared == bridge_path:
        return BridgeMatch(
            str(bridge_path), "declared", True, engine_commit, None,
            f"{env_var} names this file explicitly")

    if prov.install_kind == "wheel" or not engine_commit:
        return BridgeMatch(
            str(bridge_path), "unanswerable", True, engine_commit, None,
            "the engine is not a git checkout, so there is no tree "
            "revision to match the renderer against")

    revisions: tuple[str, ...] = ()
    try:
        from woof.bridge_assets import embedded_source_revisions

        revisions = embedded_source_revisions(bridge_path.read_bytes())
    except Exception as error:                          # noqa: BLE001
        return BridgeMatch(
            str(bridge_path), "foreign", False, engine_commit, None,
            f"the renderer's source-revision stamp could not be read "
            f"({type(error).__name__}: {error})")
    stamp = revisions[0] if len(revisions) == 1 else None
    if stamp == engine_commit:
        return BridgeMatch(
            str(bridge_path), "stamp-matches", True, engine_commit, stamp,
            "the renderer's embedded GPUWM_BRIDGE_SOURCE_REV is this "
            "checkout's HEAD")
    if not revisions:
        detail = "it carries no GPUWM_BRIDGE_SOURCE_REV stamp at all"
    elif len(revisions) > 1:
        detail = (f"it carries {len(revisions)} distinct source-revision "
                  f"stamps ({', '.join(revisions)})")
    else:
        detail = f"it was built from {revisions[0]}"
    return BridgeMatch(
        str(bridge_path), "foreign", False, engine_commit,
        revisions[0] if revisions else None, detail)


#: The line a stamped bridge prints after its ``--abi`` contract line
#: (``rw_ensbatch`` does since 356c94560): the source revision it was
#: built from, the same ``GPUWM_BRIDGE_SOURCE_REV`` stamp its bytes carry.
ABI_SOURCE_REV_PREFIX = "GPUWM_BRIDGE_SOURCE_REV="


def split_abi_answer(stdout: str | None) -> tuple[str, str | None]:
    """``(contract, revision)`` of one ``--abi`` answer.

    The contract is what a probe compares exactly; the revision is not
    part of it.  Comparing the whole answer as one string refused this
    checkout's own ``rw_ensbatch`` as "a build from another checkout"
    once the binary printed its stamp, so ``woof enprod --engine rust``
    refused to draw.  Only a LAST line carrying the prefix, and only
    one such line, is split off; any other extra line stays in the
    contract text and fails the exact comparison as before.
    """

    lines = [line.strip() for line in (stdout or "").strip().splitlines()]
    stamped = [line.startswith(ABI_SOURCE_REV_PREFIX) for line in lines]
    if len(lines) >= 2 and stamped[-1] and not any(stamped[:-1]):
        return ("\n".join(lines[:-1]).strip(),
                lines[-1][len(ABI_SOURCE_REV_PREFIX):])
    return (stdout or "").strip(), None


def abi_revision_refusal(bridge, revision: str, *, env_var: str,
                         prov: Provenance | None = None) -> str | None:
    """Why a bridge whose ``--abi`` printed ``revision`` is not this tree's.

    ``None`` when it is.  Decided by :func:`bridge_tree_match`, the one
    stamp check the renderer gate and ``woof doctor`` already use, so a
    lane probe cannot judge provenance differently from them: a binary
    inside this source root or this wheel, one named through ``env_var``,
    or one stamped with this checkout's HEAD passes; a binary found
    elsewhere and built from another revision is refused, naming both
    revisions.  The breakage it prevents is the one the exact ``--abi``
    comparison was there for: a build from another checkout drawing
    this tree's ensemble panels with its own catalog.
    """

    match = bridge_tree_match(bridge, env_var=env_var, prov=prov)
    if match.matched or match.verdict == "absent":
        return None
    head = match.engine_commit or "an unknown commit"
    return (f"its --abi names source revision {revision or 'nothing'} "
            f"while this checkout is at {head} ({match.basis}) -- it is a "
            f"build from another checkout")


def renderer_bridge_refusal(bridge, *, env_var: str | None = None,
                            prov: Provenance | None = None,
                            match: BridgeMatch | None = None) -> str | None:
    """Why this renderer may not be used by this tree, or None.

    Only a ``foreign`` verdict refuses -- a binary nobody chose, from a
    tree that is not the one running.  Everything else, including every
    shape a plain wheel install can produce, returns ``None``.
    """

    if env_var is None:
        from woof.rustwx import RENDERER_ENV

        env_var = RENDERER_ENV
    prov = resolve() if prov is None else prov
    match = bridge_tree_match(bridge, env_var=env_var,
                              prov=prov) if match is None else match
    if match.matched or match.verdict == "absent":
        return None

    from woof.bridges import RUSTWX_CRATE_RELATIVE, cargo_build_one_liner

    build = cargo_build_one_liner(RUSTWX_CRATE_RELATIVE)
    engine = match.engine_commit or "an unknown commit"
    action = (
        f"the rust render engine at {match.bridge} does not belong to the "
        f"tree invoking it: {match.basis}, while this engine is running "
        f"from {prov.source_root} at {engine[:12]}.  Nothing chose that "
        f"binary -- it was the last candidate that happened to exist.  "
        f"Build the matching engine in this tree: {build}   ... or, if "
        f"that binary IS the one you mean to use, say so: set "
        f"{env_var}={match.bridge}")
    why = (
        "The renderer is resolved by taking the first candidate path "
        "that is a file, and the last candidate is the shared staging "
        "directory every woof on this machine writes into.  A checkout "
        "with no local build therefore silently borrows whichever "
        "engine some other tree staged there, and the two do not render "
        "the same catalog: a stale engine drew 153 products where the "
        "matching one drew 168, with nothing in the output saying which "
        "engine had run.  This gate is deliberately narrow -- it asks "
        "nothing of an installed wheel (which has no tree to match and "
        "no way to build one), nothing of a renderer inside the "
        "executing tree, and nothing of a renderer the caller named "
        "through the environment.  It refuses exactly the case where "
        "nobody chose.")
    return layered(f"REFUSING: renderer bridge is from another tree -- "
                   f"{action}", why)


def require_matched_renderer(bridge, *, env_var: str | None = None,
                             prov: Provenance | None = None) -> BridgeMatch:
    """Raise the bridge refusal when it applies; return the verdict.

    Returned rather than discarded so the caller can put the verdict in
    its receipt: "this render used the in-tree engine" is a fact worth
    recording even on the passing path, and it is the fact that was
    missing when a foreign engine's output had to be explained after
    the fact.
    """

    if env_var is None:
        from woof.rustwx import RENDERER_ENV

        env_var = RENDERER_ENV
    prov = resolve() if prov is None else prov
    match = bridge_tree_match(bridge, env_var=env_var, prov=prov)
    refusal = renderer_bridge_refusal(bridge, env_var=env_var, prov=prov,
                                      match=match)
    if refusal is not None and str(match.bridge) not in _FOREIGN_NOTED:
        # Refusal audit, 3 Dec 2026: the gate fired on the commit stamp, not on
        # the catalog the breakage was about, and refused every render from a
        # checkout with no local build.  The engine that runs is now named once
        # and returned for the receipt; a product it does not draw is reported
        # as skipped by the render itself.
        _FOREIGN_NOTED.add(str(match.bridge))
        import sys
        first = refusal.splitlines()[0].replace("REFUSING: ", "", 1)
        print(f"woof: warning: {first}", file=sys.stderr, flush=True)
    return match


_FOREIGN_NOTED: set = set()


# ---------------------------------------------------------------------------
# Announcement
# ---------------------------------------------------------------------------

#: One announcement per process.  A front door that dispatches into
#: another front door (``woof go`` runs the prepared runners in-process)
#: must not print the same line twice.
_ANNOUNCED = False


def banner_enabled() -> bool:
    """Is the startup banner wanted?  Anything but ``0`` means yes."""

    return os.environ.get(BANNER_ENV, "1").strip() != "0"


def reset_announcement() -> None:
    """Forget that this process has announced (tests, and only tests).

    Clears both once-per-process latches -- the banner's and the
    borrowed-version warning's -- because a test that resets one and
    not the other inherits the previous test's silence.
    """

    global _ANNOUNCED, _BORROWED_WARNED
    _ANNOUNCED = False
    _BORROWED_WARNED = False


def announce(command: str, *, stream=None,
             prov: Provenance | None = None) -> Provenance:
    """Print the one-line provenance form once, then enforce refusal (a).

    stderr, not stdout: several of these front doors write JSON or an
    event stream to stdout and a banner in it would be a parse error for
    the program reading it.  The one line always names the command, so a
    log holding several runs can be read back.

    Returns the resolved provenance so a caller that is about to write a
    receipt does not resolve it a second time.
    """

    global _ANNOUNCED
    prov = resolve() if prov is None else prov
    if not _ANNOUNCED and banner_enabled():
        _ANNOUNCED = True
        target = sys.stderr if stream is None else stream
        try:
            print(f"{command}: {prov.banner()}", file=target, flush=True)
        except Exception:                               # noqa: BLE001
            # A banner must never be the reason a run dies -- a closed
            # or replaced stderr is somebody's legitimate setup.
            pass
    require_consistent_version(command.split()[-1], prov)
    return prov


def announce_for_main(command: str, *, explain: bool = False,
                      stream=None) -> str | None:
    """:func:`announce` for an entry point with no refusal boundary.

    ``woof.cli.main`` catches ``ValueError`` and prints it as one
    sentence at exit 2; the standalone console scripts
    (``rw-wps``/``woof-wrf-init``, the two prepared runners,
    ``woof-wrf-runtime-check``, ``woof-mapped-inspect``) have no such
    boundary and would turn a refusal into a traceback.  So this one
    RETURNS the message, already rendered at the requested layer, and
    the caller prints it with its own prefix and returns 2.

    ``None`` means "announced, nothing to refuse", which is every
    healthy install.
    """

    from woof.explain import render as render_layer

    try:
        announce(command, stream=stream)
    except ValueError as refusal:
        return render_layer(str(refusal), explain=explain, command=command)
    return None


__all__ = [
    "ABI_SOURCE_REV_PREFIX",
    "BANNER_ENV", "BRIDGE_VERDICTS", "BridgeMatch", "DIAGNOSTIC_COMMANDS",
    "RECEIPT_SCHEMA", "abi_revision_refusal", "announce",
    "announce_for_main", "banner_enabled",
    "borrowed_version_origin", "bridge_tree_match",
    "executing_version", "receipt_block", "renderer_bridge_refusal",
    "require_consistent_version", "require_matched_renderer",
    "require_version_identity",
    "reset_announcement", "split_abi_answer", "version_identity_refusal",
    "warn_borrowed_version",
]
