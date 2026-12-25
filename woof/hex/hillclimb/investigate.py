# SPDX-License-Identifier: Apache-2.0
"""``woof hex hillclimb investigate`` and ``woof hex ask``: supervised research on a forecast.

EXPERIMENTAL, off by default: nothing here runs unless one of its words is typed, and no forecast changes because it
exists (it composes the forecast, derivative and hill-climb doors and adds no numerics of its own).

A person or an agent asks a question about a forecast ("why did the 60 km run deepen this low 8 hPa too much by day
3?", "would an IFS start have caught this?").  The playbook (data) picks the experiment that answers that kind of
question; the plan shows its steps, the exact commands, a quote from measured rates and the result that would
confirm or reject the idea; a supervisor approves it, edits it or picks a cheaper alternative; it runs under a hard
budget; the evidence report gives the result against the stated test, a confidence and its caveats, maps from the
Rust renderer, a numbers table and the receipts.  Autonomous callers run plans inside a budget they are given and
chain at most one follow-up per question unless allowed more.  When an investigation finds a fixable model error it
writes a recipe proposal that ``hillclimb run/score`` tests on the bench's dev set: one case is never a verdict.

Words:  ``hillclimb investigate plan | approve | run | report | propose | templates | schema | session``, and the
front door ``woof hex ask "question"`` (plan, quote, run, report in one command, in a session that later questions
reuse).  Python: :class:`Session` and :func:`ask`.  Agent tools: :data:`TOOLS` (collected by ``hillclimb tools``).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import investigate_plan as P
from . import investigate_rain as RAIN
from . import pool

SESSION_SCHEMA = "gpuwm-hex.investigate-session/v1"
PROPOSAL_SCHEMA = "gpuwm-hex.investigate-proposal/v1"
#: The environment word that names a card runner (a command prefix the card steps run under, e.g. a home pool's
#: queue); empty on a machine whose card is the caller's own.
CARD_RUNNER_ENV = "WOOF_HEX_INVESTIGATE_CARD_RUNNER"
SESSION_ENV = "WOOF_HEX_ASK_SESSION"


def _utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _slug(text: str, n: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:n].strip("-") or "question"


# ---------------------------------------------------------------------------------------------------- the session

class Session:
    """A folder that holds a case and everything made for it: runs, analyses, questions, measured rates.

    A follow-up question reuses a run the session holds when the run covers it (same start, mesh and cycle; at
    least the hours; a checkpoint and state file at the hour it needs), so "now warm the sea surface 2 K" or "try an
    ICON start" runs only what is new.  The mesh, static and kernel caches are the engine's own (under ~/.cache)."""

    def __init__(self, root: Path | str):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.file = self.root / "session.json"
        if self.file.is_file():
            self.doc = json.loads(self.file.read_text(encoding="utf-8"))
        else:
            self.doc = {"schema": SESSION_SCHEMA, "created_utc": _utc().strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "case": None, "questions": [], "adopted": {}}
            self.save()

    def save(self) -> None:
        """Write the session, merged with what another question wrote meanwhile (two questions may run at once in
        one session: each keeps its own copy of the document, and the last to save would drop the other's)."""
        import fcntl
        with open(self.root / ".session.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.file.is_file():
                disk = json.loads(self.file.read_text(encoding="utf-8"))
                self.doc["questions"] = sorted(set(disk.get("questions", [])) | set(self.doc.get("questions", [])))
                for key in ("runs", "adopted"):
                    self.doc[key] = {**disk.get(key, {}), **self.doc.get(key, {})}
                if self.doc.get("case") is None:
                    self.doc["case"] = disk.get("case")
                if "last" not in self.doc and "last" in disk:
                    self.doc["last"] = disk["last"]
            tmp = self.file.with_name("session.json.part")
            tmp.write_text(json.dumps(self.doc, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.file)

    def for_dry_run(self) -> "Session":
        """This session for a run that only prints its commands: a copy that writes nothing.  THE BREAKAGE THIS
        PREVENTS: a dry run recorded 0 s for an adjoint that never ran, and the session's next plan quoted that step
        at 0 s; it also listed runs that were never made (19 Dec 2026)."""
        dry = copy.copy(self)
        dry.doc = copy.deepcopy(self.doc)
        dry.save = lambda: None
        dry.record_rate = lambda row: None
        return dry

    def case(self) -> dict | None:
        return self.doc.get("case")

    def set_case(self, case: Mapping[str, Any]) -> None:
        self.doc["case"] = {k: case[k] for k in ("mesh", "cycle", "source", "suite") if k in case}
        self.doc["case"]["hours"] = case.get("lead_h") or case.get("hours")
        self.save()

    def _key(self, step: Mapping[str, Any]) -> str:
        member = f"-m{step['member']}" if step.get("member") else ""
        cycle = "" if (self.case() or {}).get("cycle") == step["cycle"] else "-" + step["cycle"].replace("-", "").replace("T", "")
        # a run made with a checkpoint and a state file at hour R is its own folder: the plain run other questions
        # reuse is never overwritten by it
        restart = f"-r{float(step['checkpoint_at']):g}" if step.get("checkpoint_at") is not None else ""
        return f"{step['source']}{member}-{str(step['row']).removeprefix('global-')}{cycle}{restart}"

    def run_dir(self, step: Mapping[str, Any]) -> Path:
        adopted = self.doc.get("adopted", {}).get(self._key(step))
        return Path(adopted) if adopted else self.root / "runs" / self._key(step)

    def truth_dir(self, step: Mapping[str, Any]) -> Path:
        if step["source"] == RAIN.SOURCE:              # on the radar's own pixels: one for every mesh
            return self.root / "truths" / f"{step['source']}-{step['hours']:g}h-{step['cycle'].replace('-', '').replace('T', '')}"
        return self.root / "truths" / f"{step['source']}-{str(step['row']).removeprefix('global-')}-{step['cycle'].replace('-', '').replace('T', '')}"

    def find_run(self, step: Mapping[str, Any]) -> Path | None:
        """A run (or analysis) this session holds that covers the step, else None."""
        from . import investigate_measure as M
        if step["kind"] == "truth":
            d = self.truth_dir(step)
            if step["source"] == RAIN.SOURCE:          # and it holds every hour over this question's own place
                return d if RAIN.holds(d / "rain.npz", step["region"]) else None
            return d if (d / "init" / "init.nc").is_file() else None
        d = self.run_dir(step)
        plan = d / "global-plan.json"
        if not plan.is_file() or not M.history_frames(d):
            return None
        value = json.loads(plan.read_text(encoding="utf-8"))
        words = [str(w) for w in value.get("commands", {}).get("forecast", [])]
        hours = float(value.get("hours") or 0)
        every = float(value.get("history_every_minutes") or 0)
        if hours < float(step["hours"]) - 1e-9 or value.get("cycle") != step["cycle"]:
            return None
        if every and (float(step.get("history_every_minutes", every)) % every) > 1e-9:
            return None
        valid = datetime.strptime(step["cycle"], "%Y-%m-%dT%H") + timedelta(hours=float(step["hours"]))
        if valid not in M.history_frames(d):
            return None
        if step.get("checkpoint_at") is not None:
            wanted = f"{float(step['checkpoint_at']):g}"
            have = [w.split("=", 1)[1] for w in words if w.startswith("--checkpoint-hours")]
            if "--checkpoint-hours" in words:
                have.append(words[words.index("--checkpoint-hours") + 1])
            if not any(wanted in h.split(",") for h in have):
                return None
        if step.get("background") and not any(w.startswith(("--jedi-background", "--background-hours")) for w in words):
            return None
        if step.get("checkpoint_at") is not None or step.get("background"):
            # the files themselves, not only the words: a run copied from a bucket keeps its history, not always
            # its checkpoints (then the base is run again, and the plan quotes it)
            from .investigate_steps import StepError, find_restart_files
            at = datetime.strptime(step["cycle"], "%Y-%m-%dT%H") + timedelta(hours=float(step.get("checkpoint_at") or 0))
            try:
                find_restart_files(d, at)
            except StepError:
                return None
        return d

    def adopt(self, run_dir: Path | str) -> str:
        """Take an existing ``woof hex global`` run folder into the session (its plan names source, row, cycle)."""
        run_dir = Path(run_dir).resolve()
        value = json.loads((run_dir / "global-plan.json").read_text(encoding="utf-8"))
        row = value["row"]["id"] if isinstance(value.get("row"), dict) else str(value["row"])
        source = value.get("source")
        if isinstance(source, dict):
            source = source.get("source") or source.get("row") or source.get("id")
        member = value.get("member") if isinstance(value.get("member"), (str, int)) else None
        step = {"source": str(source or "gfs"), "row": row, "cycle": value["cycle"], "member": member}
        if self.case() is None:
            self.set_case({"mesh": row, "cycle": value["cycle"], "source": step["source"], "suite": "gfs_v17",
                           "hours": value.get("hours")})
        key = self._key(step)
        self.doc.setdefault("adopted", {})[key] = str(run_dir)
        self.save()
        return key

    def record_run(self, step: Mapping[str, Any], work: Path) -> None:
        self.doc.setdefault("runs", {})[self._key(step)] = str(work)
        self.save()

    def record_rate(self, row: Mapping[str, Any]) -> None:
        derived = dict(row)
        if row.get("stage") in ("forecast", "forecast_state", "restart_member") and row.get("hours"):
            from .investigate_plan import rate
            table = rate(row["stage"], mesh=row.get("mesh"), card=row.get("card_class"))
            start = float(table.get("startup_s", 60.0))
            derived["startup_s"] = start
            derived["s_per_hour"] = round(max(0.5, (float(row["seconds"]) - start) / float(row["hours"])), 2)
        if row.get("stage") in ("sensitivity", "param_grad") and row.get("steps"):
            from .investigate_plan import rate
            steps, check_s, runs = float(row["steps"]), float(row.get("check_s") or 0.0), int(row.get("check_forwards") or 0)
            derived["startup_s"] = 0.0
            derived["s_per_step"] = round((float(row["seconds"]) - check_s) / steps, 1)
            if runs:   # the check apart, so the next quote counts the runs its own check takes
                table = rate(row["stage"], mesh=row.get("mesh"), card=row.get("card_class"))
                derived["check_s_per_step"] = round(check_s / (runs * steps), 2)
                derived.update({k: table[k] for k in ("check_runs", "full_check_runs") if k in table})
        derived["measured"] = f"this session, {_utc():%Y-%m-%d %H:%MZ}"
        with open(self.root / "rates-measured.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(derived) + "\n")

    def measured_rates(self) -> list[dict]:
        p = self.root / "rates-measured.jsonl"
        if not p.is_file():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    def new_question_dir(self, text: str) -> Path:
        (self.root / "q").mkdir(parents=True, exist_ok=True)
        taken = [int(m.group(1)) for m in (re.match(r"q(\d+)-", d.name) for d in (self.root / "q").iterdir()) if m]
        n = max(taken + [len(self.doc.get("questions", []))]) + 1
        d = self.root / "q" / f"q{n:03d}-{_slug(text)}"
        d.mkdir(parents=True, exist_ok=False)
        self.doc.setdefault("questions", []).append(d.name)
        self.save()
        return d

    def summary(self) -> dict:
        return {"session": str(self.root), "case": self.case(), "questions": self.doc.get("questions", []),
                "runs": {**self.doc.get("runs", {}), **self.doc.get("adopted", {})}}


def default_budget_min(plan: Mapping[str, Any]) -> float:
    """The budget ask gives a plan when none is named: twice the quote, or the quote and 20 minutes, whichever is
    longer (a fresh machine's first forecast fetches and compiles its kernels).  The budget is wall time: on a shared
    card queue the wait counts, so name a budget that covers it (--budget-min)."""
    total = float(plan["quote"]["total_s"])
    return max(2.0 * total, total + 1200.0) / 60.0


def default_cycle(kind: str, lead_h: float, now: datetime | None = None, *, truth_h: float = 6.0) -> str:
    """The newest GFS cycle that has posted (6 h back), and for a question about an error, whose lead is past too, so
    its truth exists (``truth_h``: how long after its hour that truth is out)."""
    now = now or _utc()
    posted = now - timedelta(hours=6)
    cycle = posted.replace(hour=posted.hour - posted.hour % 6, minute=0, second=0, microsecond=0)
    if kind in ("cause", "start", "uncertainty", "physics"):
        while cycle + timedelta(hours=lead_h) > now - timedelta(hours=truth_h):
            cycle -= timedelta(hours=6)
    return cycle.strftime("%Y-%m-%dT%H")


# ---------------------------------------------------------------------------------------------------- plan and run

def plan_question(session: Session, text: str, fields: Mapping[str, Any] | None = None, *,
                  card: Mapping[str, Any] | None = None, overrides: Mapping[str, Any] | None = None) -> tuple[dict, Path]:
    """Parse, plan and write ``plan.json`` in a new question folder; the plan's status is "proposed"."""
    fields = dict(fields or {})
    last = session.doc.get("last") or {}
    if last and not any(k in fields for k in ("at", "box", "region")) and \
            not P.parse_region(text or "")[0] and P.refers_back(text or ""):
        # "would an IFS start have caught this?": the feature, measure and lead of the session's last question
        fields.setdefault("at", f"{last['feature']['lat']},{last['feature']['lon']}")
        fields.setdefault("measure", last["measure"])
        if P.parse_lead(text or "", None)[0] is None:
            fields.setdefault("lead_h", last["lead_h"])
    q = P.parse_question(text, fields, case=session.case())
    P.refuse_a_question_it_would_misread(q)
    P.refuse_a_question_not_run(q)
    if last and fields.get("at") == f"{last['feature']['lat']},{last['feature']['lon']}":
        q["parsed"].append({"field": "region", "value": fields["at"],
                            "from": f"the session's last question ({last['question']}): its {last['measure']} at "
                                    f"hour {last['lead_h']:g}"})
    if not q.get("cycle"):
        q["cycle"] = default_cycle(q["kind"], float(q.get("lead_h") or 72.0))
        q["assumed"].append(f"no cycle given: {q['cycle']}Z, the newest whose lead has passed (so its truth exists)"
                            if q["kind"] in ("cause", "start", "uncertainty", "physics")
                            else f"no cycle given: {q['cycle']}Z, the newest posted")
    plan = P.make_plan(q, session=session, card=card, overrides=overrides)
    if session.case() is None:
        session.set_case(plan["case"])
    qdir = session.new_question_dir(text or q["template"])
    plan["id"] = qdir.name
    plan["folder"] = str(qdir)
    (qdir / "question.json").write_text(json.dumps(q, indent=2) + "\n", encoding="utf-8")
    write_plan(qdir, plan)
    return plan, qdir


def write_plan(qdir: Path, plan: Mapping[str, Any]) -> Path:
    path = Path(qdir) / "plan.json"
    tmp = path.with_name("plan.json.part")
    tmp.write_text(json.dumps(plan, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load_plan(where: Path | str) -> tuple[dict, Path]:
    where = Path(where)
    path = where / "plan.json" if where.is_dir() else where
    return json.loads(path.read_text(encoding="utf-8")), path.parent


def approve(where: Path | str, *, by: str, choose: str | None = None, sets: Mapping[str, Any] | None = None,
            budget_min: float | None = None, session: Session | None = None) -> dict:
    """The supervisor's step: approve the plan as shown, or with a cheaper alternative or edited values (the plan is
    made again from the question with them, and its quote and test follow).  Records who, when and what."""
    plan, qdir = load_plan(where)
    P.refuse_a_question_not_run(plan["question"])          # a plan an earlier release made
    if plan.get("status") == "needs-input":
        raise P.PlanError(f"the plan needs {', '.join(plan.get('needs', []))} before it can be approved "
                          "(plan the question again with them)")
    overrides: dict[str, Any] = {}
    if choose:
        alt = next((a for a in plan.get("alternatives", []) if a["id"] == choose), None)
        if alt is None:
            raise P.PlanError(f"no alternative {choose!r} (the plan offers {', '.join(a['id'] for a in plan.get('alternatives', [])) or 'none'})")
        overrides.update(alt["set"])
    overrides.update(sets or {})
    if overrides:
        session = session or Session(Path(qdir).parent.parent)
        new = P.make_plan(plan["question"], session=session, card=plan.get("card"),
                          overrides={**plan.get("values", {}), **overrides})
        new["id"], new["folder"] = plan.get("id"), plan.get("folder")
        new["revised_from"] = {"quote": plan["quote"]["words"], "choose": choose, "set": sets}
        plan = new
    plan["status"] = "approved"
    plan["approval"] = {"by": by, "utc": _utc().strftime("%Y-%m-%dT%H:%M:%SZ"), "choose": choose, "set": sets or {},
                        "budget_s": None if budget_min is None else float(budget_min) * 60.0}
    write_plan(qdir, plan)
    return plan


def run_plan(where: Path | str, *, session: Session | None = None, budget_min: float | None = None,
             card_runner: str | None = None, follow_ups: int = 1, autonomous: bool = False,
             hex_command: Sequence[str] | None = None, dry: bool = False, resume: bool = False,
             redo: Sequence[str] = (), until: str | None = None, echo=print) -> dict:
    """Run an approved plan under its hard budget; write the evidence report.  ``autonomous``: the caller's budget is
    its approval (an agent running on its own); then at most ``follow_ups`` follow-up questions are chained."""
    from . import investigate_report as R
    from . import investigate_steps as S
    plan, qdir = load_plan(where)
    session = session or Session(Path(qdir).parent.parent)
    if dry:
        session = session.for_dry_run()
    kinds = {step["kind"] for step in plan["steps"]}
    if set(redo or ()) - kinds:
        raise P.PlanError(f"{qdir.name}: --redo {', '.join(sorted(set(redo) - kinds))}: this plan has no such step; its "
                          f"kinds are {', '.join(sorted(kinds))}")
    if resume and plan.get("approval") and (plan.get("status") in ("failed", "stopped-budget", "paused") or
                                            (plan.get("status") == "done" and redo)):
        # a resumed run continues under the approval it had.  THE BREAKAGE THIS PREVENTS (19 Dec 2026): a finished
        # question's maps could not be drawn again; `--resume --redo maps` was refused as "done, not approved"
        plan["status"] = "approved"
    if plan.get("status") == "done" and not autonomous:
        raise P.PlanError(f"{qdir.name}: this question is finished; its report is {qdir / 'report.md'}. "
                          "--resume --redo KIND runs its steps of that kind again")
    if plan.get("status") != "approved":
        if not autonomous:
            raise P.PlanError(f"{qdir.name}: the plan is {plan.get('status')}, not approved: a supervisor approves it "
                              "first (hillclimb investigate approve), or an autonomous caller runs it with a budget")
        if budget_min is None:
            raise P.PlanError("an autonomous run needs a budget (--budget-min)")
        plan["status"] = "approved"
        plan["approval"] = {"by": "autonomous caller, inside its budget", "utc": _utc().strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "budget_s": float(budget_min) * 60.0}
        if not dry:
            write_plan(qdir, plan)
    budget_s = float(budget_min) * 60.0 if budget_min is not None else (plan.get("approval") or {}).get("budget_s")
    if budget_s is not None and plan["quote"]["total_s"] > budget_s:
        cheaper = ", ".join(f"{a['id']} ({a['about']})" for a in plan.get("alternatives", [])) or "none"
        raise P.PlanError(f"the plan is quoted {plan['quote']['words']}, over the budget of {budget_s / 60:.0f} min; "
                          f"cheaper alternatives: {cheaper}")
    # the one card queue setting of every hillclimb job (hillclimb/pool.py); the older name of its own is read first
    card_runner = card_runner if card_runner is not None else pool.configured(CARD_RUNNER_ENV) or None
    if not dry and any(s.get("card") and not s.get("cached") for s in plan["steps"]):
        # THE BREAKAGE THIS PREVENTS: a plan laid out on another machine ran its forecasts here, and the derivative
        # door then refused its window for card or host memory.
        here = P.card_in_hand()
        windows = [s.get("gradient") or {} for s in plan["steps"] if s["kind"] in ("sensitivity", "param_grad")]
        P.refuse_a_forecast_too_large(plan["steps"], here)
        for what, key, has in (("card memory", "price_mib", (here.get("total_mib") or 0) - 700),
                               ("host memory", "host_mib", here.get("host_total_mib") or 0)):
            need = max([int(g.get(key) or 0) for g in windows] or [0])
            if has > 0 and need > has:
                raise P.PlanError(f"the plan's gradient needs {need:,} MiB of {what} and this machine has {has:,} MiB for "
                                  "it: plan the question again here (a coarser gradient mesh is taken)")
    for step in plan["steps"]:
        if step.get("cached") and step["kind"] in ("base", "gradient_run", "truth") and not session.find_run(step):
            step["cached"] = False
            step["cache_miss"] = "the run this plan reused is not in this session here; it is run"
    ctx = S.Context(session, qdir, plan, budget_s=budget_s, card_runner=card_runner, hex_command=hex_command,
                    dry=dry, echo=echo)
    ctx.results["runs"], ctx.results["truths"], ctx.results["_steps"] = {}, {}, []
    done: set[str] = set()
    saved = qdir / "work" / "results.json"
    if resume and saved.is_file():
        # a run that failed or met its budget continues: the steps it finished are not run again
        ctx.results.update(json.loads(saved.read_text(encoding="utf-8")))
        done = {s["id"] for s in ctx.results.get("_steps", []) if s.get("kind") not in set(redo or ())}
        ctx.results["_steps"] = [s for s in ctx.results.get("_steps", []) if s["id"] in done]
        # a step that runs again lists its new command in the report, not both
        ctx.commands.extend(c for c in ctx.results.get("_commands", []) if c.get("step") is None or c["step"] in done)
    case = plan["case"]
    if not any(s["kind"] == "gradient_run" for s in plan["steps"]):
        ctx.results["gradient_mesh"] = P.MESHES[case["mesh"]]["mesh"]
    t_all = time.monotonic()
    status = "done"
    ctx.log("plan", "start", quote=plan["quote"]["words"], budget_s=budget_s)
    for step in plan["steps"]:
        if until and step["kind"] == until:
            ctx.log(step["id"], "paused", why=f"--until {until}: the run stops before this step")
            status = "paused"
            break
        if step["id"] in done:
            ctx.log(step["id"], "skipped", why="finished in an earlier run of this plan (resume)")
            continue
        t0 = time.monotonic()
        left = ctx.remaining()
        need = step["quote"]["card_s"] + step["quote"]["cpu_s"]
        if left is not None and need > left and not step.get("cached"):
            ctx.log(step["id"], "stopped", why=f"quoted {need:.0f} s, {left:.0f} s of the budget left")
            status = "stopped-budget"
            break
        ctx.log(step["id"], "start", kind=step["kind"], about=step.get("about"))
        echo(f"[{step['id']}] {step['kind']}: {step.get('about', '')}")
        try:
            result = _dispatch(ctx, step, S, R)
        except S.BudgetStop as stop:
            ctx.log(step["id"], "stopped", why=str(stop))
            status = "stopped-budget"
            break
        except (S.StepError, P.PlanError, R.M.MeasureError, RuntimeError, OSError, KeyError, ValueError) as error:
            if step.get("optional"):
                ctx.log(step["id"], "skipped", why=str(error))
                echo(f"[{step['id']}] skipped (optional): {error}")
                continue
            if dry:   # a later step reads what an earlier one writes, and a dry run writes nothing
                echo(f"[{step['id']}] its command is known once the steps before it have run")
                continue
            ctx.log(step["id"], "failed", why=str(error))
            echo(f"[{step['id']}] FAILED: {error}")
            ctx.results["_failure"] = {"step": step["id"], "why": str(error)}
            status = "failed"
            break
        if not dry:
            save_results(ctx)
        seconds = round(time.monotonic() - t0, 1)
        ctx.results["_steps"].append({"id": step["id"], "kind": step["kind"], "seconds": seconds,
                                      "quoted_s": need, "cached": bool(step.get("cached"))})
        ctx.log(step["id"], "end", seconds=seconds)
    ctx.results["_spent"] = round(time.monotonic() - t_all + float(ctx.results.get("_spent_before") or 0.0), 1)
    ctx.results["_spent_before"] = ctx.results["_spent"]
    ctx.results["_status"] = status
    if dry:
        # THE BREAKAGE THIS PREVENTS: --dry-run on an approved plan wrote "failed" into it (the step that places the
        # edits found no gradient), and the run itself was then refused as not approved (19 Dec 2026)
        return {"status": "dry", "commands": ctx.commands, "events": ctx.said}
    save_results(ctx)
    report = R.build_report(ctx)
    follow = next_question(plan, report)
    report["follow_up"] = follow
    if follow and autonomous and follow_ups > 0 and status == "done":
        left = None if budget_s is None else budget_s - ctx.results["_spent"]
        try:
            fplan, fdir = plan_question(session, follow["question"], follow["fields"], card=plan.get("card"))
            if left is None or fplan["quote"]["total_s"] <= left:
                echo(f"follow-up: {follow['question']}")
                sub = run_plan(fdir, session=session, budget_min=None if left is None else left / 60.0,
                               card_runner=card_runner, follow_ups=follow_ups - 1, autonomous=True,
                               hex_command=hex_command, echo=echo)
                follow["ran"] = {"folder": str(fdir), "outcome": sub.get("result", {}).get("outcome")}
            else:
                follow["not_run"] = f"quoted {fplan['quote']['words']}; {left / 60:.0f} min of the budget left"
        except P.PlanError as error:
            follow["not_run"] = str(error)
    (qdir / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    if ctx.results.get("feature"):
        session.doc["last"] = {"question": plan["id"] if plan.get("id") else qdir.name, "feature": ctx.results["feature"],
                               "measure": plan["question"]["measure"]["kind"], "lead_h": plan["case"]["lead_h"]}
        session.save()
    ctx.log("plan", "end", status=status, spent_s=ctx.results["_spent"])
    plan["status"] = status
    write_plan(qdir, plan)
    return report


def _dispatch(ctx, step: dict, S, R) -> dict:
    kind = step["kind"]
    if kind in ("midrun_start", "sensitivity", "param_grad", "aim_edits", "zoom_run", "measure", "maps") and \
            ctx.results.get("case_run") and not ctx.results.get("feature"):
        R.locate(ctx, step)
    if kind == "locate":
        return R.locate(ctx, step)
    if kind == "measure":
        if ctx.results.get("edit_set"):
            _edit_set_runs(ctx)
        return R.measure_all(ctx, step)
    if kind == "maps":
        if ctx.card_runner and not ctx.dry:
            # the maps' nearest-cell remap runs on the card (hexcore's GPU remap): under a card runner it takes a
            # small lease of its own, so it never puts memory on a card another job holds
            save_results(ctx)
            import sys as _sys
            from .investigate_steps import HOST_MIB, MAPS_CARD_MIB
            ctx.run({**step, "host_mib": HOST_MIB[("maps", None)]},
                    [_sys.executable, "-m", "woof.hex.hillclimb.investigate_report", "maps", str(ctx.qdir), step["id"]],
                    card_mib=MAPS_CARD_MIB, est_s=300, name="hcinv-maps")
            ctx.results["maps"] = json.loads((ctx.qdir / "maps.json").read_text(encoding="utf-8"))
            return {"maps": str(ctx.qdir / "maps.json"), "count": len(ctx.results["maps"])}
        return R.draw_maps(ctx, step)
    result = S.STEPS[kind](ctx, step)
    case = ctx.plan["case"]
    if kind == "base":
        label = step["source"] + (f":{step['member']}" if step.get("member") else "")
        ctx.results["runs"][label] = result["run"]
        if step["source"] == case["source"] and not step.get("member") and step["row"] == case["mesh"]:
            ctx.results["case_run"] = result
    elif kind == "gradient_run":
        ctx.results["gradient_run"] = result
        ctx.results["gradient_mesh"] = P.MESHES[step["row"]]["mesh"]
    elif kind == "truth":
        ctx.results["truths"][step["source"]] = result["init"]
    ctx.results[kind] = result
    if kind == "truth" or (kind == "base" and ctx.results.get("case_run") is result):
        _locate_when_ready(ctx, R)
    return result


def save_results(ctx) -> None:
    """What the steps so far returned (paths and numbers), so a step run in another process can read them, and the
    commands run so far, so a resumed run's report lists every command of the plan."""
    ctx.results["_commands"] = list(ctx.commands)
    path = ctx.qdir / "work" / "results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ctx.results, indent=1, default=str) + "\n", encoding="utf-8")


def _locate_when_ready(ctx, R) -> None:
    """Place the feature as soon as the case run and every planned truth are in (the adjoint's box needs it)."""
    planned = {s["source"] for s in ctx.plan["steps"] if s["kind"] == "truth"}
    if ctx.results.get("case_run") and planned <= set(ctx.results["truths"]) and not ctx.results.get("feature"):
        R.locate(ctx, {})


def _edit_set_runs(ctx) -> None:
    out = Path(ctx.results["edit_set"]["out"])
    for d in sorted((out / "members").glob("*")):
        ctx.results["runs"][d.name] = str(d)


def next_question(plan: Mapping[str, Any], report: Mapping[str, Any]) -> dict | None:
    """The playbook's follow-up for this result, as a question an autonomous caller may run (one at most, unless
    allowed more)."""
    rule = plan.get("follow_up")
    if not rule:
        return None
    outcome = (report.get("result") or {}).get("outcome")
    when = rule["when"]
    feature = report.get("feature") or {}
    # THE BREAKAGE THIS PREVENTS (20 Dec 2026): a rain or wind question's follow-up carried no measure, so it asked about the low with the
    # largest error; and a follow-up this release does not plan is not asked
    measure = plan["question"]["measure"]["kind"]
    if not P.is_offered(rule["kind"], measure):
        return None
    fields = {"kind": rule["kind"], "lead_h": plan["case"]["lead_h"], "cycle": plan["case"]["cycle"],
              "source": plan["case"]["source"], "measure": measure}
    if feature:
        fields["at"] = f"{feature['lat']},{feature['lon']}"
    text = None
    if when == "always_beyond_window" and outcome in ("confirmed", "rejected"):
        text = (f"The adjoint covered only the last {plan['values']['window_h']:g} h: would another start have caught "
                f"the error at hour {plan['case']['lead_h']:g}?")
    elif when == "start_not_to_blame" and outcome == "rejected" and not (report.get("result") or {}).get("start_explains"):
        text = "No start caught it and the starts agree: was it the physics?"
    elif when == "candidate" and outcome == "confirmed":
        text = "Is this a bias across the frozen cases?"
    elif when == "bias_shown" and outcome == "confirmed":
        text = "Which physics term would cut this bias?"
    return {"question": text, "fields": fields, "kind": rule["kind"]} if text else None


# ---------------------------------------------------------------------------------------------------- the bridge

def propose(where: Path | str, out: Path | str | None = None) -> dict:
    """A recipe proposal from an investigation that found a fixable model error, for ``hillclimb run/score`` on the
    bench's dev set.  Refused, with the reason, when the investigation found nothing a recipe can change."""
    qdir = Path(where)
    report = json.loads((qdir / "report.json").read_text(encoding="utf-8"))
    outcome = (report.get("result") or {}).get("outcome")
    if report.get("template") != "physics" or outcome != "confirmed":
        raise P.PlanError(f"{qdir.name}: no recipe to propose: a recipe changes the model, and this investigation "
                          f"({report.get('template')}, {outcome}) found "
                          + ("what the state or the start does to the measure, not a model term to change" if report.get("template")
                             in ("cause", "starts", "spread") else "no physics change that cut the error"))
    trial = report["result"].get("trial") or {}
    recipe = {"schema": "gpuwm-hex-hillclimb-recipe/1", "bench": "hex-gfs_v17-60km",
              "options": {f"mult.{trial['term']}": trial["value"]},
              "note": f"from investigate {qdir.name}: {report['question']}"[:300]}
    try:
        from . import recipe as Rcp
        recipe = Rcp.load(recipe).canonical()
    except ImportError:
        pass
    doc = {"schema": PROPOSAL_SCHEMA, "recipe": recipe, "evidence": str(qdir / "report.json"),
           "one_case": True, "next": ["woof hex hillclimb run RECIPE --split dev",
                                      "woof hex hillclimb score RUN --split dev"],
           "words": "One case is never a verdict: the bench's dev set decides whether this recipe helps."}
    path = Path(out) if out else qdir / "recipe-proposal.json"
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return {"proposal": str(path), **doc}


# ---------------------------------------------------------------------------------------------------- Python API

def ask(question: str, *, session: Path | str | None = None, fields: Mapping[str, Any] | None = None,
        run: bool = True, budget_min: float | None = None, card_class: str | None = None,
        card_runner: str | None = None, follow_ups: int = 0, echo=print) -> dict:
    """One call: plan the question in a session (made if new), then run it inside the budget and return the report;
    ``run=False`` returns the plan only (the supervised path)."""
    s = Session(session or os.environ.get(SESSION_ENV) or Path.cwd() / "hex-session")
    card = P.card_for_class(card_class) if card_class else None
    plan, qdir = plan_question(s, question, fields, card=card)
    if not run or plan["status"] != "proposed":
        return {"plan": plan, "folder": str(qdir)}
    budget = budget_min if budget_min is not None else default_budget_min(plan)
    report = run_plan(qdir, session=s, budget_min=budget, card_runner=card_runner, follow_ups=follow_ups,
                      autonomous=True, echo=echo)
    return {"report": report, "folder": str(qdir)}


# ---------------------------------------------------------------------------------------------------- printing

def plan_text(plan: Mapping[str, Any]) -> str:
    q = plan["question"]
    L = [f"Question: {q['text']}", f"Kind: {plan['kind']} -> {plan['title']}", f"Why: {plan['why']}",
         f"Case: {plan['case']['mesh']} gfs_v17, {plan['case']['source']} start {plan['case']['cycle']}Z, lead "
         f"{plan['case']['lead_h']:g} h (valid {plan['case']['valid']}Z); card class {plan['card'].get('class')}"]
    if q.get("assumed"):
        L.append("Assumed: " + "; ".join(q["assumed"]))
    if plan.get("outside"):
        L.append(f"Outside the templates: {plan['outside']['why']}; offered instead: {plan['template']}")
    L.append("Steps:")
    for s in plan["steps"]:
        tag = " (reused)" if s.get("cached") else ""
        L.append(f"  {s['id']} {s['kind']}{tag}: {s.get('about', '')} [card {s['quote']['card_s']} s, cpu {s['quote']['cpu_s']} s]")
    L.append(f"Quote: {plan['quote']['words']}")
    if plan["quote"].get("split"):
        L.append(f"  of that: {plan['quote']['split']}")
    L.append(f"Test (stated before it runs): {plan['test']['confirm']}")
    L.append(f"  rejected if: {plan['test']['reject']}")
    if plan.get("alternatives"):
        L.append("Alternatives: " + "; ".join(f"{a['id']}: {a['about']}" for a in plan["alternatives"]))
    L.append(f"No future data: {'ok' if plan['no_future_data']['ok'] else 'BREACH'} ({plan['no_future_data']['rule']})")
    if plan.get("status") == "needs-input":
        L.append(f"Needs: {', '.join(plan.get('needs', []))}")
    return "\n".join(L)


def report_text(report: Mapping[str, Any]) -> str:
    r = report.get("result") or {}
    return (f"{(r.get('outcome') or '').upper()} (confidence {report.get('confidence')}): "
            f"{r['headline'] + ' ' if r.get('headline') else ''}{r.get('words') or r.get('why') or ''}")


# ---------------------------------------------------------------------------------------------------- the door

def _fields(args: argparse.Namespace) -> dict:
    out = {}
    for name in ("cycle", "source", "at", "box", "kind", "template", "measure"):
        v = getattr(args, name, None)
        if v:
            out[name] = v
    if getattr(args, "lead_h", None) is not None:
        out["lead_h"] = args.lead_h
    if getattr(args, "other_sources", None):
        out["other_sources"] = [s for s in args.other_sources.split(",") if s]
    if getattr(args, "radius_km", None):
        out["radius_km"] = args.radius_km
    if getattr(args, "products", False):
        out["products"] = True
    if getattr(args, "full_check", False):
        out["full_check"] = True
    return out


def _can_be_asked() -> str:
    return f"Can be asked: {P.offer_words()}. Any other question is refused by name while planning (hillclimb investigate templates lists them)."


def _question_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--session", default=None, help=f"session folder (default ${SESSION_ENV} or ./hex-session); "
                                                   "later questions in it reuse its runs")
    p.add_argument("--cycle", help="YYYY-MM-DDTHH: the case's start (default: the session's, else the newest whose "
                                   "lead has passed)")
    p.add_argument("--source", help="the case's start (an init-source row; default gfs)")
    p.add_argument("--other-sources", help="other starts to compare, comma separated (ifs, aifs, icon, gefs:N)")
    p.add_argument("--at", help="LAT,LON of the feature (for 'this low')")
    p.add_argument("--radius-km", type=float, help="with --at: how far from it to look")
    p.add_argument("--box", help="S,N,W,E region")
    p.add_argument("--lead-h", type=float, help="the lead the question is about, hours")
    offered = P.playbook()["offered"]
    p.add_argument("--kind", help=f"the playbook kind, instead of reading it from the words ({', '.join(offered['kinds'])})")
    p.add_argument("--template", help="the template, instead of reading it from the words")
    p.add_argument("--measure", help="what the question is about, instead of reading it from the words ("
                   + ", ".join(dict.fromkeys(m for measures in offered["kinds"].values() for m in measures)) + ")")
    p.add_argument("--card-class", help="plan for this card class (24gb, 32gb, 48gb, 80gb, 96gb) instead of the "
                                        "card in this machine")
    p.add_argument("--products", action="store_true", help="also draw the run's standard product set (thousands of "
                                                           "maps; about 23 min for a 72 h 60 km run)")
    p.add_argument("--full-check", action="store_true",
                   help="check the gradient field by field, on ten sizes for the temperature (about 36 runs of the "
                        "window); without it one direction over every field is checked, in 9 to 11 runs")
    p.add_argument("--json", action="store_true", help="print JSON")


def _run_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--budget-min", type=float, help="hard budget, minutes: a step that would pass it is not started, "
                                                     "and a running one is stopped")
    p.add_argument("--card-runner", default=None,
                   help=f"command prefix for card steps, with {{name}} {{vram}} {{host}} {{est}} (default ${pool.ENV}; unset, the "
                        "visible card)")
    p.add_argument("--follow-ups", type=int, default=1, help="follow-up questions an autonomous run may chain (default 1)")
    p.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")


def add_parsers(words: argparse._SubParsersAction) -> None:
    inv = words.add_parser("investigate", help="EXPERIMENTAL: supervised research on a forecast: a question, the "
                                               "experiment that answers it, a quote, a stated test, evidence",
                           description=_can_be_asked())
    sub = inv.add_subparsers(dest="investigate_word", required=True)
    p = sub.add_parser("plan", help="plan a question (nothing runs): steps, commands, quote, stated test", description=_can_be_asked())
    p.add_argument("question")
    _question_flags(p)
    p.set_defaults(handler=_cmd_plan)
    p = sub.add_parser("approve", help="approve a plan as shown, with a cheaper alternative, or with edited values")
    p.add_argument("plan", help="the question folder or its plan.json")
    p.add_argument("--by", required=True, help="who approves (a person, or the supervising agent's name)")
    p.add_argument("--choose", help="an alternative's id")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="edit a plan value (JSON value)")
    p.add_argument("--budget-min", type=float)
    p.add_argument("--json", action="store_true")
    p.set_defaults(handler=_cmd_approve)
    p = sub.add_parser("run", help="run an approved plan under its budget and write the evidence report")
    p.add_argument("plan")
    p.add_argument("--autonomous", action="store_true", help="the budget is the approval (an agent on its own)")
    p.add_argument("--resume", action="store_true", help="continue a run that failed or met its budget: the steps it "
                                                         "finished are not run again")
    p.add_argument("--redo", action="append", default=[], metavar="KIND",
                   help="with --resume: run the steps of this kind again (e.g. maps)")
    p.add_argument("--until", metavar="KIND", help="stop before the first step of this kind (status paused; "
                                                    "--resume continues)")
    _run_flags(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(handler=_cmd_run)
    p = sub.add_parser("report", help="print a question's evidence report")
    p.add_argument("plan")
    p.add_argument("--json", action="store_true")
    p.set_defaults(handler=_cmd_report)
    p = sub.add_parser("propose", help="write a recipe proposal for the bench from an investigation's finding")
    p.add_argument("plan")
    p.add_argument("--out")
    p.set_defaults(handler=_cmd_propose)
    p = sub.add_parser("templates", help="the playbook: kinds of question and the experiment each gets")
    p.add_argument("--json", action="store_true")
    p.set_defaults(handler=_cmd_templates)
    p = sub.add_parser("schema", help="the JSON Schema of a question, plan, report or the tool manifest")
    p.add_argument("which", choices=("question", "plan", "report", "tools"))
    p.set_defaults(handler=_cmd_schema)
    p = sub.add_parser("session", help="a session's case, questions and cached runs; --adopt takes in a global run folder")
    p.add_argument("--session", default=None)
    p.add_argument("--adopt", action="append", default=[], metavar="RUN_DIR")
    p.set_defaults(handler=_cmd_session)


def add_ask_parser(commands: argparse._SubParsersAction) -> None:
    p = commands.add_parser("ask", help="EXPERIMENTAL: ask a research question about a forecast; plans the experiment, "
                                        "quotes it, runs it and reports (woof hex hillclimb investigate in one command)",
                            description=_can_be_asked())
    p.add_argument("question")
    _question_flags(p)
    _run_flags(p)
    p.add_argument("--plan-only", action="store_true", help="stop after the plan (the supervised path: approve, then run)")
    p.set_defaults(handler=_cmd_ask)


def _session(args) -> Session:
    return Session(args.session or os.environ.get(SESSION_ENV) or Path.cwd() / "hex-session")


def _card(args):
    return P.card_for_class(args.card_class) if getattr(args, "card_class", None) else None


def _print(value, as_json: bool, text: str) -> None:
    print(json.dumps(value, indent=2, default=str) if as_json else text)


def _cmd_plan(args) -> int:
    try:
        plan, qdir = plan_question(_session(args), args.question, _fields(args), card=_card(args))
    except P.PlanError as error:
        print(f"woof hex: {error}", file=sys.stderr)
        return 2
    _print(plan, args.json, plan_text(plan) + f"\nPlan: {qdir / 'plan.json'}\nNext: woof hex hillclimb investigate "
                                             f"approve {qdir} --by NAME, then run {qdir}")
    return 0


def _cmd_approve(args) -> int:
    sets = {}
    for item in args.set:
        key, _, value = item.partition("=")
        try:
            sets[key] = json.loads(value)
        except json.JSONDecodeError:
            sets[key] = value
    try:
        plan = approve(args.plan, by=args.by, choose=args.choose, sets=sets, budget_min=args.budget_min)
    except P.PlanError as error:
        print(f"woof hex: {error}", file=sys.stderr)
        return 2
    _print(plan, args.json, plan_text(plan) + f"\nApproved by {args.by}.")
    return 0


def _cmd_run(args) -> int:
    try:
        report = run_plan(args.plan, budget_min=args.budget_min, card_runner=args.card_runner,
                          follow_ups=args.follow_ups, autonomous=args.autonomous, dry=args.dry_run,
                          resume=args.resume, redo=args.redo, until=args.until)
    except P.PlanError as error:
        print(f"woof hex: {error}", file=sys.stderr)
        return 2
    if args.dry_run:
        return 0
    _print(report, args.json, report_text(report) + f"\nReport: {Path(load_plan(args.plan)[1]) / 'report.md'}")
    return 0 if report.get("status") == "done" else 3


def _cmd_report(args) -> int:
    _, qdir = load_plan(args.plan)
    if args.json:
        print((qdir / "report.json").read_text(encoding="utf-8"))
    else:
        print((qdir / "report.md").read_text(encoding="utf-8"))
    return 0


def _cmd_propose(args) -> int:
    try:
        doc = propose(load_plan(args.plan)[1], args.out)
    except P.PlanError as error:
        print(f"woof hex: {error}", file=sys.stderr)
        return 2
    print(json.dumps(doc, indent=2))
    return 0


def _cmd_templates(args) -> int:
    book = P.playbook()
    if args.json:
        print(json.dumps(book, indent=2))
        return 0
    offered, at = book["offered"], {k["id"]: k["template"] for k in book["kinds"]}
    print(f"Can be asked: {P.offer_words()}.")
    for kind, measures in offered["kinds"].items():
        t = book["templates"][at[kind]]
        print(f"{kind:12s} -> {at[kind]:9s} {t['title']}")
        print(f"{'':26s}about: {', '.join(offered['words'][m] for m in measures)}")
        print(f"{'':26s}test: {t['test']['confirm']}")
    print("Refused while planning, by name:")
    for row in book["not_run"]["rows"]:
        why, instead = P.not_run_words(row)
        print(f"  {row['asks']}: {why}." + (f" {instead}." if instead else ""))
    return 0


def _cmd_schema(args) -> int:
    if args.which == "tools":
        print(json.dumps(tool_manifest(), indent=2))
    else:
        print(P._data(f"investigate-{args.which}.schema.v1.json") and json.dumps(P._data(f"investigate-{args.which}.schema.v1.json"), indent=2))
    return 0


def _cmd_session(args) -> int:
    s = _session(args)
    for run in args.adopt:
        print(f"adopted {run} as {s.adopt(run)}")
    print(json.dumps(s.summary(), indent=2))
    return 0


def _cmd_ask(args) -> int:
    s = _session(args)
    try:
        plan, qdir = plan_question(s, args.question, _fields(args), card=_card(args))
    except P.PlanError as error:
        print(f"woof hex: {error}", file=sys.stderr)
        return 2
    print(plan_text(plan))
    if args.plan_only or plan["status"] != "proposed":
        print(f"Plan: {qdir / 'plan.json'}")
        return 0 if plan["status"] == "proposed" else 2
    budget = args.budget_min if args.budget_min is not None else \
        default_budget_min(plan)
    print(f"Running inside a budget of {budget:.0f} min (--budget-min sets it).", flush=True)
    try:
        report = run_plan(qdir, session=s, budget_min=budget, card_runner=args.card_runner, follow_ups=args.follow_ups,
                          autonomous=True, dry=args.dry_run)
    except P.PlanError as error:
        print(f"woof hex: {error}", file=sys.stderr)
        return 2
    if args.dry_run:
        return 0
    _print(report, args.json, report_text(report) + f"\nReport: {qdir / 'report.md'}")
    return 0 if report.get("status") == "done" else 3


# ---------------------------------------------------------------------------------------------------- agent tools

def _tool_session(arguments: Mapping[str, Any]) -> Session:
    return Session(arguments.get("session") or os.environ.get(SESSION_ENV) or Path.cwd() / "hex-session")


def _tool_plan(arguments):
    s = _tool_session(arguments)
    card = P.card_for_class(arguments["card_class"]) if arguments.get("card_class") else None
    plan, qdir = plan_question(s, arguments["question"], arguments.get("fields"), card=card)
    return {"folder": str(qdir), "plan": plan, "text": plan_text(plan)}


def _tool_ask(arguments):
    out = _tool_plan(arguments)
    if arguments.get("run") and out["plan"]["status"] == "proposed":
        report = run_plan(out["folder"], budget_min=arguments.get("budget_min") or
                          max(out["plan"]["quote"]["total_s"] * 1.5 / 60.0, 10.0),
                          autonomous=True, follow_ups=int(arguments.get("follow_ups", 1)), echo=lambda *_: None)
        out["report"] = {"folder": out["folder"], "result": report.get("result"), "confidence": report.get("confidence"),
                         "caveats": report.get("caveats"), "maps": [m["images"][0] for m in report.get("maps", [])],
                         "report_md": str(Path(out["folder"]) / "report.md")}
    return out


def _tool_approve(arguments):
    plan = approve(arguments["folder"], by=arguments["by"], choose=arguments.get("choose"),
                   sets=arguments.get("set"), budget_min=arguments.get("budget_min"))
    return {"plan": plan, "text": plan_text(plan)}


def _tool_run(arguments):
    report = run_plan(arguments["folder"], budget_min=arguments.get("budget_min"),
                      autonomous=bool(arguments.get("autonomous")), follow_ups=int(arguments.get("follow_ups", 1)),
                      echo=lambda *_: None)
    return {"status": report.get("status"), "result": report.get("result"), "confidence": report.get("confidence"),
            "report_md": str(Path(arguments["folder"]) / "report.md")}


def _tool_report(arguments):
    _, qdir = load_plan(arguments["folder"])
    return json.loads((qdir / "report.json").read_text(encoding="utf-8"))


def _tool_propose(arguments):
    return propose(arguments["folder"], arguments.get("out"))


def _tool_session_info(arguments):
    return _tool_session(arguments).summary()


_Q = {"type": "object", "properties": {
    "question": {"type": "string", "description": "the question, in words"},
    "session": {"type": "string", "description": "session folder; later questions in it reuse its runs"},
    "fields": {"type": "object", "description": "structured fields that win over the words: cycle, source, "
               "other_sources, at (LAT,LON), box (S,N,W,E), lead_h, kind, template, measure"},
    "card_class": {"type": "string", "enum": ["24gb", "32gb", "48gb", "80gb", "96gb"]}}, "required": ["question"]}
_F = {"type": "object", "properties": {"folder": {"type": "string", "description": "the question folder"}},
      "required": ["folder"]}

#: The agent tools (MCP-style): collected by ``hillclimb tools`` from every door.WORDS module that defines TOOLS.
TOOLS: list[dict[str, Any]] = [
    {"name": "investigate_ask", "description": "Ask a research question about a forecast. Returns the plan (steps, "
     "quote, the stated test); with run=true and a budget, runs it and returns the evidence report's result. " + _can_be_asked(),
     "input_schema": {**_Q, "properties": {**_Q["properties"], "run": {"type": "boolean"},
                                           "budget_min": {"type": "number"}, "follow_ups": {"type": "integer"}}},
     "handler": _tool_ask},
    {"name": "investigate_plan", "description": "Plan a question without running anything: the experiment, the exact "
     "commands, the quote from measured rates, and what result would confirm or reject the idea.",
     "input_schema": _Q, "handler": _tool_plan},
    {"name": "investigate_approve", "description": "Approve a plan (supervised mode), optionally choosing a cheaper "
     "alternative or setting plan values; records who approved and the budget.",
     "input_schema": {"type": "object", "properties": {**_F["properties"], "by": {"type": "string"},
                      "choose": {"type": "string"}, "set": {"type": "object"}, "budget_min": {"type": "number"}},
                      "required": ["folder", "by"]}, "handler": _tool_approve},
    {"name": "investigate_run", "description": "Run an approved plan under a hard budget (autonomous=true: the budget "
     "is the approval), chaining at most follow_ups follow-up questions; writes the evidence report.",
     "input_schema": {"type": "object", "properties": {**_F["properties"], "budget_min": {"type": "number"},
                      "autonomous": {"type": "boolean"}, "follow_ups": {"type": "integer"}}, "required": ["folder"]},
     "handler": _tool_run},
    {"name": "investigate_report", "description": "The evidence report of a question: result against the stated "
     "test, confidence, caveats, maps, numbers, receipts.", "input_schema": _F, "handler": _tool_report},
    {"name": "investigate_propose", "description": "Write a recipe proposal for the hill-climb bench's dev set from an "
     "investigation that found a fixable model error (refused, with the reason, otherwise).",
     "input_schema": {"type": "object", "properties": {**_F["properties"], "out": {"type": "string"}},
                      "required": ["folder"]}, "handler": _tool_propose},
    {"name": "investigate_session", "description": "A session's case, questions and cached runs.",
     "input_schema": {"type": "object", "properties": {"session": {"type": "string"}}}, "handler": _tool_session_info},
]


def tool_manifest() -> list[dict]:
    return [{k: v for k, v in t.items() if k != "handler"} for t in TOOLS]
