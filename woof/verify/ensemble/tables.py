"""CSV tables and charts from scores.json (charts are score plots, not maps; maps come from the Rust renderer)."""
from __future__ import annotations

import csv
from pathlib import Path

# Categorical slots in fixed order (validated default palette, light surface); members drawn in neutral grey.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MEMBER_GREY = "#b4b4b4"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
RANK_LEADS = (6, 12, 24, 36, 48)


def _num(v):
    return "" if v is None else v


def write(doc: dict, out: Path):
    groups = doc["groups"]
    with open(out / "points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "kind", "members", "var", "units", "lead", "n", "bias", "rmse", "mae", "spread", "spread_obs",
                    "spread_error_ratio", "spread_error_ratio_corrected", "crps", "crps_fair", "rank_outer_over_flat"])
        for g, gd in groups.items():
            for var, vd in gd["points"].items():
                for row in [dict(vd["all"], lead="all")] + vd["leads"]:
                    w.writerow([g, gd["kind"], len(gd["members"]), var, vd["units"], row["lead"], row["n"],
                                *(_num(row.get(k)) for k in ("bias", "rmse", "mae", "spread", "spread_obs",
                                                             "spread_error_ratio", "spread_error_ratio_corrected",
                                                             "crps", "crps_fair", "rank_outer_over_flat"))])
    with open(out / "rank.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "var", "lead", "n", "bins"])
        for g, gd in groups.items():
            if gd["kind"] != "ensemble":
                continue
            for var, vd in gd["points"].items():
                for row in [dict(vd["all"], lead="all")] + vd["leads"]:
                    if row.get("rank"):
                        w.writerow([g, var, row["lead"], row["n"], " ".join(str(x) for x in row["rank"])])
    with open(out / "events.csv", "w", newline="") as f, open(out / "reliability.csv", "w", newline="") as fr:
        w, wr = csv.writer(f), csv.writer(fr)
        w.writerow(["group", "kind", "event", "where", "radius_cells", "lead", "n", "base_rate", "brier",
                    "brier_climatology", "bss", "roc_area"])
        wr.writerow(["group", "event", "where", "radius_cells", "forecast_probability", "observed_frequency", "count"])
        for g, gd in groups.items():
            items = [(name, "stations", "-", ed) for name, ed in gd.get("point_events", {}).items()]
            items += [(name, "lattice", r, rd) for name, ed in gd.get("events", {}).items() for r, rd in ed["nmep"].items()]
            for name, where, r, ed in items:
                for row in [dict(ed["all"], lead="all")] + ed["leads"]:
                    w.writerow([g, gd["kind"], name, where, r, row["lead"], row["n"],
                                *(_num(row.get(k)) for k in ("base_rate", "brier", "brier_climatology", "bss", "roc_area"))])
                for p, o, c in ed["all"].get("reliability", []):
                    wr.writerow([g, name, where, r, p, o, c])
    with open(out / "fss.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "event", "window_cells", "lead", "efss", "member_fss_mean", "dispersion_fss", "obs_frac", "fc_frac"])
        for g, gd in groups.items():
            for name, ed in gd.get("events", {}).items():
                cover = {c["lead"]: c for c in ed.get("coverage", [])}
                for s, sd in ed["fss"].items():
                    for row in sd["leads"]:
                        c = cover.get(row["lead"], {})
                        w.writerow([g, name, s, row["lead"], _num(row["efss"]), _num(row["member_fss_mean"]),
                                    _num(row["dispersion_fss"]), _num(c.get("obs_frac")), _num(c.get("fc_frac"))])
    try:
        charts(doc, out / "charts")
    except ImportError:
        pass


def _colours(groups):
    out, k = {}, 0
    for g, gd in groups.items():
        if g.startswith("member "):
            out[g] = MEMBER_GREY
        else:
            out[g] = SERIES[k % len(SERIES)] if k < len(SERIES) else "#7a7a7a"
            k += 1
    return out


def _style(ax, title, ylabel):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT2)
    ax.set_xlabel("lead (h)", fontsize=9, color=TEXT2)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=8)


def charts(doc, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    groups = doc["groups"]
    colour = _colours(groups)
    title0 = f"{doc['name']}  init {doc['init']}Z"
    made = []
    variables = sorted({v for gd in groups.values() for v in gd["points"]})
    for var in variables:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
        units = next(gd["points"][var]["units"] for gd in groups.values() if var in gd["points"])
        panels = (("rmse", "RMSE of the mean (deterministic: RMSE)"), ("bias", "bias of the mean"),
                  ("spread_obs", "spread with obs error (dashed) and RMSE (solid)"), ("crps", "CRPS"))
        for ax, (key, title) in zip(axes.ravel(), panels):
            for g, gd in groups.items():
                vd = gd["points"].get(var)
                if not vd or not vd["leads"]:
                    continue
                x = [r["lead"] for r in vd["leads"]]
                member = g.startswith("member ")
                lw = 1.0 if member else 2.0
                if key == "spread_obs":
                    if gd["kind"] != "ensemble":
                        continue
                    ax.plot(x, [r.get("rmse") for r in vd["leads"]], color=colour[g], lw=lw, label=g)
                    ax.plot(x, [r.get("spread_obs") for r in vd["leads"]], color=colour[g], lw=lw, ls="--")
                else:
                    ax.plot(x, [r.get(key) for r in vd["leads"]], color=colour[g], lw=lw,
                            label=None if member else g, marker="o" if len(x) < 20 else None, ms=3)
            if key == "bias":
                ax.axhline(0, color="#9c9c9c", lw=0.8)
            _style(ax, title, units)
        seen = {}
        for ax in axes.ravel():
            for h, lab in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(lab, h)
        if not seen:   # no group scored this variable at any lead
            plt.close(fig)
            continue
        handles, labels = list(seen.values()), list(seen)
        if any(g.startswith("member ") for g in groups):
            from matplotlib.lines import Line2D
            handles.append(Line2D([], [], color=MEMBER_GREY, lw=1.0))
            labels.append("single members")
        fig.legend(handles, labels, loc="outside lower center", ncol=min(5, len(labels)), frameon=False, fontsize=8)
        n = max((r["n"] for gd in groups.values() if var in gd["points"] for r in gd["points"][var]["leads"]), default=0)
        fig.suptitle(f"{title0}  {var} against observations (up to {n} per lead)", fontsize=11, color=TEXT, x=0.01, ha="left")
        p = out / f"points-{var}.png"
        fig.savefig(p, dpi=90)
        plt.close(fig)
        made.append(p)
    # rank histograms
    ens = [(g, gd) for g, gd in groups.items() if gd["kind"] == "ensemble"]
    for var in variables:
        rows = [(g, gd["points"][var]) for g, gd in ens if var in gd["points"]]
        if not rows:
            continue
        leads = [l for l in RANK_LEADS if any(r["lead"] == l for _, vd in rows for r in vd["leads"])]
        if not leads:
            leads = sorted({r["lead"] for _, vd in rows for r in vd["leads"]})[-3:]
        cols = leads + ["all"]
        fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.4 * len(cols), 1.9 * len(rows) + 0.6),
                                 squeeze=False, constrained_layout=True)
        for a, (g, vd) in enumerate(rows):
            for b, l in enumerate(cols):
                ax = axes[a, b]
                r = vd["all"] if l == "all" else next((x for x in vd["leads"] if x["lead"] == l), None)
                if r and r.get("rank") and r["n"]:
                    bins = r["rank"]
                    tot = sum(bins)
                    ax.bar(range(len(bins)), [x / tot for x in bins], color=colour[g], width=0.85)
                    ax.axhline(1 / len(bins), color="#666666", lw=0.8, ls=":")
                    when = "all leads" if l == "all" else f"f{l:02d}"
                    ax.set_title(f"{g}\n{when}, n={r['n']}", fontsize=7, color=TEXT, loc="left")
                else:
                    ax.set_title(f"{g}  {l}: no sample", fontsize=7, color=TEXT2, loc="left")
                ax.set_xticks([])
                ax.tick_params(labelsize=7, colors=TEXT2)
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
        fig.suptitle(f"{title0}  rank histograms, {var} (dotted: flat)", fontsize=10, color=TEXT, x=0.01, ha="left")
        p = out / f"rank-{var}.png"
        fig.savefig(p, dpi=90)
        plt.close(fig)
        made.append(p)
    # probability events: reliability, ROC, Brier skill by lead
    names = []
    for gd in groups.values():
        names += [(n, "stations", "-") for n in gd.get("point_events", {})]
        names += [(n, "lattice", r) for n, ed in gd.get("events", {}).items() for r in ed["nmep"]]
    for name, where, r in dict.fromkeys(names):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
        for g, gd in groups.items():
            ed = gd.get("point_events", {}).get(name) if where == "stations" else \
                gd.get("events", {}).get(name, {}).get("nmep", {}).get(r)
            if not ed or not ed["all"].get("n"):
                continue
            member = g.startswith("member ")
            lw = 1.0 if member else 2.0
            rel = ed["all"].get("reliability", [])
            if rel:
                axes[0].plot([x[0] for x in rel], [x[1] for x in rel], color=colour[g], lw=lw, marker="o", ms=4,
                             label=None if member else g)
            roc = ed["all"].get("roc", [])
            if roc:
                axes[1].plot([x[0] for x in roc], [x[1] for x in roc], color=colour[g], lw=lw,
                             label=None if member else f"{g} ({ed['all'].get('roc_area') or 0:.2f})")
            axes[2].plot([x["lead"] for x in ed["leads"]], [x.get("bss") for x in ed["leads"]], color=colour[g], lw=lw,
                         label=None if member else g)
        axes[0].plot([0, 1], [0, 1], color="#9c9c9c", lw=0.8)
        axes[1].plot([0, 1], [0, 1], color="#9c9c9c", lw=0.8)
        axes[2].axhline(0, color="#9c9c9c", lw=0.8)
        _style(axes[0], "reliability (all leads)", "observed frequency")
        axes[0].set_xlabel("forecast probability", fontsize=9, color=TEXT2)
        _style(axes[1], "ROC (all leads; area in legend)", "hit rate")
        axes[1].set_xlabel("false alarm rate", fontsize=9, color=TEXT2)
        _style(axes[2], "Brier skill against the sample's own frequency", "BSS")
        for ax in axes:
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7, frameon=False)
        where_words = "at stations" if where == "stations" else f"on the lattice, neighbourhood {r} cells"
        fig.suptitle(f"{title0}  {name} {where_words}", fontsize=11, color=TEXT, x=0.01, ha="left")
        p = out / f"event-{name}-{where}{'' if r == '-' else '-r' + str(r)}.png"
        fig.savefig(p, dpi=90)
        plt.close(fig)
        made.append(p)
    # FSS
    evnames = sorted({n for gd in groups.values() for n in gd.get("events", {})})
    for name in evnames:
        fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
        drew = False
        for g, gd in groups.items():
            ed = gd.get("events", {}).get(name)
            if not ed:
                continue
            for s, sd in ed["fss"].items():
                x = [r["lead"] for r in sd["leads"]]
                member = g.startswith("member ")
                ax.plot(x, [r["efss"] for r in sd["leads"]], color=colour[g], lw=1.0 if member else 2.0,
                        label=None if member else f"{g} (window {s} cells)")
                if gd["kind"] == "ensemble":
                    ax.plot(x, [r["dispersion_fss"] for r in sd["leads"]], color=colour[g], lw=1.2, ls="--")
                drew = True
        if not drew:
            plt.close(fig)
            continue
        _style(ax, f"{title0}  {name}\nFSS of the ensemble probability (solid); members against each other (dashed)", "FSS")
        ax.legend(fontsize=7, frameon=False)
        p = out / f"fss-{name}.png"
        fig.savefig(p, dpi=90)
        plt.close(fig)
        made.append(p)
    return made
