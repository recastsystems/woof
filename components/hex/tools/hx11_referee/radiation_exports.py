"""HX11: the measured LW native matrices that test_mpas_rrtmg_lw_v842.py replays through Rust exports.

Three sets, each measured on two hosts with the same binaries (one process twice, and two processes), then compared
word for word and exported by the tree's own fixture_words.rs (Rust decodes; Python never reads a native word):
  short-exports/    MPAS_LW_SHORT_EXPORTS: the 288-input short_mcica matrix (manifest.json "mcica": every continued
                    repeat1 call, 278) and the one-model-layer wrapper (manifest.json "wrapper", 300 columns)
  vinterp-edges/    MPAS_LW_VINTERP_EDGE_EXPORTS: the 72-case public vinterp_ozn boundary matrix (summary.json)
  one-level-ozone/  MPAS_LW_ONE_LEVEL_OZONE_EXPORTS: the 300-column wrapper with one ozone level (summary.json)

usage:
  radiation_exports.py measure BUILD OUT    BUILD is build_radiation.sh's output (lw-build, lw-wrapper-build);
                                            run once on each host; OUT paths are recorded relative to OUT
  radiation_exports.py census BUILD HOST1 HOST2 EXPORTS
                                            HOST1's runs are the reference; writes the three sets under EXPORTS,
                                            the layout build_radiation.sh's HX11_LW_PUBLISHED reads
"""
import hashlib
import itertools
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

RANKED = 'exec "$1" "${@:2:$#-2}" "${@: -1}/rank${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-0}}"'


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def two(argv, dest):
    """argv run as two independent processes (no physics decomposition), each writing dest/rankN."""
    for rank in range(2):
        (dest / f"rank{rank}").mkdir(parents=True, exist_ok=True)
    return ["mpirun", "--oversubscribe", "--bind-to", "none", "-n", "2", "bash", "-c", RANKED, "hx11", *argv, str(dest)]


def run(argv, cwd, log, timeout):
    with open(log, "wb") as stream:
        try:
            return subprocess.run(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return 124


def measure(build, out):
    build, out = Path(build).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    lw, wrap = build / "lw-build", build / "lw-wrapper-build"
    rel = lambda p: str(Path(p).relative_to(out))
    table = lw / "RRTMG_LW_DATA"
    # short_mcica: the tree's own measurement script (288 inputs, repeat1, repeat2, two processes)
    tree_script = Path(os.environ["HEX_TREE"]) / "tests/oracles/rrtmg_lw_v842/measure_short_native.py"
    subprocess.run([sys.executable, str(tree_script), "--root", str(lw), "--out", str(out / "short")], check=True)
    labels = [("repeat1", 1), ("repeat2", 1), ("two-process", 2)]
    # the one-model-layer wrapper (columns.F90 with nm=1) and the one-level-ozone wrapper: 300 columns each
    for name, exe in (("wrapper", wrap / "columns"), ("ozone", lw / "one_level_ozone_columns")):
        rows = []
        for label, np in labels:
            dest = out / name / label
            dest.mkdir(parents=True)
            (dest / "RRTMG_LW_DATA").symlink_to(table)
            argv = [str(exe), str(dest)] if np == 1 else two([str(exe)], dest)
            rc = run(argv, dest, dest / "run.log", 300)
            paths = [dest] if np == 1 else [dest / f"rank{r}" for r in range(2)]
            rows.append({"label": label, "process_count": np, "actual_exit": rc,
                         "outputs": [{"path": rel(p / "native-columns.bin"), "sha256": sha(p / "native-columns.bin")}
                                     for p in paths if (p / "native-columns.bin").is_file()]})
        (out / name / "matrix.json").write_text(json.dumps({"host": socket.gethostname(), "executable": sha(exe),
                                                              "columns_per_run": 300, "runs": rows}, indent=1) + "\n")
    # vinterp_ozn public boundary matrix: 72 cases
    exe, cases = lw / "vinterp_edges", []
    for nz, nc, nl, scenario in itertools.product([1, 2, 7], [1, 3], [1, 8], range(6)):
        name = f"z{nz}-c{nc}-l{nl}-s{scenario}"
        runs = []
        for label, np in labels:
            dest = out / "vinterp" / name / label
            dest.mkdir(parents=True)
            argv = [str(exe), str(nc), str(nl), str(nz), str(scenario)]
            argv = argv + [str(dest)] if np == 1 else two(argv, dest)
            rc = run(argv, dest, dest / "run.log", 60)
            paths = [dest] if np == 1 else [dest / f"rank{r}" for r in range(2)]
            runs.append({"label": label, "process_count": np, "actual_exit": rc,
                         "outputs": [{"path": rel(p / "native-vinterp.bin"), "sha256": sha(p / "native-vinterp.bin")}
                                     for p in paths if (p / "native-vinterp.bin").is_file()]})
        cases.append({"name": name, "levels": nz, "columns": nc, "model_layers": nl, "scenario": scenario, "runs": runs})
    (out / "vinterp" / "matrix.json").write_text(json.dumps({"host": socket.gethostname(), "executable": sha(exe),
                                                             "case_count": len(cases), "cases": cases}, indent=1) + "\n")
    print(json.dumps({"host": socket.gethostname(), "out": str(out), "vinterp_cases": len(cases)}))


def census(build, host1, host2, exports):
    build, host1, host2, exports = (Path(x).resolve() for x in (build, host1, host2, exports))
    tool = build / "lw-build" / "fixture_words"
    exports.mkdir(parents=True, exist_ok=False)

    def compare(reference, actual, receipt):
        with open(receipt, "wb") as stream:
            subprocess.run([str(tool), str(reference), str(actual)], stdout=stream, check=True)
        c = json.loads(Path(receipt).read_text())
        return {"compared_words": c["compared_words"], "differing_words": c["differing_words"], "receipt": Path(receipt).name}

    def export(source, dest):
        subprocess.run([str(tool), "export", str(source), str(dest)], check=True)
        return {"source_sha256": sha(source), "directory": str(dest), "manifest_sha256": sha(dest / "manifest.json")}

    hosts = {"host1": host1, "host2": host2}
    tool_pin = {"fixture_words_sha256": sha(tool)}
    # ---- short: mcica (host1 repeat1 continued calls) + wrapper (host1 repeat2), with both hosts' word censuses
    out = exports / "short-exports"
    out.mkdir()
    matrix = json.loads((host1 / "short/matrix.json").read_text())
    mcica = []
    for row in matrix["runs"]:
        if row["variant"] != "repeat1" or not row["outputs"]:
            continue
        src = host1 / "short/repeat1" / f"nl{row['layers']}-nc{row['columns_per_process']}-case{row['scenario']:02}"
        dest = out / "mcica" / src.name
        mcica.append({"controls": {k: row[k] for k in ("layers", "columns_per_process", "scenario", "overlap", "rng_in", "decorrelation")},
                      "input": export(src / "rank0-input.bin", dest / "input"),
                      "output": export(src / "rank0-output.bin", dest / "output")})
    short_census = []
    for host, root in hosts.items():
        for row in json.loads((root / "short/matrix.json").read_text())["runs"]:
            if not row["outputs"]:
                continue
            ref_dir = host1 / "short/repeat1" / f"nl{row['layers']}-nc{row['columns_per_process']}-case{row['scenario']:02}"
            for out_pin in row["outputs"]:
                actual = root / "short" / Path(out_pin["path"]).relative_to(Path(out_pin["path"]).parents[2])  # paths as recorded on the measuring host
                c = compare(ref_dir / "rank0-output.bin", actual, out / "census-tmp.json")
                short_census.append({"host": host, "variant": row["variant"], "layers": row["layers"], "columns": row["columns_per_process"],
                                     "scenario": row["scenario"], **{k: c[k] for k in ("compared_words", "differing_words")}})
    (out / "census-tmp.json").unlink(missing_ok=True)
    wref = host1 / "wrapper/repeat2/native-columns.bin"
    wrapper = export(wref, out / "wrapper")
    variants = {}
    for host, root in hosts.items():
        for row in json.loads((root / "wrapper/matrix.json").read_text())["runs"]:
            assert row["actual_exit"] == 0 and len(row["outputs"]) == row["process_count"], (host, row)
            for rank, p in enumerate(row["outputs"]):
                key = f"{host}-{row['label']}-rank{rank}"
                variants[key] = compare(wref, root / p["path"], out / f"{key}-vs-host1-repeat2.json")
    (out / "manifest.json").write_text(json.dumps({"schema": "gpuwm-hex.hx11-lw-short-exports/v1", **tool_pin,
        "mcica": mcica, "wrapper": wrapper, "wrapper_variants": variants,
        "mcica_census": {"runs": len(short_census), "differing_runs": sum(c["differing_words"] != 0 for c in short_census)},
        "wrapper_bitwise_grade": False}, indent=1) + "\n")
    # ---- vinterp edges
    out = exports / "vinterp-edges"
    (out / "exports").mkdir(parents=True)
    m1, m2 = (json.loads((h / "vinterp/matrix.json").read_text()) for h in (host1, host2))
    peer = {c["name"]: c for c in m2["cases"]}
    assert m1["case_count"] == m2["case_count"] == 72
    rows = []
    for case in m1["cases"]:
        reference = host1 / case["runs"][0]["outputs"][0]["path"]
        censuses = []
        for host, root, row in (("host1", host1, case), ("host2", host2, peer[case["name"]])):
            for r in row["runs"]:
                assert r["actual_exit"] == 0 and len(r["outputs"]) == r["process_count"], (host, case["name"], r)
                for rank, p in enumerate(r["outputs"]):
                    receipt = out / f"{case['name']}-{host}-{r['label']}-rank{rank}.json"
                    censuses.append({"host": host, "label": r["label"], "rank": rank, **compare(reference, root / p["path"], receipt)})
        export(reference, out / "exports" / case["name"])
        rows.append({k: case[k] for k in ("name", "levels", "columns", "model_layers", "scenario")} |
                    {"all_selected_strict_words_stable": all(c["differing_words"] == 0 for c in censuses), "censuses": censuses})
    (out / "summary.json").write_text(json.dumps({"schema": "gpuwm-hex.hx11-lw-vinterp-edges/v1", **tool_pin, "case_count": 72,
        "native_hosts": [m1["host"], m2["host"]], "process_counts": [1, 2], "cases": rows,
        "all_selected_strict_words_stable": all(r["all_selected_strict_words_stable"] for r in rows)}, indent=1) + "\n")
    # ---- one-level ozone wrapper
    out = exports / "one-level-ozone"
    out.mkdir()
    m1, m2 = (json.loads((h / "ozone/matrix.json").read_text()) for h in (host1, host2))
    reference = host1 / m1["runs"][0]["outputs"][0]["path"]
    rows = []
    for host, root, m in (("host1", host1, m1), ("host2", host2, m2)):
        for r in m["runs"]:
            assert r["actual_exit"] == 0 and len(r["outputs"]) == r["process_count"], (host, r)
            for rank, p in enumerate(r["outputs"]):
                receipt = out / f"{host}-{r['label']}-rank{rank}.json"
                rows.append({"host": host, "label": r["label"], "rank": rank, **compare(reference, root / p["path"], receipt)})
    export(reference, out / "exports")
    (out / "summary.json").write_text(json.dumps({"schema": "gpuwm-hex.hx11-lw-one-level-ozone/v1", **tool_pin, "columns_per_run": 300,
        "native_hosts": [m1["host"], m2["host"]], "process_counts": [1, 2], "censuses": rows,
        "all_selected_words_stable": all(r["differing_words"] == 0 for r in rows)}, indent=1) + "\n")
    print(json.dumps({"mcica": len(mcica), "mcica_runs_differing": sum(c["differing_words"] != 0 for c in short_census),
                      "wrapper_variants_differing": sum(v["differing_words"] != 0 for v in variants.values()),
                      "vinterp_stable": sum(r["all_selected_strict_words_stable"] for r in json.loads((exports / "vinterp-edges/summary.json").read_text())["cases"]),
                      "ozone_stable": json.loads((exports / "one-level-ozone/summary.json").read_text())["all_selected_words_stable"]}))


if __name__ == "__main__":
    if sys.argv[1:2] == ["measure"] and len(sys.argv) == 4:
        measure(sys.argv[2], sys.argv[3])
    elif sys.argv[1:2] == ["census"] and len(sys.argv) == 6:
        census(*sys.argv[2:6])
    else:
        raise SystemExit(__doc__)
