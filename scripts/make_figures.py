"""One command for the paper's figures and tables: writes paper/data/*.csv (drawn by
pgfplots in paper/root.tex) and paper/data/*.tex (tables), from the analysis files.

    python scripts/make_figures.py            # from results/analysis and results/sim
    python scripts/make_figures.py --rebuild  # first rerun the analyses from the raw results
    python scripts/make_figures.py --images   # also export each figure as PDF and PNG

--rebuild runs compare_policies.py on jobs D, E (and G when its folder exists),
gate_calibration.py on the batch-1 traces, and simulate_cache.py on the b1/b4/b8 traces,
then builds the paper data. Then compile paper/root.tex (pdflatex, bibtex, pdflatex x2).

The paper draws its figures itself (TikZ/pgfplots code in paper/Figures/*.tex, data in
paper/data/). --images also builds each figure on its own (paper/Figures/standalone.tex) and
writes paper/Figures/<name>.pdf, at the size it has in the paper, and <name>.png (300 dpi),
for slides and reuse. Needs pdflatex and pdftoppm (both in MiKTeX and TeX Live), and the
paper compiled once before (paper/root.aux gives the equation numbers in the engine figure).

Main figure (Fig. "harm"): change in p95 step latency against no prefetch, with 95% paired
block-bootstrap CIs, for always prefetching, the gate, gate + transfer budget + cache budget,
and gate + demand-aware budget + cache budget, under competing traffic: batch 1 and 4 with
neighbor / same-GPU traffic, batch 8 with neighbor traffic (job G, all tasks).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "paper" / "data"
AN = REPO / "results" / "analysis"
SIM = REPO / "results" / "sim"
PAPER = REPO / "paper"
FIGURES = ("engine", "harm", "reliability")  # paper/Figures/<name>.tex

E_FOLDERS = [f"results/contention_11227352/{t}/{lv}" for t in ("b1_interleave", "b4_interleave")
             for lv in ("none", "neighbor", "same")] + ["results/contention_11227352/b1_blocked/none"]
D_FOLDERS = [f"results/timing_11153668/{t}" for t in ("b1_interleave", "b4_interleave", "b8_interleave")]


def run(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def rebuild() -> None:
    py = sys.executable
    run([py, "scripts/compare_policies.py", *E_FOLDERS, *D_FOLDERS, "--out", "results/analysis/harm_map_DE.csv"])
    g = sorted(REPO.glob("results/abstention_*/*/*"))
    g = [str(p.relative_to(REPO)) for p in g if p.is_dir() and p.name in ("none", "neighbor", "same", "burst")]
    if g:
        run([py, "scripts/compare_policies.py", *g, "--out", "results/analysis/harm_map_G.csv"])
    # WikiText/FineWeb alone (the paper's threshold numbers), then with job G's code trace (Fig.
    # "reliability"). The code trace of the task 2 rerun (11927833) is bit-identical to 11920895's,
    # so only the first is used, or code would count twice.
    trace_a = "results/trace_11147313/trace_b1_full.npz"
    run([py, "scripts/gate_calibration.py", trace_a, "--out", "results/analysis/gate_calibration.json"])
    code = sorted(REPO.glob("results/abstention_*/b1_code_shift/trace_code_b1_full.npz"))
    if code:
        run([py, "scripts/gate_calibration.py", trace_a, str(code[0].relative_to(REPO)),
             "--out", "results/analysis/gate_calibration_code.json"])
    for t in ("b1_interleave", "b4_interleave", "b8_interleave"):
        run([py, "scripts/simulate_cache.py", "grid", f"results/sweep_11147322/{t}/trace.npz", "--slots", "16,32",
             "--policy", "lru", "--prefetch-budget", "0,8", "--prefetch-min-score", "0,0.03,0.04", "--gate-max", "0,1",
             "--cache-guard", "0,1", "--out", f"results/sim/{t}_policies.csv"])
        run([py, "scripts/simulate_cache.py", "grid", f"results/sweep_11147322/{t}/trace.npz", "--slots", "8,16,32",
             "--policy", "lru", "--prefetch-budget", "0,8", "--prefetch-min-score", "0,0.03", "--cache-guard", "0,1",
             "--oracle", "--out", f"results/sim/{t}_cache_budget.csv"])


def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {path.relative_to(REPO)} ({len(rows)} rows)")


def num(x, nd=1):
    return "--" if x in (None, "", "nan") else f"{float(x):.{nd}f}"


HARM_CONDITIONS = (("1", "neighbor"), ("1", "same"), ("4", "neighbor"), ("4", "same"), ("8", "neighbor"))
HARM_POLICIES = {"always": "always", "gate(max)": "gate", "gate(max)+TB+CB": "tbcb", "gate(max)+TBd+CB": "tbdcb"}


def harm_figure() -> None:
    """paper/data/harm.csv: one row per condition (batch x traffic), columns per policy:
    the p95 change vs no prefetch and the CI half-widths below/above (pgfplots error bars).

    Job G only (harm_map_G.csv; harm_map_Gextra.csv holds tasks 4-6 when they were analysed
    separately), WikiText/FineWeb, 16 slots, traffic levels only: without traffic the p95 is
    set by host-side episodes of slow steps, not by the rule. One run
    per configuration; a missing run (b8 has no gate + TB + CB) is left empty."""
    rows, seen = [], set()
    for name in ("harm_map_G.csv", "harm_map_Gextra.csv"):
        if (AN / name).exists():
            for r in read_csv(AN / name):
                key = (r["folder"].replace("\\", "/"), r["policy"])
                if key not in seen:  # after --rebuild, harm_map_G.csv holds tasks 4-6 as well
                    seen.add(key)
                    rows.append(r)
    out = []
    for b, lv in HARM_CONDITIONS:
        sel = [r for r in rows if r["job"].startswith("abstention_") and r["batch_size"] == b
               and r["traffic"] == lv and r["slots"] == "16" and r["domains"] == "wikitext,fineweb"
               and r["order"] == "interleave"]
        row = {"x": len(out), "cond": f"b{b} {lv}"}
        for pol, col in HARM_POLICIES.items():
            hits = [r for r in sel if r["policy"] == pol]
            if len(hits) > 1:
                raise SystemExit(f"harm figure: {len(hits)} runs of {pol} at b{b} {lv}: "
                                 + ", ".join(r["folder"] for r in hits))
            if not hits:
                row.update({col: "nan", f"{col}_m": "nan", f"{col}_p": "nan"})
                continue
            r = hits[0]
            d, lo, hi = float(r["dp95_vs_none"]), float(r["dp95_vs_none_lo"]), float(r["dp95_vs_none_hi"])
            row.update({col: round(d, 2), f"{col}_m": round(d - lo, 2), f"{col}_p": round(hi - d, 2)})
        out.append(row)
    write_csv(OUT / "harm.csv", out)
    print("  main figure from job G")


def reliability_figure() -> None:
    """paper/data/reliability.csv: share of candidates used per score bin, one column per domain
    (with Python code when job G's code calibration exists)."""
    path = AN / "gate_calibration_code.json"
    if not path.exists():
        path = AN / "gate_calibration.json"
    res = json.loads(path.read_text())
    rel = res["reliability"]
    doms = sorted({d for v in rel.values() for d in v})
    out = []
    for key, v in rel.items():
        lo, hi = (float(x) for x in key.split("-"))
        hi = min(hi, 0.5)
        row = {"mid": round((lo + hi) / 2 if lo > 0 else 0.005, 4)}
        for d in doms:
            row[d] = round(v[d]["used"], 4) if v.get(d, {}).get("used") is not None and v[d]["n"] >= 1000 else "nan"
        out.append(row)
    write_csv(OUT / "reliability.csv", out)
    print(f"  reliability from {path.name}")


def cache_table() -> None:
    """paper/data/table_cache.tex: simulated (exact) cache-side costs at 16 slots."""
    lines = []
    specs = [("none", dict(prefetch_budget="0")),
             ("always top-8", dict(prefetch_budget="8", prefetch_min_score="0.0", prefetch_cache_guard="False",
                                   prefetch_oracle="False")),
             ("gate (mean)", dict(prefetch_budget="8", prefetch_min_score="0.03", prefetch_gate_max="False",
                                  prefetch_cache_guard="False")),
             ("gate (max)", dict(prefetch_budget="8", prefetch_min_score="0.03", prefetch_gate_max="True",
                                 prefetch_cache_guard="False")),
             ("gate (max) + CB", dict(prefetch_budget="8", prefetch_min_score="0.03", prefetch_gate_max="True",
                                      prefetch_cache_guard="True")),
             ("oracle + CB", dict(prefetch_budget="8", prefetch_oracle="True", prefetch_cache_guard="True"))]
    for name, want in specs:
        cells = [name]
        for b in ("b1", "b4", "b8"):
            pool = read_csv(SIM / f"{b}_interleave_policies.csv") + read_csv(SIM / f"{b}_interleave_cache_budget.csv")
            r = next((r for r in pool if r["slots"] == "16" and r["policy"] == "lru"
                      and all(r.get(k, "False" if k in ("prefetch_gate_max", "prefetch_oracle") else None) == v
                              for k, v in want.items())), None)
            if r is None:
                cells += ["--"] * 3
                continue
            steps = float(r["steps"])
            cells += [num(r["miss_rate"], 3), num(r["mb_per_step"], 0),
                      num(float(r["prefetch_induced_misses"]) / steps, 1)]
        lines.append(" & ".join(cells) + r" \\")
    head = [r"\begin{tabular}{@{}l rrr rrr rrr@{}}", r"\toprule",
            r"& \multicolumn{3}{c}{$b=1$} & \multicolumn{3}{c}{$b=4$} & \multicolumn{3}{c}{$b=8$} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
            r"Policy & miss & MB & ind. & miss & MB & ind. & miss & MB & ind. \\", r"\midrule"]
    tail = [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_cache.tex").write_text("% generated by scripts/make_figures.py\n" + "\n".join(head + lines + tail) + "\n",
                                         newline="\n")
    print(f"wrote paper/data/table_cache.tex ({len(lines)} rows)")


def traffic_table() -> None:
    """paper/data/table_traffic.tex: job E (and G) at 16 slots, neighbor traffic."""
    rows = read_csv(AN / "harm_map_DE.csv")
    lines = []
    order = ["none", "always", "always+TB", "gate", "gate+TB"]
    names = {"none": "no prefetch", "always": "always top-8", "always+TB": "budget only", "gate": "gate",
             "gate+TB": "gate + budget"}
    for pol in order:
        cells = [names[pol]]
        for b, lv in (("1", "none"), ("1", "neighbor"), ("1", "same"), ("4", "neighbor")):
            r = next((r for r in rows if r["job"] == "contention_11227352" and r["batch_size"] == b
                      and r["traffic"] == lv and r["policy"] == pol and r["order"] == "interleave"), None)
            if r is None:
                cells += ["--", "--"]
                continue
            wasted_gb = float(r["wasted_mb_per_step"]) * 2**20 * float(r["steps"]) / 1e9  # GB per run
            cells += [num(r["p95_ms"], 1), num(wasted_gb, 0) if pol != "none" else "0"]
        lines.append(" & ".join(cells) + r" \\")
    head = [r"\begin{tabular}{@{}l rr rr rr rr@{}}", r"\toprule",
            r"& \multicolumn{2}{c}{$b=1$, none} & \multicolumn{2}{c}{$b=1$, neighbor} & "
            r"\multicolumn{2}{c}{$b=1$, same} & \multicolumn{2}{c}{$b=4$, neighbor} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
            r"Policy & p95 & GB & p95 & GB & p95 & GB & p95 & GB \\", r"\midrule"]
    tail = [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_traffic.tex").write_text("% generated by scripts/make_figures.py\n" + "\n".join(head + lines + tail) + "\n",
                                           newline="\n")
    print(f"wrote paper/data/table_traffic.tex ({len(lines)} rows)")


def export_images() -> None:
    """paper/Figures/<name>.pdf and .png for every figure, from the same TikZ code as the paper."""
    for tool in ("pdflatex", "pdftoppm"):
        if shutil.which(tool) is None:
            raise SystemExit(f"--images needs {tool} on the PATH")
    aux = PAPER / "root.aux"
    if not aux.exists() or r"\newlabel{eq:score}" not in aux.read_text(errors="replace"):
        raise SystemExit("--images: compile paper/root.tex fully first (its equation numbers are used)")
    for name in FIGURES:
        tex = r"\def\figname{%s}\input{Figures/standalone.tex}" % name
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-output-directory=Figures",
                            f"-jobname={name}", tex], cwd=PAPER, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"--images: pdflatex failed for {name}; see paper/Figures/{name}.log")
        subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", f"Figures/{name}.pdf", f"Figures/{name}"],
                       cwd=PAPER, check=True)
        for ext in (".aux", ".log"):
            (PAPER / "Figures" / f"{name}{ext}").unlink(missing_ok=True)
        print(f"wrote paper/Figures/{name}.pdf and {name}.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild", action="store_true", help="rerun the analyses from the raw results first")
    ap.add_argument("--images", action="store_true", help="also write paper/Figures/<name>.pdf and .png")
    args = ap.parse_args()
    if args.rebuild:
        rebuild()
    OUT.mkdir(parents=True, exist_ok=True)
    harm_figure()
    reliability_figure()
    cache_table()
    traffic_table()
    if args.images:
        export_images()


if __name__ == "__main__":
    main()
