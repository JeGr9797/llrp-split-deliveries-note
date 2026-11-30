"""Step 6: reference values, Table 2 (LaTeX rows), and every number quoted in the note."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import pandas as pd

from .common import INSTANCES, display_name, instance, normalize_name, write_json

PRIORITY = {"R": 0, "P": 1, "M": 2}


def _num(x: float) -> str:
    return f"{x:,.2f}".replace(",", "{,}")


def _pct(x: float) -> str:
    return f"$-${abs(x):.2f}" if x < 0 else f"{x:.2f}"


def _load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


def run(orig_repo: Path, out_dir: Path, have_flex: bool = True) -> dict:
    s1 = _load(out_dir / "step1_summary.json")
    R = _load(out_dir / "best_verified_released.json")
    P = _load(out_dir / "best_verified_reproduced.json")
    s2 = _load(out_dir / "step2_summary.json")
    cplex = pd.read_excel(Path(orig_repo) / "Experiment results" / "Results_CPLEX.xlsx")
    cplex.columns = [c.strip() for c in cplex.columns]
    M = {normalize_name(r["Instance"]): (float(r["BestObj"]), float(r["GAP"]))
         for _, r in cplex.iterrows() if pd.notna(r["BestObj"])}

    flex = pd.read_csv(out_dir / "flexible_ils_stats.csv", index_col=0) if have_flex else None
    con = (pd.read_csv(out_dir / "flexible_construction_only.csv").groupby("instance").cost.min()
           if have_flex and (out_dir / "flexible_construction_only.csv").exists() else None)

    rows, references = [], {}
    for name in INSTANCES:
        reported = s1["reported_best"][name]
        cands = []
        if name in R:
            cands.append((R[name]["cost_reported"], "R"))
        if name in P:
            cands.append((P[name]["cost_reported"], "P"))
        if name in M:
            cands.append((M[name][0], "M"))
        verified_costs = [c for c, s in cands if s in "RP"]
        supported = any(abs(c - reported) <= 1e-6 * reported for c in verified_costs)
        ref, src = (min(cands, key=lambda t: (round(t[0], 6), PRIORITY[t[1]])) if cands else (None, None))
        row = {"instance": name, "reported_best": reported, "supported": supported,
               "R": R.get(name, {}).get("cost_reported"), "P": P.get(name, {}).get("cost_reported"),
               "M": M.get(name, (None,))[0], "M_gap": M.get(name, (None, None))[1],
               "reference": ref, "source": src}
        if src in ("R", "P"):
            sol = (R if src == "R" else P)[name]
            row["ref_open_depots"] = len(sol["open_depots"])
            row["ref_opening_share_pct"] = 100 * sol["opening_cost"] / sol["cost"]
            references[name] = sol
        elif src == "M":
            references[name] = {"source": "M", "cost": ref, "note": "formulation incumbent; no solution released"}
        if flex is not None:
            f = flex.loc[name]
            row.update(flex_best=f.best, flex_average=f.average, flex_cv=f.cv_pct,
                       flex_seconds=f.mean_seconds, flex_max_open_depots=int(f.max_open_depots))
            if ref is not None:
                row["delta"] = 100 * (ref - f.best) / ref
            if con is not None and ref is not None:
                row["construction_best5"] = con[name]
                row["delta_construction"] = 100 * (ref - con[name]) / ref
        row["original_ils_mean_seconds"] = s1["original_ils_mean_time"][name]
        rows.append(row)

    t = pd.DataFrame(rows)
    t.to_csv(out_dir / "table2.csv", index=False)
    write_json(out_dir / "reference_solutions.json", references)

    # LaTeX rows in the format of the note.
    lines = []
    for r in rows:
        rep = _num(r["reported_best"]) + ("" if r["supported"] else "$^{\\dagger}$")
        ref = _num(r["reference"]) if r["reference"] is not None else "--"
        src = r["source"] or "--"
        if flex is not None:
            best = _num(r["flex_best"])
            if r["reference"] is not None and r["flex_best"] < r["reference"] - 1e-6:
                best = f"\\textbf{{{best}}}"
            delta = _pct(r["delta"]) if "delta" in r else "--"
            lines.append(f"{display_name(r['instance'])} & {rep} & {ref} & {src} & {best} & "
                         f"{_num(r['flex_average'])} & {r['flex_cv']:.2f} & {r['flex_seconds']:.1f} & {delta} \\\\")
        else:
            lines.append(f"{display_name(r['instance'])} & {rep} & {ref} & {src} \\\\")
    (out_dir / "table2_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Numbers quoted in the text.
    summary = {"table1": s1["table1"], "step1": {k: s1[k] for k in (
        "infeasible", "defects", "instances_with_infeasible", "instances_all_infeasible",
        "inconsistent", "inconsistent_gap_mean_pct", "inconsistent_gap_max_pct",
        "instances_zero_variability")}, "step2": s2}
    summary["unsupported_reported_best"] = [display_name(n) for n in t[~t.supported].instance]
    summary["instances_with_reference"] = int(t.reference.notna().sum())
    summary["reference_sources"] = t.source.value_counts().to_dict()
    if flex is not None:
        d = t.dropna(subset=["delta"])
        improved = d[d.delta > 0]
        large = d[d.delta > 40]
        rest = d[d.delta <= 40]
        big = (t.instance.str.startswith("100_") | t.instance.str.startswith("200_"))
        summary["flex"] = {
            "improved": len(improved), "compared": len(d),
            "delta_mean": d.delta.mean(), "delta_mean_improved": improved.delta.mean(),
            "delta_max": d.delta.max(), "delta_max_instance": display_name(d.loc[d.delta.idxmax(), "instance"]),
            "delta_median": statistics.median(d.delta),
            "not_improved": {display_name(r.instance): round(r.delta, 2) for r in d[d.delta <= 0].itertuples()},
            "large_gap_instances": [display_name(n) for n in large.instance],
            "large_gap_reference_open_depots": sorted(set(int(x) for x in large.ref_open_depots.dropna())),
            "large_gap_reference_opening_share_min_pct": float(large.ref_opening_share_pct.min()),
            "large_gap_flex_open_depots": sorted(set(int(x) for x in large.flex_max_open_depots)),
            "delta_mean_other_instances": rest.delta.mean(), "other_instances": len(rest),
            "cv_mean": t.flex_cv.mean(),
            "cv_max_100_200_sets": t[big].flex_cv.max(),
            "cv_by_instance_ge_100_customers_above_025": {
                display_name(r.instance): round(r.flex_cv, 2) for r in t.itertuples()
                if instance(orig_repo, r.instance)["n"] >= 100 and r.flex_cv >= 0.25},
            "flex_mean_seconds_by_set": {k: v for k, v in t.assign(set=t.instance.map(_set_label))
                                         .groupby("set").flex_seconds.mean().round(1).items()},
            "original_mean_seconds_by_set": {k: v for k, v in t.assign(set=t.instance.map(_set_label))
                                             .groupby("set").original_ils_mean_seconds.mean().round(1).items()},
        }
        if con is not None:
            summary["flex"]["construction"] = {
                "better_than_reference": int((d.delta_construction > 0).sum()),
                "large_gap_mean_delta_construction": large.delta_construction.mean(),
                "large_gap_mean_delta_ils": large.delta.mean(),
            }
    s5 = _load(out_dir / "step5_summary.json")
    if s5:
        summary["step5"] = s5
    write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(_markdown(summary, t), encoding="utf-8")
    return summary


def _set_label(name: str) -> str:
    if name[0].isdigit():
        return name.split("_")[0] + " customers"
    return "classical"


def _markdown(s: dict, t: pd.DataFrame) -> str:
    out = ["# Numbers quoted in the note", "", "```json", json.dumps(s, indent=1, default=float), "```", "",
           "# Table 2", "", t.round(2).to_markdown(index=False) if _has_tabulate() else t.round(2).to_string()]
    return "\n".join(out) + "\n"


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
