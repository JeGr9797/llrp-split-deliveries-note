"""Step 1: evaluate the 1140 ILS solutions released with the ITOR paper (Table 1)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .common import (INSTANCES, check_routes, consistent, instance, module_to_file,
                     objective, parse_released_routes, positive_continuous,
                     solution_record, write_json)


def run(orig_repo: Path, out_dir: Path) -> dict:
    xlsx = Path(orig_repo) / "Experiment results" / "Experimentation_results_ILS.xlsx"
    df = pd.read_excel(xlsx)
    df["instance"] = df["Instance ID"].str.extract(r"module '([^']+)'")[0].map(module_to_file)
    df["run"] = df.groupby("instance").cumcount() + 1

    rows, best = [], {}
    for idx, row in df.iterrows():
        ins = instance(orig_repo, row["instance"])
        routes = parse_released_routes(row["Routes"])
        chk = check_routes(routes, ins)
        total, latency, opening, open_depots = objective(routes, ins)
        reported = float(row["Cost"])
        cons = consistent(reported, total)
        zero_only = (chk["flow_ok"] and not chk["positive_ok"] and not chk["too_many_routes"]
                     and not chk["too_few_routes"] and chk["unserved"] == 0 and not chk["repeated"])
        rec = {
            "instance": row["instance"], "run": int(row["run"]), "reported": reported,
            "recomputed": total, "consistent": cons, "lower": reported < total and not cons,
            "higher": reported > total and not cons, "feasible": chk["feasible"],
            "flow_ok": chk["flow_ok"], "positive_ok": chk["positive_ok"],
            "too_many_routes": chk["too_many_routes"], "too_few_routes": chk["too_few_routes"],
            "unserved": chk["unserved"], "repeated": chk["repeated"],
            "zero_quantity_only": zero_only,
            "zero_quantity_only_continuous_ok": (positive_continuous([(d, r) for d, r in routes if r],
                                                                     ins["d"], ins["Q"])
                                                 if zero_only else None),
            "open_depots": json.dumps([h + 1 for h in open_depots]),
            "opening_cost": opening, "time": float(row["Time"]),
        }
        rows.append(rec)
        if chk["feasible"] and cons:
            b = best.get(row["instance"])
            if b is None or reported < b["cost_reported"]:
                sol = solution_record(routes, chk["quantities"], ins)
                sol.update(source="R", run=int(row["run"]), cost_reported=reported)
                best[row["instance"]] = sol

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "released_solutions_check.csv", index=False)
    write_json(out_dir / "best_verified_released.json", best)

    gap = 100 * (res.recomputed - res.reported) / res.recomputed
    inconsistent = res[res.lower]
    stats = res.groupby("instance").reported.agg(["min", "std"])
    summary = {
        "solutions": len(res),
        "table1": {
            "feasible_equal": int((res.feasible & res.consistent).sum()),
            "feasible_lower": int((res.feasible & res.lower).sum()),
            "infeasible_equal": int((~res.feasible & res.consistent).sum()),
            "infeasible_lower": int((~res.feasible & res.lower).sum()),
            "reported_higher": int(res.higher.sum()),
        },
        "infeasible": int((~res.feasible).sum()),
        "defects": {
            "no_quantity_allocation": int((~res.flow_ok).sum()),
            "too_many_routes": int(res.too_many_routes.sum()),
            "too_few_routes": int(res.too_few_routes.sum()),
            "customer_unserved": int((res.unserved > 0).sum()),
            "repeated_visit": int(res.repeated.sum()),
            "zero_quantity_only": int(res.zero_quantity_only.sum()),
            "zero_quantity_only_but_continuous_positive_ok":
                int(res.zero_quantity_only_continuous_ok.fillna(False).astype(bool).sum()),
        },
        "instances_with_infeasible": int(res[~res.feasible].instance.nunique()),
        "instances_all_infeasible": sorted(res.groupby("instance").feasible.sum()
                                           .loc[lambda s: s == 0].index.tolist()),
        "inconsistent": len(inconsistent),
        "inconsistent_gap_mean_pct": float(gap[res.lower].mean()),
        "inconsistent_gap_max_pct": float(gap[res.lower].max()),
        "instances_zero_variability": int((stats["std"].fillna(0) == 0).sum()),
        "reported_best": {k: float(v) for k, v in stats["min"].items()},
        "original_ils_mean_time": {k: float(v) for k, v in res.groupby("instance").time.mean().items()},
        "missing_instances": [i for i in INSTANCES if i not in set(res.instance)],
    }
    write_json(out_dir / "step1_summary.json", summary)
    return summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--orig-repo", required=True, type=Path)
    p.add_argument("--out", default=Path("results"), type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(run(a.orig_repo, a.out)["table1"], indent=1))
