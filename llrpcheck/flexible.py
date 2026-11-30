"""Steps 4 and 5: the flexible ILS (package ``flexible_ils`` of this repository).

Step 4 verifies the stored flexible-ILS runs (results/flexible_ils_runs.csv) independently (feasibility with the
stored delivered quantities, objective (1)) and computes the statistics of Table 2.
Step 5 runs the construction phase alone (seeds 2026-2030) and, optionally, counts
how often the perturbation changes the solution.
"""
from __future__ import annotations

import importlib
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .common import INSTANCES, instance, objective, write_json


# ---------------------------------------------------------------- step 4
def check_results(orig_repo: Path, runs_csv: Path, out_dir: Path) -> dict:
    df = pd.read_csv(runs_csv)
    rows = []
    for _, r in df.iterrows():
        ins = instance(orig_repo, r["instance"])
        errors = []
        vehicles = json.loads(r["routes_json"])
        if len(vehicles) != ins["K"]:
            errors.append("number of routes")
        delivered = [0.0] * ins["n"]
        routes = []
        for v in vehicles:
            depot = v["depot"] - 1
            cust = [x["customer"] - 1 for x in v["deliveries"]]
            qty = [x["quantity"] for x in v["deliveries"]]
            if not cust:
                errors.append("empty route")
            if len(cust) != len(set(cust)):
                errors.append("repeated visit")
            if any(q <= 0 for q in qty):
                errors.append("non-positive quantity")
            if sum(qty) > ins["Q"] + 1e-6:
                errors.append("capacity")
            for i, q in zip(cust, qty):
                delivered[i] += q
            routes.append((depot, cust))
        if any(abs(a - b) > 1e-6 for a, b in zip(delivered, ins["d"])):
            errors.append("demand")
        total, latency, opening, open_depots = objective(routes, ins)
        if abs(total - r["cost"]) > 1e-6 * max(1.0, total):
            errors.append("objective")
        rows.append({"instance": r["instance"], "seed": int(r["seed"]), "cost": float(r["cost"]),
                     "recomputed": total, "seconds": float(r["seconds"]),
                     "n_open_depots": len(open_depots), "opening_cost": opening,
                     "errors": ";".join(errors)})
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "flexible_ils_check.csv", index=False)
    g = res.groupby("instance")
    stats = pd.DataFrame({
        "best": g.cost.min(), "average": g.cost.mean(),
        "cv_pct": 100 * g.cost.std(ddof=1) / g.cost.mean(),
        "mean_seconds": g.seconds.mean(), "runs": g.size(),
        "max_open_depots": g.n_open_depots.max(),
    })
    stats.to_csv(out_dir / "flexible_ils_stats.csv")
    summary = {"runs": len(res), "runs_with_errors": int((res.errors != "").sum()),
               "max_abs_cost_difference": float((res.cost - res.recomputed).abs().max()),
               "seeds": [int(res.seed.min()), int(res.seed.max())],
               "missing_instances": [i for i in INSTANCES if i not in stats.index]}
    write_json(out_dir / "step4_summary.json", summary)
    return summary


# ---------------------------------------------------------------- step 5
def _import_flex():
    ils = importlib.import_module("flexible_ils.enhanced_ils")
    config = importlib.import_module("flexible_ils.config")
    return ils, config


def _flex_instance(ils, orig_repo, name):
    d = instance(Path(orig_repo), name)
    return ils.Instance(name, d["O"], d["C"], d["hc"], d["d"], d["K"], d["Q"])


def _construction_job(args):
    orig_repo, name, seeds = args
    ils, tuned = _import_flex()
    ins = _flex_instance(ils, orig_repo, name)
    out = []
    for s in seeds:
        started = time.perf_counter()
        sol = ils.construct(ins, random.Random(s), config=tuned.TUNED_CONFIG)
        out.append({"instance": name, "seed": s, "cost": sol.cost,
                    "seconds": time.perf_counter() - started,
                    "valid": not ils.validate(sol, ins)})
    return out


def _perturbation_job(args):
    orig_repo, name, seed = args
    ils, tuned = _import_flex()
    ins = _flex_instance(ils, orig_repo, name)
    counts = {"instance": name, "seed": seed, "calls": 0, "strength_above_1": 0,
              "exchange_applied": 0, "depot_changed": 0, "unchanged": 0}
    original = ils.perturb

    def wrapped(sol, ins_, rng, strength, config=None):
        cand = original(sol, ins_, rng, strength, config=config)
        counts["calls"] += 1
        counts["strength_above_1"] += int(strength > 1)
        routes_changed = cand.routes != sol.routes
        depots_changed = cand.depots != sol.depots
        counts["exchange_applied"] += int(routes_changed)
        counts["depot_changed"] += int(depots_changed)
        counts["unchanged"] += int(not routes_changed and not depots_changed)
        return cand

    ils.perturb = wrapped
    try:
        sol, elapsed = ils.solve(ins, seed=seed, iterations=50, config=tuned.TUNED_CONFIG)
    finally:
        ils.perturb = original
    counts["cost"] = sol.cost
    counts["seconds"] = elapsed
    return counts


def construction_and_perturbation(orig_repo: Path, out_dir: Path, workers: int = 1,
                                  perturbation_stats: bool = False, perturbation_instances=None,
                                  log=print) -> dict:
    seeds = list(range(2026, 2031))
    jobs = [(str(orig_repo), n, seeds) for n in INSTANCES]
    rows = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for out in ex.map(_construction_job, jobs):
                rows.extend(out)
    else:
        for j in jobs:
            rows.extend(_construction_job(j))
    con = pd.DataFrame(rows)
    con.to_csv(out_dir / "flexible_construction_only.csv", index=False)
    summary = {"construction_runs": len(con), "construction_invalid": int((~con.valid).sum()),
               "construction_mean_seconds_by_instance_max": float(con.groupby("instance").seconds.mean().max()),
               "construction_mean_seconds_200_customers": float(
                   con[con.instance.str.startswith("200_")].seconds.mean())}
    log(f"  construction only: {len(con)} runs, {summary['construction_invalid']} invalid")
    if perturbation_stats:
        names = perturbation_instances or [n for n in INSTANCES if not n.startswith("200_")]
        pjobs = [(str(orig_repo), n, 2026) for n in names]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                prow = list(ex.map(_perturbation_job, pjobs))
        else:
            prow = [_perturbation_job(j) for j in pjobs]
        pd.DataFrame(prow).to_csv(out_dir / "flexible_perturbation_stats.csv", index=False)
    pfile = out_dir / "flexible_perturbation_stats.csv"
    if pfile.exists():
        per = pd.read_csv(pfile)
        per["unchanged_pct"] = 100 * per.unchanged / per.calls
        per["exchange_pct"] = 100 * per.exchange_applied / per.calls
        summary.update(perturbation_instances=len(per),
                       strength_above_1=int(per.strength_above_1.sum()),
                       unchanged_pct_min=float(per.unchanged_pct.min()),
                       unchanged_pct_max=float(per.unchanged_pct.max()),
                       unchanged_pct_overall=float(100 * per.unchanged.sum() / per.calls.sum()),
                       exchange_pct_overall=float(100 * per.exchange_applied.sum() / per.calls.sum()))
        log(f"  perturbation: {summary['unchanged_pct_overall']:.1f}% of perturbations change nothing")
    write_json(out_dir / "step5_summary.json", summary)
    return summary
