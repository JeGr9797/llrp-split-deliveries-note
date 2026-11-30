"""Step 2: run the released ILS with the perturbation phase disabled ("P" references).

Each (instance, seed) run is appended to a JSONL file as soon as it finishes, so an
interrupted run can be resumed by calling the step again.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .common import (INSTANCES, check_routes, consistent, instance, objective,
                     solution_record, write_json)
from .original_code import run_once


def _job(args):
    orig_repo, name, seed = args
    return run_once(Path(orig_repo), name, seed, perturbation=False)


def run(orig_repo: Path, out_dir: Path, seeds: int = 30, workers: int = 1,
        instances=None, log=print) -> dict:
    instances = instances or INSTANCES
    runs_file = out_dir / "original_noperturbation_runs.jsonl"
    done = set()
    if runs_file.exists():
        for line in runs_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["instance"], r["seed"]))
    jobs = [(str(orig_repo), n, s) for n in instances for s in range(seeds) if (n, s) not in done]
    log(f"  {len(done)} runs already stored, {len(jobs)} to go")
    if jobs:
        with open(runs_file, "a", encoding="utf-8") as fh:
            if workers > 1:
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    futures = [ex.submit(_job, j) for j in jobs]
                    for k, f in enumerate(as_completed(futures), 1):
                        r = f.result()
                        fh.write(json.dumps(r) + "\n")
                        fh.flush()
                        if k % 50 == 0 or k == len(jobs):
                            log(f"  {k}/{len(jobs)} runs")
            else:
                for k, j in enumerate(jobs, 1):
                    fh.write(json.dumps(_job(j)) + "\n")
                    fh.flush()
                    if k % 50 == 0 or k == len(jobs):
                        log(f"  {k}/{len(jobs)} runs")
    return evaluate(orig_repo, out_dir, seeds, instances)


def evaluate(orig_repo: Path, out_dir: Path, seeds: int, instances) -> dict:
    rows, best = [], {}
    records = [json.loads(line) for line in
               (out_dir / "original_noperturbation_runs.jsonl").read_text(encoding="utf-8").splitlines()]
    # Runs finish in arbitrary order with several workers; sort so that ties go to the lowest seed.
    records.sort(key=lambda r: (r["instance"], r["seed"]))
    for r in records:
        if r["instance"] not in instances or r["seed"] >= seeds:
            continue
        ins = instance(orig_repo, r["instance"])
        routes = [(d, rt) for d, rt in r["routes"]]
        chk = check_routes(routes, ins)
        total = objective(routes, ins)[0]
        cons = consistent(r["cost"], total)
        rows.append({"instance": r["instance"], "seed": r["seed"], "reported": r["cost"],
                     "recomputed": total, "consistent": cons, "feasible": chk["feasible"],
                     "flow_ok": chk["flow_ok"], "too_many_routes": chk["too_many_routes"],
                     "unserved": chk["unserved"], "seconds": r["seconds"]})
        if chk["feasible"] and cons:
            b = best.get(r["instance"])
            if b is None or r["cost"] < b["cost_reported"]:
                sol = solution_record(routes, chk["quantities"], ins)
                sol.update(source="P", seed=r["seed"], cost_reported=r["cost"])
                best[r["instance"]] = sol
    res = pd.DataFrame(rows).sort_values(["instance", "seed"])
    res.to_csv(out_dir / "original_noperturbation_check.csv", index=False)
    write_json(out_dir / "best_verified_reproduced.json", best)
    bad = res[~res.feasible]
    summary = {
        "runs": len(res), "seeds": seeds,
        "consistent": int(res.consistent.sum()), "feasible": int(res.feasible.sum()),
        "infeasible_by_instance": {k: int(v) for k, v in bad.groupby("instance").size().items()},
        "infeasible_too_many_routes": int(bad.too_many_routes.sum()),
        "infeasible_unserved": int((bad.unserved > 0).sum()),
        "infeasible_no_allocation": int((~bad.flow_ok).sum()),
    }
    write_json(out_dir / "step2_summary.json", summary)
    return summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--orig-repo", required=True, type=Path)
    p.add_argument("--out", default=Path("results"), type=Path)
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(run(a.orig_repo, a.out, a.seeds, a.workers), indent=1))
