"""Regenerate the flexible-ILS runs of Table 2 (30 seeds per instance, 50 iterations).

    python run_flexible_ils.py --workers 4                         # all 38 instances
    python run_flexible_ils.py --instances 20_5_1,50_5_3 --workers 2

Writes output/flexible_ils_runs.csv (same solution columns as results/flexible_ils_runs.csv;
costs and routes are identical, times depend on the machine). Each run is appended as soon
as it finishes, so an interrupted job resumes when the command is repeated. The full set
takes several CPU-hours, most of it on the six 200-customer instances.
Check the output with: python run_all.py --flex-results output/flexible_ils_runs.csv --skip 2,3,5
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from llrpcheck.common import INSTANCES, instance
from llrpcheck.external import DEFAULT_PATH, ensure_original_repo

FIELDS = ["instance", "run", "seed", "cost", "seconds", "valid", "open_depots",
          "n_open_depots", "routing_latency", "depot_opening_cost", "routes_json"]


def _job(args):
    orig_repo, name, run, seed = args
    from flexible_ils import enhanced_ils as ils
    from flexible_ils.config import ITERATIONS, TUNED_CONFIG

    d = instance(Path(orig_repo), name)
    ins = ils.Instance(name, d["O"], d["C"], d["hc"], d["d"], d["K"], d["Q"])
    sol, elapsed = ils.solve(ins, seed=seed, iterations=ITERATIONS, config=TUNED_CONFIG)
    errors = ils.validate(sol, ins)
    vehicles, latency = [], 0.0
    for k, (depot, route) in enumerate(zip(sol.depots, sol.routes), 1):
        rl = ils.route_cost(route, depot, ins)
        latency += rl
        vehicles.append({"vehicle": k, "depot": depot + 1, "route": [c + 1 for c, _ in route],
                         "deliveries": [{"customer": c + 1, "quantity": q} for c, q in route],
                         "load": sum(q for _, q in route), "route_latency": rl})
    open_depots = sorted({d_ + 1 for d_, r in zip(sol.depots, sol.routes) if r})
    return {"instance": name, "run": run, "seed": seed, "cost": repr(sol.cost),
            "seconds": f"{elapsed:.4f}", "valid": not errors, "open_depots": json.dumps(open_depots),
            "n_open_depots": len(open_depots), "routing_latency": repr(latency),
            "depot_opening_cost": repr(sol.cost - latency), "routes_json": json.dumps(vehicles)}


def main() -> None:
    from flexible_ils.config import SEEDS

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--orig-repo", type=Path, default=DEFAULT_PATH)
    p.add_argument("--clone", action="store_true", help="clone the original repository if missing")
    p.add_argument("--out", type=Path, default=Path("output") / "flexible_ils_runs.csv")
    p.add_argument("--instances", default="", help="comma-separated instance names (default: all 38)")
    p.add_argument("--runs", type=int, default=len(SEEDS), help="runs per instance (seeds 2026, 2027, ...)")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()

    orig = ensure_original_repo(a.orig_repo, a.clone)
    names = [n.strip() for n in a.instances.split(",") if n.strip()] or INSTANCES
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        with open(a.out, newline="", encoding="utf-8") as fh:
            done = {(r["instance"], int(r["seed"])) for r in csv.DictReader(fh)}
    jobs = [(str(orig), n, run + 1, SEEDS[run]) for n in names for run in range(a.runs)
            if (n, SEEDS[run]) not in done]
    print(f"{len(done)} runs already stored, {len(jobs)} to go", flush=True)
    new_file = not a.out.exists()
    started = time.time()
    with open(a.out, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
            futures = [ex.submit(_job, j) for j in jobs]
            for k, f in enumerate(as_completed(futures), 1):
                row = f.result()
                w.writerow(row)
                fh.flush()
                print(f"[{time.time() - started:7.0f}s] {k}/{len(jobs)} {row['instance']} "
                      f"seed {row['seed']}: {float(row['cost']):.2f}", flush=True)


if __name__ == "__main__":
    main()
