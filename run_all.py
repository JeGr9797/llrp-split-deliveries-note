"""Reproduce every number of the note from the stored runs and the original repository.

    python run_all.py --clone --workers 4

Results are written to output/ (results/ holds the outputs used for the note, for comparison).

Steps:
  1  evaluate the 1140 ILS solutions released with the ITOR paper     Table 1            ~10 s
  2  rerun the released ILS without perturbation, seeds 0-29          "P" references     ~20 CPU-min
  3  diagnostics of the released code (perturbation phase, d2)        Section 1          ~3 CPU-min
  4  verify the stored flexible-ILS runs                               Table 2            ~10 s
  5  flexible ILS: construction alone (and perturbation statistics)   Section 2          ~1-4 CPU-min
  6  reference values, Table 2 rows (LaTeX) and summary.json
Step 2 keeps finished runs, so an interrupted run resumes when the command is repeated.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from llrpcheck import build_tables, check_released, diagnostics, flexible, reproduce_original
from llrpcheck.external import DEFAULT_PATH, ensure_original_repo


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--orig-repo", type=Path, default=DEFAULT_PATH,
                   help=f"clone of the original repository (default: {DEFAULT_PATH})")
    p.add_argument("--clone", action="store_true", help="clone the original repository at the pinned commit if missing")
    p.add_argument("--flex-results", type=Path, default=Path("results") / "flexible_ils_runs.csv",
                   help="flexible-ILS runs to verify (default: the stored runs of the note)")
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--workers", type=int, default=1, help="parallel processes for steps 2 and 5")
    p.add_argument("--seeds", type=int, default=30, help="seeds 0..N-1 for step 2")
    p.add_argument("--skip", default="", help="comma-separated steps to skip, e.g. 3,5")
    p.add_argument("--perturbation-stats", action="store_true",
                   help="step 5: also count perturbations that change nothing (adds ~3 CPU-min)")
    a = p.parse_args()

    skip = {s.strip() for s in a.skip.split(",") if s.strip()}
    orig = ensure_original_repo(a.orig_repo, a.clone, log=log)
    a.out.mkdir(parents=True, exist_ok=True)

    if "1" not in skip:
        log("step 1: released ILS solutions")
        s = check_released.run(orig, a.out)
        log(f"  Table 1: {s['table1']}")
    if "2" not in skip:
        log(f"step 2: released ILS without perturbation, seeds 0-{a.seeds - 1}")
        s = reproduce_original.run(orig, a.out, a.seeds, a.workers, log=log)
        log(f"  feasible {s['feasible']}/{s['runs']}, consistent {s['consistent']}/{s['runs']}")
    if "3" not in skip:
        log("step 3: diagnostics of the released code")
        diagnostics.run(orig, a.out, log=log)
    if "4" not in skip:
        log(f"step 4: flexible-ILS runs in {a.flex_results}")
        s = flexible.check_results(orig, a.flex_results, a.out)
        log(f"  {s['runs']} runs, {s['runs_with_errors']} with errors")
    if "5" not in skip:
        log("step 5: flexible ILS, construction alone" + (" and perturbation statistics" if a.perturbation_stats else ""))
        flexible.construction_and_perturbation(orig, a.out, a.workers, a.perturbation_stats, log=log)
    if "6" not in skip:
        log("step 6: tables")
        s = build_tables.run(orig, a.out, have_flex=(a.out / "flexible_ils_stats.csv").exists())
        log(f"  unsupported reported best values: {s['unsupported_reported_best']}")
        if "flex" in s:
            f = s["flex"]
            log(f"  improved {f['improved']}/{f['compared']}, mean delta {f['delta_mean']:.2f}%, "
                f"median {f['delta_median']:.2f}%")
        log(f"done: compare {a.out / 'summary.json'} with results/summary.json")


if __name__ == "__main__":
    main()
