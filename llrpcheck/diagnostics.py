"""Step 3: diagnostics of the released code (Section 1 of the note).

(a) Perturbation phase: counts exchanges applied in place to the stored routes, Swap
    moves written into the stored routes, and checks that the stored cost never changes.
(b) Construction phase: reruns construction with the demand vector d2 re-copied for each
    depot configuration and compares feasibility with the unmodified code.
"""
from __future__ import annotations

import json
from pathlib import Path

from .common import check_routes, consistent, instance, objective, write_json
from .original_code import run_once

PERTURBATION_CASES = ["50_5_3", "100_5_3b", "Christofides69-50x5", "Gaskell67-29x5"]
D2_CASES = ["100_10_1", "200_10_3", "Gaskell67-21x5", "Christofides69-100x10"]


def _perturbation_hooks(stats):
    def hooks(g):
        orig_pert, orig_swap, orig_reins = g["Perturbation"], g["Swap"], g["reinsercion"]

        def stored(route):
            return any(route is x for rs in g["mejorPropuesta"][1].values() for x in rs)

        def pert(r1, r2, *a):
            before = (list(r1), list(r2))
            out = orig_pert(r1, r2, *a)
            stats["perturbation_calls"] += 1
            if (list(r1), list(r2)) != before:
                stats["exchanges_applied"] += 1
            return out

        def swap(route, *a):
            if not g["IN_PERT"]:
                return orig_swap(route, *a)
            before, is_stored = list(route), stored(route)
            out = orig_swap(route, *a)
            if list(route) != before:
                stats["swap_moves_written_to_stored_routes" if is_stored
                      else "swap_moves_on_detached_copies"] += 1
            return out

        def reins(route, *a):
            out = orig_reins(route, *a)
            if g["IN_PERT"] and out[0] is not route:
                stats["reinsertions_on_detached_copies"] += 1
            return out

        g["Perturbation"], g["Swap"], g["reinsercion"] = pert, swap, reins
    return hooks


def run(orig_repo: Path, out_dir: Path, seeds_perturbation: int = 3, seeds_d2: int = 10, log=print):
    report = {"perturbation_phase": [], "d2_fix": []}
    for name in PERTURBATION_CASES:
        ins = instance(orig_repo, name)
        for seed in range(seeds_perturbation):
            stats = dict.fromkeys(["perturbation_calls", "exchanges_applied",
                                   "swap_moves_written_to_stored_routes",
                                   "swap_moves_on_detached_copies",
                                   "reinsertions_on_detached_copies"], 0)
            r = run_once(orig_repo, name, seed, perturbation=True, hooks=_perturbation_hooks(stats))
            final_total = objective(r["routes"], ins)[0]
            snap_chk = check_routes(r["snapshot_routes"], ins)
            final_chk = check_routes(r["routes"], ins)
            stats.update(
                instance=name, seed=seed,
                stored_cost_unchanged=r["cost"] == r["snapshot_cost"],
                routes_changed=r["routes"] != r["snapshot_routes"],
                before_feasible=snap_chk["feasible"],
                before_consistent=consistent(r["snapshot_cost"], objective(r["snapshot_routes"], ins)[0]),
                after_feasible=final_chk["feasible"],
                after_consistent=consistent(r["cost"], final_total),
            )
            report["perturbation_phase"].append(stats)
            log(f"  perturbation {name} seed {seed}: {stats['exchanges_applied']} exchanges, "
                f"{stats['swap_moves_written_to_stored_routes']} swap moves stored")
    for name in D2_CASES:
        ins = instance(orig_repo, name)
        counts = {"instance": name, "runs": seeds_d2, "feasible_released": 0, "feasible_d2_fixed": 0}
        for seed in range(seeds_d2):
            for fix, key in ((False, "feasible_released"), (True, "feasible_d2_fixed")):
                r = run_once(orig_repo, name, seed, perturbation=False, fix_d2=fix)
                counts[key] += int(check_routes(r["routes"], ins)["feasible"])
        report["d2_fix"].append(counts)
        log(f"  d2 {name}: feasible {counts['feasible_released']}/{seeds_d2} released, "
            f"{counts['feasible_d2_fixed']}/{seeds_d2} with d2 re-copied")
    write_json(out_dir / "step3_diagnostics.json", report)
    return report


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--orig-repo", required=True, type=Path)
    p.add_argument("--out", default=Path("results"), type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(run(a.orig_repo, a.out), indent=1))
