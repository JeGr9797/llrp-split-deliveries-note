# Latency location routing with split deliveries: verified reference values

Code and data for the note

> J.E. Gómez-Rocha, E. Salazar-Treviño. *A note on the reported solutions for the latency location routing problem with split deliveries*. Submitted to Operations Research Letters.

The note evaluates the 1140 ILS solutions released with Nucamendi-Guillén et al. (2026), *The latency location routing problem with split deliveries: Mathematical formulation and metaheuristic algorithm*, Int. Trans. Oper. Res. 33(3), 1609–1635. It identifies the causes of the infeasible and inconsistent solutions in the released code, gives reference values for the 38 benchmark instances, and compares them with a flexible ILS. This repository reproduces every number in the note and provides the reference solutions with the quantity delivered at each visit.

## Contents

| Path | Content |
|---|---|
| `results/reference_solutions.json` | Reference value of each instance. For sources R and P, the full solution: depot, ordered route and delivered quantity of every visit (1-based ids). For source M, the value only. |
| `results/flexible_ils_runs.csv` | The 1140 runs of the flexible ILS in Table 2 (30 per instance, seeds 2026–2055), with routes and delivered quantities in `routes_json`. |
| `results/table2.csv`, `results/table2_rows.tex` | Table 2 with all intermediate values, and its rows in LaTeX. |
| `results/summary.json`, `results/summary.md` | Every number quoted in the note. |
| `results/released_solutions_check.csv` | Evaluation of each of the 1140 released ILS solutions (Table 1). |
| `results/original_noperturbation_*` | Reruns of the released ILS with the perturbation phase disabled (source P). |
| `results/step*_summary.json`, `results/step3_diagnostics.json`, `results/flexible_*.csv` | Outputs of the individual steps. |
| `llrpcheck/` | Checker and reproduction code. |
| `flexible_ils/` | Flexible ILS (`enhanced_ils.py`) and the configuration of the note (`config.py`). |
| `run_all.py` | Reproduces the note from the stored runs. |
| `run_flexible_ils.py` | Regenerates the flexible-ILS runs. |
| `tests/test_quick.py` | Checks Table 1 and the stored flexible-ILS runs in about 30 seconds. |

## The original repository

The instances, the released ILS code and its results belong to the repository of the ITOR paper, which has no license file, so they are not copied here. The scripts clone it at the commit evaluated in the note:

- <https://github.com/JeGr9797/The-Latency-Location-Routing-Problem-with-Split-Deliveries>, commit `4ba6944` (2 September 2026)

into `external/` (`--clone`), and warn if an existing clone is at a different commit.

## Reproducing the note

Python 3.10 or newer (tested with 3.13).

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py --clone --workers 4 --perturbation-stats
```

`--workers` is the number of parallel processes; use the number of physical cores. With 4 workers the run takes about 10 minutes (about 30 minutes with one), almost all of it in step 2. Outputs go to `output/`; compare `output/summary.json` and `output/table2_rows.tex` with the files in `results/`. Apart from timings they should be identical. One exception: when a split demand admits several allocations, the max-flow solver may return a different but equally valid one depending on the networkx version.

| Step | What it does | In the note |
|---|---|---|
| 1 | Recomputes objective (1) for the 1140 released solutions, checks routes and coverage, and decides feasibility with the flow test of the Observation | Table 1, defect counts |
| 2 | Runs the released notebook code with the perturbation loop set to zero iterations, seeds 0–29 | Source P, daggers in Table 2 |
| 3 | Instruments the perturbation phase of the released code; reruns construction with the demand vector `d2` copied for each depot configuration | Section 1, causes |
| 4 | Verifies the stored flexible-ILS runs with their delivered quantities | Table 2 (Best, Average, CV, Time) |
| 5 | Construction alone (seeds 2026–2030); with `--perturbation-stats`, the share of perturbations that leave the solution unchanged | Section 2 |
| 6 | Reference values (best of R, P, M), Δ, Table 2 rows and summary | Table 2, Section 2 |

The released notebook (`Solution_methods/ILS_VF.ipynb`) is executed from its own source. The only edits are exact text replacements that fail loudly if the text is not found (`llrpcheck/original_code.py`). Instance files are parsed with `ast.literal_eval` and never executed.

Quick check only:

```bash
python run_all.py --clone --skip 1,2,3,4,5,6     # clone the original repository
python tests/test_quick.py
```

## Regenerating the flexible-ILS runs

```bash
python run_flexible_ils.py --workers 4                            # all 38 instances, 30 seeds
python run_all.py --flex-results output/flexible_ils_runs.csv --skip 2,3,5
```

Costs and routes are identical to `results/flexible_ils_runs.csv`, because each run depends only on its seed. Times depend on the machine. The full set takes several CPU-hours, most of it on the six 200-customer instances; `--instances 20_5_1,50_5_3` runs a subset. Finished runs are kept, so the command resumes after an interruption.

The times in Table 2 were measured on an Intel Core i7-11370H with an earlier, slower implementation of the same algorithm. That implementation produced the same solutions.

## Conventions

- **Feasible:** exactly |K| nonempty routes, every customer served, no customer visited twice by the same vehicle, and integer quantities q_ik ≥ 1 with demands met and capacities respected (second statement of the Observation). Demands and capacities are integer in all instances.
- **Consistent:** the reported value equals the recomputed objective within a relative tolerance of 1e-6.
- **Reference value:** the best of R (best feasible and consistent released solution), P (best feasible and consistent solution of step 2, ties to the lowest seed) and M (incumbent of the mathematical formulation after 7200 s, reported in the original repository and not checkable).
- **Δ:** 100 (F_ref − F_best) / F_ref.

## The flexible ILS

`flexible_ils/enhanced_ils.py` is the implementation used for the note. It also contains neighbourhoods and perturbations that the configuration of the note switches off (`relocate_search`, `depot_search`, `fast_exchange` and the alternative perturbations). `flexible_ils/config.py` holds the configuration of the note. With `restart_threshold=10`, the stagnation counter never exceeds 9, so the perturbation strength is always 1 and `strength_step` and `max_strength` have no effect. They are kept so that the stored runs are reproduced exactly.

## License

Code: MIT (see `LICENSE`). Data in `results/`: CC BY 4.0. The benchmark instances and the released ILS belong to the authors of the ITOR paper and are subject to their terms.

## Citation

See `CITATION.cff`.
