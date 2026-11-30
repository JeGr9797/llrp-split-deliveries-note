"""Runs the released ILS (Solution_methods/ILS_VF.ipynb) unchanged, one run at a time.

The functions cell and the body of one run of the main cell are taken verbatim
from the notebook. Only three optional edits are applied, each by exact text
replacement (an error is raised if the text is not found):
  * perturbation=False: the perturbation loop runs zero iterations;
  * a snapshot of the stored solution is taken right before the perturbation phase;
  * fix_d2=True: the demand vector d2 is re-copied for every depot configuration.
"""
from __future__ import annotations

import ast
import copy
import json
import math
import random
import time
import types
from pathlib import Path

import numpy as np

_MAIN_START = "        timeStart = time.time()"
_MAIN_END = "        data_by_save['Open_depots']"
_PERT_LOOP = "for it in range(1, nmov):"
_PLAT = "PLAT = mejorPropuesta[2]"
_D_COPY = "    d=copy.deepcopy(Da.d)\n"


def _cells(orig_repo: Path):
    nb = json.loads((Path(orig_repo) / "Solution_methods" / "ILS_VF.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    funcs = next(s for s in sources if "def Perturbation(" in s)
    main = next(s for s in sources if _MAIN_START in s)
    return funcs, main


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"expected exactly one occurrence of {old!r} in the released code")
    return text.replace(old, new)


def build_body(orig_repo: Path, perturbation: bool, fix_d2: bool = False):
    funcs, main = _cells(orig_repo)
    body = main[main.index(_MAIN_START):main.index(_MAIN_END)]
    body = "\n".join(line[8:] if line.startswith("        ") else line for line in body.splitlines())
    if not perturbation:
        body = _replace_once(body, _PERT_LOOP, "for it in range(1, 1):")
    body = _replace_once(body, _PLAT, _PLAT + "\nSNAP = copy.deepcopy(mejorPropuesta)\nIN_PERT = True")
    if fix_d2:
        body = _replace_once(body, _D_COPY, _D_COPY + "    d2=copy.deepcopy(Da.d)\n")
    return funcs, body


def load_raw_instance(orig_repo: Path, name: str):
    tree = ast.parse((Path(orig_repo) / "Instances" / f"{name}.py").read_text(encoding="utf-8"))
    values = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)}
    return types.SimpleNamespace(**values)


def _routes(proposal):
    return [(int(dep.split()[-1]) - 1, [int(c) for c in r])
            for dep in proposal[1] for r in proposal[1][dep]]


def run_once(orig_repo: Path, name: str, seed: int, perturbation: bool = False,
             fix_d2: bool = False, hooks=None):
    """One run of the released ILS. Returns a dict with the stored cost and routes.

    hooks: optional callable(namespace) that may wrap functions in the namespace
    before the run (used by the diagnostics).
    """
    funcs, body = build_body(orig_repo, perturbation, fix_d2)
    Da = load_raw_instance(orig_repo, name)
    random.seed(seed)
    np.random.seed(seed)
    g = {"np": np, "copy": copy, "random": random, "math": math, "time": time,
         "Da": Da, "data_by_save": {"Instance ID": []}, "IN_PERT": False}
    exec(compile(funcs, "ILS_VF_functions", "exec"), g)
    if hooks:
        hooks(g)
    started = time.perf_counter()
    exec(compile(body, "ILS_VF_main", "exec"), g)
    best, snap = g["mejorPropuesta"], g["SNAP"]
    return {
        "instance": name, "seed": seed, "perturbation": perturbation, "fix_d2": fix_d2,
        "cost": float(best[2]), "routes": _routes(best),
        "snapshot_cost": float(snap[2]), "snapshot_routes": _routes(snap),
        "seconds": time.perf_counter() - started,
    }
