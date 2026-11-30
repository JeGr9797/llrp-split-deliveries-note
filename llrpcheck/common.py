"""Shared helpers: instance loading, objective (1), and feasibility checks.

Instances are read with ast.literal_eval, so instance files are never executed.
Customers and depots are 0-based internally.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import networkx as nx

# Module names used in the released Excel file -> instance file names.
MODULE_TO_FILE = {
    "coordChrist50": "Christofides69-50x5",
    "coordChrist75": "Christofides69-75x10",
    "coordChrist100": "Christofides69-100x10",
    "coordGaspelle": "Gaskell67-21x5",
    "coordGaspelle2": "Gaskell67-29x5",
    "coordGaspelle4": "Gaskell67-32x5",
    "coordGaspelle6": "Gaskell67-36x5",
    "coordMin27": "Min92-27x5",
}

# Order of Table 2 in the note (instance file names).
INSTANCES = [
    "20_5_1", "20_5_1b", "20_5_2", "20_5_2b",
    "50_5_1", "50_5_1b", "50_5_2", "50_5_2b", "50_5_2BIS", "50_5_2bBIS", "50_5_3", "50_5_3b",
    "100_5_1", "100_5_1b", "100_5_2", "100_5_2b", "100_5_3", "100_5_3b",
    "100_10_1", "100_10_1b", "100_10_2", "100_10_2b", "100_10_3", "100_10_3b",
    "200_10_1", "200_10_1b", "200_10_2", "200_10_2b", "200_10_3", "200_10_3b",
    "Christofides69-50x5", "Christofides69-75x10", "Christofides69-100x10",
    "Gaskell67-21x5", "Gaskell67-29x5", "Gaskell67-32x5", "Gaskell67-36x5",
    "Min92-27x5",
]

SOURCE, SINK = -1, -2
REL_TOL = 1e-6  # relative tolerance for "reported value equals recomputed cost"


def module_to_file(module: str) -> str:
    return MODULE_TO_FILE.get(module, module.replace("coord", "", 1))


def display_name(name: str) -> str:
    """'20_5_1' -> '20-5-1'; classical names unchanged."""
    return name.replace("_", "-") if name[0].isdigit() else name


def normalize_name(label: str) -> str:
    """Map any label used in the spreadsheets ('20-5-1b', '20_5_1 ') to a file name."""
    label = str(label).strip()
    if label and label[0].isdigit():
        return label.replace("-", "_")
    return label


def load_instance(orig_repo: Path, name: str) -> dict:
    path = Path(orig_repo) / "Instances" / f"{name}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    data = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            data[node.targets[0].id] = ast.literal_eval(node.value)
    data["name"] = name
    data["n"] = len(data["C"])
    return data


_INSTANCE_CACHE: dict = {}


def instance(orig_repo: Path, name: str) -> dict:
    key = (str(orig_repo), name)
    if key not in _INSTANCE_CACHE:
        _INSTANCE_CACHE[key] = load_instance(orig_repo, name)
    return _INSTANCE_CACHE[key]


def parse_released_routes(text: str):
    """'Depot 3: [7, 10] ; Depot 3: [5] ; ' -> [(2, [7, 10]), (2, [5])]."""
    out = []
    for m in re.finditer(r"Depot (\d+): \[([^\]]*)\]", text):
        customers = [int(x) for x in m.group(2).split(",") if x.strip()]
        out.append((int(m.group(1)) - 1, customers))
    return out


def route_latency(depot: int, route, ins: dict) -> float:
    p = len(route)
    if p == 0:
        return 0.0
    O, C = ins["O"], ins["C"]
    total = p * O[depot][route[0]]
    for ell in range(1, p):
        total += (p - ell) * C[route[ell - 1]][route[ell]]
    return total


def objective(routes, ins: dict):
    """Objective (1). Returns (total, latency, opening_cost, open_depots)."""
    used = [(d, r) for d, r in routes if r]
    latency = sum(route_latency(d, r, ins) for d, r in used)
    open_depots = sorted({d for d, _ in used})
    opening = sum(ins["hc"][h] for h in open_depots)
    return latency + opening, latency, opening, open_depots


def _flow_network(routes, d, Q, reserve: bool):
    """Network of the Observation; with reserve=True one unit per visit is reserved.

    Nodes are integers (customers 0..n-1, routes n..n+m-1, source -1, sink -2) so that
    the max-flow solver, and hence the allocation it returns, does not depend on
    Python's per-process string hashing.
    """
    n = len(d)
    G = nx.DiGraph()
    need = 0.0
    for i, di in enumerate(d):
        visits = sum(1 for _, r in routes if i in r)
        cap = di - (visits if reserve else 0)
        if cap < 0:
            return None, None
        G.add_edge(SOURCE, i, capacity=cap)
        need += cap
    for k, (_, r) in enumerate(routes):
        cap = Q - (len(set(r)) if reserve else 0)
        if cap < 0:
            return None, None
        G.add_edge(n + k, SINK, capacity=cap)
        for i in sorted(set(r)):
            G.add_edge(i, n + k)  # no capacity attribute: unbounded
    return G, need


def allocate(routes, d, Q, positive: bool):
    """Delivered quantities satisfying demands and capacities, or None.

    positive=False: q_ik >= 0 (first statement of the Observation).
    positive=True : integer q_ik >= 1 (second statement).
    Returns {(k, i): q} with k the route index.
    """
    G, need = _flow_network(routes, d, Q, reserve=positive)
    if G is None:
        return None
    value, flow = nx.maximum_flow(G, SOURCE, SINK)
    if abs(value - need) > 1e-6:
        return None
    n = len(d)
    q = {}
    for k, (_, r) in enumerate(routes):
        for i in set(r):
            q[(k, i)] = flow[i][n + k] + (1 if positive else 0)
    return q


def positive_continuous(routes, d, Q) -> bool:
    """True if continuous quantities q_ik > 0 exist (LP: maximize min q_ik)."""
    import numpy as np
    from scipy.optimize import linprog

    arcs = [(i, k) for k, (_, r) in enumerate(routes) for i in set(r)]
    n = len(arcs)
    c = np.zeros(n + 1)
    c[-1] = -1.0
    A_eq = np.zeros((len(d), n + 1))
    for a, (i, _) in enumerate(arcs):
        A_eq[i, a] = 1.0
    A_ub = np.zeros((len(routes) + n, n + 1))
    b_ub = np.zeros(len(routes) + n)
    for a, (_, k) in enumerate(arcs):
        A_ub[k, a] = 1.0
    b_ub[: len(routes)] = Q
    for a in range(n):
        A_ub[len(routes) + a, a] = -1.0
        A_ub[len(routes) + a, -1] = 1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=list(d),
                  bounds=[(0, None)] * (n + 1), method="highs")
    return res.status == 0 and -res.fun > 1e-7


def check_routes(routes, ins: dict) -> dict:
    """Structural checks plus the Observation, for routes without quantities."""
    used = [(d, r) for d, r in routes if r]
    K, n = ins["K"], ins["n"]
    covered = {i for _, r in used for i in r}
    out = {
        "n_routes": len(used),
        "too_many_routes": len(used) > K,
        "too_few_routes": len(used) < K,
        "unserved": n - len(covered & set(range(n))),
        "repeated": any(len(r) != len(set(r)) for _, r in used),
        "index_error": any(i < 0 or i >= n for _, r in used for i in r),
    }
    if out["index_error"]:
        out.update(flow_ok=False, positive_ok=False, quantities=None)
        return out
    q0 = allocate(used, ins["d"], ins["Q"], positive=False)
    q1 = allocate(used, ins["d"], ins["Q"], positive=True) if q0 is not None else None
    out["flow_ok"] = q0 is not None
    out["positive_ok"] = q1 is not None
    out["quantities"] = q1
    out["feasible"] = (not out["too_many_routes"] and not out["too_few_routes"]
                       and out["unserved"] == 0 and not out["repeated"]
                       and out["positive_ok"])
    return out


def consistent(reported: float, recomputed: float) -> bool:
    return abs(reported - recomputed) <= REL_TOL * max(1.0, abs(recomputed))


def solution_record(routes, quantities, ins):
    """JSON-friendly solution with 1-based identifiers and delivered quantities."""
    used = [(d, r) for d, r in routes if r]
    total, latency, opening, open_depots = objective(used, ins)
    vehicles = []
    for k, (d, r) in enumerate(used):
        vehicles.append({
            "vehicle": k + 1,
            "depot": d + 1,
            "visits": [{"customer": i + 1, "quantity": quantities[(k, i)]} for i in r],
        })
    return {"cost": total, "routing_latency": latency, "opening_cost": opening,
            "open_depots": [h + 1 for h in open_depots], "vehicles": vehicles}


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=1), encoding="utf-8")
