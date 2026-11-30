"""Corrected and enhanced ILS for the latency location-routing problem.

Routes store (customer, delivered_quantity) visits.  The objective is the sum
of arrival times plus the fixed costs of depots used by at least one vehicle.
Each customer can appear at most once in a given vehicle route, consistently
with the MILP formulation. The implementation is self-contained and reproducible.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import itertools
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path


EPS = 1e-8


@dataclass
class Instance:
    name: str
    O: list[list[float]]
    C: list[list[float]]
    fixed: list[float]
    demand: list[float]
    vehicles: int
    capacity: float


@dataclass
class Solution:
    depots: list[int]
    routes: list[list[tuple[int, float]]]
    cost: float = math.inf


@dataclass(frozen=True)
class ILSConfig:
    """Search-control parameters; defaults reproduce Enhanced ILS v2."""
    construction_noise: float = 0.25
    insertion_noise: float = 0.05
    temperature_factor: float = 0.01
    cooling: float = 0.97
    depot_probability: float = 0.20
    strength_step: int = 10
    max_strength: int = 5
    restart_threshold: int = 25
    acceptance: str = "sa"
    interroute_search: bool = True
    # Additional neighbourhoods (off by default so the published configuration
    # is reproduced exactly).  ``relocate_search`` moves one visit between
    # routes, merging it into an existing visit of the same customer when
    # possible; ``depot_search`` reassigns a vehicle to the depot that
    # minimises latency plus opening cost.
    relocate_search: bool = False
    depot_search: bool = False
    # "exchange": the original random exchange, which is simply skipped when
    # the capacities do not allow it.  "split_exchange": the visit that does
    # not fit is delivered partially and its remainder stays in the origin
    # route as a split, so the perturbation always changes the solution.
    perturbation: str = "exchange"
    # "ruin_recreate": remove a random customer and its nearest neighbours
    # (2 to ``ruin_size`` customers) and reinsert them with the split-aware
    # insertion rule, choosing uniformly among the ``recreate_rcl`` cheapest
    # insertion options.  Always feasible.
    ruin_size: int = 6
    recreate_rcl: int = 3
    # Fast exchange: exchange two customer-quantity pairs, each inserted at its
    # cheapest position, priced without reoptimizing the routes (they are
    # reoptimized only when the move is accepted).  When one pair does not
    # fit, only the part that fits is exchanged and the remainder stays in
    # its origin route, so tight capacities never block the neighbourhood.
    fast_exchange: bool = False

    def __post_init__(self):
        if not 0.0 <= self.construction_noise <= 1.0:
            raise ValueError("construction_noise must be in [0,1]")
        if not 0.0 <= self.insertion_noise <= 1.0:
            raise ValueError("insertion_noise must be in [0,1]")
        if self.temperature_factor <= 0.0:
            raise ValueError("temperature_factor must be positive")
        if not 0.0 < self.cooling <= 1.0:
            raise ValueError("cooling must be in (0,1]")
        if not 0.0 <= self.depot_probability <= 1.0:
            raise ValueError("depot_probability must be in [0,1]")
        if self.strength_step < 1 or self.max_strength < 1:
            raise ValueError("perturbation parameters must be positive")
        if self.restart_threshold < 1:
            raise ValueError("restart_threshold must be positive")
        if self.acceptance not in {"sa", "greedy"}:
            raise ValueError("acceptance must be 'sa' or 'greedy'")
        if self.perturbation not in {"exchange", "split_exchange", "ruin_recreate"}:
            raise ValueError("perturbation must be 'exchange', 'split_exchange' "
                             "or 'ruin_recreate'")
        if self.ruin_size < 2:
            raise ValueError("ruin_size must be at least 2")
        if self.recreate_rcl < 1:
            raise ValueError("recreate_rcl must be positive")


def load_instance(path: str | Path) -> Instance:
    path = Path(path)
    spec = importlib.util.spec_from_file_location("llrp_instance", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return Instance(path.stem, module.O, module.C, module.hc, module.d,
                    module.K, module.Q)


def route_cost(route, depot, ins):
    """Latency of a route; quantities do not alter a visit's arrival time."""
    total = 0.0
    remaining = len(route)
    previous = None
    for customer, _ in route:
        distance = ins.O[depot][customer] if previous is None else ins.C[previous][customer]
        total += remaining * distance
        remaining -= 1
        previous = customer
    return total


def open_depots(sol):
    """Depots assigned to at least one nonempty route."""
    return {d for d, r in zip(sol.depots, sol.routes) if r}


def objective(sol, ins):
    routing = sum(route_cost(r, d, ins) for r, d in zip(sol.routes, sol.depots))
    return routing + sum(ins.fixed[d] for d in open_depots(sol))


# ---------------------------------------------------------------------------
# O(1) move evaluation for the latency objective.
#
# For a route c_1..c_n served from depot d let A[k] be the arrival time at
# c_k (A[0] = 0 at the depot) and S[k] = A[1] + ... + A[k], so the route
# latency is S[n].  Any move (insertion, reinsertion, swap) turns the route
# into a concatenation of a few blocks of consecutive original visits plus one
# or two relocated visits.  A block of visits a..b whose first visit now
# arrives at time A[a] + delta contributes (S[b] - S[a-1]) + (b-a+1) * delta,
# because every arrival in the block shifts by the same delta.  Hence the new
# latency needs only prefix lookups and three or four distance lookups, and
# the O(n) rebuild of the original implementation is avoided.
# ---------------------------------------------------------------------------

def _prefix_arrays(route, depot, ins):
    """Return (customers, A, S) with 1-based indexing and a depot sentinel."""
    n = len(route)
    customers = [None] * (n + 1)
    A = [0.0] * (n + 1)
    S = [0.0] * (n + 1)
    C = ins.C
    previous = None
    for k in range(1, n + 1):
        customer = route[k - 1][0]
        customers[k] = customer
        A[k] = A[k - 1] + (ins.O[depot][customer] if previous is None
                           else C[previous][customer])
        S[k] = S[k - 1] + A[k]
        previous = customer
    return customers, A, S


# The closed-form values agree with an explicit rebuild to roughly 1e-9, but
# benchmark instances with integer coordinates produce many exact ties between
# candidate moves, and a tie can be rounded either way.  Whenever a comparison
# falls inside this window the candidates are re-evaluated with the explicit
# rebuild of the original implementation, so every decision (and therefore
# every published result) is reproduced exactly.  Fallbacks are rare, so the
# cost is negligible.
TIE = 1e-5


def best_position(route, visit, depot, ins):
    """Cheapest insertion position of ``visit``; O(1) per candidate position.

    Returns the exact (rebuild-computed) latency increase and the position.
    """
    n = len(route)
    cust, A, S = _prefix_arrays(route, depot, ins)
    C = ins.C
    v = visit[0]
    Cv = C[v]
    old_estimate = S[n]
    old_exact = route_cost(route, depot, ins)
    exact = lambda p: route_cost(route[:p] + [visit] + route[p:], depot, ins) - old_exact
    best_est, best_p, best_exact = math.inf, 0, None
    for p in range(n + 1):
        arrival = A[p] + (ins.O[depot][v] if p == 0 else C[cust[p]][v])
        value = S[p] + arrival
        if p < n:
            shift = arrival + Cv[cust[p + 1]] - A[p + 1]
            value += (S[n] - S[p]) + (n - p) * shift
        delta = value - old_estimate
        if delta < best_est - TIE:
            best_est, best_p, best_exact = delta, p, None
        elif delta < best_est + TIE:
            if best_exact is None:
                best_exact = exact(best_p)
            candidate = exact(p)
            if candidate < best_exact:
                best_est, best_p, best_exact = delta, p, candidate
    if best_exact is None:
        best_exact = exact(best_p)
    return best_exact, best_p


def consolidate_route(route):
    """Merge all quantities for a customer into its first route occurrence.

    Consolidation preserves the route load and demand satisfaction while
    enforcing the MILP condition that a customer has at most one position in a
    vehicle route. Removing a repeated visit cannot increase metric route cost.
    """
    quantities = {}
    order = []
    for customer, quantity in route:
        if customer not in quantities:
            quantities[customer] = 0.0
            order.append(customer)
        quantities[customer] += quantity
    return [(customer, quantities[customer]) for customer in order]


def route_has_duplicates(route):
    customers = [customer for customer, _ in route]
    return len(customers) != len(set(customers))


def improve_route(route, depot, ins):
    """Best-improvement reinsertion and swap until a local optimum.

    Every move is priced in O(1) from prefix arrays; the scanning order
    and tie-breaking match the original list-rebuilding implementation, so the
    same local optimum is reached.
    """
    route = consolidate_route(route)
    n = len(route)
    if n < 2:
        return route
    C = ins.C
    Od = ins.O[depot]
    while True:
        cust, A, S = _prefix_arrays(route, depot, ins)
        Sn = S[n]
        # ``base`` is the rebuild value, as in the original; ``best_cost``
        # holds the O(1) estimate of the incumbent move and ``best_exact`` its
        # rebuild value, computed only when a comparison is close.
        base = route_cost(route, depot, ins)
        best_cost, best_move, best_exact = base, None, base
        # Reinsertion of the visit at 1-based position I.  The scanning order
        # (target positions before I, then after I, both ascending) matches
        # the original 0-based (i, j) loops, so ties resolve identically.
        for I in range(1, n + 1):
            cI = cust[I]
            CI = C[cI]
            # Suffix I+1..n once c_I is removed; needed when moving earlier.
            if I < n:
                after = cust[I + 1]
                if I == 1:
                    gap_removed = Od[after] - A[I + 1]
                else:
                    gap_removed = A[I - 1] + C[cust[I - 1]][after] - A[I + 1]
            # Move earlier: place c_I right after position p (p = 0 is the depot).
            for p in range(I - 1):
                arrival = A[p] + (Od[cI] if p == 0 else C[cust[p]][cI])
                shift = arrival + CI[cust[p + 1]] - A[p + 1]
                value = S[p] + arrival + (S[I - 1] - S[p]) + (I - 1 - p) * shift
                if I < n:
                    value += (Sn - S[I]) + (n - I) * (shift + gap_removed)
                if value + EPS < best_cost - TIE:
                    best_cost, best_move, best_exact = value, ("move", I - 1, p), None
                elif value + EPS < best_cost + TIE:
                    best_cost, best_move, best_exact = _settle_tie(
                        route, depot, ins, value, best_cost, best_move, best_exact,
                        ("move", I - 1, p))
            # Move later: place c_I right after position J (J > I).
            if I < n:
                shift = gap_removed
                for J in range(I + 1, n + 1):
                    cJ = cust[J]
                    arrival = A[J] + shift + C[cJ][cI]
                    value = S[I - 1] + (S[J] - S[I]) + (J - I) * shift + arrival
                    if J < n:
                        shift2 = arrival + CI[cust[J + 1]] - A[J + 1]
                        value += (Sn - S[J]) + (n - J) * shift2
                    if value + EPS < best_cost - TIE:
                        best_cost, best_move, best_exact = value, ("move", I - 1, J - 1), None
                    elif value + EPS < best_cost + TIE:
                        best_cost, best_move, best_exact = _settle_tie(
                            route, depot, ins, value, best_cost, best_move, best_exact,
                            ("move", I - 1, J - 1))
        # Swap of the visits at 1-based positions I < J.
        for I in range(1, n):
            cI = cust[I]
            CI = C[cI]
            head = S[I - 1]
            for J in range(I + 1, n + 1):
                cJ = cust[J]
                CJ = C[cJ]
                arrival1 = A[I - 1] + (Od[cJ] if I == 1 else C[cust[I - 1]][cJ])
                if J > I + 1:
                    shift = arrival1 + CJ[cust[I + 1]] - A[I + 1]
                    value = (head + arrival1 + (S[J - 1] - S[I])
                             + (J - 1 - I) * shift)
                    arrival2 = A[J - 1] + shift + C[cust[J - 1]][cI]
                else:
                    value = head + arrival1
                    arrival2 = arrival1 + CJ[cI]
                value += arrival2
                if J < n:
                    shift2 = arrival2 + CI[cust[J + 1]] - A[J + 1]
                    value += (Sn - S[J]) + (n - J) * shift2
                if value + EPS < best_cost - TIE:
                    best_cost, best_move, best_exact = value, ("swap", I - 1, J - 1), None
                elif value + EPS < best_cost + TIE:
                    best_cost, best_move, best_exact = _settle_tie(
                        route, depot, ins, value, best_cost, best_move, best_exact,
                        ("swap", I - 1, J - 1))
        if best_move is None:
            return route
        route = _apply_move(route, best_move)


def _settle_tie(route, depot, ins, value, best_cost, best_move, best_exact, move):
    """Decide a near-tie between the incumbent move and ``move`` exactly.

    Both routes are rebuilt and compared with the original rule
    ``rebuilt(move) + EPS < rebuilt(incumbent)``.  ``best_exact`` caches the
    incumbent's rebuilt value (None when not yet computed).
    """
    if best_exact is None:
        best_exact = route_cost(_apply_move(route, best_move), depot, ins)
    exact = route_cost(_apply_move(route, move), depot, ins)
    if exact + EPS < best_exact:
        return value, move, exact
    return best_cost, best_move, best_exact


def _apply_move(route, move):
    """Route after a reinsertion ("move", i, j) or a swap ("swap", i, j)."""
    if move is None:
        return route
    kind, i, j = move
    if kind == "move":
        reduced = route[:i] + route[i + 1:]
        return reduced[:j] + [route[i]] + reduced[j:]
    route = list(route)
    route[i], route[j] = route[j], route[i]
    return route


def construct(ins, rng, randomized=True, config=None):
    """Randomized split-aware parallel insertion construction."""
    config = config or ILSConfig()
    # One initial vehicle per selected depot; remaining vehicle depots are chosen
    # by insertion cost.  Testing all singleton depots guarantees a broad location start.
    candidates = []
    depot_sets = [(d,) for d in range(len(ins.O))]
    if len(ins.O) <= 10:
        depot_sets += list(itertools.combinations(range(len(ins.O)), 2))
    for open_depots in depot_sets:
        depots = list(open_depots)
        while len(depots) < ins.vehicles:
            depots.append(rng.choice(open_depots))
        rng.shuffle(depots)
        routes = [[] for _ in range(ins.vehicles)]
        residual = [ins.capacity] * ins.vehicles
        customers = list(range(len(ins.demand)))
        # Large and remote customers first, with randomized keys for multi-start diversity.
        score = lambda c: (ins.demand[c] * min(ins.O[d][c] for d in open_depots)
                           * (rng.uniform(1.0 - config.construction_noise,
                                          1.0 + config.construction_noise)
                              if randomized else 1.0))
        customers.sort(key=score, reverse=True)
        feasible = True
        for customer in customers:
            remaining = float(ins.demand[customer])
            while remaining > EPS:
                options = []
                for r in range(ins.vehicles):
                    if residual[r] > EPS:
                        qty = min(remaining, residual[r])
                        delta, pos = best_position(routes[r], (customer, qty), depots[r], ins)
                        noise = (rng.uniform(1.0 - config.insertion_noise,
                                             1.0 + config.insertion_noise)
                                 if randomized else 1.0)
                        options.append((delta * noise, -residual[r], r, pos, qty))
                if not options:
                    feasible = False
                    break
                _, _, r, pos, qty = min(options)
                routes[r].insert(pos, (customer, qty))
                residual[r] -= qty
                remaining -= qty
            if not feasible:
                break
        if feasible:
            routes = [improve_route(consolidate_route(r), d, ins)
                      for r, d in zip(routes, depots)]
            sol = Solution(depots, routes)
            sol.cost = objective(sol, ins)
            candidates.append(sol)
    if not candidates:
        raise ValueError("Instance is infeasible: total vehicle capacity is insufficient")
    return min(candidates, key=lambda s: s.cost)


def _exchange_pass(sol, ins):
    """First improving inter-route exchange of two customer-quantity pairs.

    The two affected routes are reoptimized before the comparison, as in the
    original algorithm.  Returns True when a move was applied.
    """
    # The objective is separable by route and depots never change here, so an
    # exchange is judged on the two affected routes only.  Route latencies and
    # loads are cached per pass instead of being recomputed (and the whole
    # solution deep-copied) for every candidate exchange.
    costs = [route_cost(r, d, ins) for r, d in zip(sol.routes, sol.depots)]
    loads = [sum(q for _, q in r) for r in sol.routes]
    members = [{c for c, _ in r} for r in sol.routes]
    base = objective(sol, ins)   # only used to settle near-ties exactly
    for a in range(len(sol.routes)):
        route_a, load_a = sol.routes[a], loads[a]
        for b in range(a + 1, len(sol.routes)):
            route_b, load_b = sol.routes[b], loads[b]
            current = costs[a] + costs[b]
            for i, va in enumerate(route_a):
                for j, vb in enumerate(route_b):
                    # After the exchange, neither receiving route may
                    # already contain the incoming customer.
                    if vb[0] in members[a] and vb[0] != va[0]:
                        continue
                    if va[0] in members[b] and va[0] != vb[0]:
                        continue
                    if load_a - va[1] + vb[1] > ins.capacity + EPS:
                        continue
                    if load_b - vb[1] + va[1] > ins.capacity + EPS:
                        continue
                    new_a = list(route_a)
                    new_b = list(route_b)
                    new_a[i], new_b[j] = vb, va
                    new_a = improve_route(new_a, sol.depots[a], ins)
                    new_b = improve_route(new_b, sol.depots[b], ins)
                    value = (route_cost(new_a, sol.depots[a], ins)
                             + route_cost(new_b, sol.depots[b], ins))
                    if value + EPS < current + TIE:
                        if value + EPS >= current - TIE:
                            # Near tie: decide on the full objective, as the
                            # original implementation did.
                            trial_routes = list(sol.routes)
                            trial_routes[a], trial_routes[b] = new_a, new_b
                            trial = Solution(sol.depots, trial_routes)
                            if objective(trial, ins) + EPS >= base:
                                continue
                        sol.routes[a], sol.routes[b] = new_a, new_b
                        return True
    return False


def _removal_cost(cust, A, S, n, I, depot, ins):
    """Latency of a route once its visit at 1-based position I is removed."""
    if I == n:
        return S[n - 1]
    after = cust[I + 1]
    if I == 1:
        shift = ins.O[depot][after] - A[2]
    else:
        shift = A[I - 1] + ins.C[cust[I - 1]][after] - A[I + 1]
    return S[I - 1] + (S[n] - S[I]) + (n - I) * shift


def _relocate_pass(sol, ins, reoptimize=True):
    """First improving relocation of one visit into another route.

    A visit (c, q) leaves route a and either merges into an existing visit of
    customer c in route b (no latency is added to b, since quantities do not
    affect arrival times) or is inserted at its cheapest position in b.  Both
    forms are priced in O(1) per candidate.  Vehicle capacity is respected and
    a route is never emptied, so every vehicle stays in use.  Returns the
    predicted objective change of the applied move, or None if none exists.
    """
    K = len(sol.routes)
    loads = [sum(q for _, q in r) for r in sol.routes]
    members = [{c for c, _ in r} for r in sol.routes]
    capacity = ins.capacity
    for a in range(K):
        route_a = sol.routes[a]
        n_a = len(route_a)
        if n_a < 2:
            continue
        depot_a = sol.depots[a]
        cust, A, S = _prefix_arrays(route_a, depot_a, ins)
        for i, (c, q) in enumerate(route_a):
            gain = S[n_a] - _removal_cost(cust, A, S, n_a, i + 1, depot_a, ins)
            for b in range(K):
                if b == a or loads[b] + q > capacity + EPS:
                    continue
                route_b, depot_b = sol.routes[b], sol.depots[b]
                if c in members[b]:
                    delta, pos = -gain, None
                else:
                    added, pos = best_position(route_b, (c, q), depot_b, ins)
                    delta = added - gain
                if delta < -EPS:
                    new_a = route_a[:i] + route_a[i + 1:]
                    new_b = list(route_b)
                    if pos is None:
                        j = next(k for k, (cb, _) in enumerate(new_b) if cb == c)
                        new_b[j] = (c, new_b[j][1] + q)
                    else:
                        new_b.insert(pos, (c, q))
                    if reoptimize:
                        new_a = improve_route(new_a, depot_a, ins)
                        new_b = improve_route(new_b, depot_b, ins)
                    sol.routes[a], sol.routes[b] = new_a, new_b
                    return delta
    return None


def _fast_exchange_pass(sol, ins, reoptimize=True):
    """First improving exchange of two customer-quantity pairs, priced in O(n).

    Visit (ca, qa) of route a and (cb, qb) of route b change routes; each is
    inserted at its cheapest position of the receiving route.  If one of them
    does not fit, only the quantity that fits moves and the remainder stays at
    its original position, so at most one side is truncated and capacity is
    always respected.  Unlike the original exchange, the two routes are
    reoptimized after acceptance rather than for every candidate.  Returns
    the predicted objective change of the applied move, or None.
    """
    K = len(sol.routes)
    capacity = ins.capacity
    costs = [route_cost(r, d, ins) for r, d in zip(sol.routes, sol.depots)]
    loads = [sum(q for _, q in r) for r in sol.routes]
    members = [{c for c, _ in r} for r in sol.routes]
    prefix = [_prefix_arrays(r, d, ins) for r, d in zip(sol.routes, sol.depots)]
    for a in range(K):
        route_a, depot_a, n_a = sol.routes[a], sol.depots[a], len(sol.routes[a])
        cust_a, A_a, S_a = prefix[a]
        for i, (ca, qa) in enumerate(route_a):
            removed_a = _removal_cost(cust_a, A_a, S_a, n_a, i + 1, depot_a, ins)
            minus_a = route_a[:i] + route_a[i + 1:]
            resid_a = capacity - (loads[a] - qa)
            for b in range(a + 1, K):
                if ca in members[b]:
                    continue
                route_b, depot_b, n_b = sol.routes[b], sol.depots[b], len(sol.routes[b])
                cust_b, A_b, S_b = prefix[b]
                current = costs[a] + costs[b]
                for j, (cb, qb) in enumerate(route_b):
                    if cb == ca or cb in members[a]:
                        continue
                    resid_b = capacity - (loads[b] - qb)
                    qb_to_a = min(qb, resid_a)
                    qa_to_b = min(qa, resid_b)
                    if qb_to_a <= EPS or qa_to_b <= EPS:
                        continue
                    # Route a loses (ca, qa), or keeps the part that does not
                    # fit in b at the same position, and receives cb.
                    if qa_to_b < qa - EPS:
                        recv_a = route_a[:i] + [(ca, qa - qa_to_b)] + route_a[i + 1:]
                        base_a = costs[a]
                    else:
                        recv_a, base_a = minus_a, removed_a
                    add_a, pos_a = best_position(recv_a, (cb, qb_to_a), depot_a, ins)
                    # Route b's new latency is at least its latency without
                    # visit j, so prune before pricing the second insertion.
                    removed_b = _removal_cost(cust_b, A_b, S_b, n_b, j + 1, depot_b, ins)
                    if base_a + add_a + removed_b - current >= -EPS:
                        continue
                    if qb_to_a < qb - EPS:
                        recv_b = route_b[:j] + [(cb, qb - qb_to_a)] + route_b[j + 1:]
                        base_b = costs[b]
                    else:
                        recv_b, base_b = route_b[:j] + route_b[j + 1:], removed_b
                    add_b, pos_b = best_position(recv_b, (ca, qa_to_b), depot_b, ins)
                    delta = base_a + add_a + base_b + add_b - current
                    if delta < -EPS:
                        new_a = list(recv_a)
                        new_a.insert(pos_a, (cb, qb_to_a))
                        new_b = list(recv_b)
                        new_b.insert(pos_b, (ca, qa_to_b))
                        if reoptimize:
                            new_a = improve_route(new_a, depot_a, ins)
                            new_b = improve_route(new_b, depot_b, ins)
                        sol.routes[a], sol.routes[b] = new_a, new_b
                        return delta
    return None


def _depot_pass(sol, ins, reoptimize=True):
    """Best reassignment of one vehicle to another depot.

    Only the first arc of a route depends on its depot, so the latency change
    is n * (o(d', c1) - o(d, c1)); the opening-cost change accounts for depots
    that become open or closed.  Returns the predicted objective change of the
    applied move, or None if no reassignment improves the objective.
    """
    usage = {}
    for d, r in zip(sol.depots, sol.routes):
        if r:
            usage[d] = usage.get(d, 0) + 1
    best = (-EPS, None, None)
    for k, (d, route) in enumerate(zip(sol.depots, sol.routes)):
        if not route:
            continue
        n, first = len(route), route[0][0]
        # Leaving d saves its opening cost when this vehicle is its only user.
        base = n * ins.O[d][first] + (ins.fixed[d] if usage[d] == 1 else 0.0)
        for d2 in range(len(ins.O)):
            if d2 == d:
                continue
            delta = n * ins.O[d2][first] - base
            if d2 not in usage:
                delta += ins.fixed[d2]
            if delta < best[0]:
                best = (delta, k, d2)
    delta, k, d2 = best
    if k is None:
        return None
    sol.depots[k] = d2
    if reoptimize:
        sol.routes[k] = improve_route(sol.routes[k], d2, ins)
    return delta


def local_search(sol, ins, config=None):
    """VND: intra-route optimization, then inter-route neighbourhoods.

    Neighbourhoods are tried in order of cost: relocation and depot
    reassignment (both O(1) per candidate) before the exchange move, which
    reoptimizes two routes per candidate.  After any improvement the search
    returns to the first enabled neighbourhood.  With the additional
    neighbourhoods disabled this is exactly the original exchange-only VND.
    """
    config = config or ILSConfig()
    sol = copy.deepcopy(sol)
    sol.routes = [improve_route(r, d, ins) for r, d in zip(sol.routes, sol.depots)]
    while True:
        if config.relocate_search and _relocate_pass(sol, ins) is not None:
            continue
        if config.depot_search and _depot_pass(sol, ins) is not None:
            continue
        if config.fast_exchange and _fast_exchange_pass(sol, ins) is not None:
            continue
        if config.interroute_search and not config.fast_exchange and _exchange_pass(sol, ins):
            continue
        break
    sol.cost = objective(sol, ins)
    return sol


def _split_exchange(routes, a, ia, b, ib, capacity, rng):
    """Exchange visits ia of route a and ib of route b, splitting if needed.

    After a plain exchange at most one route can exceed its capacity (that
    would require both q_b > q_a and q_a > q_b).  The visit that does not fit
    is delivered only up to the residual capacity of the receiving route and
    the remainder stays in its origin route, inserted at a random position, so
    the move is always capacity feasible and always changes the solution.
    """
    (ca, qa), (cb, qb) = routes[a][ia], routes[b][ib]
    if ca == cb:
        # Same customer on both sides: the remainder would duplicate it.
        return False
    la = sum(q for _, q in routes[a])
    lb = sum(q for _, q in routes[b])
    qb_to_a = min(qb, capacity - (la - qa))
    qa_to_b = min(qa, capacity - (lb - qb))
    if qb_to_a <= EPS or qa_to_b <= EPS:
        return False
    routes[a][ia] = (cb, qb_to_a)
    routes[b][ib] = (ca, qa_to_b)
    if qb - qb_to_a > EPS:
        routes[b].insert(rng.randrange(len(routes[b]) + 1), (cb, qb - qb_to_a))
    if qa - qa_to_b > EPS:
        routes[a].insert(rng.randrange(len(routes[a]) + 1), (ca, qa - qa_to_b))
    return True


def _ruin_recreate(candidate, ins, rng, config):
    """Remove a random customer and its nearest neighbours, then reinsert them.

    Every visit of the selected customers is removed (a route keeps its first
    such visit if it would otherwise become empty).  The removed demand is
    reinserted with the construction rule (randomized insertion cost over the
    vehicles with residual capacity, splitting whenever the chosen vehicle
    cannot take the whole remainder), picking uniformly among the
    ``recreate_rcl`` cheapest options so that the perturbation does not simply
    rebuild the local optimum it started from.  The freed capacity guarantees a feasible
    reinsertion; if greedy choices leave no route without the customer, the
    remainder merges into one of its existing visits.
    """
    routes = candidate.routes
    n_customers = len(ins.demand)
    size = rng.randint(2, min(config.ruin_size, n_customers))
    seed = rng.randrange(n_customers)
    chosen = sorted(range(n_customers), key=lambda c: ins.C[seed][c])[:size]
    removed = {c: 0.0 for c in chosen}
    for r, route in enumerate(routes):
        kept, taken = [], []
        for visit in route:
            (taken if visit[0] in removed else kept).append(visit)
        if not kept and taken:
            kept.append(taken.pop(0))
        for c, q in taken:
            removed[c] += q
        routes[r] = kept
    residual = [ins.capacity - sum(q for _, q in r) for r in routes]
    order = [c for c in chosen if removed[c] > EPS]
    rng.shuffle(order)
    for c in order:
        remaining = removed[c]
        while remaining > EPS:
            options = []
            for r in range(ins.vehicles):
                if residual[r] <= EPS or any(cc == c for cc, _ in routes[r]):
                    continue
                qty = min(remaining, residual[r])
                delta, pos = best_position(routes[r], (c, qty), candidate.depots[r], ins)
                noise = rng.uniform(1.0 - config.insertion_noise, 1.0 + config.insertion_noise)
                options.append((delta * noise, -residual[r], r, pos, qty))
            if options:
                options.sort()
                _, _, r, pos, qty = options[rng.randrange(min(config.recreate_rcl, len(options)))]
                routes[r].insert(pos, (c, qty))
            else:
                r = max((r for r in range(ins.vehicles) if residual[r] > EPS),
                        key=lambda r: residual[r])
                qty = min(remaining, residual[r])
                k = next(k for k, (cc, _) in enumerate(routes[r]) if cc == c)
                routes[r][k] = (c, routes[r][k][1] + qty)
            residual[r] -= qty
            remaining -= qty


def perturb(sol, ins, rng, strength, config=None):
    config = config or ILSConfig()
    candidate = copy.deepcopy(sol)
    if config.perturbation == "ruin_recreate":
        for _ in range(strength):
            _ruin_recreate(candidate, ins, rng, config)
            if rng.random() < config.depot_probability:
                r = rng.randrange(ins.vehicles)
                candidate.depots[r] = rng.randrange(len(ins.O))
        candidate.cost = objective(candidate, ins)
        return candidate
    for _ in range(strength):
        a, b = rng.sample(range(ins.vehicles), 2)
        if not candidate.routes[a] or not candidate.routes[b]:
            continue
        ia = rng.randrange(len(candidate.routes[a]))
        ib = rng.randrange(len(candidate.routes[b]))
        va, vb = candidate.routes[a][ia], candidate.routes[b][ib]
        la = sum(q for _, q in candidate.routes[a])
        lb = sum(q for _, q in candidate.routes[b])
        duplicate_in_a = any(c == vb[0] for p, (c, _) in enumerate(candidate.routes[a])
                             if p != ia)
        duplicate_in_b = any(c == va[0] for p, (c, _) in enumerate(candidate.routes[b])
                             if p != ib)
        capacity_feasible = (la - va[1] + vb[1] <= ins.capacity + EPS
                             and lb - vb[1] + va[1] <= ins.capacity + EPS)
        if duplicate_in_a or duplicate_in_b:
            pass
        elif capacity_feasible:
            candidate.routes[a][ia], candidate.routes[b][ib] = vb, va
        elif config.perturbation == "split_exchange":
            _split_exchange(candidate.routes, a, ia, b, ib, ins.capacity, rng)
        # Occasionally alter a vehicle's depot: a genuine location perturbation.
        if rng.random() < config.depot_probability:
            r = rng.randrange(ins.vehicles)
            candidate.depots[r] = rng.randrange(len(ins.O))
    candidate.cost = objective(candidate, ins)
    return candidate


def validate(sol, ins):
    delivered = [0.0] * len(ins.demand)
    errors = []
    if len(sol.routes) != ins.vehicles or len(sol.depots) != ins.vehicles:
        errors.append(f"solution has {len(sol.routes)} routes for {ins.vehicles} vehicles")
    for r, (depot, route) in enumerate(zip(sol.depots, sol.routes)):
        if not 0 <= depot < len(ins.O):
            errors.append(f"route {r} departs from unknown depot {depot}")
        if not route:
            errors.append(f"route {r} is empty: every vehicle must be used")
        load = sum(q for _, q in route)
        if load > ins.capacity + 1e-6:
            errors.append(f"route {r} load {load} > {ins.capacity}")
        customers = [c for c, _ in route]
        repeated = sorted({c for c in customers if customers.count(c) > 1})
        if repeated:
            errors.append(f"route {r} contains repeated customers: {repeated}")
        for c, q in route:
            if c < 0 or c >= len(ins.demand) or q <= 0:
                errors.append(f"invalid visit {(c, q)}")
            else:
                delivered[c] += q
    for c, (got, need) in enumerate(zip(delivered, ins.demand)):
        if abs(got - need) > 1e-6:
            errors.append(f"customer {c}: delivered {got}, demand {need}")
    if all(0 <= d < len(ins.O) for d in sol.depots) and not any(
            "invalid visit" in e for e in errors):
        recomputed = objective(sol, ins)
        if abs(recomputed - sol.cost) > 1e-6:
            errors.append(f"stored cost {sol.cost}, recomputed {recomputed}")
    return errors


def solve(ins, seed=0, iterations=50, time_limit=None, config=None):
    config = config or ILSConfig()
    rng = random.Random(seed)
    started = time.perf_counter()
    current = local_search(construct(ins, rng, config=config), ins, config)
    best = copy.deepcopy(current)
    temperature = max(1.0, config.temperature_factor * current.cost)
    stagnant = 0
    for _ in range(iterations):
        if time_limit and time.perf_counter() - started >= time_limit:
            break
        strength = min(config.max_strength,
                       1 + stagnant // config.strength_step)
        candidate = perturb(current, ins, rng, strength, config=config)
        if candidate.routes == current.routes and candidate.depots == current.depots:
            # The perturbation was infeasible and changed nothing; ``current``
            # is already a VND local optimum, so the descent would return it
            # unchanged.  Skipping it gives identical results.
            candidate = copy.deepcopy(current)
        else:
            candidate = local_search(candidate, ins, config)
        delta = candidate.cost - current.cost
        if delta < -EPS:
            accept = True
        elif config.acceptance == "sa":
            accept = rng.random() < math.exp(-delta / temperature)
        else:
            accept = False
        if accept:
            current = candidate
        if candidate.cost + EPS < best.cost:
            best = copy.deepcopy(candidate)
            stagnant = 0
        else:
            stagnant += 1
        temperature *= config.cooling
        if stagnant >= config.restart_threshold:
            current = local_search(
                construct(ins, rng, config=config), ins, config)
            stagnant = 0
    best.cost = objective(best, ins)
    return best, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("instance")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--time-limit", type=float)
    parser.add_argument("--construction-noise", type=float, default=0.25)
    parser.add_argument("--insertion-noise", type=float, default=0.05)
    parser.add_argument("--temperature-factor", type=float, default=0.01)
    parser.add_argument("--cooling", type=float, default=0.97)
    parser.add_argument("--depot-probability", type=float, default=0.20)
    parser.add_argument("--strength-step", type=int, default=10)
    parser.add_argument("--max-strength", type=int, default=5)
    parser.add_argument("--restart-threshold", type=int, default=25)
    parser.add_argument("--acceptance", choices=("sa", "greedy"), default="sa")
    parser.add_argument("--relocate-search", action="store_true",
                        help="enable the relocate/merge neighbourhood")
    parser.add_argument("--depot-search", action="store_true",
                        help="enable the depot-reassignment neighbourhood")
    parser.add_argument("--perturbation",
                        choices=("exchange", "split_exchange", "ruin_recreate"),
                        default="exchange")
    parser.add_argument("--ruin-size", type=int, default=6)
    parser.add_argument("--recreate-rcl", type=int, default=3)
    parser.add_argument("--fast-exchange", action="store_true",
                        help="price exchanges without reoptimizing; reoptimize on acceptance")
    args = parser.parse_args()
    ins = load_instance(args.instance)
    config = ILSConfig(
        construction_noise=args.construction_noise,
        insertion_noise=args.insertion_noise,
        temperature_factor=args.temperature_factor,
        cooling=args.cooling,
        depot_probability=args.depot_probability,
        strength_step=args.strength_step,
        max_strength=args.max_strength,
        restart_threshold=args.restart_threshold,
        acceptance=args.acceptance,
        relocate_search=args.relocate_search,
        depot_search=args.depot_search,
        perturbation=args.perturbation,
        ruin_size=args.ruin_size,
        recreate_rcl=args.recreate_rcl,
        fast_exchange=args.fast_exchange,
    )
    sol, elapsed = solve(ins, args.seed, args.iterations, args.time_limit, config)
    errors = validate(sol, ins)
    print({"instance": ins.name, "seed": args.seed, "cost": sol.cost,
           "time": elapsed, "open_depots": sorted(set(sol.depots)),
           "valid": not errors, "errors": errors})


if __name__ == "__main__":
    main()
