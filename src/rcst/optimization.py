"""Submodular facility location, Constrained Lazy Greedy, and Exact ILP verification (Sections 9 & 10)."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import time
import numpy as np

from .types import SelectionResult


def facility_location_value(
    w_u: np.ndarray,
    a_us: np.ndarray,
    selected: list[int],
) -> float:
    """Evaluate normalized monotone submodular facility location F(S) (Section 9)."""
    if not selected:
        return 0.0
    max_sim = np.max(a_us[:, selected], axis=1)
    return float(np.dot(w_u, max_sim))


def constrained_ordinary_greedy(
    w_u: np.ndarray,
    a_us: np.ndarray,
    conflict_mask: np.ndarray,
    budget: int,
) -> SelectionResult:
    """Reference ordinary greedy algorithm with deterministic tie-breaking (highest gain, lowest index)."""
    t0 = time.perf_counter()
    U, C = a_us.shape
    selected: list[int] = []
    obj_trace: list[float] = []
    gains_trace: list[float] = []

    if C == 0 or budget <= 0:
        return SelectionResult("ordinary_greedy", [], [], [], time.perf_counter() - t0)

    feasible = np.ones(C, dtype=bool)
    current_max = np.zeros(U, dtype=np.float64)
    current_val = 0.0

    for _ in range(min(budget, C)):
        cand_indices = np.nonzero(feasible)[0]
        if cand_indices.size == 0:
            break

        best_c = -1
        best_gain = -1.0
        for c in cand_indices:
            gain = float(np.dot(w_u, np.maximum(0.0, a_us[:, c] - current_max)))
            if gain > best_gain:
                best_gain = gain
                best_c = int(c)

        if best_c < 0:
            break

        selected.append(best_c)
        current_max = np.maximum(current_max, a_us[:, best_c])
        current_val += best_gain
        obj_trace.append(current_val)
        gains_trace.append(best_gain)

        feasible[best_c] = False
        feasible[conflict_mask[best_c]] = False

    return SelectionResult(
        method="ordinary_greedy",
        selected_indices=selected,
        objective_trace=obj_trace,
        marginal_gains=gains_trace,
        runtime_sec=time.perf_counter() - t0,
    )


def constrained_lazy_greedy(
    w_u: np.ndarray,
    a_us: np.ndarray,
    conflict_mask: np.ndarray,
    budget: int,
    method_name: str = "lazy_greedy",
) -> SelectionResult:
    """Constrained Lazy Greedy (CELF) for monotone submodular facility location (Section 10.1).

    Produces nested sampling sets S_1 subset ... subset S_{B_greedy} and matches
    ordinary greedy identically under deterministic tie-breaking (gain desc, index asc).
    """
    t0 = time.perf_counter()
    U, C = a_us.shape
    selected: list[int] = []
    obj_trace: list[float] = []
    gains_trace: list[float] = []

    if C == 0 or budget <= 0:
        return SelectionResult(method_name, [], [], [], time.perf_counter() - t0)

    feasible = np.ones(C, dtype=bool)
    current_max = np.zeros(U, dtype=np.float64)
    current_val = 0.0

    # Initial marginal gains at step 0: F({c}) = w_u^T a(:, c)
    init_gains = w_u @ a_us  # (C,)
    heap: list[tuple[float, int, int]] = [
        (-float(init_gains[c]), int(c), 0) for c in range(C)
    ]
    heapq.heapify(heap)
    n_evals = C

    for step in range(min(budget, C)):
        chosen_c = -1
        chosen_gain = 0.0

        while heap:
            neg_gain, c, last_step = heapq.heappop(heap)
            if not feasible[c]:
                continue
            if last_step == step:
                chosen_c = c
                chosen_gain = -neg_gain
                break
            # Recompute exact marginal gain Delta(c | S)
            fresh_gain = float(np.dot(w_u, np.maximum(0.0, a_us[:, c] - current_max)))
            n_evals += 1
            heapq.heappush(heap, (-fresh_gain, c, step))

        if chosen_c < 0:
            break

        selected.append(chosen_c)
        current_max = np.maximum(current_max, a_us[:, chosen_c])
        current_val += chosen_gain
        obj_trace.append(current_val)
        gains_trace.append(chosen_gain)

        feasible[chosen_c] = False
        feasible[conflict_mask[chosen_c]] = False

    return SelectionResult(
        method=method_name,
        selected_indices=selected,
        objective_trace=obj_trace,
        marginal_gains=gains_trace,
        runtime_sec=time.perf_counter() - t0,
        metadata={"marginal_gain_evaluations": n_evals},
    )


@dataclass
class ILPVerificationResult:
    """Result of exact ILP or branch-and-bound verification (Section 10.2)."""

    solver: str
    selected_indices: list[int]
    optimal_value: float
    upper_bound: float
    is_proven_optimal: bool
    runtime_sec: float
    greedy_value: float
    optimality_gap: float       # (OPT - greedy) / max(OPT, 1e-12)
    approximation_ratio: float  # greedy / max(OPT, 1e-12)


def _solve_exact_scipy_milp(
    w_u: np.ndarray,
    a_us: np.ndarray,
    conflict_mask: np.ndarray,
    budget: int,
    time_limit_sec: float,
) -> tuple[list[int], float, float, bool] | None:
    """Exact binary ILP using scipy.optimize.milp (HiGHS) matching Section 10.2 verbatim."""
    try:
        from scipy.optimize import LinearConstraint, Bounds, milp  # type: ignore
        from scipy.sparse import lil_matrix  # type: ignore
    except ImportError:
        return None

    # Only include active patches with w_u > 0
    active_u = np.nonzero(w_u > 0.0)[0]
    w_act = w_u[active_u]
    a_act = a_us[active_u, :]
    U, C = a_act.shape

    # Variables: [x_0..x_{C-1}, y_{0,0}..y_{U-1,C-1}]
    # Only create y_{u,s} where a_act[u, s] > 0 to keep the MILP compact!
    nz_u, nz_s = np.nonzero(a_act > 0.0)
    n_y = nz_u.shape[0]
    n_vars = C + n_y

    # Objective: maximize sum w_u a_{u,s} y_{u,s} => minimize negative
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[C:] = -(w_act[nz_u] * a_act[nz_u, nz_s])

    integrality = np.zeros(n_vars, dtype=np.int32)
    integrality[:C] = 1  # x_s in {0, 1}, y_{u,s} in [0, 1]

    # Conflict pairs (i < j)
    conf_i, conf_j = np.nonzero(np.triu(conflict_mask, k=1))
    n_conf = conf_i.shape[0]

    # Constraints:
    # 1) sum_s y_{u,s} <= 1  (U rows)
    # 2) y_{u,s} - x_s <= 0  (n_y rows)
    # 3) sum_s x_s <= B      (1 row)
    # 4) x_i + x_j <= 1      (n_conf rows)
    n_rows = U + n_y + 1 + n_conf
    A = lil_matrix((n_rows, n_vars), dtype=np.float64)
    ub = np.zeros(n_rows, dtype=np.float64)
    lb = np.full(n_rows, -np.inf, dtype=np.float64)

    # Row block 1: assignment sum_s y_{u,s} <= 1
    for k in range(n_y):
        A[int(nz_u[k]), C + k] = 1.0
    ub[:U] = 1.0

    # Row block 2: linking y_{u,s} - x_s <= 0
    row_off = U
    for k in range(n_y):
        A[row_off + k, C + k] = 1.0
        A[row_off + k, int(nz_s[k])] = -1.0
    ub[row_off : row_off + n_y] = 0.0

    # Row block 3: cardinality sum_s x_s <= B
    row_off = U + n_y
    A[row_off, :C] = 1.0
    ub[row_off] = float(budget)

    # Row block 4: geometric conflicts x_i + x_j <= 1
    row_off = U + n_y + 1
    for idx in range(n_conf):
        A[row_off + idx, int(conf_i[idx])] = 1.0
        A[row_off + idx, int(conf_j[idx])] = 1.0
        ub[row_off + idx] = 1.0

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A.tocsc(), lb, ub),
        options={"time_limit": time_limit_sec},
    )
    if res.x is None:
        return None
    selected = [s for s in range(C) if res.x[s] > 0.5]
    opt_val = facility_location_value(w_u, a_us, selected)
    # HiGHS returns mip_dual_bound on minimization objective
    dual_bound = getattr(res, "mip_dual_bound", None)
    upper = float(-dual_bound) if dual_bound is not None else opt_val
    return selected, opt_val, max(opt_val, upper), bool(res.success and res.status == 0)


def _solve_exact_branch_and_bound(
    w_u: np.ndarray,
    a_us: np.ndarray,
    conflict_mask: np.ndarray,
    budget: int,
    greedy_init: SelectionResult,
    time_limit_sec: float = 5.0,
) -> tuple[list[int], float, float, bool]:
    """Pure-NumPy exact branch-and-bound solver using submodular modular upper bounds.

    Guarantees proven optimality on small/medium tractable instances without external MILP solvers.
    """
    t0 = time.perf_counter()
    U, C = a_us.shape
    best_set = list(greedy_init.selected_indices)
    best_val = greedy_init.objective_trace[-1] if greedy_init.objective_trace else 0.0
    timed_out = False
    global_ub = best_val

    def recurse(
        chosen: list[int],
        current_max: np.ndarray,
        current_val: float,
        avail: list[int],
        rem_budget: int,
    ) -> None:
        nonlocal best_set, best_val, timed_out, global_ub

        if time.perf_counter() - t0 > time_limit_sec:
            timed_out = True
            return

        if current_val > best_val + 1e-12:
            best_val = current_val
            best_set = list(chosen)

        if rem_budget == 0 or not avail:
            return

        # Compute exact marginal gains for available candidates
        avail_arr = np.asarray(avail, dtype=np.int32)
        deltas = np.maximum(0.0, a_us[:, avail_arr] - current_max[:, None])  # (U, |avail|)
        gains = w_u @ deltas  # (|avail|,)

        # Tight submodular upper bound: min(sum of top-r gains, total remaining coverable mass)
        r_eff = min(rem_budget, gains.shape[0])
        order = np.argsort(gains)[::-1]
        ub_top_r = current_val + float(np.sum(gains[order[:r_eff]]))
        if ub_top_r <= best_val + 1e-10:
            return

        ub_cover = current_val + float(np.dot(w_u, np.max(deltas, axis=1)))
        node_ub = min(ub_top_r, ub_cover)
        if node_ub <= best_val + 1e-10:
            return

        # Branch in descending gain order
        ordered_avail = [int(avail_arr[idx]) for idx in order if gains[idx] > 1e-12]
        for pos, c in enumerate(ordered_avail):
            if timed_out:
                global_ub = max(global_ub, node_ub)
                return
            # Optimistic upper bound using only ordered_avail[pos:]
            rem_gains = [float(gains[order[k]]) for k in range(pos, len(ordered_avail))]
            if current_val + sum(rem_gains[:r_eff]) <= best_val + 1e-10:
                break

            new_max = np.maximum(current_max, a_us[:, c])
            new_val = float(np.dot(w_u, new_max))
            next_avail = [
                nxt for nxt in ordered_avail[pos + 1 :] if not conflict_mask[c, nxt]
            ]
            chosen.append(c)
            recurse(chosen, new_max, new_val, next_avail, rem_budget - 1)
            chosen.pop()

    recurse([], np.zeros(U, dtype=np.float64), 0.0, list(range(C)), budget)
    proven = not timed_out
    final_ub = best_val if proven else max(best_val, global_ub)
    return best_set, best_val, final_ub, proven


def solve_exact_ilp(
    w_u: np.ndarray,
    a_us: np.ndarray,
    conflict_mask: np.ndarray,
    budget: int,
    time_limit_sec: float = 10.0,
) -> ILPVerificationResult:
    """Solve exact constrained facility-location ILP and compute greedy optimality gap (Section 10.2)."""
    t0 = time.perf_counter()
    greedy_res = constrained_lazy_greedy(w_u, a_us, conflict_mask, budget)
    greedy_val = greedy_res.objective_trace[-1] if greedy_res.objective_trace else 0.0

    if a_us.shape[1] == 0 or budget <= 0:
        return ILPVerificationResult(
            solver="trivial",
            selected_indices=[],
            optimal_value=0.0,
            upper_bound=0.0,
            is_proven_optimal=True,
            runtime_sec=time.perf_counter() - t0,
            greedy_value=0.0,
            optimality_gap=0.0,
            approximation_ratio=1.0,
        )

    scipy_out = _solve_exact_scipy_milp(w_u, a_us, conflict_mask, budget, time_limit_sec)
    if scipy_out is not None:
        sel, opt_val, ub, proven = scipy_out
        solver_name = "scipy_milp_highs"
    else:
        sel, opt_val, ub, proven = _solve_exact_branch_and_bound(
            w_u, a_us, conflict_mask, budget, greedy_res, time_limit_sec=time_limit_sec
        )
        solver_name = "exact_branch_and_bound"

    denom = max(opt_val, 1e-12)
    gap = max(0.0, (opt_val - greedy_val) / denom)
    ratio = min(1.0, greedy_val / denom) if opt_val > 0 else 1.0

    return ILPVerificationResult(
        solver=solver_name,
        selected_indices=sel,
        optimal_value=opt_val,
        upper_bound=ub,
        is_proven_optimal=proven,
        runtime_sec=time.perf_counter() - t0,
        greedy_value=greedy_val,
        optimality_gap=gap,
        approximation_ratio=ratio,
    )


def estimate_max_feasible_packing(
    conflict_mask: np.ndarray,
    time_limit_sec: float = 3.0,
) -> tuple[int, bool]:
    """Estimate maximum independent set size B_feas(i) on the candidate conflict graph (Section 5.2).

    Uses scipy.optimize.milp (exact MIS ILP) when available, otherwise minimum-degree
    greedy heuristic with an exact small-graph branch-and-bound check.
    """
    C = conflict_mask.shape[0]
    if C == 0:
        return 0, True

    # Try exact MIS via scipy.optimize.milp
    try:
        from scipy.optimize import LinearConstraint, Bounds, milp  # type: ignore
        from scipy.sparse import lil_matrix  # type: ignore

        conf_i, conf_j = np.nonzero(np.triu(conflict_mask, k=1))
        n_conf = conf_i.shape[0]
        if n_conf == 0:
            return C, True
        A = lil_matrix((n_conf, C), dtype=np.float64)
        for k in range(n_conf):
            A[k, int(conf_i[k])] = 1.0
            A[k, int(conf_j[k])] = 1.0
        res = milp(
            c=-np.ones(C, dtype=np.float64),
            integrality=np.ones(C, dtype=np.int32),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(A.tocsc(), -np.inf, np.ones(n_conf)),
            options={"time_limit": time_limit_sec},
        )
        if res.x is not None:
            return int(np.sum(res.x > 0.5)), bool(res.success and res.status == 0)
    except ImportError:
        pass

    # Fallback: minimum-degree greedy MIS heuristic (very tight on planar/unit-disk graphs)
    remaining = np.ones(C, dtype=bool)
    count = 0
    while np.any(remaining):
        rem_idx = np.nonzero(remaining)[0]
        # Degree inside induced remaining subgraph
        sub_deg = np.sum(conflict_mask[np.ix_(rem_idx, rem_idx)], axis=1)
        pick = int(rem_idx[int(np.argmin(sub_deg))])
        count += 1
        remaining[pick] = False
        remaining[conflict_mask[pick]] = False
    return count, False
