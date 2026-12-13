"""Pareto optimality, constraint-domination, quality indicators, conflict analysis, and MCDM selection.

All objectives are assumed to be in MINIMIZATION convention.
Implements:
  - Deb's constraint-domination relation & Fast Non-Dominated Sorting (Deb et al., 2002)
  - Crowding distance & front spacing indicator
  - Exact Hypervolume (HV) for M = 2 (sweep) and M <= 5 (exact recursive Fonseca-Fleming / WFG slicing),
    with deterministic scrambled-Sobol' Quasi-Monte-Carlo fallback for M >= 6 or large N
  - Weakly Pareto-compliant Inverted Generational Distance Plus (IGD+, Ishibuchi et al. 2015)
  - Additive epsilon-indicator I_{eps+}
  - Multi-Criteria Decision-Making (MCDM) compromise selectors:
      1. Weighted Utopia-Chebyshev min-max regret design
      2. Maximum hyperplane-reflex Knee-Point design
      3. TOPSIS engineering compromise design
  - Pairwise objective conflict analysis (Spearman rank correlation & antagonism matrix)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import qmc, rankdata


@dataclass
class CompromiseSelection:
    utopia_chebyshev_idx: int       # index within Pareto front array
    knee_point_idx: int             # index within Pareto front array
    topsis_idx: int                 # index within Pareto front array
    utopia_point: np.ndarray        # ideal min per objective across front
    nadir_point: np.ndarray         # worst max per objective across front
    topsis_scores: np.ndarray       # closeness coefficient in [0, 1] for each front member


def is_pareto_efficient(F: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated rows of F (shape N x M, minimization)."""
    pts = np.asarray(F, dtype=float)
    n = pts.shape[0]
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        # Any point j that is <= pts[i] in all objectives and < in at least one dominates i
        dom_i = np.all(pts <= pts[i], axis=1) & np.any(pts < pts[i], axis=1)
        if np.any(dom_i):
            mask[i] = False
        else:
            # Eliminate all points dominated by i immediately
            i_dom = np.all(pts[i] <= pts, axis=1) & np.any(pts[i] < pts, axis=1)
            mask[i_dom] = False
            mask[i] = True
    return mask


def constraint_dominates(f_a: np.ndarray, cv_a: float, f_b: np.ndarray, cv_b: float, tol: float = 1e-9) -> bool:
    """Deb's feasibility-first constraint domination rule."""
    feas_a = cv_a <= tol
    feas_b = cv_b <= tol
    if feas_a and not feas_b:
        return True
    if not feas_a and feas_b:
        return False
    if not feas_a and not feas_b:
        return cv_a < cv_b
    return bool(np.all(f_a <= f_b) and np.any(f_a < f_b))


def non_dominated_sort(F: np.ndarray, CV: Optional[np.ndarray] = None) -> Tuple[List[np.ndarray], np.ndarray]:
    """Fast constraint-aware non-dominated sorting.

    Returns (fronts, ranks) where each element of `fronts` is a 1D integer index array
    and `ranks[i]` in {0, 1, ...} is the front index of solution i.
    """
    pts = np.asarray(F, dtype=float)
    n = pts.shape[0]
    cvs = np.zeros(n, dtype=float) if CV is None else np.maximum(0.0, np.asarray(CV, dtype=float))

    dom_sets: List[List[int]] = [[] for _ in range(n)]
    dom_counts = np.zeros(n, dtype=int)
    ranks = np.full(n, -1, dtype=int)
    front0: List[int] = []

    for p in range(n):
        for q in range(p + 1, n):
            if constraint_dominates(pts[p], cvs[p], pts[q], cvs[q]):
                dom_sets[p].append(q)
                dom_counts[q] += 1
            elif constraint_dominates(pts[q], cvs[q], pts[p], cvs[p]):
                dom_sets[q].append(p)
                dom_counts[p] += 1
        if dom_counts[p] == 0:
            ranks[p] = 0
            front0.append(p)

    fronts: List[np.ndarray] = [np.array(front0, dtype=int)]
    curr = front0
    r = 0
    while curr:
        nxt: List[int] = []
        for p in curr:
            for q in dom_sets[p]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    ranks[q] = r + 1
                    nxt.append(q)
        r += 1
        if nxt:
            fronts.append(np.array(nxt, dtype=int))
        curr = nxt
    return fronts, ranks


def crowding_distance(F_front: np.ndarray) -> np.ndarray:
    """NSGA-II crowding distance for a single front (shape N_f x M)."""
    pts = np.asarray(F_front, dtype=float)
    n, m = pts.shape
    if n <= 2:
        return np.full(n, np.inf)
    dist = np.zeros(n, dtype=float)
    for k in range(m):
        order = np.argsort(pts[:, k])
        f_min, f_max = pts[order[0], k], pts[order[-1], k]
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = f_max - f_min
        if span > 1e-12:
            dist[order[1:-1]] += (pts[order[2:], k] - pts[order[:-2], k]) / span
    return dist


def _hv_exact_2d(pts: np.ndarray, ref: np.ndarray) -> float:
    """Exact O(N log N) sweep hypervolume for M = 2."""
    valid = pts[np.all(pts < ref, axis=1)]
    if len(valid) == 0:
        return 0.0
    valid = valid[is_pareto_efficient(valid)]
    order = np.argsort(valid[:, 0])
    s = valid[order]
    hv = 0.0
    prev_y = float(ref[1])
    for x, y in s:
        if y < prev_y:
            hv += (ref[0] - x) * (prev_y - y)
            prev_y = float(y)
    return float(hv)


def _hv_exact_recursive(pts: np.ndarray, ref: np.ndarray) -> float:
    """Exact recursive dimension-slicing hypervolume (Fonseca-Fleming / WFG slicing) for M >= 2."""
    m = pts.shape[1]
    if m == 1:
        return float(max(0.0, ref[0] - np.min(pts[:, 0])))
    if m == 2:
        return _hv_exact_2d(pts, ref)

    # Sort descending along last coordinate so slices accumulate remaining points monotonically
    order = np.argsort(pts[:, -1])[::-1]
    sorted_pts = pts[order]
    z_vals = np.append(sorted_pts[:, -1], ref[-1])  # wait: sorted descending => ref[-1] > sorted_pts[0, -1]

    # Better: sort ascending along last coordinate: slice k from z_k to z_{k+1} is dominated by prefix [0..k]!
    order_asc = np.argsort(pts[:, -1])
    s_pts = pts[order_asc]
    z_bounds = np.append(s_pts[:, -1], ref[-1])

    hv = 0.0
    active_proj = np.empty((0, m - 1), dtype=float)
    for k in range(len(s_pts)):
        cand = s_pts[k, :-1]
        if len(active_proj) == 0:
            active_proj = cand[None, :]
        else:
            # Keep non-dominated set in (M-1) projection
            if not np.any(np.all(active_proj <= cand, axis=1)):
                keep = ~np.all(cand <= active_proj, axis=1)
                active_proj = np.vstack([active_proj[keep], cand])
        dz = float(z_bounds[k + 1] - z_bounds[k])
        if dz > 1e-15:
            hv += dz * _hv_exact_recursive(active_proj, ref[:-1])
    return float(hv)


def hypervolume(
    F: np.ndarray,
    ref_point: np.ndarray,
    qmc_samples: int = 65536,
    seed: int = 12345,
) -> float:
    """Compute dominated Hypervolume wrt `ref_point` (minimization).

    Uses exact 2D sweep for M=2, exact recursive slicing for M <= 5 & N_eff <= 180,
    and deterministic scrambled-Sobol' Quasi-Monte-Carlo integration inside the tight
    bounding box [ideal, ref_point] for M >= 6 or large fronts.
    """
    pts = np.asarray(F, dtype=float)
    ref = np.asarray(ref_point, dtype=float)
    if pts.ndim == 1:
        pts = pts[None, :]
    valid = pts[np.all(pts < ref, axis=1)]
    if len(valid) == 0:
        return 0.0
    nd = valid[is_pareto_efficient(valid)]
    n_nd, m = nd.shape

    if m <= 2:
        return _hv_exact_Recursive_or_2d(nd, ref)
    if m <= 4 and n_nd <= 220:
        return _hv_exact_recursive(nd, ref)
    if m == 5 and n_nd <= 90:
        return _hv_exact_recursive(nd, ref)

    # Tight bounding-box scrambled Sobol' QMC integration
    ideal = np.min(nd, axis=0)
    box_vol = float(np.prod(ref - ideal))
    if box_vol <= 0.0:
        return 0.0
    sampler = qmc.Sobol(d=m, scramble=True, seed=seed)
    u = sampler.random(qmc_samples)
    samples = ideal + u * (ref - ideal)

    # Batch dominance check to stay cache-friendly
    dominated = np.zeros(qmc_samples, dtype=bool)
    chunk = 4096
    for start in range(0, qmc_samples, chunk):
        end = min(qmc_samples, start + chunk)
        sub = samples[start:end]  # (C, M)
        # sub[c] dominated if exists p in nd s.t. all(nd[p] <= sub[c])
        dom_sub = np.any(np.all(nd[None, :, :] <= sub[:, None, :], axis=2), axis=1)
        dominated[start:end] = dom_sub
    return box_vol * float(np.mean(dominated))


def _hv_exact_Recursive_or_2d(nd: np.ndarray, ref: np.ndarray) -> float:
    if nd.shape[1] == 1:
        return float(max(0.0, ref[0] - np.min(nd[:, 0])))
    return _hv_exact_2d(nd, ref)


def igd_plus(F_approx: np.ndarray, F_ref: np.ndarray) -> float:
    """Weakly Pareto-compliant Inverted Generational Distance Plus (Ishibuchi et al., 2015).

    d^+(r, a) = || max(a - r, 0) ||_2;  IGD+(A, R) = mean_{r in R} min_{a in A} d^+(r, a).
    """
    A = np.asarray(F_approx, dtype=float)
    R = np.asarray(F_ref, dtype=float)
    if len(A) == 0:
        return float("inf")
    diff_plus = np.maximum(0.0, A[None, :, :] - R[:, None, :])  # (|R|, |A|, M)
    dists = np.linalg.norm(diff_plus, axis=2)                   # (|R|, |A|)
    return float(np.mean(np.min(dists, axis=1)))


def additive_epsilon_indicator(F_approx: np.ndarray, F_ref: np.ndarray) -> float:
    """Additive epsilon-indicator I_{eps+}(A, R) = max_{r in R} min_{a in A} max_k (a_k - r_k)."""
    A = np.asarray(F_approx, dtype=float)
    R = np.asarray(F_ref, dtype=float)
    if len(A) == 0:
        return float("inf")
    eps_ra = np.max(A[None, :, :] - R[:, None, :], axis=2)
    return float(np.max(np.min(eps_ra, axis=1)))


def front_spacing(F_front: np.ndarray) -> float:
    """Schott's spacing metric measuring uniformity of nearest-neighbor distances along a front."""
    pts = np.asarray(F_front, dtype=float)
    if len(pts) <= 2:
        return 0.0
    # Normalize each objective to [0, 1] on the front
    lo = np.min(pts, axis=0)
    hi = np.max(pts, axis=0)
    norm_pts = (pts - lo) / np.maximum(hi - lo, 1e-12)
    dmat = np.sum(np.abs(norm_pts[:, None, :] - norm_pts[None, :, :]), axis=2)
    np.fill_diagonal(dmat, np.inf)
    d_min = np.min(dmat, axis=1)
    return float(np.std(d_min))


def select_compromise_designs(
    F_front: np.ndarray,
    weights: Optional[Sequence[float]] = None,
) -> CompromiseSelection:
    """Select engineering compromise designs from a non-dominated Pareto front (minimization)."""
    pts = np.asarray(F_front, dtype=float)
    n, m = pts.shape
    w = np.ones(m, dtype=float) / m if weights is None else np.asarray(weights, dtype=float)
    w = w / np.sum(w)

    utopia = np.min(pts, axis=0)
    nadir = np.max(pts, axis=0)
    span = np.maximum(nadir - utopia, 1e-12)
    norm_f = (pts - utopia) / span  # in [0, 1]^M, 0 = utopia, 1 = nadir

    # 1. Weighted Chebyshev (min-max regret wrt Utopia) + small augmented L1 tie-breaker
    cheb = np.max(w[None, :] * norm_f, axis=1) + 1e-3 * (norm_f @ w)
    idx_cheb = int(np.argmin(cheb))

    # 2. Geometric Knee Point: maximum signed distance below the extreme-point hyperplane sum_k norm_f_k = 1
    # Lower sum_k norm_f_k bulges deepest toward Utopia (0, ..., 0)!
    bulge = np.sum(norm_f, axis=1)
    idx_knee = int(np.argmin(bulge))

    # 3. TOPSIS closeness coefficient
    weighted = norm_f * w[None, :]
    ideal_w = np.min(weighted, axis=0)
    anti_w = np.max(weighted, axis=0)
    d_pos = np.linalg.norm(weighted - ideal_w[None, :], axis=1)
    d_neg = np.linalg.norm(weighted - anti_w[None, :], axis=1)
    topsis = d_neg / np.maximum(d_pos + d_neg, 1e-12)
    idx_topsis = int(np.argmax(topsis))

    return CompromiseSelection(
        utopia_chebyshev_idx=idx_cheb,
        knee_point_idx=idx_knee,
        topsis_idx=idx_topsis,
        utopia_point=utopia,
        nadir_point=nadir,
        topsis_scores=topsis,
    )


def compute_objective_conflict_matrix(
    F_samples: np.ndarray,
    objective_names: Sequence[str],
) -> Dict[str, Any]:
    """Compute Spearman rank correlation rho_{kl} and pairwise conflict index C_{kl} = 0.5 * (1 - rho_{kl}).

    Notice:
      - On the full unconstrained/feasible design sample space, negative correlation rho < 0 indicates inherent global conflict.
      - Computed specifically on the Pareto-optimal subset, negative correlation indicates front trade-off antagonism!
    """
    pts = np.asarray(F_samples, dtype=float)
    m = pts.shape[1]
    if len(pts) < 3:
        return {
            "objective_names": list(objective_names),
            "spearman_corr": np.eye(m, dtype=float),
            "conflict_index": np.zeros((m, m), dtype=float),
        }
    ranks = np.column_stack([rankdata(pts[:, k]) for k in range(m)])
    corr = np.corrcoef(ranks, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    conflict = 0.5 * (1.0 - corr)
    np.fill_diagonal(conflict, 0.0)
    return {
        "objective_names": list(objective_names),
        "spearman_corr": corr,
        "conflict_index": conflict,
    }
