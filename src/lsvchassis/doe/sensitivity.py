"""Screening and paired variance estimation for independent uniform inputs."""
from itertools import product

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import qmc


def morris(d, count, seed):
    """Four levels, random orientation, one change per step."""
    rng = np.random.default_rng(seed)
    paths = []
    for _ in range(count):
        low = rng.integers(2, size=d)
        start = low + 2 * rng.integers(2, size=d)
        path = [start]
        for j in rng.permutation(d):
            x = path[-1].copy()
            x[j] += 2 if x[j] < 2 else -2
            path.append(x)
        paths.append(path)
    return np.array(paths) / 3


def effects(paths, values):
    dx = np.diff(paths, axis=1)
    dy = np.diff(values, axis=1)
    slopes = np.einsum('rsi,rso->rio', dx, dy) / (2/3)**2
    return np.abs(slopes).mean(axis=0), slopes.std(axis=0, ddof=1)


def paired_design(d, power, seed):
    a, b = np.split(qmc.Sobol(2*d, seed=seed).random_base2(power), 2, axis=1)
    blocks = [a, b]
    for j in range(d):
        x = a.copy()
        x[:, j] = b[:, j]
        blocks.append(x)
    return np.array(blocks)


def indices(y):
    """Saltelli S1 and Jansen ST, shape (2, factors, outputs)."""
    a, b, *mixed = y
    ab = np.concatenate([a, b])
    var = ab.var(axis=0)
    var = np.where(np.ptp(ab, axis=0) == 0, np.nan, var)
    diff = np.asarray(mixed) - a
    first = ((b - ab.mean(axis=0)) * diff).mean(axis=1)
    total = (diff**2).mean(axis=1) / 2
    return np.array([first, total]) / var


def intervals(y, count, seed):
    rng = np.random.default_rng(seed)
    n = y.shape[1]
    draws = [indices(y[:, rng.integers(n, size=n)]) for _ in range(count)]
    return np.quantile(draws, [.025, .975], axis=0)


def designs(d, power, seed):
    """Equal budgets. Nonzero ternary directions modulo scalar multiples."""
    rng = np.random.default_rng(seed)
    n = 3**power
    grid = np.array(list(product(range(3), repeat=power)))
    directions = grid[1:]
    directions = [v for v in directions if v[v != 0][0] == 1]
    if d > len(directions):
        raise ValueError("Too many factors for this array")
    oa = (grid @ rng.permutation(directions)[:d].T) % 3
    lhs = [qmc.LatinHypercube(d, seed=int(rng.integers(2**31))).random(n) for _ in range(32)]
    return {"MC": rng.random((n, d)), "LHS": max(lhs, key=lambda x: pdist(x).min()),
            "Sobol": qmc.Sobol(d, seed=seed+1).random_base2((n-1).bit_length())[:n],
            f"L{n}": (oa + .5)/3}
