"""
analysis.py -- kinematics pipeline, error norms, feature extraction, k-means, scores.

Pipeline for one lunge:
  noisy observed frames --reconstruct--> position on a dense uniform grid (step H_GRID)
  --finite differences--> velocity, acceleration --features--> k-means --> class
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

import config
from numerics import reconstruct, fd_first, fd_second

EDGE = 2  # grid points excluded at each end (the 4th-order stencil needs 2)


def dense_grid(window=config.WINDOW, h=config.H_GRID):
    return np.arange(int(round(window / h)) + 1) * h


def kinematics(method, t_obs, y_obs, window=config.WINDOW, h=config.H_GRID,
               scheme="central2", dtype=np.float64):
    """Reconstruct on the dense grid, then differentiate. Returns (t, x, v, a)."""
    t = dense_grid(window, h)
    x = np.asarray(reconstruct(method, t_obs, y_obs, t.astype(dtype), window, dtype), dtype)
    scheme2 = scheme if scheme != "forward" else "central2"
    v = fd_first(x, h, scheme)
    a = fd_second(x, h, scheme2)
    return t, x, v, a


def error_norms(est, ref):
    """Discrete 2-norm (as RMSE) and infinity-norm of est - ref, edges excluded."""
    e = (np.asarray(est, float) - np.asarray(ref, float))[EDGE:-EDGE]
    return float(np.sqrt(np.mean(e ** 2))), float(np.max(np.abs(e)))


# ---------------------------------------------------------------- features


def features(t, x, v, a):
    """Five kinematic features of one lunge, from a reconstructed (x, v, a):
    extension [m], peak velocity [m/s], peak acceleration [m/s^2],
    duration [s] (5% -> 95% of the extension), time from start to peak velocity [s]."""
    h = t[1] - t[0]
    k = max(1, int(round(0.1 / h)))
    x0, x1 = np.median(x[:k]), np.median(x[-k:])
    ext = x1 - x0
    vi, ai = v[EDGE:-EDGE], a[EDGE:-EDGE]

    def first_cross(level):
        if not ext > 0:
            return np.nan
        idx = np.where(x >= x0 + level * ext)[0]
        return t[idx[0]] if len(idx) else np.nan

    t05, t95 = first_cross(0.05), first_cross(0.95)
    t_pk = t[EDGE:-EDGE][np.nanargmax(vi)]
    f = np.array([ext, np.nanmax(vi), np.nanmax(ai), t95 - t05, t_pk - t05], float)
    return np.clip(np.nan_to_num(f, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)


FEATURE_NAMES = ["extension [m]", "peak velocity [m/s]", "peak acceleration [m/s^2]",
                 "duration [s]", "time to peak velocity [s]"]


def standardize(X):
    s = X.std(axis=0)
    s[s < 1e-12] = 1.0
    return (X - X.mean(axis=0)) / s


# ---------------------------------------------------------------- k-means


def kmeans(X, k, seed, n_init=10, max_iter=100):
    """Lloyd's algorithm with k-means++ seeding and n_init restarts (Euclidean / 2-norm)."""
    rng = np.random.default_rng(seed)
    best = (np.inf, None, None)
    for _ in range(n_init):
        C = [X[rng.integers(len(X))]]
        for _ in range(1, k):
            d2 = np.min(((X[:, None, :] - np.array(C)[None]) ** 2).sum(2), axis=1)
            if d2.sum() == 0:
                C.append(X[rng.integers(len(X))])
            else:
                C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        C = np.array(C)
        for _ in range(max_iter):
            lab = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
            Cn = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
            if np.allclose(Cn, C):
                C = Cn
                break
            C = Cn
        lab = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
        inertia = ((X - C[lab]) ** 2).sum()
        if inertia < best[0]:
            best = (inertia, lab, C)
    return best[1], best[2]


def adjusted_rand_index(a, b):
    a, b = np.asarray(a), np.asarray(b)
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    M = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(M, (ia, ib), 1)
    c2 = lambda z: z * (z - 1) / 2
    sij, sa, sb, n = c2(M).sum(), c2(M.sum(1)).sum(), c2(M.sum(0)).sum(), c2(len(a))
    exp, mx = sa * sb / n, (sa + sb) / 2
    return 1.0 if mx == exp else float((sij - exp) / (mx - exp))


def matched_accuracy(true, pred):
    """Accuracy after optimally matching cluster ids to class ids (Hungarian)."""
    true, pred = np.asarray(true), np.asarray(pred)
    M = np.zeros((true.max() + 1, pred.max() + 1))
    np.add.at(M, (true, pred), 1)
    r, c = linear_sum_assignment(-M)
    return float(M[r, c].sum() / len(true))
