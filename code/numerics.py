"""
numerics.py -- the numerical building blocks.

Reconstruction (position samples -> continuous curve):
  lagrange_global      : one polynomial through ALL observed samples (barycentric form)
  lagrange_chebyshev   : one polynomial through the m samples nearest to Chebyshev nodes
  lagrange_piecewise   : local cubic Lagrange through 4 neighbouring samples
  spline               : cubic spline interpolation (baseline)
  lsq_chebyshev        : least-squares polynomial APPROXIMATION in a Chebyshev basis (baseline)

Differentiation (finite differences on a uniform grid):
  fd_first, fd_second  : forward / central 2nd-order / central 4th-order stencils
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import linear_sum_assignment

# ----------------------------------------------------------------- reconstruction


def _bary_weights(x):
    """Barycentric weights w_j = 1 / prod_{k != j} (x_j - x_k), computed via logs so
    that products of many small spacings do not underflow. A common scale factor
    cancels in the barycentric formula, so we normalise by the largest weight."""
    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    log_abs = np.log(np.abs(diff)).sum(axis=1)
    sign = np.prod(np.sign(diff), axis=1)
    lw = -log_abs
    return sign * np.exp(lw - lw.max())


def lagrange_global(x, y, t):
    """Interpolating polynomial through every node (degree n-1), second barycentric form."""
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float)
    w = _bary_weights(x)
    d = t[:, None] - x[None, :]
    exact = d == 0.0
    d[exact] = 1.0
    c = w[None, :] / d
    out = (c @ y) / c.sum(axis=1)
    rows = exact.any(axis=1)
    if rows.any():
        out[rows] = (exact[rows] * y[None, :]).sum(axis=1)
    return out


def lagrange_chebyshev(x, y, t, window, m=12):
    """Degree m-1 Lagrange polynomial through the m observed samples that lie closest to
    the Chebyshev nodes of [0, window]. (Video frames cannot be placed freely, so we pick
    the nearest available frames; each frame is used at most once.)"""
    x = np.asarray(x, float); y = np.asarray(y, float)
    if m >= len(x):
        return lagrange_global(x, y, t)
    k = np.arange(m)
    nodes = 0.5 * window * (1 + np.cos((2 * k + 1) * np.pi / (2 * m)))
    cost = np.abs(x[:, None] - nodes[None, :])
    rows, _ = linear_sum_assignment(cost)
    rows = np.sort(rows)
    return lagrange_global(x[rows], y[rows], t)


def lagrange_piecewise(x, y, t, deg=3, dtype=np.float64):
    """Piecewise Lagrange of degree `deg`: on each interval [x_i, x_{i+1}] use the
    deg+1 nearest samples. The curve is continuous; its slope jumps at the nodes."""
    x = np.asarray(x, dtype); y = np.asarray(y, dtype); t = np.asarray(t, dtype)
    n = len(x); p = deg + 1
    i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, n - 2)
    start = np.clip(i - (p // 2 - 1), 0, n - p)
    idx = start[:, None] + np.arange(p)[None, :]
    X, Y = x[idx], y[idx]
    out = np.zeros_like(t)
    for j in range(p):
        L = np.ones_like(t)
        for k in range(p):
            if k != j:
                L = L * (t - X[:, k]) / (X[:, j] - X[:, k])
        out = out + Y[:, j] * L
    return out


def spline(x, y, t):
    return CubicSpline(np.asarray(x, float), np.asarray(y, float))(np.asarray(t, float))


def lsq_chebyshev(x, y, t, window, deg=12):
    """Least-squares polynomial fit (minimises the 2-norm of the residual) in a
    Chebyshev basis, which is numerically well conditioned."""
    c = np.polynomial.Chebyshev.fit(np.asarray(x, float), np.asarray(y, float), deg,
                                    domain=[0.0, window])
    return c(np.asarray(t, float))


METHODS = ["lagrange_equi", "lagrange_cheb", "lagrange_pw3", "spline", "lsq_cheb12"]
METHOD_LABELS = {
    "lagrange_equi": "Lagrange, all frames (equispaced)",
    "lagrange_cheb": "Lagrange, Chebyshev-selected frames (m=12)",
    "lagrange_pw3": "Piecewise cubic Lagrange",
    "spline": "Cubic spline (baseline)",
    "lsq_cheb12": "Least-squares polynomial, deg 12 (baseline)",
}


def reconstruct(method, x, y, t, window, dtype=np.float64):
    if method == "lagrange_equi":
        return lagrange_global(x, y, t)
    if method == "lagrange_cheb":
        return lagrange_chebyshev(x, y, t, window)
    if method == "lagrange_pw3":
        return lagrange_piecewise(x, y, t, 3, dtype)
    if method == "spline":
        return spline(x, y, t)
    if method == "lsq_cheb12":
        return lsq_chebyshev(x, y, t, window)
    raise ValueError(method)

# ----------------------------------------------------------------- differentiation


def fd_first(y, h, scheme="central2"):
    """First derivative on a uniform grid; NaN where the stencil does not fit."""
    y = np.asarray(y); h = y.dtype.type(h)
    out = np.full_like(y, np.nan)
    if scheme == "forward":                      # O(h)
        out[:-1] = (y[1:] - y[:-1]) / h
    elif scheme == "central2":                   # O(h^2)
        out[1:-1] = (y[2:] - y[:-2]) / (2 * h)
    elif scheme == "central4":                   # O(h^4)
        out[2:-2] = (-y[4:] + 8 * y[3:-1] - 8 * y[1:-3] + y[:-4]) / (12 * h)
    else:
        raise ValueError(scheme)
    return out


def fd_second(y, h, scheme="central2"):
    """Second derivative on a uniform grid; NaN where the stencil does not fit."""
    y = np.asarray(y); h = y.dtype.type(h)
    out = np.full_like(y, np.nan)
    if scheme == "central2":                     # O(h^2)
        out[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / (h * h)
    elif scheme == "central4":                   # O(h^4)
        out[2:-2] = (-y[4:] + 16 * y[3:-1] - 30 * y[2:-2] + 16 * y[1:-3] - y[:-4]) / (12 * h * h)
    else:
        raise ValueError(scheme)
    return out


def fd_at_point(vals, h, order, scheme):
    """Derivative at one point from f(-2h..2h) = vals[0..4] (used in the step-size study)."""
    fm2, fm1, f0, fp1, fp2 = vals
    h = vals.dtype.type(h)
    if order == 1:
        if scheme == "forward":  return (fp1 - f0) / h
        if scheme == "central2": return (fp1 - fm1) / (2 * h)
        if scheme == "central4": return (-fp2 + 8 * fp1 - 8 * fm1 + fm2) / (12 * h)
    if order == 2:
        if scheme == "central2": return (fp1 - 2 * f0 + fm1) / (h * h)
        if scheme == "central4": return (-fp2 + 16 * fp1 - 30 * f0 + 16 * fm1 - fm2) / (12 * h * h)
    raise ValueError((order, scheme))
