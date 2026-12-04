"""verify.py -- sanity checks of the building blocks (writes results/verification.txt)."""
import os
import numpy as np
from scipy.interpolate import BarycentricInterpolator

import config
from experiments import scurve
from generate_data import make_dataset
from lunge_model import trajectory, sample_params, LUNGE_TYPES
from numerics import fd_at_point, lagrange_global

lines = []
rng = np.random.default_rng(0)

# (a) analytic velocity/acceleration of the lunge model vs a very fine numerical derivative
t = np.linspace(0, 1.4, 280001)
for label in LUNGE_TYPES:
    x, v, a = trajectory(sample_params(label, rng), t)
    lines.append(f"[a] {label:8s} max|v - dx/dt| = {np.abs(v - np.gradient(x, t)).max():.1e}, "
                 f"max|a - dv/dt| = {np.abs(a - np.gradient(v, t)).max():.1e}")

# (b) own barycentric Lagrange vs SciPy on an analytic function (43 equispaced nodes)
x = np.arange(43) / 30.0; tt = np.linspace(0, 1.4, 400)
mine = lagrange_global(x, np.sin(3 * x), tt)
lines.append(f"[b] sin(3t), 43 equispaced nodes: max|mine - SciPy| = "
             f"{np.abs(mine - BarycentricInterpolator(x, np.sin(3 * x))(tt)).max():.1e}, "
             f"max|mine - exact| = {np.abs(mine - np.sin(3 * tt)).max():.1e} (rounding x Lebesgue constant)")

# (c) observed convergence order of the stencils (float64, S-curve), slope of log(err) vs log(h)
t0 = 0.35 - 0.035
for order, scheme, expect in [(1, "forward", 1), (1, "central2", 2), (1, "central4", 4),
                              (2, "central2", 2), (2, "central4", 4)]:
    hs = np.array([0.02, 0.01, 0.005])
    ex = scurve(t0)[order]
    err = [abs(float(fd_at_point(scurve(t0 + np.arange(-2, 3) * h)[0], h, order, scheme)) - ex) for h in hs]
    slope = np.polyfit(np.log(hs), np.log(err), 1)[0]
    lines.append(f"[c] d^{order}/dt^{order} {scheme:9s}: observed order {slope:.2f} (expected {expect})")

# (d) reproducibility: same seed -> identical data
A = make_dataset(5, 30, 0.01, 0.05, 7); B = make_dataset(5, 30, 0.01, 0.05, 7)
lines.append(f"[d] deterministic data generation: {all(np.array_equal(p['x_noisy'], q['x_noisy']) for p, q in zip(A, B))}")

# (e) global equispaced Lagrange on a NOISE-FREE lunge with NO dropped frames (own code vs SciPy)
L = make_dataset(1, 30, 0.0, 0.0, 1)[0]; tt = np.linspace(0, 1.4, 500)
xt = trajectory(L["params"], tt)[0]
e_mine = np.abs(lagrange_global(L["t"], L["x_noisy"], tt) - xt).max()
e_scipy = np.abs(BarycentricInterpolator(L["t"], L["x_noisy"])(tt) - xt).max()
lines.append(f"[e] exact data, all 43 frames, equispaced Lagrange: max error mine = {e_mine:.1e} m, SciPy = {e_scipy:.1e} m (Runge phenomenon)")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "verification.txt")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
