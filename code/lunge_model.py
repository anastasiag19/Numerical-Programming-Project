"""
lunge_model.py -- analytic ground-truth model of a fencing lunge.

We track ONE point (e.g. the weapon hand) and model its horizontal
displacement x(t) in metres. Because the model is analytic, we know the exact
position, velocity and acceleration at ANY time t. This is the "reference
solution" used later to measure interpolation and differentiation error.

NOTE: the amplitudes/durations below are modelling ASSUMPTIONS chosen to give
three distinguishable lunge types. They are not measured fencing data.
"""
import numpy as np


def min_jerk(t, t0, T, A):
    """Minimum-jerk move from 0 to A over [t0, t0 + T].

    x(tau) = A * (10 tau^3 - 15 tau^4 + 6 tau^5),  tau = (t - t0) / T
    Velocity and acceleration are the exact analytic derivatives.
    Returns (x, v, a) as arrays the same shape as t.
    """
    t = np.asarray(t, dtype=float)
    tau = np.clip((t - t0) / T, 0.0, 1.0)
    inside = (t >= t0) & (t <= t0 + T)

    x = A * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)
    v = np.where(inside, (A / T) * (30 * tau**2 - 60 * tau**3 + 30 * tau**4), 0.0)
    a = np.where(inside, (A / T**2) * (60 * tau - 180 * tau**2 + 120 * tau**3), 0.0)
    return x, v, a


# Nominal segments per lunge type: (start offset [s], duration T [s], amplitude A [m]).
# A lunge is one segment; the advance-lunge is a short step followed by a lunge.
LUNGE_TYPES = {
    "simple":  [(0.00, 0.40, 0.90)],
    "advance": [(0.00, 0.30, 0.25), (0.35, 0.40, 0.90)],
    "fleche":  [(0.00, 0.55, 1.60)],
}


def sample_params(label, rng):
    """Draw random per-lunge parameters so lunges of one type are not identical."""
    return {
        "label": label,
        "onset": float(rng.uniform(0.10, 0.25)),            # when the move starts [s]
        "t_scale": float(rng.lognormal(0.0, 0.08)),          # ~8% duration variation
        "a_scale": float(rng.lognormal(0.0, 0.08)),          # ~8% amplitude variation
    }


def trajectory(params, t):
    """Exact (x, v, a) of one lunge at times t. Segments are summed; since each
    min-jerk piece starts and ends with zero velocity and acceleration, the
    result is smooth (C^2) at the joins."""
    t = np.asarray(t, dtype=float)
    x = np.zeros_like(t)
    v = np.zeros_like(t)
    a = np.zeros_like(t)
    for (off, T, A) in LUNGE_TYPES[params["label"]]:
        xs, vs, as_ = min_jerk(
            t,
            params["onset"] + off * params["t_scale"],
            T * params["t_scale"],
            A * params["a_scale"],
        )
        x += xs
        v += vs
        a += as_
    return x, v, a


if __name__ == "__main__":
    # Quick self-check: analytic velocity must match a very fine numerical derivative.
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1.2, 200001)
    for label in LUNGE_TYPES:
        p = sample_params(label, rng)
        x, v, a = trajectory(p, t)
        v_num = np.gradient(x, t)
        print(f"{label:8s} peak v = {v.max():.2f} m/s, "
              f"peak a = {a.max():.1f} m/s^2, "
              f"max |v - dx/dt| = {np.abs(v - v_num).max():.2e}")
