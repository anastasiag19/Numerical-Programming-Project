"""
generate_data.py -- Step 2: turn exact lunges into noisy, sparsely sampled "video-like" data.

Pipeline for each synthetic lunge:
  1. draw random parameters (onset, duration scale, amplitude scale)
  2. evaluate the exact trajectory at the video frame times t_k = k / fps
  3. add Gaussian measurement noise (pose-estimation jitter), std = sigma
  4. randomly drop a fraction of frames (failed detections); first/last frame kept
"""
import csv
import json
import os

import numpy as np

import config
from lunge_model import LUNGE_TYPES, sample_params, trajectory

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")


def make_dataset(n_per_class, fps, sigma, dropout, seed, window=config.WINDOW):
    """Return a list of dicts, one per lunge. Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, window, int(round(window * fps)) + 1)
    lunges = []
    for label_id, label in enumerate(config.CLASSES):
        for _ in range(n_per_class):
            p = sample_params(label, rng)
            x, v, a = trajectory(p, t)
            noise = rng.normal(0.0, sigma, size=t.shape)
            observed = rng.random(t.shape) >= dropout
            observed[0] = observed[-1] = True
            lunges.append(dict(id=len(lunges), label=label_id, params=p, t=t,
                               x_true=x, v_true=v, a_true=a,
                               x_noisy=x + noise, observed=observed))
    return lunges


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    lunges = make_dataset(config.N_PER_CLASS, config.FPS, config.SIGMA,
                          config.DROPOUT, config.SEED)
    with open(os.path.join(DATA_DIR, "synthetic_lunges.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lunge_id", "label", "t", "x_true", "v_true", "a_true",
                    "x_noisy", "observed"])
        for L in lunges:
            for k in range(len(L["t"])):
                w.writerow([L["id"], config.CLASSES[L["label"]], f"{L['t'][k]:.6f}",
                            f"{L['x_true'][k]:.6f}", f"{L['v_true'][k]:.6f}",
                            f"{L['a_true'][k]:.6f}", f"{L['x_noisy'][k]:.6f}",
                            int(L["observed"][k])])
    with open(os.path.join(DATA_DIR, "synthetic_params.json"), "w") as f:
        json.dump([dict(id=L["id"], **L["params"]) for L in lunges], f, indent=1)
    n_obs = sum(int(L["observed"].sum()) for L in lunges)
    n_all = sum(len(L["t"]) for L in lunges)
    print(f"generate_data: {len(lunges)} lunges, {n_obs}/{n_all} frames observed "
          f"(sigma={config.SIGMA} m, dropout={config.DROPOUT}, fps={config.FPS})")


if __name__ == "__main__":
    main()
