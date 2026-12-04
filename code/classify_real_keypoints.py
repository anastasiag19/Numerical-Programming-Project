"""
classify_real_keypoints.py -- OPTIONAL: run the same pipeline on REAL tracked positions.

Input CSV (one row per detected frame; lost frames are simply absent):
    lunge_id,t,x[,label]      t in seconds from the start of a 1.4 s window, x in metres
Usage:
    python classify_real_keypoints.py my_keypoints.csv [method]
    method: lagrange_cheb (default) | lsq_cheb12 | lagrange_pw3 | spline
There is no exact reference for real data, so only features, clusters and (if a label
column exists) ARI/accuracy are reported; no reconstruction error can be computed.
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

import config
from analysis import (adjusted_rand_index, features, kinematics, kmeans, matched_accuracy,
                      standardize, FEATURE_NAMES)


def main(path, method="lagrange_cheb"):
    data, labels = defaultdict(list), {}
    for r in csv.DictReader(open(path)):
        data[r["lunge_id"]].append((float(r["t"]), float(r["x"])))
        if "label" in r and r["label"] != "":
            labels[r["lunge_id"]] = r["label"]
    ids = sorted(data)
    F = []
    for i in ids:
        a = np.array(sorted(data[i]))
        t, x, v, acc = kinematics(method, a[:, 0], a[:, 1])
        F.append(features(t, x, v, acc))
    F = np.array(F)
    lab, _ = kmeans(standardize(F), 3, config.SEED)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "real_features.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["lunge_id", *FEATURE_NAMES, "cluster"])
        for i, row, c in zip(ids, F, lab):
            w.writerow([i, *[f"{q:.5g}" for q in row], int(c)])
    print(f"{len(ids)} lunges, method={method}; features/clusters -> {out}")
    if len(labels) == len(ids):
        names = sorted(set(labels.values()))
        y = np.array([names.index(labels[i]) for i in ids])
        print(f"ARI = {adjusted_rand_index(y, lab):.3f}, matched accuracy = {matched_accuracy(y, lab):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], *(sys.argv[2:3]))
