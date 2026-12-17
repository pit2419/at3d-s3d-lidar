#!/usr/bin/env python3
"""Temporal prediction experiment on consecutive KITTI frames.

KITTI Velodyne points are unorganized: point counts and point order vary
between frames.  We test a nearest-neighbour temporal predictor: each point
in frame t is predicted from its nearest XYZ neighbour in frame t-1, storing
the neighbour index plus XOR residuals of the float32 fields.
"""

from __future__ import annotations

import glob
import json
import lzma
import os

import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(os.path.join(ROOT, "real_3d_data", "lidar", "kitti_odometry_00_00000[0-5].bin")))


def field_independent_size(a: np.ndarray) -> int:
    total = 0
    for k in range(4):
        f = np.ascontiguousarray(a[:, k]).tobytes()
        u = np.frombuffer(f, dtype=np.uint32).copy()
        d = u.copy()
        d[1:] = u[1:] ^ u[:-1]
        total += min(len(lzma.compress(f, preset=6)), len(lzma.compress(d.tobytes(), preset=6)))
    return total


def temporal_forced(prev: np.ndarray, cur: np.ndarray) -> dict:
    tree = cKDTree(prev[:, :3])
    dist, idx = tree.query(cur[:, :3], k=1, workers=-1)
    idx32 = idx.astype(np.int32)
    # Both raw index and index differences are tried.
    idx_raw = idx32.tobytes()
    idx_delta = np.diff(np.r_[0, idx32.astype(np.int64)]).astype(np.int32).tobytes()
    idx_cost = min(len(lzma.compress(idx_raw, preset=6)), len(lzma.compress(idx_delta, preset=6)))
    pred = prev[idx]
    residuals = []
    field_costs = []
    for k in range(4):
        cur_bits = cur[:, k].view(np.uint32)
        pred_bits = pred[:, k].view(np.uint32)
        res = np.bitwise_xor(cur_bits, pred_bits).tobytes()
        cost = len(lzma.compress(res, preset=6))
        field_costs.append(cost)
        residuals.append(cost)
    # Geometry-only temporal: coordinates residual, intensity independent.
    intensity_plain = len(lzma.compress(np.ascontiguousarray(cur[:, 3]).tobytes(), preset=6))
    geom_temporal = idx_cost + sum(field_costs[:3]) + intensity_plain
    return {
        "points": int(len(cur)),
        "mean_nearest_distance": float(np.mean(dist)),
        "index_bytes": idx_cost,
        "residual_field_bytes": field_costs,
        "temporal_all_fields": idx_cost + sum(field_costs),
        "temporal_geometry_only": geom_temporal,
    }


def main() -> int:
    frames = [np.fromfile(p, dtype=np.float32).reshape(-1, 4) for p in FILES]
    rows = []
    independent_total = sum(field_independent_size(a) for a in frames)
    temporal_total = field_independent_size(frames[0])
    geom_temporal_total = field_independent_size(frames[0])
    for i in range(1, len(frames)):
        indep = field_independent_size(frames[i])
        t = temporal_forced(frames[i - 1], frames[i])
        rows.append({"frame": i, "independent": indep, **t})
        temporal_total += t["temporal_all_fields"]
        geom_temporal_total += t["temporal_geometry_only"]
        print(
            f"frame {i}: independent={indep} temporal_all={t['temporal_all_fields']} "
            f"temporal_geom={t['temporal_geometry_only']} mean_dist={t['mean_nearest_distance']:.3f}"
        )
    summary = {
        "frames": len(frames),
        "independent_total": independent_total,
        "temporal_all_total": temporal_total,
        "temporal_geometry_total": geom_temporal_total,
        "temporal_all_vs_independent_pct": 100.0 * (temporal_total - independent_total) / independent_total,
        "temporal_geometry_vs_independent_pct": 100.0 * (geom_temporal_total - independent_total) / independent_total,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    out = os.path.join(ROOT, "at3d_prototype", "kitti_temporal_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
