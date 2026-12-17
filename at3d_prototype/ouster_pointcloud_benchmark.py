#!/usr/bin/env python3
"""Cross-sensor point-cloud benchmark on the Ouster OS2 sample frames."""

from __future__ import annotations

import glob
import json
import os

import numpy as np

import lidar_ablation as la

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(os.path.join(ROOT, "real_3d_data", "ouster_frames", "*.bin")))


def main() -> int:
    totals = {
        "raw_bytes": 0,
        "aos_best": 0,
        "soa_best": 0,
        "soa_xor_best": 0,
        "per_field_best": 0,
    }
    rows = []
    for path in FILES:
        raw = open(path, "rb").read()
        a = np.frombuffer(raw, dtype=np.float32).reshape(-1, 4)
        aos = la.codec_sizes(raw)
        fields = [np.ascontiguousarray(a[:, k]).tobytes() for k in range(4)]
        soa = b"".join(fields)
        soa_c = la.codec_sizes(soa)
        xor_fields = [la.xor_delta_float_field(f) for f in fields]
        soa_xor = b"".join(xor_fields)
        soa_xor_c = la.codec_sizes(soa_xor)
        per_field = 0
        for f, x in zip(fields, xor_fields):
            per_field += min(la.best_of(la.codec_sizes(f)), la.best_of(la.codec_sizes(x)))
        per_field += 4 * 2
        row = {
            "file": os.path.basename(path),
            "points": len(a),
            "raw_bytes": len(raw),
            "aos_best": la.best_of(aos),
            "soa_best": la.best_of(soa_c),
            "soa_xor_best": la.best_of(soa_xor_c),
            "per_field_best": per_field,
        }
        rows.append(row)
        for key in totals:
            totals[key] += row[key]
    totals["aos_best_saving_pct"] = 100 * (1 - totals["aos_best"] / totals["raw_bytes"])
    totals["soa_best_saving_pct"] = 100 * (1 - totals["soa_best"] / totals["raw_bytes"])
    totals["per_field_saving_pct"] = 100 * (1 - totals["per_field_best"] / totals["raw_bytes"])
    summary = {
        "files": len(rows),
        "totals": totals,
        "per_field_vs_aos_pct": 100 * (totals["aos_best"] - totals["per_field_best"]) / totals["aos_best"],
        "per_field_vs_soa_pct": 100 * (totals["soa_best"] - totals["per_field_best"]) / totals["soa_best"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    out = os.path.join(ROOT, "at3d_prototype", "ouster_pointcloud_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
