#!/usr/bin/env python3
"""Cross-sensor test on nuScenes LIDAR_TOP samples (Velodyne HDL-32E)."""

from __future__ import annotations

import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

import lidar_ablation as la

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARROW = os.path.join(ROOT, "real_3d_data", "extra", "nuscenes-qa-mini-00000.arrow")
N_FRAMES = 10


def main() -> int:
    with pa.memory_map(ARROW, "r") as src:
        try:
            reader = ipc.open_file(src)
            batch = reader.get_batch(0)
        except Exception:
            src.seek(0)
            reader = ipc.open_stream(src)
            batch = next(reader)
    col = batch.column(batch.schema.get_field_index("LIDAR_TOP"))
    rows = []
    totals = {"raw_bytes": 0, "aos_best": 0, "soa_best": 0, "soa_xor_best": 0, "per_field_best": 0}
    for i in range(min(N_FRAMES, batch.num_rows)):
        v = np.asarray(col[i].as_py(), dtype=np.float32)  # (5, 32, 2048)
        if v.shape != (5, 32, 2048):
            continue
        aos = np.ascontiguousarray(v.transpose(1, 2, 0)).tobytes()
        fields = [np.ascontiguousarray(v[k]).tobytes() for k in range(v.shape[0])]
        soa = b"".join(fields)
        aos_c = la.codec_sizes(aos)
        soa_c = la.codec_sizes(soa)
        xor_fields = [la.xor_delta_float_field(f) for f in fields]
        soa_xor_c = la.codec_sizes(b"".join(xor_fields))
        per_field = 0
        for f, x in zip(fields, xor_fields):
            per_field += min(la.best_of(la.codec_sizes(f)), la.best_of(la.codec_sizes(x)))
        per_field += len(fields) * 2
        row = {
            "index": i,
            "raw_bytes": len(aos),
            "aos_best": la.best_of(aos_c),
            "soa_best": la.best_of(soa_c),
            "soa_xor_best": la.best_of(soa_xor_c),
            "per_field_best": per_field,
        }
        rows.append(row)
        for key in totals:
            totals[key] += row[key]
    summary = {
        "frames": len(rows),
        "totals": totals,
        "per_field_vs_aos_pct": 100 * (totals["aos_best"] - totals["per_field_best"]) / totals["aos_best"],
        "per_field_vs_soa_pct": 100 * (totals["soa_best"] - totals["per_field_best"]) / totals["soa_best"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    out = os.path.join(ROOT, "at3d_prototype", "nuscenes_lidar_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
