#!/usr/bin/env python3
"""Extract organized range/reflectivity and point clouds from Ouster OS2 pcap."""

from __future__ import annotations

import os

import numpy as np
from ouster.sdk import core, pcap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PCAP = os.path.join("real_3d_data", "ouster", "1-to-SW.pcap")
OUT = os.path.join(ROOT, "real_3d_data", "ouster_frames")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    os.chdir(ROOT)
    source = pcap.PcapFrameSetSource(PCAP)
    info = source.sensor_info[0]
    lut = core.XYZLut(info)
    ranges_all = []
    refl_all = []
    for index, frames in enumerate(source):
        frame = frames[0]
        ranges = np.asarray(frame.field(core.ChanField.RANGE))
        refl = np.asarray(frame.field(core.ChanField.REFLECTIVITY))
        ranges_all.append(ranges)
        refl_all.append(refl)
        if index % 12 == 0 or index == 146:
            xyz = lut(ranges)
            valid = np.isfinite(xyz).all(axis=-1) & (ranges > 0)
            pts = np.empty((int(valid.sum()), 4), dtype=np.float32)
            pts[:, :3] = xyz[valid]
            pts[:, 3] = refl[valid].astype(np.float32)
            pts.tofile(os.path.join(OUT, f"ouster_{index:04d}.bin"))
    source.close()
    np.save(os.path.join(OUT, "ouster_ranges.npy"), np.stack(ranges_all))
    np.save(os.path.join(OUT, "ouster_reflectivity.npy"), np.stack(refl_all))
    print("frames", len(ranges_all), "shape", ranges_all[0].shape, "dtype", ranges_all[0].dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
