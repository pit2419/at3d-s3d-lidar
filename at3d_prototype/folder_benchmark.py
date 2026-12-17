#!/usr/bin/env python3
"""Read-only stratified sample benchmark of a large folder.

It never writes into the source folder.  It walks the folder for metadata,
selects a deterministic sample across file types, compresses each sampled
file with AT3D in a temporary directory, verifies roundtrip, and compares
against the best of plain zlib/lzma/bz2 (including raw).
"""

from __future__ import annotations

import argparse
import bz2
import collections
import json
import lzma
import os
import random
import tempfile
import time
import zlib

import at3d as at
try:
    import zstandard as zstd
except ImportError:
    zstd = None

# Per-extension quotas.  Adjustable for larger/smaller sample runs.
QUOTAS = {
    ".png": 8,
    ".jpg": 12,
    ".jpeg": 8,
    ".xlsx": 6,
    ".docx": 6,
    ".pptx": 1,
    ".dll": 3,
    ".exe": 2,
    ".pyd": 2,
    ".json": 4,
    ".js": 2,
    ".py": 3,
    ".csv": 2,
    ".txt": 2,
    ".log": 2,
    ".zip": 1,
    ".css": 1,
}


def plain_best(data: bytes) -> tuple[int, str]:
    options = [
        (len(data), "raw"),
        (len(zlib.compress(data, 6)), "zlib"),
        (len(lzma.compress(data, preset=6)), "lzma"),
        (len(bz2.compress(data, 9)), "bz2"),
    ]
    if zstd is not None:
        options.append((len(zstd.ZstdCompressor(level=3).compress(data)), "zstd3"))
        options.append((len(zstd.ZstdCompressor(level=19).compress(data)), "zstd19"))
    return min(options, key=lambda item: item[0])


def classify(ext: str) -> str:
    if ext in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}:
        return "image"
    if ext in {".docx", ".pptx", ".xlsx", ".zip", ".7z", ".rar"}:
        return "office/zip"
    if ext in {".json", ".jsonl", ".js", ".py", ".csv", ".txt", ".log", ".css", ".html"}:
        return "text"
    if ext in {".dll", ".exe", ".pyd", ".cat"}:
        return "binary"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--budget-mb", type=float, default=32.0)
    ap.add_argument("--max-file-mb", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--unit", choices=("byte", "bit"), default="byte")
    ap.add_argument("--shape", default="64,64,64")
    ap.add_argument("--modes", default=",".join(at.DEFAULT_MODES))
    default_codecs = "zlib,lzma,bz2,zstd" if zstd is not None else "zlib,lzma,bz2"
    ap.add_argument("--codecs", default=default_codecs)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    root = os.path.abspath(args.folder)
    if not os.path.isdir(root):
        raise SystemExit(f"not a folder: {root}")

    by_ext: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    total_files = 0
    total_bytes = 0
    for dp, dns, fns in os.walk(root):
        for fn in fns:
            p = os.path.join(dp, fn)
            try:
                size = os.path.getsize(p)
            except OSError:
                continue
            total_files += 1
            total_bytes += size
            ext = os.path.splitext(fn)[1].lower() or "<noext>"
            by_ext[ext].append((p, size))

    rng = random.Random(args.seed)
    max_file = int(args.max_file_mb * 1024 * 1024)
    budget = int(args.budget_mb * 1024 * 1024)
    selected: list[tuple[str, int, str]] = []
    used = 0
    skipped_large = 0

    for ext, quota in QUOTAS.items():
        candidates = [(p, s) for p, s in by_ext.get(ext, []) if s <= max_file]
        skipped_large += sum(1 for _, s in by_ext.get(ext, []) if s > max_file)
        if not candidates:
            continue
        picked_for_ext = 0
        # Always try to include a few of the largest files of each format.
        largest_n = max(1, quota // 3)
        largest = sorted(candidates, key=lambda item: item[1], reverse=True)[:largest_n]
        largest_paths = {p for p, _ in largest}
        for p, s in largest:
            if used + s > budget:
                continue
            selected.append((p, s, ext))
            used += s
            picked_for_ext += 1
        # Fill the rest from size buckets, so the sample is not all tiny or
        # all huge.  The largest picks above are excluded from this pool.
        rest = [(p, s) for p, s in candidates if p not in largest_paths]
        rng.shuffle(rest)
        buckets: dict[int, list[tuple[str, int]]] = collections.defaultdict(list)
        for p, s in rest:
            buckets[max(0, s.bit_length() - 10)].append((p, s))
        bucket_keys = sorted(buckets)
        while picked_for_ext < quota and bucket_keys:
            progressed = False
            for key in list(bucket_keys):
                bucket = buckets[key]
                if not bucket:
                    bucket_keys.remove(key)
                    continue
                p, s = bucket.pop()
                if used + s > budget:
                    # Put it back; try smaller candidates from other buckets.
                    bucket.append((p, s))
                    continue
                selected.append((p, s, ext))
                used += s
                picked_for_ext += 1
                progressed = True
                if picked_for_ext >= quota or used >= budget:
                    break
            if not progressed:
                break
    # Add at most a few other non-tiny types if budget remains.  Do not fill
    # the sample with hundreds of tiny marker files such as ".done".
    if used < budget:
        remaining = []
        for ext, items in by_ext.items():
            if ext in QUOTAS or ext == "<noext>":
                continue
            for p, s in items:
                if 1024 <= s <= max_file:
                    remaining.append((p, s, ext))
        rng.shuffle(remaining)
        for p, s, ext in remaining[:20]:
            if used + s > budget:
                continue
            selected.append((p, s, ext))
            used += s

    unit = at.UNIT_BYTE if args.unit == "byte" else at.UNIT_BIT
    parts = [int(p.strip()) for p in args.shape.replace("X", "x").replace("x", ",").split(",")]
    shape = (parts[0], parts[1], parts[2])
    modes = tuple(p.strip() for p in args.modes.split(",") if p.strip())
    codecs = tuple(at.CODEC_IDS[p.strip().lower()] for p in args.codecs.split(",") if p.strip())
    cfg = at.Config(unit=unit, shape=shape, cube_size=8, modes=modes, codecs=codecs)

    print(f"folder: {root}")
    print(f"all files: {total_files}, total MiB: {total_bytes / 1048576:.1f}")
    print(f"sample: {len(selected)} files, {used / 1048576:.2f} MiB, budget={args.budget_mb} MiB")
    print(f"config: unit={args.unit} shape={shape} modes={modes} codecs={[at.CODEC_NAMES[c] for c in codecs]}")
    print()

    results = []
    mode_total = collections.Counter()
    ext_agg = collections.defaultdict(lambda: {"n": 0, "raw": 0, "plain": 0, "at3d": 0, "modes": collections.Counter()})

    print(f"{'file':68s} {'raw':>10s} {'plain':>10s} {'at3d':>10s} {'mode':>12s} {'sec':>7s}")
    for index, (path, size, ext) in enumerate(sorted(selected)):
        with open(path, "rb") as f:
            data = f.read()
        if len(data) != size:
            raise IOError(f"file changed while reading: {path}")
        with tempfile.TemporaryDirectory() as td:
            comp = os.path.join(td, "out.at3d")
            dec = os.path.join(td, "dec.bin")
            t0 = time.perf_counter()
            stats = at.compress_file(path, comp, cfg)
            t1 = time.perf_counter()
            at.decompress_file(comp, dec)
            with open(dec, "rb") as f:
                restored = f.read()
            ok = restored == data
        plain_size, plain_choice = plain_best(data)
        display = os.path.relpath(path, root)
        mode_str = ",".join(f"{k}:{v}" for k, v in sorted(stats["modes"].items()))
        print(
            f"{display[:68]:68s} {size:10d} {plain_size:10d} {stats['packed_bytes']:10d} "
            f"{mode_str[:12]:>12s} {t1-t0:7.2f} lossless={ok}"
        )
        if not ok:
            raise SystemExit(f"roundtrip failed: {path}")
        results.append(
            {
                "path": path,
                "ext": ext,
                "size": size,
                "plain": plain_size,
                "plain_choice": plain_choice,
                "at3d": stats["packed_bytes"],
                "modes": stats["modes"],
                "codecs": stats["codecs"],
            }
        )
        for k, v in stats["modes"].items():
            mode_total[k] += v
            ext_agg[ext]["modes"][k] += v
        ext_agg[ext]["n"] += 1
        ext_agg[ext]["raw"] += size
        ext_agg[ext]["plain"] += plain_size
        ext_agg[ext]["at3d"] += stats["packed_bytes"]

    total_raw = sum(r["size"] for r in results)
    total_plain = sum(r["plain"] for r in results)
    total_at3d = sum(r["at3d"] for r in results)
    print()
    print(
        f"TOTAL raw={total_raw} plain={total_plain} at3d={total_at3d} "
        f"plain_saving={100*(1-total_plain/total_raw):.2f}% at3d_saving={100*(1-total_at3d/total_raw):.2f}%"
    )
    print("mode counts:", dict(mode_total))
    print("by extension:")
    for ext in sorted(ext_agg):
        d = ext_agg[ext]
        print(
            f"  {ext:8s} n={d['n']:3d} raw={d['raw']:10d} plain={d['plain']:10d} "
            f"at3d={d['at3d']:10d} modes={dict(d['modes'])}"
        )

    report = {
        "folder": root,
        "all_files": total_files,
        "all_bytes": total_bytes,
        "sample_files": len(results),
        "sample_bytes": used,
        "config": {
            "unit": args.unit,
            "shape": list(shape),
            "modes": list(modes),
            "codecs": [at.CODEC_NAMES[c] for c in codecs],
        },
        "total": {
            "raw": total_raw,
            "plain": total_plain,
            "at3d": total_at3d,
            "plain_saving_pct": 100 * (1 - total_plain / total_raw) if total_raw else 0,
            "at3d_saving_pct": 100 * (1 - total_at3d / total_raw) if total_raw else 0,
        },
        "mode_counts": dict(mode_total),
        "by_extension": {
            ext: {
                "n": d["n"],
                "raw": d["raw"],
                "plain": d["plain"],
                "at3d": d["at3d"],
                "modes": dict(d["modes"]),
            }
            for ext, d in ext_agg.items()
        },
        "files": results,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print("report:", args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
