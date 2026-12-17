#!/usr/bin/env python3
"""Archive-level SHA-256 / BLAKE3 sidecar checksums."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

try:
    import blake3
except ImportError:  # pragma: no cover
    blake3 = None

CHUNK = 1024 * 1024


def digest_file(path: str, algorithm: str) -> str:
    if algorithm == "sha256":
        h = hashlib.sha256()
    elif algorithm == "blake3":
        if blake3 is None:
            raise RuntimeError("blake3 package is not installed")
        h = blake3.blake3()
    else:
        raise ValueError(f"unsupported algorithm: {algorithm}")
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sidecar_path(path: str, algorithm: str) -> str:
    return f"{path}.{algorithm}"


def write_sidecar(path: str, algorithm: str) -> tuple[str, str]:
    digest = digest_file(path, algorithm)
    target = sidecar_path(path, algorithm)
    with open(target, "w", encoding="ascii", newline="\n") as f:
        f.write(f"{digest}  {os.path.basename(path)}\n")
    return target, digest


def verify_sidecar(path: str, algorithm: str) -> bool:
    target = sidecar_path(path, algorithm)
    with open(target, "r", encoding="ascii") as f:
        line = f.readline().strip()
    expected = line.split()[0] if line else ""
    actual = digest_file(path, algorithm)
    return actual == expected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SHA-256/BLAKE3 checksum sidecar tool")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("create", "verify"):
        p = sub.add_parser(command)
        p.add_argument("path")
        p.add_argument("--alg", choices=("sha256", "blake3", "both"), default="sha256")
    args = parser.parse_args(argv)
    algorithms = ("sha256", "blake3") if args.alg == "both" else (args.alg,)
    try:
        if args.command == "create":
            for alg in algorithms:
                target, digest = write_sidecar(args.path, alg)
                print(f"{alg}: {digest}  {target}")
        else:
            ok = True
            for alg in algorithms:
                good = verify_sidecar(args.path, alg)
                print(f"{alg}: {'OK' if good else 'MISMATCH'}")
                ok = ok and good
            return 0 if ok else 1
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
