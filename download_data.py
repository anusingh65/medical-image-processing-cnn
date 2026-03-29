#!/usr/bin/env python3
"""
Download MedMNIST .npz files using curl (system TLS), avoiding Python SSL errors on some Macs.

Usage:
  python3 download_data.py --body Chest
  python3 download_data.py --body Brain
  python3 download_data.py --all
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from medmnist import INFO

from config import BODY_PARTS

DEFAULT_ROOT = os.path.expanduser("~/.medmnist")


def download_one(flag: str, root: str) -> None:
    info = INFO[flag]
    url = info["url"]
    dest = os.path.join(root, f"{flag}.npz")
    if os.path.isfile(dest):
        print(f"Already present: {dest}")
        return
    os.makedirs(root, exist_ok=True)
    print(f"Downloading {flag}.npz ...")
    print(f"  URL: {url}")
    r = subprocess.run(
        ["curl", "-fSL", "--retry", "3", "-o", dest, url],
        capture_output=False,
    )
    if r.returncode != 0:
        print(f"curl failed with code {r.returncode}", file=sys.stderr)
        sys.exit(1)
    print(f"Saved: {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MedMNIST npz via curl")
    parser.add_argument(
        "--root",
        type=str,
        default=DEFAULT_ROOT,
        help=f"MedMNIST folder (default: {DEFAULT_ROOT})",
    )
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--body",
        type=str,
        choices=list(BODY_PARTS.keys()),
        help="Body region used in train.py / app",
    )
    g.add_argument("--all", action="store_true", help="Download all MedMNIST datasets used by this project")
    g.add_argument("--flag", type=str, help="Raw MedMNIST flag, e.g. chestmnist")
    args = parser.parse_args()

    if args.all:
        flags = [BODY_PARTS[b]["dataset"] for b in BODY_PARTS]
    elif args.body:
        flags = [BODY_PARTS[args.body]["dataset"]]
    elif args.flag:
        if args.flag not in INFO:
            sys.exit(f"Unknown flag: {args.flag}. Valid keys include: {sorted(INFO.keys())}")
        flags = [args.flag]
    else:
        sys.exit("Specify --body, --all, or --flag")

    for f in flags:
        # Skip local / non-MedMNIST datasets (e.g. brain_tumor_local)
        if f not in INFO:
            print(f"Skip (not a MedMNIST flag): {f}")
            continue
        download_one(f, args.root)


if __name__ == "__main__":
    main()
