"""Command line: ``rulpolicy download | run | report [--check]``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rulpolicy", description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="repository folder")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="fetch NASA C-MAPSS and verify its hashes")
    run = sub.add_parser("run", help="train the models and store their predictions")
    run.add_argument("--splits", type=int, default=20)
    run.add_argument("--workers", type=int, default=4)
    report = sub.add_parser("report", help="rebuild the published tables")
    report.add_argument("--check", action="store_true", help="fail if they are out of date")
    args = parser.parse_args(argv)

    raw = args.root / "data" / "raw"
    predictions = args.root / "results" / "predictions.npz"
    if args.command == "download":
        from .data import download

        download(raw)
    elif args.command == "run":
        from .experiment import run as run_experiment

        run_experiment(raw, predictions, args.splits, args.workers)
    else:
        from .report import write

        ok = write(
            predictions, args.root / "results" / "tables.md", args.root / "README.md", args.check
        )
        if not ok:
            print("Published tables do not match the stored predictions.", file=sys.stderr)
            return 1
        print("Tables match the stored predictions." if args.check else "Tables written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
