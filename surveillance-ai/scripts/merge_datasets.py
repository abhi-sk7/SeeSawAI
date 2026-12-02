"""Merge a module's datasets into one training set, and tell you what you actually got.

  py scripts/merge_datasets.py ppe
  py scripts/merge_datasets.py ppe --commercial-only
  py scripts/merge_datasets.py person --out data/merged/person_v2 --dry-run

The sources, their class maps and their licences all come from ai/<module>/config.yaml, so
adding a dataset is a config edit. Read the report it prints before you start training: it is
cheaper to find a class with 12 examples now than after three hours on a GPU.

`--commercial-only` drops every source whose licence forbids commercial use, so you can keep
two sets side by side: a big one for the prototype and a clean one for the model you ship.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai.common.datasets import merge, specs_from_config          # noqa: E402
from ai.common.registry import MODULES, Registry                 # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("module", choices=sorted(MODULES), help="which module's datasets")
    parser.add_argument("--out", default=None, help="output folder (default data/merged/<module>)")
    parser.add_argument("--commercial-only", action="store_true",
                        help="drop sources whose licence forbids commercial use")
    parser.add_argument("--splits", default="0.8,0.1,0.1", help="train,val,test")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would happen without copying any images")
    args = parser.parse_args(argv)

    registry = Registry(root=ROOT)
    config = registry.config(args.module)
    specs = specs_from_config(config.datasets)
    if not specs:
        print(f"{args.module} lists no datasets in its config.yaml")
        return 2

    out = Path(args.out) if args.out else ROOT / "data" / "merged" / args.module
    splits = tuple(float(v) for v in args.splits.split(","))

    print(f"module   : {args.module} ({config.name})")
    print(f"classes  : {', '.join(config.classes)}")
    print(f"sources  : {len(specs)}")
    for spec in specs:
        mark = "ok " if spec.commercial else "NC "
        exists = "" if spec.resolve(ROOT).exists() else "   [MISSING - download it first]"
        print(f"  [{mark}] {spec.name:24} {spec.licence}{exists}")
        if spec.url:
            print(f"         {spec.url}")
    print(f"output   : {out}")
    print()

    missing = [s for s in specs if not s.resolve(ROOT).exists()]
    if missing:
        print("Download the missing datasets into the paths above, then run this again.")
        print("Each one needs YOLO layout: images/ next to labels/, one .txt per image.")
        if not args.dry_run:
            return 2

    if args.dry_run:
        print("(dry run, nothing written)")
        return 0

    try:
        report = merge(specs, config.classes, out, root=ROOT, splits=splits,
                       commercial_only=args.commercial_only, seed=args.seed)
    except (ValueError, FileNotFoundError) as exc:
        print(f"merge failed: {exc}")
        return 1

    print(report.text())
    print()
    print(f"data.yaml written to {out / 'data.yaml'}")
    print(f"next: py scripts/train.py {args.module}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
