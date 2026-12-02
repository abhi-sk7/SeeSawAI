"""What is installed, what is enabled, and what still needs training.

  py scripts/status.py
  py scripts/status.py --client acme

The first thing to run after cloning: it tells you exactly which modules can run right now and
which are waiting on weights, without starting a camera.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai.common.registry import Registry, load_client_registry     # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--client", default=None, help="client name from configs/features.yaml")
    args = parser.parse_args(argv)

    features = ROOT / "configs" / "features.yaml"
    registry = (load_client_registry(features, args.client, root=ROOT)
                if features.exists() and args.client else Registry(root=ROOT))

    print(f"{'module':16} {'enabled':8} {'weights':9} {'commercial':11} datasets")
    print("-" * 86)
    for entry in registry.catalogue():
        if "error" in entry:
            print(f"{entry['key']:16} ERROR  {entry['error']}")
            continue
        print(f"{entry['key']:16} "
              f"{'yes' if entry['enabled'] else 'no':8} "
              f"{'ready' if entry['available'] else 'MISSING':9} "
              f"{'safe' if entry['commercial_safe'] else 'NC':11} "
              f"{', '.join(entry['datasets'] or ['-'])}")

    missing = registry.missing()
    if missing:
        print(f"\n{len(missing)} module(s) need weights:")
        for key in missing:
            print(f"  py scripts/merge_datasets.py {key}   &&   py scripts/train.py {key}")
    else:
        print("\nevery enabled module has weights")

    unsafe = [e["key"] for e in registry.catalogue()
              if not e.get("error") and e["enabled"] and not e["commercial_safe"]]
    if unsafe:
        print(f"\ntrained on non-commercial data, fine-tune on your own footage before shipping:")
        print(f"  {', '.join(unsafe)}")
    print(f"\nrun order: {' -> '.join(registry.order())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
