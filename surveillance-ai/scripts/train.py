"""Train one module from its merged dataset.

  py scripts/merge_datasets.py ppe        # build the dataset first
  py scripts/train.py ppe                 # then train

Everything - base model, epochs, image size, augmentation - comes from the `training:` block in
ai/<module>/config.yaml, so a training run is reproducible from the repository alone.

Needs ultralytics and a GPU; run it on Colab. The ONNX it produces runs anywhere, including on
a CPU with nothing but opencv installed.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai.common.registry import MODULES, Registry        # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("module", choices=sorted(MODULES))
    parser.add_argument("--data", default=None, help="data.yaml (default: data/merged/<module>)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    config = Registry(root=ROOT).config(args.module)
    training = config.extra.get("training", {}) or {}
    data_yaml = Path(args.data) if args.data else ROOT / "data" / "merged" / args.module / "data.yaml"

    if not data_yaml.exists():
        print(f"no dataset at {data_yaml}")
        print(f"build it first:  py scripts/merge_datasets.py {args.module}")
        return 2

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics is not installed - it is only needed for training.")
        print("  pip install ultralytics")
        print("This PC has no GPU; run this on Colab and copy the .onnx back into models/.")
        return 2

    epochs = args.epochs or training.get("epochs", 60)
    imgsz = args.imgsz or training.get("imgsz", config.input_size)
    batch = args.batch or training.get("batch", 16)
    base = training.get("base_model", "yolo11n.pt")

    print(f"training {args.module} ({config.name})")
    print(f"  base {base}   epochs {epochs}   imgsz {imgsz}   batch {batch}")
    print(f"  classes: {', '.join(config.classes)}")
    print(f"  licence: {config.licence_note()}\n")

    model = YOLO(base)
    model.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch,
                patience=training.get("patience", 15), device=args.device, resume=args.resume,
                project=str(ROOT / "runs"), name=config.key, **(training.get("augment") or {}))

    metrics = model.val()
    print(f"\nmAP50 {metrics.box.map50:.3f}   mAP50-95 {metrics.box.map:.3f}")
    for i, name in enumerate(config.classes):
        if i < len(metrics.box.p):
            print(f"  {name:16} precision {metrics.box.p[i]:.3f}  recall {metrics.box.r[i]:.3f}")
    print("\nFor an alarm, recall matters more than precision: a missed fire is worse than an")
    print("extra alert, and the Confirmer throws most stray alerts away anyway.")

    exported = model.export(format="onnx", opset=12, imgsz=imgsz, simplify=True)
    target = ROOT / Path(config.weights)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, target)
    print(f"\nexported -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
