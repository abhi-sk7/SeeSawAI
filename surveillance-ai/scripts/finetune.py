"""Fine-tune any module on your own footage, or on an object nobody has a dataset for.

Two things this does, and they are the two things you actually need after the first deployment:

**1. Adapt an existing module to your site.**

    py scripts/finetune.py ppe --data data/raw/site_ppe

    Takes the module's current weights and trains them further on a few hundred of your own
    images. This beats merging your data into the public set: a few hundred images drown in
    eight thousand, but as a second stage at a low learning rate they dominate — which is the
    point, because your camera angle and your uniforms are what the model keeps getting wrong.

**2. Add an object nobody published a dataset for.**

    py scripts/finetune.py person --data data/raw/forklift --classes forklift --new-module forklift_detection

    Scaffolds a new module folder from the existing one, with its own config.yaml, its own
    class list and its own weights, and starts it from the person model rather than from
    scratch. Forty labelled forklifts gets you further than you would expect, because the
    backbone already knows what edges and shapes look like.

Training needs ultralytics and a GPU (Colab is fine). Inference afterwards needs neither.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai.common.registry import AI_DIR, MODULES, Registry        # noqa: E402

# A low learning rate is the whole trick. The default would wash the pretrained weights away
# ("catastrophic forgetting") and you would end up with a model that knows only your 300
# images and has forgotten the 8,000 it was good at.
FINETUNE_LR = 0.0005
FREEZE_LAYERS = 10          # keep the backbone still; only the head learns your site


def scaffold(source_key: str, new_key: str, classes, data_path: str) -> Path:
    """Create ai/<new_key>/ from an existing module, with its own classes and config."""
    source_dir = AI_DIR / MODULES[source_key]
    target_dir = AI_DIR / new_key
    if target_dir.exists():
        raise SystemExit(f"{target_dir} already exists - pick another --new-module name")
    target_dir.mkdir(parents=True)

    config = yaml.safe_load((source_dir / "config.yaml").read_text(encoding="utf-8"))
    key = new_key.replace("_detection", "")
    config.update({
        "key": key,
        "name": key.replace("_", " ").title() + " Detection",
        "description": f"Custom module, fine-tuned from {source_key}.",
        "weights": f"models/{key}.onnx",
        "model_version": "v1",
        "classes": list(classes),
        "datasets": [{
            "name": f"{key}_site", "path": data_path, "commercial": True,
            "licence": "owned", "source_classes": list(classes), "class_map": {},
        }],
    })
    (target_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")

    module_py = (source_dir / "module.py").read_text(encoding="utf-8")
    class_name = "".join(part.title() for part in key.split("_")) + "Detection"
    header = (f'"""Custom module: {key}.\n\n'
              f'Scaffolded from {source_key} by scripts/finetune.py and fine-tuned on your own\n'
              f'labelled data. Classes: {", ".join(classes)}.\n'
              f'\nRegister it by adding "{key}": "{new_key}" to MODULES in ai/common/registry.py.\n"""\n')
    body = module_py[module_py.index("from __future__"):]
    old_class = next(line.split("class ")[1].split("(")[0]
                     for line in body.splitlines() if line.startswith("class "))
    body = body.replace(old_class, class_name).replace(f'key = "{source_key}"', f'key = "{key}"')
    (target_dir / "module.py").write_text(header + body, encoding="utf-8")
    (target_dir / "__init__.py").write_text("", encoding="utf-8")
    return target_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("module", help="module to fine-tune, or to start a new one from")
    parser.add_argument("--data", required=True, help="your labelled data (YOLO layout) or a data.yaml")
    parser.add_argument("--classes", nargs="*", default=None,
                        help="class names; required with --new-module")
    parser.add_argument("--new-module", default=None,
                        help="scaffold a new module folder instead of updating this one")
    parser.add_argument("--epochs", type=int, default=30, help="fewer than training: you are adapting, not learning from scratch")
    parser.add_argument("--lr", type=float, default=FINETUNE_LR)
    parser.add_argument("--freeze", type=int, default=FREEZE_LAYERS,
                        help="backbone layers to keep frozen (0 to train everything)")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--export", action="store_true", default=True, help="export ONNX when done")
    args = parser.parse_args(argv)

    if args.module not in MODULES:
        print(f"unknown module '{args.module}'. Known: {', '.join(sorted(MODULES))}")
        return 2

    registry = Registry(root=ROOT)
    config = registry.config(args.module)

    if args.new_module:
        if not args.classes:
            print("--new-module needs --classes, e.g. --classes forklift pallet")
            return 2
        folder = scaffold(args.module, args.new_module, args.classes, args.data)
        print(f"created {folder}")
        print(f"  config.yaml  classes: {', '.join(args.classes)}")
        print(f"  module.py    copied from {args.module}")
        print()
        print(f'Add this line to MODULES in ai/common/registry.py:')
        print(f'    "{args.new_module.replace("_detection", "")}": "{args.new_module}",')
        print()

    start_weights = config.extra.get("training", {}).get("base_model", "yolo11n.pt")
    checkpoint = ROOT / "models" / f"{config.key}.pt"
    if checkpoint.exists():
        start_weights = str(checkpoint)        # continue from your own trained weights
        print(f"starting from your trained checkpoint: {checkpoint}")
    else:
        print(f"no checkpoint at {checkpoint}, starting from {start_weights}")

    data = Path(args.data)
    data_yaml = data if data.suffix in (".yaml", ".yml") else data / "data.yaml"
    if not data_yaml.exists():
        print(f"\nno data.yaml at {data_yaml}")
        print("Either point --data at a folder containing one, or build it with:")
        print(f"  py scripts/merge_datasets.py {args.module}")
        return 2

    try:
        from ultralytics import YOLO
    except ImportError:
        print("\nultralytics is not installed - it is only needed for training.")
        print("  pip install ultralytics")
        print("On this PC that may not work; run this script on Colab with a GPU instead.")
        return 2

    imgsz = args.imgsz or config.input_size
    print(f"\nfine-tuning {args.module}")
    print(f"  data    {data_yaml}")
    print(f"  epochs  {args.epochs}   lr {args.lr}   freeze {args.freeze} layers   imgsz {imgsz}")
    print(f"  why low lr: a high one would overwrite what the model already knows\n")

    model = YOLO(start_weights)
    model.train(data=str(data_yaml), epochs=args.epochs, imgsz=imgsz, batch=args.batch,
                lr0=args.lr, freeze=args.freeze, device=args.device,
                project=str(ROOT / "runs"), name=f"{config.key}_finetune")

    metrics = model.val()
    print(f"\nmAP50 {metrics.box.map50:.3f}   mAP50-95 {metrics.box.map:.3f}")

    if args.export:
        exported = model.export(format="onnx", opset=12, imgsz=imgsz, simplify=True)
        target = ROOT / "models" / f"{config.key}.onnx"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exported, target)
        print(f"exported -> {target}")
        print(f"bump model_version in ai/{MODULES[args.module]}/config.yaml so the audit trail "
              f"records which weights produced which detections")
    return 0


if __name__ == "__main__":
    sys.exit(main())
