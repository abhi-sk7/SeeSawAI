"""Merging several datasets into one, without the four mistakes that quietly ruin the result.

Using two or three datasets together is the right way to get accuracy — more images, more
camera angles, more lighting. But a naive `cp -r` of one dataset on top of another produces a
model that is *worse* than either, and the training logs look fine while it happens. The four
failures, in the order they bite:

1. **Class ids do not line up.** SH17 calls helmet class 2; CHV calls it 0; your third set
   calls it 1 and uses the word "hardhat". Copy the label files together and the model learns
   that a helmet is sometimes a person. `class_map` in each dataset's spec fixes this: every
   source name is mapped to one name in the unified class list, and the ids are rewritten.

2. **The same image in two datasets.** Public datasets share sources constantly. The same
   photo lands in train from one and in val from the other, the model has memorised it, and
   your validation mAP is a lie. Every image is hashed and duplicates are dropped.

3. **Class imbalance after the merge.** Dataset A has 50,000 helmets, dataset B has 400
   gloves. The model learns to ignore gloves and still scores well overall. The merge prints
   per-class counts so you see it before training, not after.

4. **Licence contamination.** Merge a non-commercial dataset into a commercial one and the
   whole result is non-commercial. The merge records which sources went in, and refuses to
   build a set marked `commercial_only` from a source that is not.

Everything is YOLO format in, YOLO format out: `images/` and `labels/` with one `.txt` per
image, `class cx cy w h` normalised.
"""
from __future__ import annotations

import hashlib
import random
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class DatasetSpec:
    """One source dataset, as named in a module's config.yaml."""

    name: str
    path: str                                  # folder holding images/ and labels/
    commercial: bool = False                   # may the trained weights be sold?
    licence: str = "unknown"
    url: str = ""
    # source class name -> unified class name. A name mapped to None is dropped entirely,
    # which is how you merge a 17-class set into a 5-class model without retagging by hand.
    class_map: Dict[str, Optional[str]] = field(default_factory=dict)
    source_classes: List[str] = field(default_factory=list)   # the source's own order
    weight: float = 1.0                        # <1 takes a random sample of this source

    @classmethod
    def from_dict(cls, d: dict) -> "DatasetSpec":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def resolve(self, root: Path) -> Path:
        path = Path(self.path)
        return path if path.is_absolute() else root / path


@dataclass
class MergeReport:
    """What the merge actually did. Read it before you start training."""

    classes: List[str]
    per_class: Dict[str, int] = field(default_factory=dict)
    per_source: Dict[str, int] = field(default_factory=dict)
    images: int = 0
    duplicates_dropped: int = 0
    labels_dropped: int = 0                    # boxes whose class mapped to None
    empty_images: int = 0                      # negatives: images with no boxes at all
    non_commercial_sources: List[str] = field(default_factory=list)
    splits: Dict[str, int] = field(default_factory=dict)

    @property
    def commercial_safe(self) -> bool:
        return not self.non_commercial_sources

    def imbalance(self) -> float:
        """Biggest class count divided by the smallest. Above ~20 and the rare classes will
        be ignored by the model however good the overall number looks."""
        counts = [n for n in self.per_class.values() if n > 0]
        return (max(counts) / min(counts)) if len(counts) > 1 else 1.0

    def warnings(self) -> List[str]:
        out = []
        missing = [name for name, n in self.per_class.items() if n == 0]
        if missing:
            out.append(f"no examples at all for: {', '.join(missing)} - the model cannot learn these")
        ratio = self.imbalance()
        if ratio > 20:
            rare = min(self.per_class.items(), key=lambda kv: kv[1] if kv[1] else 1e9)
            out.append(f"class imbalance {ratio:.0f}:1 - '{rare[0]}' has only {rare[1]} boxes "
                       f"and will be under-detected. Add more, or drop the class")
        if self.images and self.empty_images / self.images < 0.1:
            out.append(f"only {self.empty_images} negative images ({self.empty_images*100//max(1,self.images)}%) "
                       "- add images with no target object, or the model will over-trigger")
        if self.non_commercial_sources:
            out.append("non-commercial sources used: " + ", ".join(self.non_commercial_sources) +
                       " - the trained weights inherit that restriction")
        if self.duplicates_dropped:
            out.append(f"{self.duplicates_dropped} duplicate images dropped (they would have "
                       "leaked between train and val and inflated your scores)")
        return out

    def text(self) -> str:
        lines = [f"merged {self.images} images across {len(self.per_source)} sources", ""]
        lines.append("per source:")
        for name, n in sorted(self.per_source.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {name:28} {n:7} images")
        lines.append("")
        lines.append("per class (boxes):")
        for name in self.classes:
            lines.append(f"  {name:28} {self.per_class.get(name, 0):7}")
        lines.append("")
        lines.append(f"negatives (no boxes): {self.empty_images}")
        lines.append(f"duplicates dropped:   {self.duplicates_dropped}")
        lines.append(f"boxes dropped (unmapped classes): {self.labels_dropped}")
        lines.append(f"splits: {self.splits}")
        lines.append(f"commercial safe: {'yes' if self.commercial_safe else 'NO'}")
        if self.warnings():
            lines.append("")
            lines.append("WARNINGS:")
            lines += [f"  ! {w}" for w in self.warnings()]
        return "\n".join(lines)


def image_hash(path: Path, chunk: int = 1 << 16) -> str:
    """Content hash, so the same photo under two different file names is still one image."""
    digest = hashlib.sha1()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def find_pairs(folder: Path) -> List[Tuple[Path, Optional[Path]]]:
    """Every image under `folder`, with its YOLO label file when one exists.

    An image with no label file is a *negative* and is kept deliberately: those are what teach
    the model not to fire on an empty corridor.
    """
    pairs = []
    for images_dir in sorted(folder.rglob("images")):
        if not images_dir.is_dir():
            continue
        labels_dir = images_dir.parent / "labels"
        for image in sorted(images_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label = labels_dir / (image.stem + ".txt")
            pairs.append((image, label if label.exists() else None))
    return pairs


def remap_label_file(label: Optional[Path], spec: DatasetSpec,
                     class_index: Dict[str, int]) -> Tuple[List[str], int, Counter]:
    """Rewrite one label file's class ids into the unified class list.

    Returns the new rows, how many boxes were dropped, and the per-class counts. A box whose
    source class maps to None (or is absent from the map) is dropped - that is how you take
    only the helmet and vest rows out of a 17-class dataset.
    """
    if label is None:
        return [], 0, Counter()
    rows, dropped, counts = [], 0, Counter()
    for line in label.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            source_id = int(float(parts[0]))
        except ValueError:
            continue
        source_name = (spec.source_classes[source_id]
                       if 0 <= source_id < len(spec.source_classes) else str(source_id))
        target = spec.class_map.get(source_name, source_name if not spec.class_map else None)
        if target is None or target not in class_index:
            dropped += 1
            continue
        counts[target] += 1
        rows.append(" ".join([str(class_index[target])] + parts[1:5]))
    return rows, dropped, counts


def merge(
    specs: Sequence[DatasetSpec],
    classes: Sequence[str],
    out_dir: str | Path,
    root: Optional[Path] = None,
    splits: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    commercial_only: bool = False,
    seed: int = 7,
    copy: bool = True,
) -> MergeReport:
    """Build one YOLO dataset out of several, and report exactly what went in.

    `commercial_only=True` refuses any source whose licence does not allow commercial use, so
    you can keep two merged sets side by side: a big one for the prototype and a clean one for
    the model you ship.
    """
    root = Path(root) if root else Path.cwd()
    out = Path(out_dir)
    classes = list(classes)
    class_index = {name: i for i, name in enumerate(classes)}
    report = MergeReport(classes=classes)
    rng = random.Random(seed)

    usable = []
    for spec in specs:
        if not spec.commercial:
            report.non_commercial_sources.append(spec.name)
            if commercial_only:
                continue
        usable.append(spec)
    if not usable:
        raise ValueError("no usable datasets: every source is non-commercial and "
                         "commercial_only is set")

    for name in ("train", "val", "test"):
        (out / name / "images").mkdir(parents=True, exist_ok=True)
        (out / name / "labels").mkdir(parents=True, exist_ok=True)

    seen_hashes: Dict[str, str] = {}
    collected: List[Tuple[Path, List[str], str]] = []

    for spec in usable:
        folder = spec.resolve(root)
        if not folder.exists():
            raise FileNotFoundError(f"dataset '{spec.name}' not found at {folder}")
        pairs = find_pairs(folder)
        if spec.weight < 1.0:
            rng.shuffle(pairs)
            pairs = pairs[:max(1, int(len(pairs) * spec.weight))]

        kept = 0
        for image, label in pairs:
            digest = image_hash(image)
            if digest in seen_hashes:
                report.duplicates_dropped += 1
                continue
            seen_hashes[digest] = spec.name
            rows, dropped, counts = remap_label_file(label, spec, class_index)
            report.labels_dropped += dropped
            for cls, n in counts.items():
                report.per_class[cls] = report.per_class.get(cls, 0) + n
            if not rows:
                report.empty_images += 1
            collected.append((image, rows, spec.name))
            kept += 1
        report.per_source[spec.name] = kept

    for name in classes:
        report.per_class.setdefault(name, 0)

    rng.shuffle(collected)
    train_end = int(len(collected) * splits[0])
    val_end = train_end + int(len(collected) * splits[1])
    buckets = {"train": collected[:train_end], "val": collected[train_end:val_end],
               "test": collected[val_end:]}

    for split, items in buckets.items():
        report.splits[split] = len(items)
        for index, (image, rows, source) in enumerate(items):
            stem = f"{source}_{index:06d}"
            target_image = out / split / "images" / f"{stem}{image.suffix.lower()}"
            if copy:
                shutil.copy2(image, target_image)
            (out / split / "labels" / f"{stem}.txt").write_text("\n".join(rows), encoding="utf-8")

    report.images = len(collected)
    _write_data_yaml(out, classes, report)
    return report


def _write_data_yaml(out: Path, classes: Sequence[str], report: MergeReport) -> None:
    lines = [
        "# generated by ai/common/datasets.py - do not edit by hand, re-run the merge",
        f"path: {out.resolve().as_posix()}",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        "",
        f"nc: {len(classes)}",
        "names:",
    ]
    lines += [f"  {i}: {name}" for i, name in enumerate(classes)]
    lines += ["", "# provenance", f"# sources: {', '.join(report.per_source)}",
              f"# commercial safe: {report.commercial_safe}"]
    (out / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def specs_from_config(datasets: Iterable[dict]) -> List[DatasetSpec]:
    return [DatasetSpec.from_dict(d) for d in datasets]
