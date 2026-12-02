"""What every feature module in ai/ looks like, and how it loads its config.

One class, `DetectionModule`, and one file per feature. A module owns:

  * its datasets (several of them — see common/datasets.py)
  * its weights and their version
  * its thresholds
  * its inference
  * whatever post-processing turns raw boxes into the thing a person cares about
    ("helmet present" is a box; "this worker has no helmet" is the answer)

Nothing outside the module knows which architecture it uses. Swap YOLO for RT-DETR inside
person_detection/ and nothing else in the platform changes.

Each module's config.yaml carries the lot, so retraining or repointing a module is a config
edit, not a code edit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

from .detection import Detection


@dataclass
class ModuleConfig:
    """One module's config.yaml, loaded."""

    key: str
    name: str
    description: str = ""
    task: str = "detection"            # detection, density, temporal, pose, classification
    weights: str = ""                  # path under models/, relative to the project root
    model_version: str = "v0"
    input_size: int = 640
    conf: float = 0.35
    nms: float = 0.45
    classes: List[str] = field(default_factory=list)
    # The model's own class list is `classes`. `report_classes` narrows what this module
    # reports, which is how one 80-class model serves both person_detection and
    # vehicle_detection without running twice. Empty means report everything.
    report_classes: List[str] = field(default_factory=list)
    datasets: List[Dict[str, Any]] = field(default_factory=list)
    depends_on: List[str] = field(default_factory=list)
    every_n_frames: int = 1            # the orchestrator's hint: how often this needs to run
    priority: int = 5                  # 1 = highest. Used when the CPU cannot keep up
    enabled: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "ModuleConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(**{k: v for k, v in data.items() if k in known}, extra=extra)

    def commercial_safe(self) -> bool:
        """True only when every dataset this module was trained on allows commercial use.

        Worth checking before a model ships: training on a non-commercial dataset makes the
        resulting weights non-commercial too, and that is easy to forget six months later.
        """
        return all(d.get("commercial", False) for d in self.datasets) if self.datasets else False

    def licence_note(self) -> str:
        blocked = [d["name"] for d in self.datasets if not d.get("commercial", False)]
        if not blocked:
            return "all datasets allow commercial use"
        return ("prototype only - trained on non-commercial data: " + ", ".join(blocked) +
                ". Fine-tune on your own footage before shipping.")


class DetectionModule:
    """Base class for every feature in ai/. Subclass it in <feature>/module.py."""

    key: str = ""
    config_file: str = "config.yaml"

    def __init__(self, config: Optional[ModuleConfig] = None, root: Optional[Path] = None):
        self.root = Path(root) if root else Path(__file__).resolve().parent.parent.parent
        self.config = config or ModuleConfig.load(self.module_dir() / self.config_file)
        self.key = self.config.key or self.key
        self._backend = None
        self.loaded = False

    @classmethod
    def module_dir(cls) -> Path:
        import inspect
        return Path(inspect.getfile(cls)).resolve().parent

    # -- lifecycle ----------------------------------------------------------

    def weights_path(self) -> Optional[Path]:
        if not self.config.weights:
            return None
        path = Path(self.config.weights)
        return path if path.is_absolute() else self.root / path

    def available(self) -> bool:
        """Can this module actually run? A module whose weights are missing says so rather
        than crashing the pipeline at the first frame."""
        path = self.weights_path()
        return path is not None and path.exists()

    def load(self) -> "DetectionModule":
        """Load the weights. Called once, lazily, so a disabled module costs nothing."""
        self.loaded = True
        return self

    def unload(self) -> None:
        self._backend = None
        self.loaded = False

    # -- inference ----------------------------------------------------------

    def detect(self, frame: np.ndarray, context: Optional[Dict[str, Any]] = None) -> List[Detection]:
        """Boxes for one frame.

        `context` carries what earlier modules already found this frame, keyed by module name.
        That is how ppe_detection reads person boxes without running a second person model:
        the orchestrator runs person_detection first and passes its output down.
        """
        raise NotImplementedError

    def status(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "name": self.config.name,
            "task": self.config.task,
            "enabled": self.config.enabled,
            "available": self.available(),
            "loaded": self.loaded,
            "weights": str(self.weights_path()) if self.weights_path() else None,
            "model_version": self.config.model_version,
            "classes": self.config.classes,
            "conf": self.config.conf,
            "datasets": [d.get("name") for d in self.config.datasets],
            "commercial_safe": self.config.commercial_safe(),
            "licence": self.config.licence_note(),
            "depends_on": self.config.depends_on,
        }
