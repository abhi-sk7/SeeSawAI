"""Which modules exist, which are switched on, and in what order they run.

This is what makes the same codebase serve different clients. Client A buys person, vehicle and
smoke; client B buys person, PPE and fire. Both run this registry with a different enabled list,
and the modules nobody bought are never imported, never loaded, and never cost a millisecond.

Order matters and is worked out, not hard-coded: ppe_detection declares `depends_on: [person]`,
so the registry runs person first and hands its boxes down. Add a module tomorrow that needs
person boxes and it slots into the right place by declaring the dependency.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

from .module import DetectionModule, ModuleConfig

AI_DIR = Path(__file__).resolve().parent.parent

# every module in the platform, in feature order. A folder not listed here is not loaded.
MODULES: Dict[str, str] = {
    "person": "person_detection",
    "vehicle": "vehicle_detection",
    "ppe": "ppe_detection",
    "fire_smoke": "fire_smoke_detection",
    "crowd": "crowd_detection",
    "face": "face_detection",
    "fight": "fight_detection",
    "activity_fall": "activity_fall_detection",
}


class ModuleNotAvailable(RuntimeError):
    """A module was asked for but cannot run — usually its weights are not installed."""


class Registry:
    """Loads the modules a client bought, in dependency order."""

    def __init__(self, enabled: Optional[Iterable[str]] = None, root: Optional[Path] = None,
                 lazy: bool = True):
        self.root = Path(root) if root else AI_DIR.parent
        self.enabled: Set[str] = set(enabled) if enabled is not None else set(MODULES)
        self.lazy = lazy
        self._modules: Dict[str, DetectionModule] = {}
        self._configs: Dict[str, ModuleConfig] = {}

    # -- discovery ----------------------------------------------------------

    def config(self, key: str) -> ModuleConfig:
        """A module's config.yaml without importing or loading the model itself. The dashboard
        lists every module this way, including ones nobody has switched on."""
        if key not in self._configs:
            folder = MODULES.get(key)
            if folder is None:
                raise KeyError(f"unknown module '{key}'. Known: {', '.join(sorted(MODULES))}")
            self._configs[key] = ModuleConfig.load(AI_DIR / folder / "config.yaml")
        return self._configs[key]

    def catalogue(self) -> List[dict]:
        """Every module, with status, for the dashboard."""
        out = []
        for key in MODULES:
            try:
                config = self.config(key)
            except (KeyError, FileNotFoundError) as exc:
                out.append({"key": key, "error": str(exc)})
                continue
            weights = (Path(config.weights) if Path(config.weights).is_absolute()
                       else self.root / config.weights) if config.weights else None
            out.append({
                "key": key, "name": config.name, "task": config.task,
                "description": config.description,
                "enabled": key in self.enabled,
                "available": bool(weights and weights.exists()),
                "model_version": config.model_version,
                "classes": config.classes,
                "datasets": [d.get("name") for d in config.datasets],
                "commercial_safe": config.commercial_safe(),
                "licence": config.licence_note(),
                "depends_on": config.depends_on,
                "folder": f"ai/{MODULES[key]}/",
            })
        return out

    # -- loading ------------------------------------------------------------

    def get(self, key: str) -> DetectionModule:
        """Import and load one module. Raises ModuleNotAvailable if its weights are missing."""
        if key in self._modules:
            return self._modules[key]
        folder = MODULES.get(key)
        if folder is None:
            raise KeyError(f"unknown module '{key}'")
        imported = importlib.import_module(f"ai.{folder}.module")
        cls = getattr(imported, "MODULE", None)
        if cls is None:
            raise ModuleNotAvailable(f"ai/{folder}/module.py does not expose MODULE")
        instance: DetectionModule = cls(root=self.root)
        if not instance.available():
            raise ModuleNotAvailable(
                f"'{key}' has no weights at {instance.weights_path()}. "
                f"Train it: py scripts/train.py {key}")
        instance.load()
        self._modules[key] = instance
        return instance

    def order(self) -> List[str]:
        """Enabled modules, dependencies first. Cycles are reported, not silently tolerated."""
        resolved: List[str] = []
        visiting: Set[str] = set()

        def visit(key: str, chain: Sequence[str] = ()) -> None:
            if key in resolved or key not in self.enabled:
                return
            if key in visiting:
                raise ValueError(f"circular dependency: {' -> '.join(list(chain) + [key])}")
            visiting.add(key)
            for parent in self.config(key).depends_on:
                if parent in self.enabled:
                    visit(parent, list(chain) + [key])
            visiting.discard(key)
            resolved.append(key)

        for key in MODULES:
            visit(key)
        return resolved

    def active(self, skip_missing: bool = True) -> List[DetectionModule]:
        """Every enabled module that can actually run, in dependency order.

        `skip_missing=True` means a module whose weights are not installed is left out with a
        warning rather than stopping the platform: one untrained model must not take the
        cameras down.
        """
        out = []
        for key in self.order():
            try:
                out.append(self.get(key))
            except ModuleNotAvailable:
                if not skip_missing:
                    raise
        return out

    def missing(self) -> List[str]:
        """Enabled modules that cannot run yet. The dashboard shows these as 'needs training'."""
        out = []
        for key in self.order():
            config = self.config(key)
            if not config.weights:
                continue
            weights = (Path(config.weights) if Path(config.weights).is_absolute()
                       else self.root / config.weights)
            if not weights.exists():
                out.append(key)
        return out

    def enable(self, key: str) -> None:
        if key not in MODULES:
            raise KeyError(f"unknown module '{key}'")
        self.enabled.add(key)

    def disable(self, key: str) -> None:
        """Switch a module off and free whatever it was holding."""
        self.enabled.discard(key)
        instance = self._modules.pop(key, None)
        if instance is not None:
            instance.unload()

    def unload_all(self) -> None:
        for instance in self._modules.values():
            instance.unload()
        self._modules.clear()


def load_client_registry(path: str | Path, client: Optional[str] = None,
                         root: Optional[Path] = None) -> Registry:
    """Build a registry from configs/features.yaml.

        clients:
          acme:    {modules: [person, vehicle, fire_smoke]}
          site_b:  {modules: [person, ppe, fire_smoke]}
    """
    import yaml
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    clients = data.get("clients", {})
    if client is None:
        client = data.get("default_client") or next(iter(clients), None)
    entry = clients.get(client, {})
    modules = entry.get("modules")
    return Registry(enabled=modules, root=root)
