"""Algorithm Auto-Discovery and Decorator-Based Plugin Registry."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import sys
from typing import Dict, List, Type
import yaml

from .algorithm_base import BaseIDAlgorithm


class AlgorithmRegistry:
    """Global singleton registry for BaseIDAlgorithm implementations."""

    _algorithms: Dict[str, Type[BaseIDAlgorithm]] = {}
    _load_errors: Dict[str, str] = {}

    @classmethod
    def register(cls, algo_cls: Type[BaseIDAlgorithm]) -> Type[BaseIDAlgorithm]:
        if not issubclass(algo_cls, BaseIDAlgorithm):
            raise TypeError(f"{algo_cls} must inherit from BaseIDAlgorithm")
        if not algo_cls.algo_id:
            raise ValueError(f"{algo_cls.__name__} must define a non-empty algo_id")
        cls._algorithms[algo_cls.algo_id] = algo_cls
        return algo_cls

    @classmethod
    def get(cls, algo_id: str) -> Type[BaseIDAlgorithm]:
        if algo_id not in cls._algorithms:
            raise KeyError(f"Algorithm '{algo_id}' not found. Available: {list(cls._algorithms)}")
        return cls._algorithms[algo_id]

    @classmethod
    def list_algorithms(cls) -> List[Type[BaseIDAlgorithm]]:
        return list(cls._algorithms.values())

    @classmethod
    def get_load_errors(cls) -> Dict[str, str]:
        return dict(cls._load_errors)

    @classmethod
    def discover_all(
        cls,
        workspace_root: str | Path,
        web_root: str | Path,
    ) -> List[Type[BaseIDAlgorithm]]:
        """Discover external paper adapters listed in algorithm_registry.yaml and local plugins/*.py."""
        ws_path = Path(workspace_root).resolve()
        wb_path = Path(web_root).resolve()
        for p in (str(ws_path), str(wb_path)):
            if p not in sys.path:
                sys.path.insert(0, p)

        reg_yaml = wb_path / "configs" / "algorithm_registry.yaml"
        if reg_yaml.exists():
            raw = yaml.safe_load(reg_yaml.read_text(encoding="utf-8")) or {}
            for mod_name in raw.get("external_modules", []):
                try:
                    importlib.import_module(mod_name)
                    cls._load_errors.pop(mod_name, None)
                except Exception as exc:
                    cls._load_errors[mod_name] = str(exc)

        plugins_dir = wb_path / "plugins"
        if plugins_dir.exists():
            for py_file in sorted(plugins_dir.glob("*.py")):
                if py_file.name.startswith("_"):
                    continue
                mod_key = f"plugins.{py_file.stem}"
                try:
                    spec = importlib.util.spec_from_file_location(mod_key, py_file)
                    if spec and spec.loader:
                        module = importlib.util.module_from_spec(spec)
                        sys.modules[mod_key] = module
                        spec.loader.exec_module(module)
                        cls._load_errors.pop(mod_key, None)
                except Exception as exc:
                    cls._load_errors[mod_key] = str(exc)

        return cls.list_algorithms()


def register_algorithm(algo_cls: Type[BaseIDAlgorithm]) -> Type[BaseIDAlgorithm]:
    """Class decorator registering an identification algorithm into AlgorithmRegistry."""
    return AlgorithmRegistry.register(algo_cls)
