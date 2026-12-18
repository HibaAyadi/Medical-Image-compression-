"""Models are discovered from the folders models/<key>/model.py (no manual registration)."""
import importlib.util
import sys

import config
from common.base_model import BaseModel


def list_models():
    if not config.MODELS_DIR.exists():
        return []
    return sorted(p.name for p in config.MODELS_DIR.iterdir()
                  if p.is_dir() and not p.name.startswith("_") and (p / "model.py").exists())


def load_model(key) -> BaseModel:
    path = config.MODELS_DIR / key / "model.py"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; known models: {list_models()}")
    spec = importlib.util.spec_from_file_location(f"pfe_models.{key}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    cls = getattr(mod, "Model", None)
    if cls is None or not issubclass(cls, BaseModel):
        raise TypeError(f"{path} must define `class Model(BaseModel)`")
    return cls()
