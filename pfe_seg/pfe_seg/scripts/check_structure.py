#!/usr/bin/env python
"""Structure checker. Run before every commit and after adding a model or dataset; exit code 1 = violations.

Checks: required files, one folder per model with the required files and README sections, adapter interface,
no leftover TODO(model), no duplicated metric code outside evaluation/, no hard-coded absolute paths,
result folders named <dataset>/<mode>, .gitignore rules.
"""
import _bootstrap  # noqa: F401
import ast
import re
import sys
from pathlib import Path

import config
from common.base_model import BaseModel
from common.modes import MODES
from common.registry import list_models, load_model

REQUIRED_TOP = ["README.md", "AGENTS.md", "config.py", "requirements.txt", ".gitignore", "docs/ADDING_A_MODEL.md",
                "docs/OUTPUT_SCHEMA.md", "docs/AGENT_PROMPT.md", "models/_template/model.py"]
README_SECTIONS = ["## Source", "## Weights", "## Input and output", "## Label mapping",
                   "## Supported input modes", "## Hardware and runtime notes", "## Commands"]
BANNED_DEF = re.compile(r"(dice|iou|hausdorff|surface_dist|jaccard)", re.I)
ABS_PATH = re.compile(r"""["'](/home/|/content/|/mnt/|/Users/|C:\\)""")
GITIGNORE_NEEDED = ["models/*/weights/*", "models/*/results/", "data/*", "comparisons/"]
ALLOW_ABS = {"config.py", "check_structure.py"}


def py_files():
    skip = {".git", "__pycache__", "venv", ".venv"}
    return [p for p in config.REPO_DIR.rglob("*.py") if not skip & set(p.parts)]


def main():
    bad = []
    root = config.REPO_DIR
    for f in REQUIRED_TOP:
        if not (root / f).exists():
            bad.append(f"missing required file: {f}")

    for key in list_models():
        d = config.MODELS_DIR / key
        if not re.fullmatch(r"[a-z][a-z0-9_]*", key):
            bad.append(f"models/{key}: folder name must be lowercase snake_case")
        for f in ("README.md", "model.py", "setup_weights.py", "weights/.gitkeep"):
            if not (d / f).exists():
                bad.append(f"models/{key}: missing {f}")
        for f in ("README.md", "model.py", "setup_weights.py"):
            if (d / f).exists() and "TODO(model)" in (d / f).read_text():
                bad.append(f"models/{key}/{f}: unfilled TODO(model)")
        if (d / "README.md").exists():
            txt = (d / "README.md").read_text()
            bad += [f"models/{key}/README.md: missing section '{s}'" for s in README_SECTIONS if s not in txt]
        try:
            m = load_model(key)
            if m.key != key:
                bad.append(f"models/{key}: Model.key is {m.key!r}, must equal the folder name")
            if not m.display_name or "TODO" in m.display_name:
                bad.append(f"models/{key}: display_name not set")
            if not m.supported_modes or not set(m.supported_modes) <= set(MODES):
                bad.append(f"models/{key}: supported_modes must be a non-empty subset of {list(MODES)}")
            if type(m).predict is BaseModel.predict:
                bad.append(f"models/{key}: predict() not implemented")
        except Exception as e:
            bad.append(f"models/{key}: cannot load model.py ({type(e).__name__}: {e})")
        results = d / "results"
        if results.exists():
            for ds in (p for p in results.iterdir() if p.is_dir()):
                if ds.name not in config.DATASETS:
                    bad.append(f"{ds}: dataset folder not in config.DATASETS")
                for md in (p for p in ds.iterdir() if p.is_dir()):
                    if md.name not in MODES:
                        bad.append(f"{md}: mode folder not in common.modes.MODES")

    for p in py_files():
        rel = p.relative_to(root)
        tree = ast.parse(p.read_text())
        in_eval = rel.parts[0] in ("evaluation", "tests")
        if not in_eval:
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and BANNED_DEF.search(node.name):
                    bad.append(f"{rel}:{node.lineno}: metric code '{node.name}' belongs in evaluation/ only")
        if p.name not in ALLOW_ABS and ABS_PATH.search(p.read_text()):
            bad.append(f"{rel}: hard-coded absolute path (use config.py or paths.py)")

    gi = (root / ".gitignore").read_text() if (root / ".gitignore").exists() else ""
    bad += [f".gitignore lacks rule: {r}" for r in GITIGNORE_NEEDED if r not in gi]

    if bad:
        print(f"{len(bad)} violation(s):")
        for b in bad:
            print("  -", b)
        sys.exit(1)
    print(f"structure OK | models: {list_models()} | datasets: {list(config.DATASETS)} | modes: {list(MODES)}")


if __name__ == "__main__":
    main()
