#!/usr/bin/env python
"""Create models/<key>/ from models/_template/ (the only allowed way to start a new model).

  python scripts/new_model.py --key nnunet_liver --name "nnU-Net Dataset006_Liver" --modes ct_only
"""
import _bootstrap  # noqa: F401
import argparse
import re
import shutil
import sys

import config
from common.modes import MODES


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True, help="folder name: lowercase letters, digits, underscores")
    ap.add_argument("--name", required=True, help="display name used in tables")
    ap.add_argument("--modes", nargs="+", default=["ct_only"], choices=list(MODES))
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[a-z][a-z0-9_]*", a.key):
        sys.exit("key must match [a-z][a-z0-9_]*")
    dst = config.MODELS_DIR / a.key
    if dst.exists():
        sys.exit(f"{dst} already exists")
    shutil.copytree(config.MODELS_DIR / "_template", dst)
    (dst / "weights").mkdir()
    (dst / "weights" / ".gitkeep").touch()
    for f in ("README.md", "model.py", "setup_weights.py"):
        p = dst / f
        t = p.read_text().replace("<model_key>", a.key).replace("<DISPLAY NAME>", a.name)
        if f == "model.py":
            t = t.replace('key = "TODO(model)"', f'key = "{a.key}"').replace('display_name = "TODO(model)"', f'display_name = "{a.name}"')
            t = t.replace('supported_modes = ("ct_only",)', f"supported_modes = {tuple(a.modes)!r}")
        p.write_text(t)
    print(f"created {dst}\nnext: fill every TODO(model) in README.md, model.py, setup_weights.py, then run\n"
          f"  python scripts/check_structure.py")


if __name__ == "__main__":
    main()
