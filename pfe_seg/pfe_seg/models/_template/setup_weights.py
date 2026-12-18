#!/usr/bin/env python
"""Download or check the weights of <DISPLAY NAME> into models/<model_key>/weights/. TODO(model)

Must be safe to run twice (skip what is already there) and must print where the weights are.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config  # noqa: E402

WEIGHTS_DIR = config.MODELS_DIR / Path(__file__).resolve().parent.name / "weights"


def main():
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    raise NotImplementedError("TODO(model)")


if __name__ == "__main__":
    main()
