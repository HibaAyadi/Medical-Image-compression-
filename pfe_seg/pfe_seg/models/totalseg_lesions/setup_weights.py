#!/usr/bin/env python
"""Download the TotalSegmentator 'liver_lesions' weights into models/totalseg_lesions/weights/ (TOTALSEG_HOME_DIR).

If the download asks for a license key (some TotalSegmentator tasks do), get the free academic key from
https://backend.totalsegmentator.com/license-academic/ and register it with  totalseg_set_license -l <key>
(run it with TOTALSEG_HOME_DIR set to the weights folder printed below).
Then:       python models/totalseg_lesions/setup_weights.py
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config  # noqa: E402

WEIGHTS_DIR = config.MODELS_DIR / "totalseg_lesions" / "weights"


def main():
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    exe = shutil.which("totalseg_download_weights")
    if exe is None:
        sys.exit("totalseg_download_weights not found: pip install TotalSegmentator in the active venv")
    env = dict(os.environ, TOTALSEG_HOME_DIR=str(WEIGHTS_DIR))
    print(f"weights folder: {WEIGHTS_DIR}")
    subprocess.run([exe, "-t", "liver_lesions"], env=env, check=True)
    print("done")


if __name__ == "__main__":
    main()
