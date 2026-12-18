#!/usr/bin/env python
"""Run one model on one dataset in one input mode (finishes unfinished cases, safe to restart).

  python scripts/run_inference.py --model totalseg_lesions --dataset waw_tace --mode ct_only
  python scripts/run_inference.py --model totalseg_lesions --dataset mct_ldiag --mode ct_only --limit 3

Output: models/<model>/results/<dataset>/<mode>/inference/
"""
import _bootstrap  # noqa: F401
import argparse

import config
from common.modes import MODES
from common.inference import run_inference
from common.registry import list_models, load_model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list_models())
    ap.add_argument("--dataset", required=True, choices=list(config.DATASETS))
    ap.add_argument("--mode", default="ct_only", choices=list(MODES))
    ap.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--limit", type=int, default=None, help="only the first N pending cases (quick test)")
    ap.add_argument("--force", action="store_true", help="re-run cases that already have a prediction")
    ap.add_argument("--no-keep-raw", action="store_true", help="delete model-native outputs after the binary mask is saved")
    args = ap.parse_args(argv)
    run_inference(load_model(args.model), args.dataset, args.mode, device=args.device, limit=args.limit,
                  force=args.force, keep_raw=not args.no_keep_raw)


if __name__ == "__main__":
    main()
