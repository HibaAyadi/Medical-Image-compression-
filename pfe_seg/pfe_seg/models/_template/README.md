# <DISPLAY NAME> (`<model_key>`)

One paragraph: what the model is and what it segments. TODO(model)

## Source
- Paper: TODO(model)
- Code repository: TODO(model)
- License: TODO(model)
- Version or commit used: TODO(model)

## Weights
- Where they come from and how they are downloaded: `python models/<model_key>/setup_weights.py`
- They are stored in `models/<model_key>/weights/` (git-ignored). TODO(model)

## Input and output
- Input preprocessing done by the adapter (orientation, resampling, intensity window): TODO(model)
- Raw output format and where it is saved (`results/<dataset>/<mode>/inference/raw/`): TODO(model)

## Label mapping
- Which output label ids count as TUMOR (the adapter returns only these): TODO(model)
- Other labels that are saved but not scored: TODO(model)

## Supported input modes
List the modes from `common/modes.py` that the model supports and how each extra input is used. TODO(model)

## Hardware and runtime notes
- Minimum GPU memory, typical seconds per case, known problems or hangs: TODO(model)

## Commands
```
python scripts/run_inference.py  --model <model_key> --dataset waw_tace  --mode ct_only
python scripts/run_evaluation.py --model <model_key> --dataset waw_tace  --mode ct_only
```
