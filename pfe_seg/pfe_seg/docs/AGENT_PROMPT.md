# Prompt to give an AI agent when adding a model

Copy everything below the line, fill the fields in angle brackets, and send it together with access to the repository.

---

You are working in the repository `pfe_seg` (comparison of liver tumor segmentation models on WAW-TACE and MCT-LTDiag).
Before doing anything, read `AGENTS.md`, `docs/ADDING_A_MODEL.md`, `docs/OUTPUT_SCHEMA.md` and the two existing model folders
`models/totalseg_lesions/` and `models/_template/`. Follow `AGENTS.md` strictly; if a rule and my request conflict, stop and ask me.

Task: add the model below as ONE new folder `models/<key>/`. Do not edit any other file except a commented optional
dependency line in `requirements.txt`. Do not write metric code, do not change paths or result layout, do not commit weights, data or results.

Model description (I fill this):
- Key (snake_case, family first): <key>
- Display name: <name>
- Paper / repository / license: <links>
- Weights source: <URL, Hugging Face id, or how to obtain>
- Input expected (3D CT? 2D slices? resampling? intensity window? orientation?): <details>
- Extra input used: <none | automatic liver mask | ground-truth liver mask | tumor box per lesion>
- Output and label ids that mean tumor: <details>
- Known hardware needs: <GPU memory, runtime>

Procedure:
1. Create the branch `model/<key>` from `dev`.
2. Run `python scripts/new_model.py --key <key> --name "<name>" --modes <modes from the extra input above>`.
3. Fill `setup_weights.py`, `model.py` and `README.md` (every section, no `TODO(model)` left, write `unknown` where the source does not say).
4. Run `python scripts/check_structure.py` and `pytest tests -q`; fix until both pass.
5. Smoke test on two cases: `python scripts/run_inference.py --model <key> --dataset waw_tace --mode <mode> --limit 2` then
   `python scripts/run_evaluation.py --model <key> --dataset waw_tace --mode <mode> --limit 2`.
6. Commit with message `model(<key>): <what>`. Do not push unless I ask.

Final answer must contain: the list of files created, the modes supported and how each extra input is used, the label mapping,
seconds per case and GPU memory seen in the smoke test, every assumption you made, and every question you could not resolve.
