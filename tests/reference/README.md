# Reference models

Baseline of the program.

* `run_reference.py` – solves the reference models (`ipmsm_v`, `eesm`) and measures core, computing and GUI times;
  writes `baseline/<date>.json` (inputs, results table, times, computer, git commit).
* `../test_reference_models.py` – solves the inputs of the newest baseline again and compares every number of the
  results table: `uv run pytest tests/test_reference_models.py --reference` (FEMM, a few minutes).

Times depend on the computer: compare only baselines of the same computer (`machine` in the JSON).
