# Does Task Structure Inform Effective Curriculum Learning?

Seok Jin Lee · Computational and Applied Mathematics · University of Chicago


## Contents

- `paper/Research_Paper.pdf` and `paper/Research_Paper.docx`: final report
- `protocol.md`: original frozen protocol, including the calibration-motivated pair-graph extension.
- `dataset.py`, `data_scale.py`: exact arithmetic enumeration, partition, encodings, seeded pools and example streams. No external dataset needs downloading.
- `model.py`, `reference/microgpt_original.py`: batched model and original scalar reference used for numerical checks.
- `calibrate.py`, `experiment.py`: graph calibration and all 84 downstream runs, including adaptive/replay dependencies.
- `verify.py`, `audit.py`: data/model verification and paired-run audit.
- `analyze.py`, `paper_figures.py`: recreate summary tables and figures from raw results. The four manuscript figures and their numeric aggregations are in `figures/paper/`; the original configuration-level plots are in `figures/`.
- `results/`: all 30 calibration traces, graph and diagnostic JSON, raw test/monitoring/skill-allocation CSVs, per-run audit JSON and the adaptive sequence `.npy` arrays required for exact replay. There are no saved model checkpoints; models are regenerated from seeds.
- Root CSV files: 11 aggregate analysis tables, including per-run metrics, per-configuration means, paired contrasts and compute matching.
- `requirements.txt`, `reproduce.py`, `manifest.json`, `validation.json`: dependencies, isolated reproduction entry point, file hashes and validation record.

## Environment

Python 3.12, NumPy 2.3.5, PyTorch 2.15.0+cpu, pandas 2.2.3, Matplotlib 3.10.8. CPU execution uses deterministic PyTorch operations and a single compute thread per process. The exact original CPU model, available memory and worker count are not in the retained logs. Install the archived versions where available. The PyTorch package build must be compatible with the chosen Python version and platform. No GPU or API key is needed.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Linux/Windows CPU, archived version if available:
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
# macOS: install the compatible CPU-capable build from the default index.
```

If the archived torch version is unavailable, select a compatible CPU build; this submission's repeat verification used Python 3.13.5 and PyTorch 2.10.0+cpu. Numerical trajectories can differ, even with deterministic operations and identical pools; results are not claimed to be bitwise portable. Do not overwrite the archive to force a match.

## Rebuild the figures and tables from measured results

From the extracted project root:

```bash
python reproduce.py --mode analysis --output analysis_run --workers 4
```

This verifies the submission manifest, copies the original raw files into a new directory, reruns model/data checks, reconstructs the graph from the archived calibration traces, checks pairings and recomputes the 11 aggregate CSVs and all figures. The original archive remains untouched. `analysis_run/comparison.json` records whether regenerated aggregates agree with the originals (relative tolerance 1e-9, absolute 1e-10). Figure appearance may vary by font/library version. The supplied manuscript is a fixed document, not auto-updated from fresh runs.

## Train everything from scratch

```bash
python reproduce.py --mode fresh --output fresh_run --workers 4
```

This starts with an empty results directory, regenerates the universe and pools, executes 30 calibration jobs (seeds 301–303), trains the primary and exploratory pair-graph arms (seeds 201–203), performs review and interference, verifies run completeness and regenerates the analysis. It writes all outputs in `fresh_run/`, not `results/`. Reproduction uses 556,800 optimizer updates in total; reduce worker count if memory is constrained. Timing is machine-dependent. Fresh training may differ from original runs and fresh CPU times are expected to differ. Compare the new metrics and hash records with the archived ones; `comparison.json` is diagnostic, not a test of bitwise reproducibility of new training.

For manual runs inside a new work directory with an empty `results/`, the underlying commands are:

```bash
python verify.py
python calibrate.py --workers 4
python experiment.py --workers 4
python experiment.py --extra --workers 4
python audit.py
python analyze.py
python paper_figures.py
```

The original training scripts skip existing calibration/run files. Do not run fresh training over saved `results/`. The two `experiment.py` commands must both be used to reproduce the 84-run study. `--extra` executes the exploratory pair-graph arm and its replay. The launcher uses a new directory to prevent accidentally skipping archived runs. A single downstream job can be run with `python experiment.py --one A 2 512 201 random` after creating `results/` and (for adaptive arms) calibrating.

## Measurement conventions

Four skills are disjoint; the stages, not skills, are cumulative. Accuracy is macro exact-answer accuracy, not individual token accuracy. ID and OOD in the paper's main tables are measured after the common 800-update review; OOD holds out absolute operand magnitudes 80–89. The forgetting metric is the mean change in ID accuracy on N+, N− and Z+ after 200 Z−-only updates. AUC uses the independent monitor during main training only. Graph/replay pairs consume the exact same realized multiset; fixed-order controls share their balanced multiset. A and B differ in within-skill pool distributions; both are used in the study. CPU costs include setup, sampling, policy validation and optimizer work but exclude reporting-only evaluation, unless explicitly stated. Discovery cost is separate. See the paper and protocol for details.

## Validation status

The original archive's 363 manifest entries were verified. On the available environment the model/data verification, 84-run pairing audit and saved-log analysis regeneration passed. All 11 original aggregate CSVs matched to tolerance. One fresh calibration job (301, N+) was independently run in the available, different PyTorch/Python environment; its pool hash matched but accuracy and loss trajectories were not exactly identical. Full fresh training of all 114 jobs was not rerun in preparing this package. The manuscript reports the original archived results, not the smoke-test results. See `validation.json`. No external repository link is invented; this archive provides the code directly.
