# Does Compression Break Explainability?

**OPEX: output-preserving pruning that keeps SHAP explanations faithful in wearable activity recognition, for older
adults too.**

Aya Al Saleh, Nakhoul Nehra — CSC 689 Research Methods in Computer Science, Lebanese American University, 2026.

Wearable models are compressed to fit small devices, and their predictions are explained with SHAP. We test whether
compression keeps those explanations faithful, and equally faithful for older adults (HAR70+) as for the general
adults the model is trained on (HARTH). We measure faithfulness with the Logic Consistency Index (LCI, Tulla et al.
2026) and our fairness-aware FA-LCI (the worse group's LCI), and propose OPEX, a one-shot, label-free pruning method
that keeps the compressed model's outputs, and with them its SHAP explanations, close to the original's.

## Research questions and answers

All numbers are held-out test results on 40 people never used for training or tuning (22 HARTH general adults,
18 HAR70+ older adults), mean over 5 subject-wise folds; details in [results/README.md](results/README.md).

| | Question | Answer |
|---|---|---|
| RQ0 | Can FA-LCI validly measure explanation faithfulness and its subgroup gap? | Yes. The uncompressed model compared with itself (two SHAP runs) gives LCI 0.919 / 0.915 (general / older), the ceiling, equal for both groups; retraining noise gives tau_k = 0.58-0.66 per fold. A second explainer (occlusion) ranks the methods the same way (80 %: OPEX 0.818 vs OBC 0.751). |
| RQ1 | How does compression affect SHAP faithfulness? | It breaks explanations faster than accuracy. Magnitude pruning: FA-LCI 0.915 -> 0.758 at 80 % (accuracy -2.4 pt) and 0.633 at 90 %. Quantization (same-SHAP-seed LCI, ceiling 1): 3-bit (27.2 KB, 8x smaller) keeps FA-LCI 0.867, 2-bit (20.7 KB) drops to 0.556. |
| RQ2 | Do older and walking-aid users lose more? | Older adults lose more accuracy (uncompressed: 76.3 % vs 90.8 %, gap -14.5 pt; walking-aid users 69.9 %), and pruning widens the gap (magnitude 90 %: older 63.6 %). Explanation faithfulness stays within 0.04 between groups for every method at 80 and 90 %. |
| RQ3 | Can an explanation-preserving method do better than standard pruning? | Yes. OPEX FA-LCI 0.860 / 0.797 at 80 / 90 % vs magnitude 0.758 / 0.633, Wanda 0.744 / 0.630, OBC 0.832 / 0.680, SparseGPT 0.718 / 0.522; with KD fine-tuning 0.857 / 0.835 vs LAMP + KD 0.830 / 0.767. Better for 31-40 of 40 people in all 14 paired comparisons (one-sided Wilcoxon, p < 0.001). Older-adult accuracy at 90 %: 74.0 % (OPEX) vs 63.6 % (magnitude). |

Limitations: one model (TinyHAR); a small walking-aid group (5, inferred); no gain at light compression (50 %).

## OPEX in one paragraph

Given the frozen model and ~980 unlabelled training windows (plus one mixup blend of each), OPEX prunes every layer in
forward order with Optimal Brain Compression (Frantar et al. 2022) around the ridge solution that reproduces the
original layer's outputs from the pruned model's own inputs, refits the kept weights by ridge regression after each
layer and once more at the end, and does this for 7 layer-group budgets; it keeps the budget whose softmax outputs
are closest to the original's (lowest KL on the calibration windows). No labels, no gradient training and no SHAP are
used to prune or choose; SHAP is used only to evaluate. "OPEX + KD" adds 20 epochs of distillation. Code:
[opex/prune.py](opex/prune.py) (method), [opex/run_validation.py](opex/run_validation.py) (pipeline, baselines,
ablations).

## Repository layout

| Path | Contents |
|---|---|
| [data/](data/) | `download.py` (HARTH, HAR70+, Phishing from UCI), `verify_checksums.py`, pinned SHA-256 hashes. Raw data go to `data/raw/` (git-ignored). |
| [har/](har/) | HAR study code: data pipeline (`build_windows`), candidate models with every value cited to its paper (`models.py`), training, SHAP and LCI per subject, compression primitives (`compression.py`, `pruning.py`), statistics, and the stage scripts listed below. Tests in `har/tests/`. |
| [opex/](opex/) | OPEX and its evaluation: method and Setting A baselines (`prune.py`), fold context and scoring (`context.py`, `scoring.py`), validation runs (`run_validation.py`), held-out test (`run_heldout.py`), per-activity LCI, tables (`analyze.py`) and figures (`make_figures.py`; article versions in `make_journal_figures.py`). Tests in `opex/tests/`. |
| [lci/](lci/) | The LCI metric (`metric.py`) and its reproduction of Tulla et al. (2026) on Phishing Websites. Tests in `lci/tests/`. |
| [results/](results/) | Every result file, one folder per experiment; [results/README.md](results/README.md) gives the key numbers of each file. Supporting experiments are in [results/supplementary/](results/supplementary/). |
| [environment/](environment/) | [requirements.md](environment/requirements.md) (setup and every command), [requirements.txt](environment/requirements.txt) (pinned packages), [specs.md](environment/specs.md) (the three machines), [time.md](environment/time.md) (run times). |
| `data/processed/` | Git-ignored caches (windows, checkpoints, SHAP), rebuilt by the scripts; the frozen model-selection checkpoints in `data/processed/har/checkpoints/har-model-selection/` are committed. |
| `papers/` | Not included (copyrighted): the source papers that `har/models.py` cites by section and page for every architecture value. |

## Setup

Python 3.11 and PyTorch 2.7.1 (CPU build on laptops, CUDA 11.8 build on GPU machines); full instructions in
[environment/requirements.md](environment/requirements.md). All runs used Windows 11; on Linux / macOS only the
virtual-environment commands differ.

```bash
git clone https://github.com/nakhoulnehra/har-compression-fairness.git
cd har-compression-fairness
py -3.11 -m venv .venv                               # Linux/macOS: python3.11 -m venv .venv
.venv\Scripts\Activate.ps1                           # cmd: .venv\Scripts\activate.bat; Git Bash: source .venv/Scripts/activate; Linux/macOS: source .venv/bin/activate
pip install -r environment/requirements.txt          # CPU; on a GPU machine install the CUDA build of torch first (requirements.md)
python data/download.py                              # ~356 MB from the UCI repository, SHA-256 checked
python data/verify_checksums.py                      # 44/44 files OK
python -m har.build_windows                          # window cache in data/processed/har/, results/har-setup/
python -m pytest har/tests lci/tests opex/tests -q   # 235 passed
```

Tests that use the real data are skipped when `data/raw/` or the window cache is missing; with both, all 235 run.

## Reproducing the study

Run from the repository root. Every long stage resumes after an interruption (with `--resume`; model selection and
the noise floor reuse finished units by themselves), takes `--folds`, writes one CSV per fold and machine, and has a `--smoke` mode (tiny sizes, outputs to `*-smoke` folders or `--out`) that checks the pipeline in
about a minute. GPU stages take `--device cuda`. Times per machine: [environment/time.md](environment/time.md).

| Step | Command | Output |
|---|---|---|
| 1. Windows, folds, explain windows, SHAP backgrounds | `python -m har.build_windows` | `results/har-setup/` |
| 2. Model selection (4 settings per candidate on fold 0, best trained on 5 folds) | `python -m har.run_model_selection --stage all --device cuda`, then `python -m har.time_model_selection_cpu` and `python -m har.select_model` | `results/har-model-selection/` (TinyHAR frozen) |
| 3. Baseline gap on HAR70+ (first HAR70+ use) | `python -m har.run_baseline_gap` | `results/har-baseline-gap/` |
| 4. Noise floor (tau_k, SHAP ceiling) | `python -m har.run_noise_floor --folds 0 1 2 3 4 --device cuda` | `results/har-noise-floor/` |
| 5. Compression grid (magnitude, SNIP, Park, KD, PTQ 8/4 bit) | `python -m har.run_compression_grid --folds 0 1 2 3 4 --device cuda`, then `--analyze` | `results/supplementary/har-compression-grid*/` |
| 6. Low-bit quantization (PTQ 4/3/2 bit, LAMP + refit) | `python -m har.run_diagnostic_low_bit --folds 0 1 2 3 4 --device cuda`, then `--analyze` | `results/har-diagnostic-low-bit/` |
| 7. OPEX validation (pipeline, baselines, ablations, Setting B) | `python -m opex.run_validation --folds <k> --block {pipeline,baselines,ablations,settingB} --resume` | `results/paper-final/validation/` |
| 8. OPEX held-out test | `python -m opex.run_heldout --folds <k> --sets A extra B --resume` | `results/paper-final/test/` |
| 9. Per-activity LCI, tables, figures | `python -m opex.per_activity --folds <k>`, `python -m opex.analyze`, `python -m opex.make_figures`, `python -m opex.make_journal_figures` | `results/paper-final/{test,analysis,figures,figures-journal}/` |
| 10. LCI reproduction on Phishing (supplementary) | `python -m lci.run_lci_phishing --seeds 0 1 2 3 4 --shap_seed 0` | `results/supplementary/lci-phishing-reproduction/` |

Step 5 also trains the Park + KD 90 % models that step 7 scores (`ext:park_kd_9a`). `opex.per_activity` (step 9)
computes no SHAP: it reads the SHAP cache that step 8 wrote, so it runs on the machine that ran step 8 for those
folds. `opex.analyze`, `opex.make_figures` and `opex.make_journal_figures` read only the committed CSVs and rebuild
`analysis/`, `figures/` and `figures-journal/` byte for byte from a fresh clone (after step 1). The exact per-machine
commands (which folds ran where, worker splits) are in [environment/requirements.md](environment/requirements.md).

## Data

- [HARTH v1.2](https://archive.ics.uci.edu/dataset/779/harth): 22 adults, back + thigh accelerometers (training and
  general test group).
- [HAR70+](https://archive.ics.uci.edu/dataset/780/har70): 18 adults aged 70+, the same sensors (test only, in every
  fold); 5 walking-aid users, inferred from the absence of stairs.
- [Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites) (UCI 327, CC BY 4.0): only for
  validating our LCI implementation against Tulla et al. (2026).

Both HAR datasets are resampled to 50 Hz, low-pass filtered at 20 Hz and cut into 2.56 s windows (128 samples,
6 channels) over 7 shared activities; windows overlap 50 % in training only.

## Provenance

Each result folder keeps the configuration of its run (command line, git commit, machine, torch version, window
hashes). Some configuration files record module names from before the code was reorganised:
`paper_study.run_paper` -> `opex.run_validation`, `paper_study.heldout` (with `gap_study_v4.test_confirm`) ->
`opex.run_heldout`, `paper_study.analyze_paper` -> `opex.analyze`, `paper_study.per_activity` ->
`opex.per_activity`, `paper_study.make_figures` -> `opex.make_figures`, `har.run_sanity_walking_aid` ->
`har.run_baseline_gap`. The plain-OBC ablation at 80 / 90 % and the reproduction check of OPEX come from an earlier
run of the same code path (`results/paper-final/plain-obc-ablation/`). Checked on fold 0, the reorganised code builds
the same models as the original code bit for bit (OPEX, its ablations and the four Setting A baselines); the OPEX
and ablation models also equal the stored checkpoints bit for bit, and the baselines match them to within 1.2e-7
in the LSTM weights, the same run-to-run floating-point difference the original code shows.
