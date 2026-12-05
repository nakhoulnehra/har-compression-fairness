# Run times

Wall-clock times of every stage of the study, from the run logs and the `seconds` columns of the result files.
Machines are described in [specs.md](specs.md): `nakhoul-3050` (laptop, RTX 3050 Ti), `uni-2080` (workstation,
RTX 2080), `aya-laptop` (laptop, CPU only). In the OPEX runs, models are built and scored on the CPU and fine-tuned
on the GPU. Times of parallel workers on one machine are per worker.

## 1. Data

| Command | Machine | Time |
|---|---|---|
| `python data/download.py` (HARTH 296 MB + HAR70+ 42 MB zips, Phishing, extraction, SHA-256 check) | aya-laptop | 158 s (network-bound) |
| `python data/verify_checksums.py` (44 files) | aya-laptop | 1.4 s |
| `python -m har.build_windows --force` (40 CSVs, 8.7 M rows -> 143,820 windows, folds, explain windows, backgrounds) | aya-laptop | 35.5 s |
| `python -m har.build_windows` (from the window cache) | aya-laptop | 4.2 s |

## 2. Model selection (RQ: which small network) — HARTH only

| Command | Machine | Time |
|---|---|---|
| `run_model_selection --stage all --models cnn1d tinyhar --device cuda` | nakhoul-3050 | 21.6 min (TinyHAR 6.9 min: tuning 187 s, 5 folds 226 s; CNN1D 14.6 min) |
| `run_model_selection --stage all --models hart deepconvlstm --device cuda` | nakhoul-3050 | 83.2 min (HART 22.9 min, DeepConvLSTM 60.2 min) |
| `run_model_selection --stage all --models xgboost --device cpu` | aya-laptop | 8.7 min (tuning 227 s, 5 folds 292 s) |
| Per epoch on 51k training windows, GPU | nakhoul-3050 | TinyHAR 4.2 s, CNN1D 9.3-11 s, HART 9-11.7 s, DeepConvLSTM 25-32 s |
| CPU SHAP per window (GradientExplainer, nsamples 200) | aya-laptop | TinyHAR 0.175 s, CNN1D 0.295 s, HART 0.335 s, DeepConvLSTM 1.196 s |

## 3. Frozen-model measurements

| Command | Machine | Time |
|---|---|---|
| `python -m har.run_baseline_gap` (5 fold models on 42,248 HARTH + 5 x 17,403 HAR70+ windows, bootstraps) | aya-laptop | 28.6 s |
| `python -m har.time_har_components --fold 0 --device cuda` | nakhoul-3050 / uni-2080 | 186.6 s / 209.1 s |
| Component costs (fold 0): CE epoch / Park epoch / SHAP for 660 windows | nakhoul-3050 | 2.5 s / 52.0 s / 92.2 s |
| | uni-2080 | 1.5 s / 65.9 s / 87.4 s |

## 4. Noise floor (tau_k and the SHAP ceiling), per fold

| Fold | Machine | Wall | Retraining 3 seeds | SHAP (18 calls) |
|---|---|---|---|---|
| 0 | nakhoul-3050 | 709 s | 104 s | 603 s |
| 1 | nakhoul-3050 | 890 s | 160 s | 728 s |
| 2 | uni-2080 | 720 s | 97 s | 622 s |
| 3 | uni-2080 (used) / nakhoul-3050 (check) | 690 s / 1,204 s | 93 s / 440 s | 596 s / 763 s |
| 4 | uni-2080 | 692 s | 70 s | 622 s |

## 5. Compression grid (standard pruning, KD, Park, PTQ 8 / 4 bit; 38 models per fold)

| Folds | Machine | Time per fold |
|---|---|---|
| 0, 1, 3 | nakhoul-3050 | 2 h 34 min, 2 h 39 min, 2 h 42 min (Park / Park + KD: ~22 min per 20-epoch run) |
| 2, 3, 4 | uni-2080 | 3 h 46 min, 3 h 55 min, 3 h 32 min (13,572 / 14,075 / 12,710 s) |
| `--analyze` (10,000 bootstraps) | nakhoul-3050 | 13 s |

## 6. Low-bit quantization (PTQ 4 / 3 / 2 bit, LAMP + refit, per-layer 2-bit; 21 models per fold, no training)

| Folds | Machine | Time per fold |
|---|---|---|
| 0, 1 (one process) and 2, 3, 4 (a second process, same GPU) | uni-2080 | 2,613 / 2,788 / 2,703 / 2,539 / 2,212 s |
| `--analyze` | uni-2080 | 6.6 s |

## 7. OPEX validation (HARTH inner validation, 5 folds x 3 calibration seeds)

Per model (mean `seconds_total` of the validation `-models.csv`; building and scoring on CPU, KD on the GPU):

| Model | nakhoul-3050 | uni-2080 |
|---|---|---|
| OPEX (7 budget candidates built + KL choice + SHAP scoring) | 243 s (build 164 s) | 190 s |
| Wanda + refit / magnitude + refit | 96 s / 84 s | 81 s / 73 s |
| OBC + refit / SparseGPT + refit | 67 s / 63 s | 61 s / 58 s |
| ablation: magnitude masks | 404 s | 301 s |
| OPEX + KD (20 epochs) | 401 s (KD 348 s) | 378 s |
| LAMP + KD / magnitude + KD | 186 s / - | 125 s / 116 s |
| Park + KD, 80 % (20 epochs) | 1,809 s | 1,891 s |

Per block and fold (sum of model times):

| Block | nakhoul-3050, folds 0 / 1 | uni-2080, folds 2 / 3 / 4 |
|---|---|---|
| pipeline (OPEX at 50 / 70 / 80 / 90 %, 3 seeds, all candidates scored) | 5,465 / 7,509 s | 2,669 / 2,275 / 1,913 s |
| ablations | 7,963 / 5,376 s | 5,705 / 5,050 / 4,662 s |
| baselines | ~2,980 s per fold | 2,566 / 2,581 / 2,523 s |
| Setting B | 8,524 / 7,538 s | 8,716 / 7,370 / 5,351 s |

On nakhoul-3050 the 8 workers (2 threads each) of folds 0-1 ran in parallel, about 8 h wall.

## 8. OPEX held-out test (22 HARTH + 18 HAR70+ subjects, 71 models per fold)

| Folds | Machine | Time |
|---|---|---|
| 0, 1 (one worker per fold, 4 threads) | nakhoul-3050 | ~3.1 h per fold (140-200 s per model; set A 6,606 s, extra 2,265 s, B 2,296 s) |
| 2, 3, 4 | uni-2080 | not recorded (no log kept); per model as on nakhoul-3050 |

## 9. Analysis and figures (CPU)

| Command | Machine | Time |
|---|---|---|
| `python -m opex.per_activity` (from the SHAP cache, no SHAP) | nakhoul-3050 | 23-32 s per fold |
| `python -m opex.analyze` (all tables, 5 folds) | nakhoul-3050 | 15-18 s |

## 10. LCI reproduction (Phishing / ResidualMLP, 5 seeds)

| Command | Machine | Time |
|---|---|---|
| `python -m lci.run_lci_phishing --seeds 0 1 2 3 4 --shap_seed 0` | aya-laptop (torch 2.7.1) | 489 s (97 s per seed) |
| `python -m lci.time_lci_phishing_components --seed 0` | nakhoul-3050 / aya-laptop | 141.6 s / 194.6 s (SHAP 93 % / 89 % of it) |

## 11. Reproduction checks of this repository (nakhoul-3050, fresh clone, 2026-12-05)

Every command of [requirements.md](requirements.md) run in a fresh clone (smoke mode for the training stages), with
the project venv (torch `2.7.1+cu118`). A second fresh clone with a new venv built from `requirements.txt`
(torch `2.7.1+cpu`) and freshly downloaded data ran the same commands except the GPU ones: every command succeeded,
with the same identical outputs and times within 25 % (Phishing reproduction 954 s, its timing 174 s).
"Identical" = byte-identical to the committed files.

| Command | Time |
|---|---|
| `python data/download.py` into an empty folder (44/44 files OK) | 306 s (2026-12-04; network-bound) |
| `python -m har.build_windows` without a cache (results/har-setup/ identical) / from the cache | 15 s / 11 s |
| `python -m pytest har/tests lci/tests opex/tests -q` (235 passed) | 92 s |
| `python -m har.run_baseline_gap` (all result CSVs identical) | 18 s |
| `python -m har.select_model --merge-only` (merged tables identical) | 6 s |
| `python -m har.run_compression_grid --analyze` / `python -m har.run_diagnostic_low_bit --analyze` (tables identical) | 22 s / 14 s |
| `python -m opex.per_activity --folds 0 1` (from the SHAP cache; identical) | 42 s |
| `python -m opex.analyze` / `python -m opex.make_figures` (identical) | 14 s / 5 s |
| `python -m opex.make_journal_figures` (identical) | 6 s |
| `python -m lci.run_lci_phishing --seeds 0 1 2 3 4 --shap_seed 0` / `python -m lci.time_lci_phishing_components --seed 0` | 847 s / 181 s |
| Smoke: model selection (5 candidates, CPU) / CPU timing / `select_model` | 36 / 10 / 5 s |
| Smoke: baseline gap / component timing / noise floor | 7 / 14 / 14 s |
| Smoke: compression grid / grid `--analyze` / low-bit / low-bit `--analyze` | 66 / 13 / 31 / 9 s |
| Smoke: OPEX validation (ref, OPEX, Wanda, OPEX + KD; CPU fine-tuning) / held-out test | 59 / 29 s |
| Smoke on the GPU (`--device cuda`): model selection (TinyHAR) / component timing / noise floor | 13 / 13 / 15 s |

## Totals (recorded compute)

| Stage | Compute |
|---|---|
| Model selection | 1.75 h GPU (nakhoul-3050) + 9 min CPU (aya-laptop) |
| Noise floor, 6 fold runs | 1.4 h |
| Compression grid, 6 fold runs | 7.9 h (nakhoul-3050) + 11.2 h (uni-2080) |
| Low-bit quantization, 5 folds | 3.6 h (uni-2080; 2.1 h wall with two processes) |
| OPEX validation, folds 0-1 | ~8 h wall (nakhoul-3050, 8 workers) |
| OPEX held-out test, folds 0-1 | 3.2 h wall (nakhoul-3050, 2 workers) |
