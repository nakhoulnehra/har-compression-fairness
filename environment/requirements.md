# Requirements and commands

## Python and packages

- Python 3.11 (all runs: 3.11.9) and PyTorch 2.7.1: the CPU build on laptops, the CUDA 11.8 build
  (`2.7.1+cu118`) on GPU machines. 2.7.1 is the newest PyTorch with a CUDA 11.8 build, which the university GPU
  machine (driver reporting CUDA 11.1) needs.
- The full pinned environment, with every transitive dependency, is [requirements.txt](requirements.txt)
  (`pip freeze`). It pins `torch==2.7.1` and adds PyTorch's CPU index, so it installs `2.7.1+cpu` on a CPU machine
  and keeps an already installed `2.7.1+cu118` on a GPU machine.
- All runs used Windows 11 (Windows PowerShell). On Linux / macOS only the virtual-environment commands differ.

| Package | Version | Used by |
|---|---|---|
| torch | 2.7.1 (CPU; `2.7.1+cu118` on GPU machines) | `lci/`, `har/`, `opex/` (models, training, compression) |
| shap | 0.51.0 | `lci/explain.py`, `har/attributions.py` (GradientExplainer) |
| numpy | 2.4.6 | everything |
| pandas | 3.1.1 | CSV outputs and analyses; Phishing fetch in `data/download.py` |
| scikit-learn | 1.9.1 | `lci/data.py` (scaling, split), F1 metrics |
| scipy | 1.17.1 | `har/data.py` (S006 decimation 100 -> 50 Hz, 20 Hz Butterworth low-pass), statistics |
| xgboost | 3.2.0 | `har/train.py` (XGBoost reference in the model selection) |
| matplotlib | 3.9.2 | `opex/analyze.py`, `opex/make_figures.py`, `opex/make_journal_figures.py` |
| ucimlrepo | 0.0.7 | Phishing fetch in `data/download.py` |
| certifi | 2026.10.23 | CA-bundle fallback for the Phishing fetch |
| pytest | 9.2.0 | `har/tests/`, `lci/tests/`, `opex/tests/` |

The HARTH / HAR70+ part of `data/download.py` and `data/verify_checksums.py` use the standard library only.

### CPU install (laptops)

```bash
winget install --id Python.Python.3.11 --version 3.11.9 --scope user --source winget   # Windows, if needed
py -3.11 -m venv .venv            # Linux/macOS: python3.11 -m venv .venv
.venv\Scripts\Activate.ps1        # cmd: .venv\Scripts\activate.bat; Git Bash: source .venv/Scripts/activate; Linux/macOS: source .venv/bin/activate
pip install -r environment/requirements.txt
python -c "import torch; print(torch.__version__)"                                     # 2.7.1+cpu
```

If PowerShell refuses to run `Activate.ps1`, allow local scripts once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### GPU install (CUDA 11.8 build of the same torch)

```bash
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r environment/requirements.txt     # keeps 2.7.1+cu118, installs every other pinned package
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expect `2.7.1+cu118 11.8 True <GPU name>`. Install the CUDA build first: on a machine without torch,
`requirements.txt` alone installs the CPU build.
CUDA 11.x builds run on any driver >= 452.39 (Windows) / 450.80.02 (Linux) through CUDA minor-version compatibility.
The GPU runners set `CUBLAS_WORKSPACE_CONFIG=:4096:8` and deterministic algorithms: results repeat on the same GPU but
are not bit-identical across GPU models or to the CPU (every result row records `device`, `gpu_name`, `machine_name`).

## Network, disk, data integrity

- One-time download from `archive.ics.uci.edu` (~356 MB): HARTH v1.2 (311 MB zip), HAR70+ (44 MB zip), Phishing
  Websites through the `ucimlrepo` API. If Python's CA store is stale, `data/download.py` retries with curl (HAR
  archives) or certifi's CA bundle (Phishing); TLS verification stays on.
- Disk: ~1.4 GB for `data/raw/`, ~1.1 GB for `.venv/`, ~0.45 GB for the window cache in `data/processed/har/`
  (143,820 windows), plus checkpoints and the SHAP cache of the stages you run.
- All 44 raw files (2 archives, 22 HARTH + 18 HAR70+ subject CSVs, 2 Phishing CSVs) must match the SHA-256 hashes in
  `data/checksums.sha256`: `python data/verify_checksums.py`.

## Commands

Run from the repository root inside the venv. `--machine-name` is written into every output file name (defaults to
the host name); use the names in [specs.md](specs.md) to reproduce the published file names. Every long stage
resumes with `--resume` (model selection and the noise floor reuse finished units without it). Times: [time.md](time.md).

### 0. Data and tests

```bash
python data/download.py                              # data/raw/, SHA-256 checked
python data/verify_checksums.py                      # 44/44 files OK
python -m har.build_windows                          # window cache + results/har-setup/ (--force rebuilds the cache)
python -m pytest har/tests lci/tests opex/tests -q
```

`build_windows` rewrites `results/har-setup/` byte for byte (`git status` stays clean) and writes the window cache
and `har-recording-stats.csv` (read by `opex.make_figures`) to `data/processed/har/`. The tests that use the real
data are skipped when `data/raw/` or the window cache is missing; with both, all 235 run.

### 1. Model selection (HARTH only)

```bash
# nakhoul-3050 (GPU)
python -m har.run_model_selection --stage all --device cuda --models cnn1d tinyhar --machine-name nakhoul-3050
python -m har.run_model_selection --stage all --device cuda --models hart deepconvlstm --machine-name nakhoul-3050
# aya-laptop (CPU)
python -m har.run_model_selection --stage all --device cpu --models xgboost --machine-name aya-laptop
python -m har.time_model_selection_cpu --machine-name Aya        # CPU latency and SHAP time of each candidate
python -m har.select_model                                       # merge, apply the rule, freeze TinyHAR
```

The 5 frozen TinyHAR fold checkpoints (and the fold-0 checkpoints of the other networks) are committed in
`data/processed/har/checkpoints/har-model-selection/`, so every later stage can start without retraining.

### 2. Baseline gap and timing of the frozen model

```bash
python -m har.run_baseline_gap                                                     # aya-laptop, CPU
python -m har.time_har_components --fold 0 --device cuda --machine-name nakhoul-3050   # also uni-2080
```

### 3. Noise floor

```bash
python -m har.run_noise_floor --folds 0 1 3 --device cuda --machine-name nakhoul-3050
python -m har.run_noise_floor --folds 2 3 4 --device cuda --machine-name uni-2080
```

### 4. Compression grid (supplementary; also trains the Park + KD 90 % models scored in step 6)

```bash
python -m har.run_compression_grid --folds 0 1 3 --device cuda --machine-name nakhoul-3050
python -m har.run_compression_grid --folds 2 3 4 --device cuda --machine-name uni-2080
python -m har.run_compression_grid --analyze          # after merging both machines' files; fold 3 = uni-2080's copy
```

### 5. Low-bit quantization

```bash
python -m har.run_diagnostic_low_bit --folds 0 1 --device cuda --machine-name uni-2080     # and, in parallel:
python -m har.run_diagnostic_low_bit --folds 2 3 4 --device cuda --machine-name uni-2080
python -m har.run_diagnostic_low_bit --analyze
```

### 6. OPEX validation (HARTH inner validation)

One terminal per block; models are built and scored on the CPU (`--threads 2` each), Setting B fine-tunes on the GPU
and waits for OPEX of the same fold, level and seed (`--wait-hours`). Folds 0-1 on nakhoul-3050:

```bash
python -u -m opex.run_validation --folds 0 --block pipeline --threads 2 --worker pipe0 --resume
python -u -m opex.run_validation --folds 1 --block pipeline --threads 2 --worker pipe1 --resume
python -u -m opex.run_validation --folds 0 --block ablations --threads 2 --worker abl0 --resume
python -u -m opex.run_validation --folds 1 --block ablations --threads 2 --worker abl1 --resume
python -u -m opex.run_validation --folds 0 1 --block baselines --threads 2 --worker base --resume
python -u -m opex.run_validation --folds 0 1 --block settingB --threads 2 --worker ftB --ft-device cuda --wait-hours 12 --g9a-machine nakhoul-3050 --resume
```

Folds 2-4 on uni-2080: the same blocks with `--folds 2`, `3`, `4` (pipeline and ablations one terminal per fold;
baselines and Setting B with `--folds 2 3 4`, `--g9a-machine uni-2080`). Machine names in the published files:
`Ansel` (nakhoul-3050's host name) and `uni-2080`.

### 7. OPEX held-out test (once, after all validation runs)

```bash
python -m opex.run_heldout --folds 0 1 --check-only                         # must list 0 missing
python -u -m opex.run_heldout --folds 0 --sets A extra B --threads 4 --resume   # one terminal per fold, on the
python -u -m opex.run_heldout --folds 1 --sets A extra B --threads 4 --resume   # machine that built the fold
```

### 8. Per-activity LCI, tables, figures (CPU, seconds)

```bash
python -m opex.per_activity --folds 0 1                        # nakhoul-3050 (reads its SHAP cache only)
python -m opex.per_activity --folds 2 3 4 --labels plain-obc   # nakhoul-3050: plain-OBC ablation, cached there
python -m opex.per_activity --folds 2 3 4 --labels paper       # uni-2080
python -m opex.analyze                                         # results/paper-final/analysis/
python -m opex.make_figures                                    # results/paper-final/figures/
python -m opex.make_journal_figures                            # results/paper-final/figures-journal/
```

`opex.analyze` prints a reproduction check (OPEX here vs the same configuration in the earlier plain-OBC run): max
|difference| of lci_indep 1.1e-7.

### 9. LCI reproduction on Phishing (supplementary)

```bash
python -m pytest lci/tests -q
python -m lci.run_lci_phishing --seeds 0 1 2 3 4 --shap_seed 0
python -m lci.time_lci_phishing_components --seed 0
```

The committed numbers were trained on aya-laptop (torch `2.7.1+cpu`). Training is not bit-identical across CPUs or
torch builds, so a rerun elsewhere gives slightly different per-seed values. The full 5-seed rerun on nakhoul-3050
(2026-12-05; the same numbers with the CPU and the cu118 build of torch) gives LCI means within 0.034 of the committed
ones (PTQ-4bit 0.695, Prune-30 / 50 / 70 % 0.873 / 0.813 / 0.739, KD 0.847; PTQ-8bit 0.981, one seed lower); the
comparison with the paper is made on the 5-seed means.

### Smoke checks (about a minute each, outputs git-ignored)

```bash
python -m har.run_model_selection --stage all --device cpu --smoke
python -m har.time_model_selection_cpu --smoke && python -m har.select_model --smoke
python -m har.run_baseline_gap --smoke
python -m har.time_har_components --fold 0 --smoke
python -m har.run_noise_floor --folds 0 --smoke
python -m har.run_compression_grid --folds 0 --smoke && python -m har.run_compression_grid --analyze --smoke --n-boot 200
python -m har.run_diagnostic_low_bit --folds 0 --smoke && python -m har.run_diagnostic_low_bit --analyze --smoke --n-boot 200
python -m opex.run_validation --folds 0 --smoke --out <dir> --ft-device cpu --g9a-machine nakhoul-3050 --stages ref pipe:P:0.8:0 base:wanda_fullrecon:0.8:0 ext:park_kd_9a:0.9:0 ft:P_fmkd:0.8:0
python -m opex.run_heldout --folds 0 --sets A B --smoke --ckpt-dir <dir>/ckpt --out <dir>/test --allow-missing
```

The `ext:park_kd_9a` stage needs the compression grid's Park + KD 90 % checkpoint of the fold (step 4); leave it
out of the smoke run on a machine without it.
