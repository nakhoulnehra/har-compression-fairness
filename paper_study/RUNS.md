# Paper runs (plan v3, `plan/paper-runs-plan.pdf`): commands

Code: `run_paper.py` (validation: pipeline, baselines, ablations, bounds, Setting B), `heldout.py` (held-out test),
`analyze_paper.py` (tables, paired tests, FA-LCI, figure), `test_paper_study.py` (tests).
Folds: 3050 (Ansel) = folds 0, 1; 2080 = folds 2, 3, 4. Every command resumes with `--resume`: after a stop
(01:50 cut-off, reboot) run the same command again; at most one model (or one budget candidate) is redone.

## What changed for v3

- **P = the pipeline with the new step 2** (asymmetric interleaved OBC + per-unit refit + final refit, KL budget
  choice) = `enhance_study`'s PA, the same code path (test: bit-for-bit equal).
- Ablations remove one part from the new P: `P-noblend`, `P-uniform` (equal cuts), `P-l1mask` (magnitude masks,
  K = 5 with the full refit), `P-norefit` (OBC's own OBS updates around W*, no ridge refits), `P-n64`, `P-n256`,
  `P-plainobc` (= the v2 pipeline = enhance_study's P; 70 % here, 80 / 90 % reused from `results/enhance-study/`).
- Bounds: every P model also scores its 7 budget candidates; `P-ub` / `P-lb` = highest / lowest inner-val LCI
  (oracle on validation; the held-out test uses those picks). Setting B adds `P-ub_fmkd` / `P-lb_fmkd` (seed 0).
- Setting B: `lamp_kd` (LAMP + refit + KD, v3's tuned lr 3e-4) at 80 and 90 % (3 seeds, so the 90 % row is in the
  same table), `l1_kd` 3 seeds, `park_kd` 80 % (new), `park_kd_9a` = the 9A park_kd 90 % model of the fold, scored.
- A Setting B worker waits (`--wait-hours`) for P of the same fold / level / seed from another terminal.

## Setup

3050 (this repo): nothing to do; tests: `python -m pytest paper_study/test_paper_study.py -q` (9 pass, ≈ 35 s).

2080: pull, copy `data/processed/` from the 3050 (windows, frozen models, SHAP cache; the 2080 keeps its own
`checkpoints/har-compression-grid/`), then:

```powershell
$env:PYTHONPATH = "bit-reduction-test"
python -m pytest paper_study/test_paper_study.py -q
python -m paper_study.run_paper --folds 2 --smoke --out $env:TEMP\pf-smoke --g9a-machine uni-2080 --stages ref pipe:P:0.8:0 pipe:P-norefit:0.8:0 base:wanda_fullrecon:0.8:0 ext:park_kd_9a:0.9:0 ft:P_fmkd:0.8:0 ft:P-ub_fmkd:0.8:0 ft:lamp_kd:0.8:0 ft:park_kd:0.8:0
python -m paper_study.heldout --folds 2 --sets A B --smoke --ckpt-dir $env:TEMP\pf-smoke\ckpt --out $env:TEMP\pf-smoke\test --allow-missing
```

## Validation block (every terminal: repo root, venv on, `$env:PYTHONPATH = "bit-reduction-test"`)

3050 (6 terminals, ≈ 12 threads, ≈ 9 GB RAM):

```powershell
python -u -m paper_study.run_paper --folds 0 --block pipeline --threads 2 --worker pipe0 --resume
python -u -m paper_study.run_paper --folds 1 --block pipeline --threads 2 --worker pipe1 --resume
python -u -m paper_study.run_paper --folds 0 --block ablations --threads 2 --worker abl0 --resume
python -u -m paper_study.run_paper --folds 1 --block ablations --threads 2 --worker abl1 --resume
python -u -m paper_study.run_paper --folds 0 1 --block baselines --threads 2 --worker base --resume
python -u -m paper_study.run_paper --folds 0 1 --block settingB --threads 2 --worker ftB --ft-device cuda --wait-hours 12 --g9a-machine nakhoul-3050 --resume
```

2080 (8 terminals; with fewer than 16 CPU threads or 16 GB RAM, use `--threads 1` or run the ablations for
folds 2 3 4 in one terminal):

```powershell
python -u -m paper_study.run_paper --folds 2 --block pipeline --threads 2 --worker pipe2 --resume
python -u -m paper_study.run_paper --folds 3 --block pipeline --threads 2 --worker pipe3 --resume
python -u -m paper_study.run_paper --folds 4 --block pipeline --threads 2 --worker pipe4 --resume
python -u -m paper_study.run_paper --folds 2 --block ablations --threads 2 --worker abl2 --resume
python -u -m paper_study.run_paper --folds 3 --block ablations --threads 2 --worker abl3 --resume
python -u -m paper_study.run_paper --folds 4 --block ablations --threads 2 --worker abl4 --resume
python -u -m paper_study.run_paper --folds 2 3 4 --block baselines --threads 2 --worker base --resume
python -u -m paper_study.run_paper --folds 2 3 4 --block settingB --threads 2 --worker ftB --ft-device cuda --wait-hours 12 --g9a-machine uni-2080 --resume
```

Blocks (`run_paper.BLOCKS`): pipeline = P at 80, 90, 70, 50 %, seeds 0-2, with the 7 candidates scored;
baselines = Wanda, magnitude (80 / 90 / 70 / 50 %), OBC, SparseGPT (80 / 90 %), seeds 0-2; ablations = table 4;
settingB = l1_kd, lamp_kd (3 seeds), park_kd_9a 90 %, P_fmkd (3 seeds), bounds + fmkd (seed 0), park_kd 80 %.
Output: `results/paper-final/validation/` (`-models`, `-candidates`, `-candidate-lci`, per-subject CSVs, config);
checkpoints `data/processed/har/checkpoints/paper-final/` (+ `cand/`, `done/` markers).

## Merge + check (3050)

Bring the 2080's `results/paper-final/validation/*` over (git or copy), then
`python -m paper_study.analyze_paper` (validation tables; prints the reproduction check P vs enhance PA, which
must be 0 on every shared (fold, seed) pair). On each machine, before the test:
`python -m paper_study.heldout --folds 0 1 --check-only` (2080: `--folds 2 3 4`) must list 0 missing.

## Held-out test block (one terminal per fold, on the machine that built the fold)

```powershell
python -u -m paper_study.heldout --folds 0 --sets A extra B --threads 4 --resume     # 3050; also --folds 1
python -u -m paper_study.heldout --folds 2 --sets A extra B --threads 3 --resume     # 2080; also 3, 4
```

Output: `results/paper-final/test/paper-final-test-tinyhar-{A,extra,B}-fold<k>-per-subject.csv`.

## Analysis (3050, CPU, seconds)

```powershell
python -m paper_study.analyze_paper
```

Writes `results/paper-final/analysis/`: `paper-validation-summary-per-method-and-level.csv`,
`paper-validation-paired-vs-pipeline.csv`, `paper-validation-all-models-per-fold-seed.csv`,
`paper-test-summary-per-method-level-and-group.csv` (LCI per group, FA-LCI, occlusion, accuracy, pooled
macro-F1), `paper-test-paired-vs-pipeline-per-subject.csv`, `paper-test-per-subject-seed-mean.csv`,
`paper-lci-vs-sparsity-setting-a.png`, `paper-validation-lci-vs-output-kl.csv`,
`paper-test-per-activity-lci-and-accuracy.csv`.

Per-activity LCI (plan section 4) needs each fold's per-window SHAP, cached only on the machine that ran its held-out
test. On each machine (CPU, ≈ 30 s per fold; stops if a cache file is missing, never computes SHAP):

```powershell
python -m paper_study.per_activity --folds 0 1                       # 3050 (done)
python -m paper_study.per_activity --folds 2 3 4 --labels enhance    # 3050: plain OBC 80 / 90 % (done)
python -m paper_study.per_activity --folds 2 3 4 --labels paper      # 2080 (done, commit ae2a5bb)
```

Then `python -m paper_study.analyze_paper` again on the 3050 (done 2026-11-30, per-activity on all 5 folds).
