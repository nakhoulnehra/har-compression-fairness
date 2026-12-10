# Results

Every result of the study, one folder per experiment. Main folders hold what the paper reports; `supplementary/`
holds supporting experiments. `{k}` = fold 0-4, `{m}` = machine (`nakhoul-3050` / `Ansel` = the RTX 3050 Ti laptop,
`uni-2080` = the RTX 2080 workstation, `aya-laptop` / `Aya` = the CPU laptop; [../environment/specs.md](../environment/specs.md)).
Each run folder keeps its `-config.json` files (command, git commit, machine, torch, window hashes) and `logs/`.

Two LCI protocols are used. **Same-seed LCI** (compression grid, low-bit quantization): original and compressed
model explained with the same SHAP seed, ceiling 1.0. **Independent-seed LCI** (`lci_indep`, OPEX runs, the paper's
main metric): model SHAP seed 1 vs original seed 0, so the uncompressed ceiling is the SHAP-noise level
(0.919 general / 0.915 older on the held-out test). FA-LCI = the worse group's mean LCI.

## Where each headline number comes from

| Claim | Number | File |
|---|---|---|
| TinyHAR chosen: most accurate network, smallest | macro-F1 0.824, acc 91.9 %, 54,273 parameters (XGBoost 0.826) | `har-model-selection/` (final per fold) |
| Older adults start lower | accuracy 76.3 % vs 90.8 % general; walking aid 69.9 % | `har-baseline-gap/har-baseline-gap-tinyhar-group-summary.csv` |
| Ceiling and noise floor | SHAP noise 0.915 / 0.917; tau_k 0.58-0.66 | `har-noise-floor/` |
| Standard pruning breaks explanations | magnitude FA-LCI 0.758 (80 %, acc -2.4 pt) / 0.633 (90 %) | `paper-final/analysis/paper-test-summary-per-method-level-and-group.csv` |
| 3-bit OK, 2-bit breaks | FA-LCI 0.867 (27.2 KB) / 0.556 (20.7 KB), same-seed | `har-diagnostic-low-bit/har-diag-lowbit-a-headline-per-setting.csv` |
| OPEX best at 80 / 90 % | FA-LCI 0.860 / 0.797; OBC 0.832 / 0.680; +KD 0.857 / 0.835 vs LAMP + KD 0.830 / 0.767 | `paper-final/analysis/paper-test-summary-per-method-level-and-group.csv` |
| Better for almost every person | 31-40 / 40 subjects, all 14 comparisons p < 0.001 | `paper-final/analysis/paper-test-paired-vs-pipeline-per-subject.csv` |
| Older-adult accuracy at 90 % | OPEX 74.0 %, OPEX + KD 75.6 %, magnitude 63.6 % (uncompressed 76.3 %) | `paper-final/figures/fig12-...png`, test summary |
| Explanations follow output KL | Spearman LCI vs calibration KL -0.81 / -0.83, vs accuracy +0.46 / +0.80 (80 / 90 %) | `paper-final/analysis/paper-validation-lci-vs-output-kl.csv` |
| Ablations at 90 % | magnitude masks -0.130, no refit -0.035, equal cuts -0.032, no blends -0.009 | `paper-final/analysis/paper-test-paired-vs-pipeline-per-subject.csv` |
| Calibration data needed (80 %) | 64 / 256 / ~980 windows: LCI 0.862 / 0.861 / 0.871 | `paper-final/analysis/paper-test-per-subject-seed-mean.csv` |
| Second explainer agrees | occlusion LCI 80 %: OPEX 0.818 vs OBC 0.751 | test summary (`occ_lci_all`) |
| Per activity | OPEX >= best baseline in 14 / 14 cells at 90 %, 12 / 14 at 80 % | `paper-final/analysis/paper-test-per-activity-lci-and-accuracy.csv` |

---

## har-setup/

HARTH and HAR70+ cut into 128-sample (2.56 s) windows of 6 axes (back + thigh), 7 shared classes, 50 Hz, 20 Hz
low-pass; subject-wise folds, normalisation statistics, explain windows and SHAP backgrounds. Written by
`python -m har.build_windows`; every choice is seeded (42) and made before any model exists. Walking-aid status is
inferred (503, 505, 513, 514, 515: the only HAR70+ subjects with no stairs rows).

- `har-window-counts-per-subject.csv`: windows per subject and split. HARTH training 191-6,300, HARTH test 97-3,161, HAR70+ 674-1,184 per subject.
- `har-window-counts-per-group-and-class.csv`: HARTH train 84,169 windows (22 subjects), HARTH test 42,248 (22), HAR70+ 17,403 (18; walking aid 4,479). Sitting is 51 % of HARTH, walking 48 % of HAR70+; stairs 2.8 % of HARTH training, 0.4 % of HAR70+ (77 windows).
- `har-dropped-data-summary.csv`: every transformation or drop per subject. S006 decimated 100 -> 50 Hz; 771,053 non-shared HARTH rows dropped (12.3 %, mostly running and cycling); 644 / 255 gaps > 40 ms, never crossed by a window.
- `har-fold-assignment.csv`: 5 folds; HARTH test sets of 4-5 subjects (8,209-8,702 windows); 14-15 training and 3 validation subjects per fold; all 18 HAR70+ subjects are test-only in every fold.
- `har-inner-validation-subjects.csv`: 3 validation subjects per fold (seed 42 + fold, subjects with >= 1,000 windows); fold 0: S010, S020, S021.
- `har-normalisation-stats-per-fold.csv`: per-fold channel mean / std from training subjects only (back_x mean -0.90 to -0.87 g; std 0.21-0.69 g).
- `har-explain-windows.csv`: the 1,200 fixed explain windows (30 per subject, class-stratified; 660 general, 540 older), the same for every model.
- `har-explain-windows-per-subject-class-and-group.csv`: explain windows per class and group (general 660, older 540, walking aid 150).
- `har-shap-background-windows.csv`: 100 training windows per fold, class-stratified (14-15 per class).
- `har-explain-and-background-windows-per-fold.csv`: per fold 660-690 test explain windows, 90 validation explain windows, 100 background windows.
- `har-calibration-windows-fold{0,1}.csv`: the calibration set (<= 10 training windows per subject and class, seed 46; 978 / 967 windows) that every one-shot method uses; the code rebuilds it and checks it against these files.

## har-model-selection/

Model choice on HARTH only (4 settings per candidate tuned on fold 0, best one trained on all 5 folds). TinyHAR is
frozen: lr 1e-3, width 1.0, 54,273 parameters (`har-frozen-model-config.json`).

- `tuning/har-tune-<model>-<setting>-fold0-{m}.csv` (+ `-config.json`, `-history.csv`; 60 files): fold-0 validation macro-F1 of each setting. Best: XGBoost 0.832, TinyHAR 0.818, DeepConvLSTM 0.768, CNN1D 0.761, HART 0.743.
- `final/har-final-<model>-fold{k}-{m}.csv` (+ `-config.json`, `-history.csv`, `-per-subject.csv`, `-confusion.csv`; 125 files): test on each fold's held-out subjects. Mean over folds, macro-F1 / accuracy: **TinyHAR 0.824 / 91.9 %**, CNN1D 0.797 / 90.8 % (316,167 parameters), HART 0.796 / 91.1 % (355,379), DeepConvLSTM 0.770 / 90.3 % (458,183), XGBoost (reference) 0.826 / 93.3 % (253-569 trees).
- `har-model-selection-{tuning,final-per-fold,per-subject-metrics,summary}.csv`: merged tables. Pooled macro-F1 over the 22 test subjects: XGBoost 0.829, TinyHAR 0.820, CNN1D 0.795, HART 0.792, DeepConvLSTM 0.772.
- `har-frozen-model-config.json`: the frozen model, the selection rule and its trace (TinyHAR is the only network within 2 pt of the best F1).
- `timing/har-cpu-inference-and-shap-time-Aya.csv` (+ config): CPU SHAP s/window | latency ms: TinyHAR 0.175 | 2.05, CNN1D 0.295 | 1.74, HART 0.335 | 6.88, DeepConvLSTM 1.196 | 10.79.
- `logs/`: terminal output of every unit and session.

## har-baseline-gap/

The frozen TinyHAR's 5 fold models on HAR70+ (first use of HAR70+), before any compression. `python -m
har.run_baseline_gap`, CPU. Bootstrap CIs (10,000, seed 42) and Mann-Whitney U.

- `har-baseline-gap-tinyhar-group-summary.csv`: subject-mean accuracy (7 classes): general 90.8 %, **older 76.3 %**, walking aid 69.9 %, other older 78.7 %. On Ustad's merged 4 classes: 95.5 / 84.6 / 74.7 / 88.4 %.
- `har-baseline-gap-tinyhar-group-tests.csv`: older - general accuracy -14.5 pt [-20.6, -9.4] (7 classes), -10.9 pt [-17.2, -6.1], p < 0.001 (4 classes); other older - walking aid +13.7 pt (p = 0.075), without subject 503 +18.9 pt (p = 0.003).
- `har-baseline-gap-tinyhar-per-subject.csv`, `-per-subject-per-fold.csv`: per subject (and fold) accuracy and macro-F1; subject 514 (walking aid) is the outlier (40.5 % accuracy).
- `har-baseline-gap-tinyhar-pooled-accuracy-and-stairs-f1-per-fold.csv`: pooled accuracy and stairs F1; older stairs F1 0.05 / 0.12 (up / down) vs general 0.79 / 0.70.
- `har-baseline-gap-tinyhar-general-recheck-vs-model-selection.csv`: CPU re-prediction of the 22 HARTH test subjects equals the stored GPU values (max |difference| 0).
- `har-baseline-gap-tinyhar-config.json`, `logs/`: run configuration (28.6 s).

## har-noise-floor/

Per fold: the frozen TinyHAR against 3 retrained seeds (retrain noise) and against 2 further SHAP seeds (SHAP noise),
same-seed LCI on the explain windows. Files `har-noise-floor-tinyhar-fold{k}-{m}-{tau,group-summary,per-subject-lci,retrained-models}.csv`,
`-config.json`, `logs/` (folds 0, 1 on nakhoul-3050; 2, 3, 4 on uni-2080; fold 3 also on nakhoul-3050 as a check).

- `-tau.csv`: tau_k = min retrain-noise inner-val LCI: 0.659, 0.583, 0.630, 0.624 (0.610 on nakhoul-3050), 0.613 for folds 0-4; all below Tulla's 0.85.
- `-group-summary.csv`: mean over folds, retrain noise general 0.688 / older 0.694; **SHAP noise general 0.915 / older 0.917**: before compression, explanations are as stable for older adults as for the general group.
- `-per-subject-lci.csv`: per subject, noise type and seed (retrain 0.60-0.93, SHAP 0.81-0.98 on fold 0).
- `-retrained-models.csv`: inner-val macro-F1 of seed 0 and the retrained seeds (fold 0: 0.818 vs 0.832 / 0.785 / 0.817).

## har-diagnostic-low-bit/

Quantization below ~30 KB, no retraining: per-channel PTQ at 4 / 3 / 2 bits, LAMP + refit pruning at 90 / 95 %
(fp32 and + 4-bit), and each layer alone at 2 bits. Same-seed LCI (ceiling 1.0). Folds 0-4 on uni-2080.

- `har-diag-lowbit-a-headline-per-setting.csv`: per setting, size, validation and test metrics. FA-LCI | size | accuracy general / older:
  - original 1.000 | 212.0 KB | 90.8 / 76.3 %
  - ptq_pc4 0.934 | 33.7 KB | 90.6 / 75.2 %
  - **ptq_pc3 0.867 | 27.2 KB | 89.8 / 77.1 %**
  - **ptq_pc2 0.556 | 20.7 KB | 68.0 / 47.3 %**
  - LAMP + refit 90 % 0.470 | 26.6 KB (33.1 with bitmask) | 85.1 / 68.2 %; 95 % 0.267 | 16.3 KB | 61.4 / 54.3 %
  - LAMP 90 % + 4-bit 0.460 | 10.5 KB (16.9) | 84.7 / 66.5 %
  - Older - general LCI gap between -0.033 and +0.003 for every setting (CI excludes 0 only for ptq_pc4, -0.026); no "silent break" (LCI below tau with accuracy within 1 pt) in any fold or on the test.
- `har-diag-lowbit-a-layer-sensitivity-2bit.csv`: inner-val LCI drop when one tensor alone is 2-bit: convs.0 0.184 (140 weights, 46 % of the full 2-bit drop), convs.9 0.149, convs.6 0.148, convs.3 0.139, fusion 0.127; attention and head <= 0.050.
- `har-diag-lowbit-a-test-fa-lci-bootstrap-ci.csv`, `-test-group-summary-gaps-bootstrap-ci.csv`, `-test-safe-explanation-rate.csv`, `-test-stairs-and-pooled-f1-per-group.csv`, `-test-per-class-lci-drift.csv`, `-test-per-subject-pooled-over-folds.csv`: the test tables behind the headline (bootstrap CIs over subjects, 10,000 draws).
- `har-diag-lowbit-a-validation-inner-val-per-fold.csv`, `-validation-inner-val-summary.csv`: inner-val LCI / F1 per fold (ptq_pc3 LCI_val 0.900, F1 0.817; ptq_pc2 0.599, 0.496).
- `har-diag-lowbit-a-analysis-config.json`; per fold `har-diag-lowbit-tinyhar-fold{k}-uni-2080-{models,per-subject-metrics,per-subject-class-lci,per-group-class-lci}.csv`, `-config.json`, `-shap-48-segments.npz` (per-window SHAP), `logs/`.

## paper-final/

OPEX and its comparison. Validation on HARTH inner val (5 folds x 3 calibration seeds), then one held-out test on
the 40 test subjects. Folds 0-1 on nakhoul-3050 (`Ansel`), 2-4 on uni-2080. `P` = OPEX in file and method names;
`P-ub` / `P-lb` = OPEX's best / worst of its 7 budgets picked by validation LCI; `_fmkd` = + KD; `park_kd_9a` = the
compression grid's Park + KD 90 % model.

### validation/

`paper-final-validation-tinyhar-fold{k}-{m}-{w}-{models,candidates,candidate-lci,candidate-per-subject-lci,per-subject-lci}.csv`,
`-config.json`, `logs/`; workers `{w}`: `pipe` (OPEX at 50-90 % with all 7 budgets scored), `abl` (ablations),
`base` (Wanda, magnitude, OBC, SparseGPT, each + refit), `ftB` (Setting B). Mean lci_indep over 5 folds x 3 seeds
(from `analysis/paper-validation-summary-per-method-and-level.csv`): OPEX 0.921 / 0.907 / **0.868 / 0.798** at
50 / 70 / 80 / 90 %; Wanda 0.916 / 0.858 / 0.765 / 0.620; magnitude 0.909 / 0.871 / 0.761 / 0.614; OBC 80 / 90 %
0.817 / 0.685; SparseGPT 0.717 / 0.476; OPEX + KD 0.882 / 0.861; LAMP + KD 0.847 / 0.780.

### test/

- `paper-final-test-tinyhar-{A,extra,B}-fold{k}-per-subject.csv`: every validation model of the fold (71: set A 40, extra 15, B 16) per test subject and group: lci_indep, ceiling, occlusion LCI, agreement, accuracy, label / prediction strings.
- `paper-final-test-tinyhar-per-activity-fold{k}.csv`: per (model, group, subject, activity) with >= 3 explain windows, from the SHAP cache; ~9,500 rows per fold; per-subject LCI recomputed equals the held-out lci_indep (max |difference| 0).
- `paper-final-test-tinyhar-per-activity-plain-obc-fold{2,3,4}.csv`: the same for the plain-OBC ablation (744-768 rows per fold).
- `logs/`: held-out runs on nakhoul-3050.

### analysis/ (`python -m opex.analyze`)

- `paper-validation-summary-per-method-and-level.csv`: the validation means above. Ablations 80 / 90 %: no blend 0.858 / 0.785, equal cuts 0.860 / 0.771, magnitude masks 0.823 / 0.694, no refit 0.865 / 0.747, plain OBC 0.867 / 0.763; budget bounds ub 0.884 / 0.815, lb 0.792 / 0.709.
- `paper-validation-paired-vs-pipeline.csv`: OPEX - method over 15 (fold, seed) pairs: 90 % Wanda +0.177, magnitude +0.184, OBC +0.113, SparseGPT +0.321 (15/15, p < 1e-4); OPEX vs its oracle budget -0.016 / -0.018.
- `paper-validation-all-models-per-fold-seed.csv`: one row per validation model (input of the tables; `source` = `enhance-study` marks the plain-OBC rows of the earlier run).
- `paper-validation-lci-vs-output-kl.csv`: Spearman over Setting A models, 50 / 70 / 80 / 90 %: LCI vs calibration KL -0.53 / -0.77 / -0.81 / -0.83, vs accuracy +0.37 / +0.68 / +0.46 / +0.80. Inside OPEX's 7 budgets, the KL pick loses 0.006-0.018 LCI to the best budget.
- `paper-test-summary-per-method-level-and-group.csv`: per method and level, LCI / occlusion LCI / accuracy / macro-F1 per group and FA-LCI (original: LCI 0.919 / 0.915, accuracy 90.8 / 76.3 %). FA-LCI 80 / 90 %: **OPEX 0.860 / 0.797**, Wanda 0.744 / 0.630, magnitude 0.758 / 0.633, OBC 0.832 / 0.680, SparseGPT 0.718 / 0.522; **OPEX + KD 0.857 / 0.835**, LAMP + KD 0.830 / 0.767, magnitude + KD 0.819 / 0.718, Park + KD 0.762 (80 %) / 0.706 (90 %). 50 %: all methods 0.905-0.906. Accuracy 80 / 90 %: OPEX 83.6 / 82.7 %, magnitude 81.9 / 73.0 %, OBC 83.6 / 73.8 %. Older accuracy: OPEX 75.0 / 74.0 %, OPEX + KD 75.9 / 75.6 %, LAMP + KD 76.2 / 75.4 %, magnitude 73.6 / 63.6 %.
- `paper-test-paired-vs-pipeline-per-subject.csv`: OPEX - method per subject (40). 80 %: Wanda +0.111 (40/40), magnitude +0.105 (40/40), OBC +0.037 (33/40), SparseGPT +0.145 (40/40), LAMP + KD +0.037 (33/40), magnitude + KD +0.050 (36/40), Park + KD +0.106 (39/40). 90 %: +0.158, +0.157, +0.115, +0.271 (all 40/40), LAMP + KD +0.035 (31/40), magnitude + KD +0.083 (36/40), Park + KD +0.093 (37/40). All p < 0.001. Ablations at 90 %: magnitude masks +0.130, no refit +0.035, equal cuts +0.032, plain OBC +0.030, no blends +0.009.
- `paper-test-per-subject-seed-mean.csv`: one row per subject x method x level (seed means); 80 % OPEX all-subject LCI 0.871 (64 / 256 calibration windows: 0.862 / 0.861).
- `paper-test-per-activity-lci-and-accuracy.csv`: per method, level, group and activity: LCI (all 5 folds) and recall. Walking and standing are the hardest activities; OPEX >= the best of 7 baselines in 14 / 14 activity x group cells at 90 % (+0.008 to +0.087) and 12 / 14 at 80 % (general standing -0.015, general sitting -0.002).
- `paper-lci-vs-sparsity-setting-a.png`: test LCI vs sparsity, Setting A methods.

### figures/ (`python -m opex.make_figures`; reads `analysis/` and `har-setup/` only)

- `dataset-summary.csv`: HARTH 22 adults, 34.8 h, 84,169 training / 42,248 test windows; HAR70+ 18 older adults (5 walking aid), 12.6 h, 17,403 test windows.
- `fig01` dataset windows per activity and subjects per group; `fig02` headline FA-LCI vs sparsity with ceiling, OPEX bounds, best and standard baseline (A: OPEX 0.905 / 0.890 / 0.860 / 0.797; B: 0.857 / 0.835); `fig03` budget bounds (90 %: P-ub 0.797, OPEX 0.797, P-lb 0.715, OBC 0.680); `fig04` all Setting A methods; `fig05` per-subject gains of OPEX; `fig06` accuracy vs FA-LCI; `fig07` general vs older LCI (OPEX 0.879 / 0.860 at 80 %, 0.807 / 0.797 at 90 %); `fig08` ablations; `fig09` Setting B; `fig10` validation LCI vs calibration KL and vs accuracy; `fig11` per-activity gain heatmap; `fig12` older-adult accuracy per method.

### figures-journal/ (`python -m opex.make_journal_figures`; reads `analysis/`, `har-setup/`, `../har-diagnostic-low-bit/` and `../har-baseline-gap/` only)

The article versions of the figures: the same data and plotting code as `figures/`, without the slide-style titles
and with OPEX (not P) in every label, at 300 dpi.

- `fig01`-`fig12`: as in `figures/`.
- `fig13-low-bit-quantization-fa-lci-vs-size-and-layer-sensitivity.png`: (a) test FA-LCI (same SHAP seed) against model size for PTQ 4 / 3 / 2 bit and LAMP + refit at 90 / 95 % (+ 4-bit), with bootstrap CIs (PTQ 3-bit 0.867 at 27.2 KB, 2-bit 0.556 at 20.7 KB); (b) inner-validation LCI drop when one tensor alone is 2-bit (convs.0 0.184).
- `fig14-baseline-accuracy-per-subject-and-group.png`: accuracy of the uncompressed TinyHAR per held-out subject: general 90.8 %, older without walking aid 78.7 %, walking aid (inferred) 69.9 %.

### plain-obc-ablation/

The ablation "plain OBC instead of asymmetric interleaved OBC" at 80 / 90 % (3 seeds) and the reproduction check of
OPEX come from an earlier run of the same code path (variants `P` = plain OBC and `PA` = OPEX; the other variants in
these files are not used). `validation/enhance-study-validation-tinyhar-fold{k}-Ansel-*-{models.csv,config.json}`
and `test/enhance-test-tinyhar-fold{k}-per-subject.csv` (labels `ENH_P80`, `ENH_P90`, `_s1`, `_s2`).
Reproduction: OPEX in `validation/` equals `PA` here on all 35 shared (fold, seed, level) pairs (max |difference|
of lci_indep 1.1e-7). Plain OBC: validation 0.867 / 0.763 at 80 / 90 %; test -0.008 / -0.030 below OPEX.

---

## supplementary/

### lci-phishing-reproduction/

Our LCI implementation against Tulla et al. (2026), Phishing / ResidualMLP, 5 seeds (`python -m lci.run_lci_phishing`).

- `lci-phishing-report.md`: comparison with the paper; 5 of 6 acceptance criteria pass (PTQ-8bit flagged by a degenerate 2-std test; KD differs as in the authors' own code).
- `lci-phishing-summary-vs-paper.csv`: LCI ours / paper: PTQ-8bit 0.9995 / 0.999, PTQ-4bit 0.661 / 0.619, prune 30 % 0.904 / 0.897, 50 % 0.833 / 0.781, 70 % 0.733 / 0.710, KD 0.833 / 0.499.
- `lci-phishing-runs-per-seed-method.csv`: 35 rows (5 seeds x 7 models).
- `lci-phishing-noise-floor.csv`: SHAP noise LCI 0.993; retraining noise 0.840 (min 0.783).
- `lci-phishing-shap-attributions.npz`, `-configs.json`: cached attributions (40 arrays of 300 x 30) and their configurations.

### har-compression-grid/ and har-compression-grid-analysis/

Standard compression on the frozen TinyHAR, 38 models per fold (magnitude and SNIP at 30-90 %, each one-shot and
with CE or KD fine-tuning, Park and Park + KD at 70 / 90 %, PTQ 8 / 4 bit, noise references). Same-seed LCI.
Folds 0, 1, 3 on nakhoul-3050; 2, 3, 4 on uni-2080; the analysis uses uni-2080's fold 3.

- `har-compression-grid/har-grid-tinyhar-fold{k}-{m}-{models,per-subject-metrics,per-subject-class-lci,per-group-class-lci,finetune-history}.csv`, `-config.json`, `-shap-48-segments.npz`, `logs/`: per model and subject: LCI, F1, accuracy, faithfulness. Magnitude + KD LCI general / older: 0.904 / 0.908 (30 %), 0.876 / 0.877 (70 %), 0.748 / 0.733 (90 %); PTQ 8-bit 1.000 / 0.994, 4-bit 0.922 / 0.904.
- `har-compression-grid-analysis/har-grid-a-fa-lci-bootstrap-ci.csv`: FA-LCI per model; magnitude + KD 0.902 / 0.885 / 0.875 / 0.733 at 30-90 %; magnitude without fine-tuning 0.877 / 0.622 / 0.337 / 0.141; Park + KD 90 % 0.713.
- `har-grid-a-group-summary-gaps-bootstrap-ci.csv`: older - general gaps; LCI gaps excluding 0 occur only without fine-tuning (magnitude 70 % -0.088); accuracy gap widens at 90 % (magnitude -0.209, magnitude + KD -0.172 vs -0.11 to -0.14 at 30-70 %).
- `har-grid-a-per-class-lci-drift.csv`: per-class gaps; without fine-tuning the older group drifts more in postures (standing 70 % -0.103, sitting 90 % -0.105, lying 50 % -0.131).
- `har-grid-a-method-comparisons-wilcoxon-holm.csv`: 594 paired tests, 385 Holm-significant; magnitude + KD - magnitude +0.10 / +0.08 / +0.06 LCI at 30 / 50 / 70 %.
- `har-grid-a-safe-explanation-rate.csv`: share of subjects with LCI >= tau_k; magnitude + KD 90 %: 0.955 general / 0.867 older.
- `har-grid-a-stairs-f1-pooled-per-group.csv`: older stairs F1 near 0 for every model (original 0.046 / 0.058).
- `har-grid-a-inner-val-lci-per-fold.csv`, `har-grid-a-per-subject-pooled-over-folds.csv` (1,520 rows), `har-grid-a-analysis-config.json`: inputs and settings (tau per fold 0.659 / 0.583 / 0.630 / 0.624 / 0.613).

### har-component-timing/

Cost of each component of the frozen TinyHAR on fold 0, measured before the compression runs
(`python -m har.time_har_components`): `har-component-timing-tinyhar-fold0-{m}-cuda{,-projection}.csv`, `-config.json`, `logs/`.

- nakhoul-3050 / uni-2080: CE epoch 2.5 / 1.5 s, Park epoch 52.0 / 65.9 s (20.8x / 44.7x CE), SHAP on 660 windows 92.2 / 87.4 s; wall 186.6 / 209.1 s.
