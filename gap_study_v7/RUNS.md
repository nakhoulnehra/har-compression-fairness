# Gap study v7: run log

2026-11-28 evening, Ansel (RTX 3050 Ti 4 GB). Goal: two settings v3–v6 never measured. No new method. HARTH inner
validation only; nothing is read on test. Protocol, windows and frozen TinyHAR unchanged from v3–v6 (`lci_indep`:
model SHAP seed 1 vs the original's seed 0; ceiling = the original's own seed-0 vs seed-1 LCI).

## 18:10 Theory and rules, written before any result

### Candidate T: time-resolved explanations (re-analysis, no new model)

Why it could hide a gap. Every LCI so far sums the 6 × 128 attribution map into 48 features (6 axes × 8 segments of
16 samples = 0.32 s at 50 Hz; `lci.metric.aggregate_time_segments`). v3 traced the 80 % loss to re-routing of
temporal evidence. A shift of evidence inside a 16-sample segment is invisible at 48 features. If the strongest
compressors keep the coarse split (what output matching pins, v5's law) but move evidence at finer time scales,
a between-method gap can open at finer resolution even where 48 features show none.

Data: the SHAP cache already holds every v3–v6 model's raw (150, 6, 128) attributions for SHAP seeds 0 and 1.
Each model is found by matching its saved 48-feature attributions (`data/processed/har/gap-study-v*/attributions`)
to the cache bit for bit. No model is rebuilt, no new SHAP run.

Metric: LCI (k, ω = 0.5) on segments of s samples, s ∈ {16 (reproduction check), 8, 4, 2, 1}; F = 768 / s
features; k = round(10 · F / 48) (the same top-k share as the 48-feature LCI). **Primary: s = 4** (192 features,
80 ms, k = 40). The ceiling is recomputed at each s from the original's two SHAP seeds.

Size groups (as in the v3–v6 reports): 80 % sparse; 90 % sparse; 2-bit weights; 3-bit weights; width-12 / width-20
students. In each group:
- y = the best existing method (mean `lci_indep` over folds, at s = 4); oracles excluded (capfit, slice_capfit,
  jfm, jfm2, unitonly / swap ablations, retrain references);
- x = the best model of the group, oracles included;
- u = the s = 4 ceiling.

Rules (s = 4):
1. **Gap** if x − y ≥ 0.05 on the same folds, positive on every fold (≥ 3 folds), and x's accuracy within 2 pt of
   the original's. Or: the method ranked best at 48 features falls ≥ 0.05 below another existing method of its
   group at s = 4 on ≥ 3 folds (a ranking flip; then that other method is y's replacement and the flip is the
   finding, not a gap).
2. **No gap** if x − y < 0.05 in every group. The residual u − y at s = 4 vs s = 16 is reported (it is not a
   between-method gap: v3–v6's bar is a fixable difference between achievable models).
3. s = 8 / 2 / 1 are secondary; they can confirm, not create, a rule-1 result.

### Candidate Q: activation quantization (full-integer deployment)

Why it could hide a gap. v6 quantized weights only. A microcontroller int8 / int4 deployment also quantizes every
activation. The quantized network is piecewise constant in its input, so the attribution read through it differs
from the float network's even where outputs agree. That is condition (a) of v6's theory (the output does not pin
what the explainer reads) without a capacity loss.

Explainer (fixed now): GradientExplainer through the fake-quantized network with the straight-through estimator
(the quantizer's backward is the identity inside its range, zero outside: what autograd gives on a PyTorch QAT /
fake-quant model). Gradient-free check: occlusion LCI (`occ_lci`, already in the scoring). A gap needs both to agree
in sign.

Quantizers (existing techniques only): per-tensor asymmetric uniform fake quantization of every activation that a
full-integer runtime stores: each conv block output (after ReLU), the transformer block output, the fusion output,
the LSTM output sequence, the attention scores and the head input. LSTM gate internals stay float (disclosed).
Weights per-channel symmetric: RTN at 8 bits, GPTQ (v6) at 4 bits. Ranges from the 978 calibration windows.

Settings: W8A8, W8A4, W4A4.

One-shot baselines (no backprop; y = the best of them):
- `minmax`: range = calibration min / max (TFLite default);
- `pct`: 0.01 / 99.99 percentiles;
- `mse`: per tensor, the clip ratio in {1, 0.9, …, 0.3} of the min-max range minimising activation MSE (TensorRT /
  Banner et al. 2019 style);
- `kl`: greedy per-tensor clip ratio from the same grid minimising the output KL to the original on the
  calibration windows (the v5 lever that closed every earlier gap, applied to ranges).

Same-size maximum (x, training): `qat_fmkd` = QAT with STE (fixed ranges from the best one-shot start) + fmkd,
20 epochs, lr 1e-4 (v6's recipe).

Rules:
1. **Gap** if x − y ≥ 0.05 in a setting, occlusion LCI difference of the same sign, x's accuracy within 2 pt of the
   original's, positive on every fold run (≥ 3 folds).
2. **Fold-0 screen**: stop if x − y < 0.03 in every setting. 0.03–0.05 → run folds 2 and 4 before deciding.
3. If y is within 0.03 of the ceiling at W4A4, Q is closed (activation quantization costs nothing to explanations).

## 18:15 Candidate T decided: no gap (rule 2)

`gap_study_v7.timeres` matched all 831 v3–v6 models (5 folds) to the raw cache, 0 missing. Check: s = 16 reproduces
the saved `lci_indep` to 1e-9. Ceiling per fold at s = 4: 0.887–0.936 (mean 0.905; at s = 16: 0.932).

| Group (s = 4, 192 features) | y best method | x best model | x − y | 95 % CI low | folds + | u − y (s = 4 / s = 16) |
|---|---|---|---|---|---|---|
| 70 % sparse | 0.798 (obc_fullrecon) | = y | 0 | — | — | 0.108 / 0.052 |
| 80 % sparse | 0.785 (alloc_a3) | 0.823 (capfit oracle) | 0.038 | −0.005 | 4/5 | 0.120 / 0.066 |
| 90 % sparse | 0.733 (fmkd from alloc_a3) | 0.744 (capfit oracle) | 0.008 | −0.031 | 3/4 | 0.172 / 0.087 |
| 3-bit weights | 0.870 (gptq) | = y | 0 | — | — | 0.035 / 0.007 |
| 2-bit weights | 0.737 (qat_fmkd_p8 lr 3e-4) | = y | 0 | — | — | 0.170 / 0.093 |
| width-20 student | 0.755 (slice_fmkd) | = y | 0 | — | — | 0.155 / 0.056 |

- Rule 1 fails in every group; no ranking flip ≥ 0.05 (largest 0.017, 80 %).
- Secondary s = 1 (768 features): 90 % sparse x − y = 0.061 (CI low 0.035, 4/4 folds), but x is the capfit
  oracle and rule 3 says a secondary resolution cannot create a gap. Not counted.
- What the data adds: at finer time resolution every compressed model's residual to the ceiling roughly doubles
  (80 %: 0.066 → 0.120; 2-bit: 0.093 → 0.170; width 20: 0.056 → 0.155) while the original's own SHAP noise stays
  at ≈ 0.90. The 48-feature LCI understates the explanation loss by about half. No measured model, oracle included,
  recovers it, so by the v3–v6 bar it is a capacity residual, not a fixable gap.

## 18:16 Candidate Q: code ready, fold-0 screen not run yet

`actquant.py`, `run_v7.py`, 5/5 tests (`test_v7.py`), CUDA smoke 19 s (folds 0, all four one-shot methods + QAT,
3 explain windows per subject, nsamples 20; numbers mean nothing). The fold-0 screen is to be launched by us.

## 18:49 Candidate Q fold-0 screen: stop (rule 2), no gap

Launched by us 18:19 (two workers, one GPU), both done 18:49. Fold 0, seed 0, ceiling 0.945, original F1 0.818 /
accuracy 0.891.

| Setting | minmax | pct | mse | kl (= y) | QAT + fmkd (x, from kl) | x − y | occlusion x − y | F1 y / x |
|---|---|---|---|---|---|---|---|---|
| W8A8 | 0.975 | 0.946 | 0.945 | **0.976** | 0.929 | −0.047 | −0.088 | 0.822 / 0.803 |
| W8A4 | 0.548 | 0.842 | 0.842 | **0.885** | 0.884 | −0.001 | −0.145 | 0.788 / 0.752 |
| W4A4 | 0.571 | 0.838 | 0.842 | **0.883** | 0.789 | −0.094 | −0.129 | 0.765 / 0.774 |

- x − y < 0.03 in every setting → stop. Training never beats the KL-chosen one-shot ranges on either metric.
- W8A8 costs nothing (0.976, at the ceiling). At 4-bit activations the best one shot stays 0.06 below the ceiling
  (rule 3 does not close Q), the same capacity residual as v5 / v6; F1 −3 to −5 pt, accuracy within 1.5 pt.
- Within the existing methods: TFLite-style min-max ranges collapse at 4 bits (0.55–0.57, accuracy −17 pt); the
  output-KL choice of ranges is +0.04 above MSE / percentile clipping. Again the v5 lever (minimise output
  divergence) is the strongest existing route.
