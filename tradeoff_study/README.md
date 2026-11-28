# Trade-off study: explanation fidelity vs older-adult accuracy after one-shot compression

Started 2026-11-28 (evening, Ansel). Results: `results/tradeoff-study/`.

## 1. The trade-off (found on v5's held-out test; step 1 diagnosis, `diagnose.py`, `analyze_diagnosis.py`)

Setting: frozen TinyHAR, 80 % unstructured pruning, backprop-free (one shot), calibration = round 4's ≈ 980
unlabelled HARTH training windows. Test = 22 HARTH test subjects + 18 HAR70+ older adults (5 folds, HAR70+ averaged
over folds), LCI with independent SHAP noise (ceiling 0.917).

| Model | Test LCI | Older accuracy Δ (subjects worse) | General Δ |
|---|---|---|---|
| AKL (KL-chosen allocation, OBC + full refit; v5's strongest one-shot) | 0.858 | −2.3 pt (18/18, p < 1e-4) | −0.4 |
| OBC5X (uniform allocation, 5× calibration) | 0.827 | +0.4 (9/18, n.s.) | −0.5 |
| OBC (uniform) | 0.834 | −0.4 (n.s.) | −0.9 |
| FMKD from AKL (same masks, 20 ep full-data KD; needs backprop + training data) | val 0.864 | −0.2 (8/18, n.s.) | −0.0 |

- Every non-uniform allocation that raises LCI (a2–a5, val LCI 0.84–0.875) costs older adults 1.7–3.2 pt
  (15–18 of 18 worse); uniform / 5× calibration keep older accuracy but have lower LCI. No existing one-shot model has both.
- Cause: older walking (42k of 87k older windows) recall 0.612 → 0.578 (to shuffling / stairs down), sitting
  0.957 → 0.933 (to standing). OBC5X keeps walking but loses stairs up in both groups (older 0.426 → 0.289).
- The masks are not the problem: FMKD on AKL's masks removes the loss. The backprop-free refit, fitted to young-adult
  calibration windows, is.
- Lower calibration KL goes with lower older accuracy among allocations; the best HARTH-only predictor of the older loss
  is accuracy under label-preserving shifts of the inner-val windows (within-fold Spearman 0.61 older-like, 0.58
  stretch + scale, 0.52 rotation; plain inner-val accuracy 0.49; calibration KL 0.09).

## 2. Pre-registration of step 2 (written 2026-11-28 ≈ 19:45, before any step-2 model is built)

**Question.** Is there a backprop-free, group-agnostic one-shot compression at 80 % that keeps AKL's explanation
fidelity without its older-adult accuracy cost? Existing pieces are tried first; a new piece counts only if they fail.

**Models** (80 %, calibration seed 0, OBC + full refit, the 7 group allocations of v5 `ALLOCS`; per variant the
allocation is chosen per fold by the lowest output KL to the original on the variant's own calibration set, label-free):

| Variant | Calibration set | Status |
|---|---|---|
| `akl` | ≈ 980 windows (v5's AKL, reused checkpoints) | existing (reference) |
| `akl_cal5x` | 5× calibration windows (50 per subject × class) | existing combination, never run |
| `akl_mixcal` | ≈ 980 + one blend per window (v4 `blend`) | existing combination, never run |
| `akl_aug4` | ≈ 980 + 4 augmented copies: time stretch s ~ U(0.8, 1.0), movement scale a ~ U(0.8, 1.2), per-sensor rotation U(−15°, 15°) | candidate (augmented calibration; augmentations from Um et al. 2017) |
| `akl_aug4ns` | as aug4 without the time stretch | ablation |

Refit-only controls on AKL's own masks (v5 checkpoints; isolate the refit): `aklm_damp0.1`, `aklm_damp1` (ridge
dampening 0.1 / 1 instead of 0.01), `aklm_refit_cal5x`, `aklm_refit_aug4`.

Stretch is slow-down only because a 128-sample window cannot be sped up without inventing samples (disclosed).
Augmentation is label-free and uses no group information. It is generic HAR augmentation, but it is closer to slower
movement than to faster movement; the `aug4ns` ablation shows how much the stretch matters.

**Validation (HARTH inner val only; the decision).** Per model: LCI_indep (v3 `score`, 50 windows × 3 subjects,
nsamples 200), inner-val accuracy / F1, accuracy and KL on three shifted copies of the inner-val windows (older-like:
round 3's transform; stretch + scale; rotation; seed 7; the same as step 1). The shift metrics overlap with the
candidate's augmentation by construction (disclosed); they are a proxy, not the claim.

A variant **passes** if, over 5 folds: mean LCI_indep ≥ AKL − 0.01; mean Δ stretch+scale shift accuracy ≥ OBC5X's
(v5 checkpoints) − 0.3 pt; mean clean inner-val accuracy ≥ AKL − 0.3 pt. Among passing variants, the highest mean
LCI_indep is selected (ties ≤ 0.005 → higher shift accuracy, then existing before new). If an existing variant
(`akl_cal5x`, `akl_mixcal`, a refit-only control on existing settings) passes, it is reported as the answer and no new
method is claimed. If nothing passes: stop, report.

**Test (once, after the validation decision, 9A / v5 test protocol).** Selected variant S vs AKL, OBC5X, FMKD-from-AKL:
- H1 (primary): older-adult accuracy S > AKL, one-sided paired Wilcoxon over the 18 HAR70+ subjects, α 0.05.
- H2: test LCI_indep S non-inferior to AKL (margin 0.01): one-sided paired Wilcoxon of S − AKL + 0.01 > 0.
- H3: test LCI_indep S > OBC5X (one-sided).
- Reported: general accuracy, per-class recall (walking, stairs up, sitting), occlusion LCI.
- "Trade-off removed" only if H1 and H2 hold and S's older accuracy is ≥ the original − 0.5 pt.

**Disclosure.** The trade-off was found on HAR70+ (v5 test, step 1). HAR70+ is the only older-adult dataset, so the
step-2 test reuses those subjects; nothing in step 2 is chosen on them.

## 3. Step 2 result (validation, 2026-11-28 19:52 → 20:36, Ansel CPU): **nothing passes → stop; test not run**

5 folds, HARTH inner val (`analyze_validation.py`; thresholds: LCI_indep ≥ 0.855, Δ stretch+scale accuracy ≥ +0.44 pt,
accuracy ≥ 0.918):

| Variant | LCI_indep | Occlusion | Accuracy | Δ stretch+scale | Δ older-like | Passes |
|---|---|---|---|---|---|---|
| AKL (v5) | 0.865 | 0.802 | 0.922 | −0.79 pt | −1.12 | – |
| OBC5X (v5) | 0.846 | 0.725 | 0.926 | +0.74 | +1.18 | – |
| akl_cal5x | 0.856 | 0.801 | 0.924 | −0.54 | −0.86 | no (shift) |
| akl_mixcal | **0.876** | 0.827 | 0.923 | −0.76 | −1.10 | no (shift) |
| akl_aug4 (candidate) | 0.854 | 0.806 | 0.923 | −0.61 | −0.82 | no (LCI, shift) |
| akl_aug4ns | 0.854 | 0.792 | 0.921 | −0.91 | −1.17 | no |
| aklm_refit_cal5x / _aug4 | 0.872 / 0.872 | 0.789 / 0.794 | 0.923 | −0.63 / −0.62 | −0.94 / −0.95 | no (shift) |
| aklm_damp0.1 / damp1 | 0.861 / 0.710 | 0.765 / 0.476 | 0.921 / 0.858 | −0.79 / −4.69 | | no |
| FMKD from AKL (retraining, reference) | 0.864 | 0.796 | 0.925 | −0.44 | −0.28 | – |

- **The allocation alone sets the shift behaviour:** over all 140 built candidates, the uniform allocation a0 gains
  +0.75 to +0.87 pt shift accuracy with every calibration set; every non-uniform allocation (a1–a6) loses (a3–a5:
  −0.4 to −1.1 pt). Calibration data (5×, blended, augmented) and the refit (data, dampening) do not change it.
- AKL + blended calibration (`akl_mixcal`) is the new strongest one-shot LCI (0.876), but it inherits the shift loss.
- Limitation of the proxy: FMKD from AKL also fails the shift rule (−0.44 pt) although it has no older-adult loss on
  HAR70+; the proxy ranks in the right direction but its threshold (OBC5X's level) is stricter than the real target.
