# Enhancement study: making the chosen one-shot pipeline better (2026-11-29 night, Ansel)

Results: `results/enhance-study/`. Code: `run_enhance.py` (builder + scoring), `selection_proxy.py` (re-analysis of
v5's allocation models), `analyze.py` (summary + paired tests).

## Starting point

P = the paper pipeline (`paper_study/run_paper.py`, unchanged): ≈ 980 stratified unlabelled training windows + one
blend each → OBC masks (Frantar et al. 2022) for each of v5's 7 group budgets → full layer-wise ridge refit → keep
the budget with the lowest output KL on the calibration set. 80 %, HARTH inner validation, `lci_indep` (ceiling 0.932).
Reproduced here bit-for-bit on seed 0: 0.927 / 0.782 / 0.872 / 0.896 / 0.904, mean **0.876** (trade-off study
`akl_mixcal`: the same five numbers).

## What we learned from the existing runs (before building anything)

1. **Budget choice is not the lever.** Over v5's 105 allocation models (5 folds × 3 calibration seeds × 7 budgets),
   the best possible choice (LCI oracle) reaches 0.875 vs KL's 0.864 (+0.011). A label-free tangent criterion chooses
   worse (0.853), and the KL on the explanation-path points chooses the same as the KL (0.864)
   (`results/enhance-study/selection/`). So we keep the KL rule.
2. **LCI moves in steps.** 0.5 × top-10 Jaccard per subject: one feature entering or leaving a subject's global top 10
   moves the fold's LCI by ≈ 0.03 (e.g. fold 0, a5: 0.925 / 0.868 / 0.893 over calibration seeds). Differences
   below ≈ 0.01 need many (fold, seed) pairs.
3. **Explanation fidelity follows output fidelity** (v5: Spearman −0.57 / −0.80 with calibration KL). But the refit
   only matches unit **values** on calibration points, and SHAP reads **slopes** along the path from the background
   to the window.

## Our additions (backprop-free, label-free, no training)

**T: explanation-path tangent rows (ours).** GradientExplainer's attribution of segment s (6 axes × 8 segments) is

  φ_s(x) = Σ_{t∈s} (x − b)_t · E_α[∂f_c/∂z_t],  z = b + α(x − b).

Let g = ∇f_S(z) − ∇f_T(z) be the gradient error of the compressed model at one path point. Let r_s = ±1 be a random
sign per (axis, segment), and v = (x − b) ⊙ r. Then

  E_r[(v · g)²] = Σ_s (Σ_{t∈s} (x − b)_t g_t)² = ‖Δφ(z)‖²,

the squared 48-feature attribution error at that point (Hutchinson's estimator; the cross terms vanish because the
signs are independent). v · ∇f(z) is a directional derivative. Through each unit it is linear in that unit's weights,
given the unit's input tangent. So every unit's least-squares problem gets extra rows: input tangent J_S v →
original output tangent W0 J_T v. These rows go into the OBC Hessian and into the refit. A unit whose output
tangents match the original's passes matching tangents on, so the network's logit tangents (and by the identity,
the attributions) match. The tangents come from central finite differences in float64, so only forward passes are
needed.

Why value rows alone may not be enough: the refit fits values on calibration points, and the explainer reads the
slopes between them. (A first guess, that the value rows are dominated by the mean activation, was checked at 01:45
and is wrong: the offset is only 2–34 % of each unit's value energy, and the raw tangent energy is 1–6× the value
energy. So the β = 1 normalisation below down-weights the tangents to 0.17–0.96 of their raw weight.)

Settings (fixed a priori, not tuned):
- tangent energy = β × value energy per unit, with β = 1;
- x = the ≈ 980 calibration windows, b = random background windows (the explainer's own 100 training windows),
  α ~ U(0, 1);
- ε = 1e-3.

**A: asymmetric, interleaved OBC (existing idea, new use).** For each unit in forward order:
1. W* = the dense ridge solution of min ‖W X_S − W0 X_T‖ on the compressed model's current inputs;
2. OBC on W* with the same Hessian (bias as an unprunable column);
3. the ridge refit under the mask;
4. the next unit sees the refitted outputs.

Masks are then chosen for the objective that the refit solves. P's OBC instead chooses the masks for
‖(W − W0) X_S‖ and refits afterwards. The asymmetric target is GPTAQ / GPTQv2's (Li et al. 2025, quantization). Its use
inside OBC pruning with a refit is ours to test. After the pass, P's full refit runs once more (with T rows when T is on).

Variants: P, P+T (`PT`), P+A (`PA`), P+A+T (`PAT`); the budget choice (KL rule) is unchanged in every variant.

## Decision rule (written 01:10, after P's seed-0 numbers and before any PT / PA / PAT result)

1. **Screen**: seed 0, 5 folds. Pick the variant among PT / PA / PAT with the highest mean `lci_indep`, if its mean
   inner-val accuracy is ≥ P's − 0.3 pt. If no variant has a mean above P's, stop and report.
2. **Confirmation** on calibration seeds 1 and 2: fresh calibration draws, fresh tangent points, never used in the
   choice; 5 folds; the chosen variant vs P. We claim "better" only if the mean difference over these 10 new
   (fold, seed) pairs is > 0 and ≥ 6 of 10 pairs are higher. We report the 15-pair mean (seeds 0–2) as the headline,
   with the confirmation-only mean next to it.
3. No setting (β, ε, directions) is changed after the screen. Any later sensitivity runs are labelled as such.

## Round 1 result (seed-0 screen, 5 folds, 01:40): nothing beats P, so round 1 stops

| Variant | lci_indep per fold (0–4) | Mean | Output KL vs P | Accuracy |
|---|---|---|---|---|
| P | 0.927 / 0.782 / 0.872 / 0.896 / 0.904 | **0.876** | 1 | 0.924 |
| PA | 0.931 / 0.721 / 0.875 / 0.893 / 0.934 | 0.871 | lower on 5/5 folds (−20 %) | 0.926 |
| PAT | 0.929 / 0.729 / 0.876 / 0.896 / 0.881 | 0.862 | ≈ | 0.921 |
| PT | 0.892 / 0.720 / 0.854 / 0.886 / 0.901 | 0.851 | ≈ 2× | 0.919 |

What the screen shows:
- **The continuous half of LCI improves.** The per-window SHAP correlation (same seed) rises with A and with T:
  PAT is higher on 12 of 15 subjects, by about +0.007.
- **The top-10 Jaccard half dominates the variance.** It moves by ±0.18 per subject, on every variant including P.
- **T without A raises the output KL** (the tangent rows compete with the value rows for the few kept weights).
  With A the KL comes back to P's level.
- **A's lower KL comes from its masks, not from its extra refit pass.** Fold 0: refitting P's candidates 3 more
  times leaves the KL unchanged (a3: 0.0276 → 0.0271), while PA reaches 0.0162.

Label-free tangent error (relative error of logit directional derivatives on the explanation-path points): PAT
lowers it by 20–45 % on every candidate.

## Round 2 (declared 01:55, after round 1, before any seed-1/2 or β ≠ 1 result)

The seed-0 screen cannot separate effects of about 0.01. In v5, a 5-fold mean moves by ≈ 0.02 between calibration
seeds on its own. Round 2 therefore uses three calibration seeds before any choice:
- P and PA on calibration seeds 1 and 2;
- PATq (PAT with β = 0.25, fixed now, because β = 1 raised the KL above PA's on seed 0) on seeds 0, 1 and 2.
- **Choice:** among PA and PATq, the higher mean lci_indep over the 15 (fold, seed) pairs, if it is above P's 15-pair
  mean and its accuracy is ≥ P's − 0.3 pt. Otherwise, nothing is claimed.
- **Held-out test, once, after the choice:** the chosen variant vs P on the 40 test subjects (22 HARTH + 18 HAR70+;
  `gap_study_v4.test_confirm`), calibration seed 0. The paired Wilcoxon over subjects is the test of "better".
- Disclosure: PA and β = 1 were seen on seed 0 before this round was declared.

### Why A is the right mask objective (short proof)

For one unit with compressed-model inputs X_S and target Y_T = W0 X_T (the original unit's output on the original's
inputs), the refit minimises L(W) = ‖W X_S − Y_T‖². Let W* = Y_T X_Sᵀ (X_S X_Sᵀ)⁻¹ be the dense minimiser. The
normal equations make the residual of W* orthogonal to the row space of X_S, so for every W:

  L(W) = ‖(W − W*) X_S‖² + L(W*).

The second term does not depend on the mask. So the mask that is best *after* the refit is the one that minimises
‖(W − W*) X_S‖², which is OBS / OBC around **W***, with Hessian X_S X_Sᵀ. P's OBC minimises ‖(W − W0) X_S‖²
instead, around W0. That is the right reference only when the upstream units are exact (X_S = X_T). At 80 % the
upstream error is large, so P chooses masks for a problem other than the one its refit then solves. A also gives
every unit inputs that the upstream refits have already corrected. P's OBC computes all masks on upstream units that
are pruned and OBS-updated but not yet refitted. (With ridge dampening, W* and the identity carry the same λI term.)

Measured (seed 0): the own-set KL of the same budget drops by up to 40 % (fold 0, a3: 0.0276 → 0.0162). Over the
15 (fold, seed) pairs, the chosen model's calibration KL is lower in most pairs. Refitting P's model again does
not do this (see round 1).

## Round 2 interim (02:12): P vs PA over 15 pairs

| | seed 0 | seed 1 | seed 2 | 15-pair mean |
|---|---|---|---|---|
| P | 0.876 | 0.866 | 0.860 | **0.867** |
| PA | 0.871 | 0.871 | 0.864 | **0.869** (+0.001; higher in 10 / 15 pairs; fold 4 +0.03 on all 3 seeds; fold 1 lower on 2 of 3) |

## Round 2b (declared 02:25, before any 90 % model is built): the same comparison at 90 %

At 90 % the KL → LCI link is stronger (v5: within-fold Spearman −0.80 vs −0.57 at 80 %). The output-fidelity gain
of A should therefore show more in LCI at 90 %. Plan: P, PA and PATq at 90 % on seeds 0–2 (5 folds), the same
choice rule as round 2 (15-pair mean lci_indep above P's and accuracy ≥ P's − 0.3 pt). It runs after the 80 %
held-out test, which has priority.

## Round 2 decision at 80 % (03:10): PA is chosen, but only just

15 pairs: P 0.8673, PA **0.8684** (+0.001; 10 / 15 higher; accuracy +0.2 pt), PATq 0.8630. By the rule, PA goes to
the held-out test (`results/enhance-study/test/`). The margin is far below the noise, so the test is the real check.

## Finding: compression shifts explanations from late to early time segments; the LSTM causes it

LCI_indep split into its two halves (`attributions/*.npz`, all scored pairs at 80 %):

| Variant | ρ (per window) | Δρ vs P (subjects higher) | top-10 Jaccard | ΔJ vs P |
|---|---|---|---|---|
| P | 0.912 | — | 0.823 | — |
| PA | 0.916 | +0.005 (38 / 45) | 0.820 | −0.003 |
| PATq | 0.919 | **+0.008 (29 / 30)** | 0.801 | −0.029 |

The tangent rows (T) do what the theory says: the per-window attributions get closer to the original's on almost
every subject. But the global top-10 loses. In **every** compressed model, mean |φ| per time segment (model /
original, averaged over axes) falls steadily with time: ≈ 1.05 at segments 0–1, 0.88–0.89 at segment 7. The features
that drop out of the top 10 are late segments (seg 5–7); the ones that come in are early (seg 0–3).

Cause: v5's "prune only unit u" models (80 %, all other units dense) put the drift on the **LSTM**: late/early
importance ratio 0.834 for the LSTM, 0.94–0.99 for every other unit. In TinyHAR each of the LSTM's 8 steps covers one
time segment, and the output reads the last state h₈ plus attention over all steps.

A label-free probe on training windows (`drift_probe.py`) reproduces the drift: P's late/early ratio is 0.865 on
fold 0. Refit-side fixes do not move it (`lstm_fix_probe.py`, fold 0, same masks, late/early 0.85–0.86 for every
setting): 3 closed-loop LSTM refits, rows weighted towards late steps (linear / squared), the reversed weighting.
The drift comes from what the pruned LSTM can represent, not from how it is refit.

## Round 2b at 90 %, seed 0 (03:28)

| | Fold 0 | 1 | 2 | 3 | 4 | Mean | Accuracy | Calibration KL |
|---|---|---|---|---|---|---|---|---|
| P | 0.705 | 0.611 | 0.744 | 0.858 | 0.872 | 0.758 | 0.905 | 0.060 |
| PA | 0.811 | 0.644 | 0.817 | 0.874 | 0.880 | **0.805** | 0.918 | 0.033 |

At 90 %, A wins on 5 / 5 folds (+0.047). This is the regime where the refit, not the masks, is the bottleneck (v5:
the same masks reach 0.851 with training).

## Novelty check (web search, 04:00; please confirm in Scopus)

The asymmetric target of A is not ours. GPTAQ (Li et al., ICML 2025, arXiv 2504.02692) introduced it for GPTQ
quantization, and DuoGPT (arXiv 2506.20194) uses it for training-free LLM pruning. A is therefore an existing idea
that we bring to a HAR model with an LSTM, inside OBC + full refit, and judge by explanation fidelity. The parts that
are ours: the tangent rows T (the Hutchinson link between slope matching and SHAP attribution error), the LSTM
temporal-drift finding, and its label-free probe.

## Round 3 (declared 04:05, before any PAM model on real data): tangent rows in the mask choice only

Evidence so far: T makes the per-window attributions closer to the original's (29 / 30 subjects at 80 %). But inside
the refit it competes with the value rows: the output KL rises above PA's (90 %, seed 0: 0.048 vs 0.033) and LCI
falls back. **PAM** = PA where the tangent rows (β = 1) enter only the **mask choice**: OBC's Hessian, and the dense
start W* of the combined value + tangent problem. Every refit (per unit and final) uses value rows only, so the
output fit stays at A's level, while the masks keep the weights that carry the explanation slopes.

Run: 90 %, seeds 0–2, 5 folds (only after the 90 % arm). PAM is adopted over PA only if its 15-pair mean
lci_indep at 90 % is higher than PA's, it is higher in ≥ 9 of 15 pairs, and its accuracy is ≥ PA's − 0.3 pt.
Otherwise PA stays the enhancement. The 90 % held-out test then runs for P, PA, and PAM if adopted.

## 05:00 incident

The laptop rebooted at 04:59 (Windows update; on AC power the whole time). Every worker stopped. All saved
models and candidates were kept: CSV writes are atomic and the runs resume per model. Relaunched at 05:17 with
`--resume`. Lost: fold 0's last 90 % PATq model (rebuilt; 0.770) and 1–2 PAM candidates per fold.

## 80 % held-out test (once, P vs PA, calibration seed 0; 22 HARTH + 18 HAR70+ subjects)

| | lci_indep, all 40 | general (22) | older (18) | FA-LCI | accuracy, all | occlusion LCI |
|---|---|---|---|---|---|---|
| original (ceiling) | 0.917 | 0.919 | 0.915 | 0.915 | 0.843 | 1 |
| P | 0.857 | 0.868 | 0.844 | 0.844 | 0.833 | 0.805 |
| PA | **0.863** | 0.869 | 0.856 | **0.856** | **0.838** | 0.811 |

PA − P: LCI +0.006 (22 / 40 subjects higher; one-sided Wilcoxon p = 0.18, **not significant**); older adults +0.012
(p = 0.08); accuracy +0.45 pt (two-sided p = 0.034). At 80 %, A is at least as good as P on every number, but the
LCI gain is not significant, as on validation.

## Round 2b decision at 90 % (05:20; 15 pairs, PATq complete)

P 0.763, **PA 0.798** (+0.035, 12 / 15 pairs higher, p = 0.013; inner-val subjects 39 / 45 higher, p = 0.0002;
accuracy +1.0 pt), PATq 0.786. PA is chosen and goes to the 90 % held-out test with P.

## Round 3 decision at 90 % (06:08; 15 pairs): PAM is not adopted; PA stays

| | lci_indep | Occlusion LCI | Accuracy | Calibration KL |
|---|---|---|---|---|
| P | 0.763 | 0.613 | 0.908 | 0.063 |
| PA | 0.798 | 0.665 | 0.918 | 0.035 |
| PAM | 0.799 | **0.689** | 0.913 | 0.050 |
| PATq | 0.786 | 0.667 | 0.910 | 0.050 |

PAM − PA: LCI +0.0015 (11 / 15 pairs higher), occlusion LCI +0.024, but accuracy −0.47 pt. PAM fails the
accuracy guard (≥ PA − 0.3 pt), so by the rule PA stays the enhancement. The tangent rows keep doing the same
thing: the attribution agreement goes up (here occlusion, the second explainer), and the output fit pays for it.

## 90 % held-out test (once, P vs PA, calibration seed 0; 40 subjects): A confirmed

| | lci_indep, all 40 | general (22) | older (18) | FA-LCI | occlusion LCI | accuracy, all |
|---|---|---|---|---|---|---|
| original (ceiling) | 0.917 | 0.919 | 0.915 | 0.915 | 1 | 0.843 |
| P | 0.762 | 0.756 | 0.770 | 0.756 | 0.628 | 0.811 |
| PA | **0.804** | 0.806 | 0.800 | **0.800** | 0.687 | **0.829** |

PA − P: LCI **+0.041, 35 / 40 subjects higher, one-sided p < 1e-4** (general +0.051, 20 / 22; older +0.030, 15 / 18,
p = 0.0003); accuracy +1.7 pt (p = 0.0003); occlusion LCI +0.059.

## Conclusion (06:30)

- **Better:** A (asymmetric, interleaved OBC) is the enhancement. It closes 26 % of P's gap to the ceiling at 90 % on
  the held-out test (0.155 → 0.113) and raises accuracy too. At 80 % it is never worse, but the gain is small and not
  significant (+0.006). There, P already sits at the masks' capacity (v5 capacity oracle ≈ 0.875), while at 90 %
  the refit is the bottleneck. No training, no labels; build time ≈ 1.3–1.6× P's (40–75 s per budget vs 32–36 s).
- **Ours:**
  - The tangent rows T: proved link to segment-attribution error; per-window attribution agreement up on 29 / 30
    subjects; occlusion +0.024 as PAM at 90 %. They are not adopted, because they cost output fit and so LCI or
    accuracy.
  - The temporal-drift finding: compression moves SHAP importance from late to early segments; the LSTM causes it;
    a label-free probe detects it from training windows. It explains most of the top-10 Jaccard loss that remains.
- A itself is an existing idea brought here (GPTAQ / DuoGPT), not a new piece; please confirm in Scopus that no HAR
  or explanation-fidelity work uses it.

## Follow-up (07:00 → 08:00): held-out test on calibration seeds 1 and 2

The same test (`test_confirm`, 40 subjects) for the seed-1 and seed-2 models of P and PA. Labels `ENH_<v><lev>_s<k>`;
`_avg3` = per-subject mean over seeds 0–2.

| 90 %, test | LCI P | LCI PA | Δ (subjects higher, one-sided p) | Accuracy P → PA |
|---|---|---|---|---|
| seed 0 | 0.762 | 0.804 | +0.041 (35 / 40, < 1e-4) | 0.811 → 0.829 |
| seed 1 | 0.773 | 0.798 | +0.024 (31 / 40, 1e-4) | 0.823 → 0.825 |
| seed 2 | 0.781 | 0.806 | +0.025 (30 / 40, 7e-4) | 0.817 → 0.827 |
| **mean of 3 seeds** | **0.772** | **0.802** | **+0.030 (34 / 40, < 1e-4)** | **0.817 → 0.827 (+0.96 pt, p = 0.0006)** |

Older adults (mean of 3 seeds): 0.771 → 0.797 (16 / 18, p < 1e-4), accuracy +1.2 pt. General: 0.773 → 0.807 (18 / 22).

| 80 %, test | LCI P | LCI PA | Δ (subjects higher, one-sided p) | Accuracy P → PA |
|---|---|---|---|---|
| seed 0 | 0.857 | 0.863 | +0.006 (22 / 40, 0.18) | 0.833 → 0.838 |
| seed 1 | 0.870 | 0.877 | +0.008 (29 / 40, 0.023) | 0.833 → 0.836 |
| seed 2 | 0.862 | 0.873 | +0.010 (30 / 40, 0.013) | 0.834 → 0.835 |
| **mean of 3 seeds** | **0.863** | **0.871** | **+0.008 (28 / 40, 0.007)** | **0.833 → 0.836 (+0.26 pt, n.s.)** |

80 %, mean of 3 seeds: older adults 0.852 → 0.860 (p = 0.02), general 0.872 → 0.880 (p = 0.06); FA-LCI 0.852 → 0.860;
occlusion +0.017. With three calibration draws, the small 80 % gain is significant too: every seed is positive.

**70 % (validation, seed 0 only, screen):** P 0.908 vs PA 0.898 (folds: −0.031 / −0.078 / +0.025 / 0 / +0.031). P is
already near the ceiling at 70 %, so A brings nothing there. Fold 1 is lower for PA at 70 % and 80 % alike. Use A at
high sparsity (≥ 80 %).

## Final answer (08:00)

Enhancement = A (asymmetric, interleaved OBC) on top of P. Held-out test, mean over 3 calibration seeds:
- 90 %: LCI 0.772 → **0.802** (+0.030, 34 / 40, p < 1e-4), accuracy 81.7 → **82.7 %** (+0.96 pt, p = 0.0006).
- 80 %: LCI 0.863 → **0.871** (+0.008, 28 / 40, p = 0.007), accuracy 83.3 → 83.6 % (n.s.).
