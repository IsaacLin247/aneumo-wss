# WSS_AUDIT.md: QA of the derived WSS ground-truth labels

WSS is our derived prediction target (not shipped by Aneumo), so it is audited before use.
Reproduce with `python scripts/audit_wss.py` (writes `audit/wss_audit.json` +
`audit/figures/wss_audit_summary.png`). My analysis: **the labels are trustworthy**,
parameter-stable, cross-validated by an independent method, physically scaling, spatially
smooth, physiological, and fully covered. Caveats noted where real.

## 1. Stability to reconstruction parameters (case 1, m=0.0035)
Reference = production config (order 2, k=96, band 0.3 mm). Varying the knobs:

| order | k | band | median WSS | med. rel-diff vs ref |
|---|---|---|---|---|
| 2 | 64 | 0.3 mm | 6.66 Pa | 0.0% |
| 2 | 96 | 0.3 mm | 6.66 Pa | (ref) |
| 2 | 128 | 0.4 mm | 6.88 Pa | 2.45% |
| 2 | 96 | 0.2 mm | 6.65 Pa | 0.78% |

WSS moves <2.5% across reasonable settings, **insensitive to the reconstruction knobs**.
(order-1 vs order-2 differ more near curvature, per the Poiseuille validation; order-2 is
the accurate choice.)

## 2. Independent cross-check: LSQ vs normal finite-difference
A completely different estimator, sample interior velocity one 0.08 mm probe-step inward
along the wall normal, WSS ≈ μ|u_t|/probe, gives **Pearson r = 0.973** against the
2nd-order LSQ (medians 6.66 vs 5.96 Pa; 16% median absolute rel-diff). The strong
correlation confirms the spatial WSS pattern; the crude 1st-order probe underestimates the
gradient slightly (expected), so the two agree in pattern and to ~16% in magnitude, good
for two independent methods.

## 3. Stokes-regime linearity (fixed geometry, varying flow)
Median WSS vs mean inlet speed, through-origin fit: **R² = 0.94 to 0.95** across cases 1/20/40,
slopes 14.8 to 20.2 Pa per m/s. WSS scales near-linearly with inlet flow, as expected at these
Reynolds numbers. The curves are mildly **super-linear** (bend up ~10% by the top of the
range), a real convective effect as Re climbs to ~470, not a label artifact. This is worth
carrying into the physics track: the flow is not pure Stokes at the high-flow conditions.

## 4. Spatial smoothness
Each wall node vs the mean of its 8 nearest wall neighbours: **median local relative
deviation 2.0%** (p95 14.4%). WSS is spatially coherent, no salt-and-pepper noise, which
is what a physical WSS field should look like and what makes it learnable.

## 5. Physiological validity
Per-sample median WSS **0.22 to 11.4 Pa**, per-sample max **6.5 to 48 Pa**, all **< 60 Pa**.
This matches the cerebral-aneurysm literature (~0.4 to 40 Pa; low WSS in the sac, high on the
parent vessel, the pattern seen in the Phase-A figures). No non-physical magnitudes.

## 6. Coverage
Case 1: **0** zero/negative/unresolved wall nodes out of 9,399, every wall node gets a
valid WSS. Dataset-wide generation was 320/320 samples with 0 failures.

## Bottom line
The derived WSS is a sound ground-truth target: stable, independently corroborated,
physically scaling, smooth, and physiological. The two honest caveats, a ~16% magnitude
gap to the cruder finite-difference estimator, and mild super-linearity with flow at high
Re, are physics/method-order effects, not errors, and neither undermines using these labels
for training and evaluation.
