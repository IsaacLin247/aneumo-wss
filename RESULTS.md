# RESULTS.md — progress report

Cerebral-aneurysm WSS prediction (Aneumo), Transolver vs DeepONet. Phases A–D. Numbers are
reproducible from `runs/*/result.json` and `audit/`. Data policy: Aneumo is CC-BY-NC-ND;
no data in the repo (regenerate via `scripts/setup_pod.sh`).

## Status
Phase A (audit) ✓ · WSS labels + QA ✓ · Phase B (downsampling) ✓ · Phase C (Transolver +
DeepONet) ✓ · **D1 overfit gate ✓** · **D2/D3 multi-geometry generalization — first sweep
done (5 runs), diagnosed, correction in progress.**

## D1 — single-sample overfit gate (case 1, m=0.0035)
| model | vel (vector) | vel (\|v\|) | p | wss | params | verdict |
|---|---|---|---|---|---|---|
| Transolver | **0.92%** | 0.65% | 0.30% | 0.16% | 2.46M | PASS |
| DeepONet | 14.1% | 13.4% | 8.98% | 1.38% | 0.45M | FAIL |
Transolver has the capacity + the pipeline is correct; DeepONet can't memorize even one
geometry (a ~15× capacity gap). D1 used **per-sample** coordinate normalization.

## D2/D3 — generalization to HELD-OUT geometries (32 train / 8 test shapes, 3 conditions each)
Overnight sweep (2026-07-30), 80k iters (deeponet 60k). Test = 8 unseen geometries.

| run | test vel | test p | test wss | train vel | train–test gap |
|---|---|---|---|---|---|
| **deeponet_base** | **0.371** | 0.313 | **0.200** | 0.370 | ~0 |
| **transolver_base** | 0.402 | 0.293 | **0.200** | 0.385 | ~0 |
| transolver_aug (rot) | 0.930 | 0.491 | 0.589 | 0.923 | ~0 |
| transolver_aug_s10k | 0.943 | 0.505 | 0.608 | 0.955 | ~0 |
| transolver_aug_long (150k) | 0.958 | 0.541 | 0.660 | 0.983 | ~0 |

Distance-to-wall binned **test velocity error** (nearest-wall bin → farthest):
- deeponet_base: **1.53**, 0.50, 0.38, 0.41, 0.36, 0.30
- transolver_base: **2.38**, 0.67, 0.48, 0.43, 0.36, 0.26

### What these say (three findings)
1. **This regime is UNDERFITTING, not overfitting.** Train ≈ test everywhere (gap ≈ 0).
   The models are limited, not memorizing. So overfitting-reducers (more reg) are the wrong
   tool right now; the priority is *fitting capacity/representation and more geometries.*
2. **Transolver's D1 advantage disappears on multi-geometry** — it ties (slightly loses to)
   the tiny DeepONet (~40%/20% both). Something in the multi-geometry setup, not model
   capacity, is the bottleneck. Prime suspect: **coordinate frame.** D1 normalized coords
   per-sample (each geometry centered); the multi-geometry runs use a *global* normalizer,
   but the geometries sit **46–75 mm from the origin at different absolute positions**, so
   they are not centered — the model keys on absolute position instead of shape, which does
   not transfer to unseen geometries. Centering per geometry (restoring what made D1 work)
   is the first fix, now in progress.
3. **The augmentation hurt badly (93–96%) — a coordinate-frame bug, not a refutation of
   augmentation.** My rotation augments about the *origin*; with geometries 46–75 mm from
   the origin, each rotation flings the shape across space, and global normalization can't
   absorb it. The fix is the same centering: per-geometry centering makes rotation-about-
   origin equal rotation-about-centroid (`R(x−c)+c` after centering), which is the correct,
   physically-exact augmentation (see `audit/AUGMENTATION_REVIEW.md`).
4. **Near-wall is by far the worst region** — the nearest-wall velocity bin is 150–238%
   error while the far-field is ~26–36%. The global ~40% hides a near-wall failure, exactly
   the "good global number hiding bad near-wall error" the brief warns about. This is the
   region that determines WSS, so it is the metric to watch.

## Cost / logistics
Per 80k Transolver run ≈ 55 min on one RTX 5090 (~7.4 GB); DeepONet 60k ≈ 8 min. All runs
checkpointed to the persistent volume; overnight queue completed cleanly.

## Next steps (prioritized) — see the message / repo for the correction now running
1. **Per-geometry isotropic coordinate centering** (restore the D1 setup; also fixes the
   augmentation frame). *Highest priority, in progress.*
2. **Re-run the aug ablation** (base vs rotation) with centering — expect augmentation to
   now help, not hurt, especially near-wall generalization.
3. **Scale geometries** (40 → hundreds; Aneumo has ~10k). Underfitting on 32 shapes is
   expected; more shapes is the classic fix and cheap.
4. **Near-wall-weighted loss / SDF input feature** to attack the near-wall error directly.
5. Only after fitting improves: revisit capacity (Transolver width/slices) and the physics
   track (Phases E–F).
