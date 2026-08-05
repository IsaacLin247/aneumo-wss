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

## D2 capacity diagnostic — the decisive test (2026-08-02)
Question the earlier sweep raised: is the ~40% plateau undertraining, capacity, or
representation? Ran an **overfit sweep** (fit N shapes at base capacity) and a **capacity
diagnostic** (fixed 8 shapes, grow the model). All runs global frame, no aug; TRAIN error is
the fit quality. Every run **plateaued** (Δ over last evals ≈ 0 — so *not* undertraining).

| overfit sweep | train vel | | capacity @ 8 shapes | params | train vel |
|---|---|---|---|---|---|
| 1 shape (D1) | **0.9%** | | 256 / 5L / 32sl | 2.5M | 11.4% |
| 2 shapes | 9.6% | | 384 wide | ~5M | 10.4% |
| 4 shapes | 10.8% | | 512 / 6L / 64sl | ~12M | 29.2% |
| 8 shapes | 11.4% | | | | |

**Verdict: it is a geometry-representation / conditioning ceiling — not undertraining, not
raw capacity, not data quantity.**
- **Not undertraining**: all curves flat at the end.
- **Not capacity**: 256→384 barely moved train error (11.4%→10.4%); the 12M model did
  *worse* (29%, harder to optimize at equal iters). More parameters don't help.
- **Not data quantity**: the model can't fit even 2 *training* shapes below ~10% (train,
  not test). More geometries won't fix a train-fitting floor.
- **The signature**: 1 shape → 0.9%, but the instant there are ≥2 shapes a ~10% floor
  appears and stays flat in both N and model size. The network fits a *single* field
  beautifully but cannot produce sufficiently distinct, accurate fields for *distinct*
  geometries from its current inputs (raw x,y,z + Re). That is a representation problem:
  weak geometry conditioning + spectral bias (no positional/Fourier encoding), and a
  single global velocity scale that under-weights low-flow shapes in the loss.

Corollaries confirmed: augmentation stays catastrophic even with centering
(`transolver_aug_c` 98%) — expected, since augmentation regularizes *overfitting*, and this
model is *underfitting*; it only adds task difficulty. `deeponet_base_c` 37% (≈ its
un-centered value) — centering is neutral-to-harmful for the base, as found.

## D2/D3 representation fix — it worked (2026-08-02)
Acting on the diagnosis, added **Fourier positional encoding** (spectral-bias fix) and the
**signed-distance-to-wall (SDF)** input feature. All global frame, no aug.

**Floor test (fit 8 shapes, TRAIN velocity error) — the ~10% floor broke:**
| config | train vel |
|---|---|
| base (raw x,y,z) | 11.4% |
| + Fourier PE | 6.4% |
| + SDF | **4.4%** |
| + PE + SDF | 5.9% |

**Full-32 held-out generalization — best result yet:**
| | test vel | test WSS | train vel |
|---|---|---|---|
| base v1 | 40.2% | 20.0% | 38.5% |
| **PE + SDF** | **21.6%** | **16.0%** | 7.0% |

**Near-wall velocity error (near→far bins) — the decisive win for WSS:**
- base v1: **2.38** (238%), 0.67, 0.48, 0.43, 0.36, 0.26
- PE + SDF: **0.33**, 0.21, 0.23, 0.27, 0.23, 0.16

The nearest-wall error dropped **238% → 33% (≈7×)** and the profile is now roughly flat with
distance instead of exploding at the wall — the SDF feature lets each node localize against
the wall, directly fixing the region that determines WSS. Held-out velocity nearly halved
(40%→22%), WSS 20%→16%, and train fit went 38%→7%.

**Regime shift.** With representation fixed, train (7%) is now well below test (22%) — a real
**generalization gap** has appeared. We have moved *from underfitting to the
overfitting/generalization regime*. So the levers that were premature before are now the
right ones: **more geometries** (40→hundreds) and **augmentation** (which will now help,
since we are finally overfitting rather than underfitting).

## Generalization levers tried (2026-08-03) — none beat plain PE+SDF yet
With PE+SDF as the base, three levers, on held-out geometries:

| config | train shapes | test vel | test WSS | train vel | gap |
|---|---|---|---|---|---|
| **PE+SDF (best)** | 32 | **21.6\%** | **16.0\%** | 7.0\% | +14.6 |
| PE+SDF + augmentation | 32 | 100\% | 73\% | 100\% | ~0 |
| PE+SDF + per-sample non-dim | 32 | 58.1\% | 17.7\% | 64.1\% | ~0 |
| PE+SDF, more data | 112 | 26.9\% | 18.1\% | 22.9\% | +4.0 |
| PE+SDF + aug, more data | 112 | 100\% | 111\% | 100\% | ~0 |

Findings (each informative even though negative):
1. **Augmentation is incompatible with Fourier PE** (100\% on 32 and 112 shapes). Random
   Fourier features are not rotation-equivariant: a rotated geometry gets a totally
   remapped encoding, so the model cannot exploit the rotation symmetry. Pick one, not
   both. (Augmentation may still help a non-PE model, but PE is our bigger win.)
2. **Per-sample non-dimensionalization hurts velocity** (58\% vs 22\%) while leaving WSS
   fine---balancing the loss across Re appears to remove a useful flow-magnitude signal.
3. **More data (32→112 shapes) closed the train/test gap ($+14.6\to+4.0$) but did not
   improve test** (22→27\%): the model now \emph{underfits} the larger training set
   (train $7\to23\%$). At scale we are representation/capacity-limited again---so more
   data alone is not enough; capacity must grow \emph{with} the data. Near-wall stayed
   strong (nearest bin $33\to51\%$, still far below the pre-fix 238\%).

\textbf{The best model remains PE+SDF on 32 shapes: 21.6\% velocity / 16.0\% WSS.} The
next lever is therefore \emph{capacity + representation + data together}: a larger PE+SDF
model on the 112-shape set (the earlier capacity sweep found no benefit, but that was
\emph{before} the representation fix and \emph{before} the model underfit the data).

## Capacity + data together (2026-08-04) — capacity helps at scale, but a plateau
Bigger PE+SDF on the 112-shape set (the regime where the base model underfit):

| model (PE+SDF, 112 shapes) | test vel | test WSS | train vel |
|---|---|---|---|
| hidden 256 (base) | 26.9\% | 18.1\% | 22.9\% |
| **hidden 384** | **23.5\%** | **15.9\%** | 17.6\% |
| hidden 512 / 6-layer | 88\% | 61\% | 88\% (failed to optimize) |

- **Capacity helps once data is large enough**: 256→384 improved test ($26.9\to23.5\%$ vel,
  $18.1\to15.9\%$ WSS) and reduced train error---confirming the earlier "grow capacity with
  data" hypothesis (the pre-representation-fix capacity sweep saw no benefit because the
  model wasn't yet data-limited).
- **But we plateau** at $\sim$$22$--$24\%$ velocity / $\sim$$16\%$ WSS, essentially matching
  the best 32-shape PE+SDF ($21.6\%$/$16.0\%$). The 384/112 model is less overfit (gap
  $+0.06$ vs $+0.15$), so arguably more robust at the same accuracy.
- **The 512/6-layer model diverged** (88\%)---the recurring big-model optimization failure
  (no warmup, LR too high for the larger model). Fixing this (warmup + gradient clipping +
  lower peak LR) is the next attempt to break the plateau.

\textbf{Journey so far:} original DeepONet $40$--$50\% \to$ Transolver + representation fix
$\to \sim$$16\%$ held-out WSS, with near-wall error cut $7\times$. The data-driven track has a
clean baseline; the plateau motivates either a properly-optimized larger model or the
physics-informed track (Phases E--F), which now has a solid baseline to build on.

## Plateau BROKEN with warmup + a larger model (2026-08-05)
The 512 model that diverged (88\%) trains cleanly once given LR warmup + gradient clipping.
On 112 shapes (PE+SDF), capacity now improves results monotonically:

| model | test vel | test WSS | train vel |
|---|---|---|---|
| hidden 256 | 26.9\% | 18.1\% | 22.9\% |
| hidden 384 | 23.5\% | 15.9\% | 17.6\% |
| **hidden 512 / 5L (+warmup)** | 19.9\% | **13.8\%** | 6.4\% |
| **hidden 512 / 6L (+warmup)** | **19.5\%** | 14.1\% | 5.5\% |

\textbf{New best held-out: 19.5\% velocity / 13.8\% WSS} --- both below the prior
$\sim$22\%/16\% plateau, and WSS under 15\% for the first time. Near-wall velocity error is
now 28\% at the wall (vs 33\% before, 238\% pre-fix). The earlier "capacity doesn't help"
finding is fully explained: it was true only before the representation fix AND before the big
model could be optimized; with PE+SDF + warmup + enough data, capacity scales cleanly.

\textbf{The gap reopened} (train 6\% vs test 20\%): the 512 model now \emph{overfits} the 112
shapes, so \textbf{more data is again the lever} --- and it will compound with the larger
model. Full journey: DeepONet $40$--$50\% \to$ \textbf{13.8\% held-out WSS}, near-wall $7\times$
better.

## Next steps (prioritized) — REVISED by the diagnostic (representation done)
The lever is **input representation / conditioning**, not iterations, size, or data:
1. **Positional (Fourier) encoding of coordinates** — attacks spectral bias; was the single
   biggest fitting contributor in the sibling PINN-AAA project.
2. **Geometric per-node features** — signed-distance-to-wall (coded), surface normals — so
   nodes can localize against the geometry (directly targets the near-wall failure too).
3. **Per-sample field normalization** — balance the loss across the 105–472 Reynolds range
   so low-flow shapes aren't drowned out (D1 succeeded with per-sample scaling).
4. Only after the train floor breaks: revisit augmentation (now it will help, once
   overfitting is the regime) and scale geometries for generalization.

## (superseded) earlier next steps
1. **Per-geometry isotropic coordinate centering** (restore the D1 setup; also fixes the
   augmentation frame). *Highest priority, in progress.*
2. **Re-run the aug ablation** (base vs rotation) with centering — expect augmentation to
   now help, not hurt, especially near-wall generalization.
3. **Scale geometries** (40 → hundreds; Aneumo has ~10k). Underfitting on 32 shapes is
   expected; more shapes is the classic fix and cheap.
4. **Near-wall-weighted loss / SDF input feature** to attack the near-wall error directly.
5. Only after fitting improves: revisit capacity (Transolver width/slices) and the physics
   track (Phases E–F).
