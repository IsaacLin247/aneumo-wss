# Project audit — 4 November 2026

> **Superseded in part on 6 November 2026.** Several statements below are wrong
> or overstated: the fold 3 failure cause, the "~6×" inflation claim, the
> diversity framing, and the trust-gate threshold. See
> [../2026-11-06_holes_audit/AUDIT.md](../2026-11-06_holes_audit/AUDIT.md),
> section 3, before relying on this file.

Audit of the repository state, development logs, writeups, and review corpus,
with next steps sized for an ISEF-affiliated fair in February 2027. Sources:
`reports/development_log_20261008/`, `BENCHMARK_RUNBOOK.md`, the
`benchmarks/` execution records, `runs/parent_replication_20261010/` and
`runs/parent_recovery_20261012/` snapshots, `research_review/` (Sep 17–28),
`research_shift_lit_review/`, and `papers_review_aneumo/`. Claims below were
checked against the recorded artifacts, not reconstructed from memory.

---

## A. Where the project actually stands

**The strongest asset is the evaluation machinery, not any accuracy number.**
Since the family-leakage discovery, the project built: an authoritative
427-parent ancestry recovery; a frozen 30-parent cohort (18 train / 6 val / 6
reserved-test parents × 3 variants, 90 geometries); hash-bound manifests;
overlap guards; validation-only checkpoint selection; a one-shot final-test
guard; two real implementation-sensitivity discoveries (order-dependent capped
pooling; row-order-dependent evaluation anchors) with corrected,
replay-verified fixes; and a learning-rate attribution that honestly split a
claimed 5.44-point gain into 3.45 (LR) + 1.99 (pooling). This chain of
self-corrections is documented to a standard far above typical fair projects.

**Verified headline numbers (parent-macro relative-L2, velocity, dev parents):**

| Result | Value | Where |
|---|---|---|
| Retrieval baseline | 124.4% | parent experiment, Oct 4–5 |
| Transolver (sampled / full context) | 86.4% / 81.3% | Oct 5, 3 seeds |
| AB-GATr, original pooling | 61.3% | Oct 5, 3 seeds |
| AB-GATr, nearest pooling + LR | 55.9% | Oct 6 |
| AB-GATr, geometry-FPS eval, global scale | 56.9 ± 3.0% | Oct 8, 3 seeds |
| Inlet-speed normalization | 57.3 ± 2.1% — failed its gate | Oct 8 |
| Cross-fold final error (folds 0/1/2) | 60.9% / 54.8% / 70.2% | Oct 10–13 |
| Training error (all folds) | 21–23% | Oct 10–13 |

So: a ~35–48 point generalization gap to unseen parents, replicated across
three predetermined folds with ~15 points of fold-to-fold spread. The spatial
diagnostics replicate the earlier jet finding across folds: fast-flow speed is
systematically underpredicted (fast-region predicted/true speed ratio
0.66–0.85, bias −0.05 to −0.07 m/s) with 28–37° mean direction error. That is
a stable, explainable failure mode — usable as both a talk figure and a
trust-gate feature.

**The six reserved test parents (100, 102, 128, 150, 279, 477) remain
untouched.** That discipline held through every October queue. It is the
project's single-use endgame asset; spend it exactly once, on the flagship.

---

## B. The stall — what happened and what is blocked

Timeline reconstructed from `runs/parent_replication_20261010` and
`runs/parent_recovery_20261012`:

1. **Oct 10:** 28-run replication queue launched on the rented 4090 server
   (81.27.69.179): 4 fold baselines (6,750 updates each) + 24 matched-budget
   diversity runs (18 parents × 1 variant vs 6 parents × 3 variants, 2,250
   updates each). Folds 0 and 1 completed.
2. **Oct 12:** fold 2 failed with CUDA OOM during backward on a ~46k-node
   cloud. A disciplined recovery followed: allocator probe
   (`expandable_segments`), equivalence checks, verified import of completed
   runs, fresh fold-2 rerun — completed (70.2%).
3. **Oct 13:** fold 3 **preflight exited 1** and the queue halted by design
   (no automatic retry). The failure log was never copied: the remote dirs
   were never created, so the rsync evidence pass failed (exit 23). Root
   cause is unrecorded; the prior OOM on the same 24 GB card is the leading
   suspect but is not established.
4. **Since Oct 13: nothing.** Three weeks idle.

**Current blockers, verified today:**

- **No reachable GPU.** Both rented servers refuse SSH: 69.145.85.70:19758
  (Oct 2–8 checkouts, incl. the original pooling/geometry run dirs) and
  81.27.69.179:33711 (replication). Treat anything not in local snapshots as
  gone.
- **25 of 28 replication runs never ran** — fold 3 baseline plus *all 24
  diversity runs*. The diversity question (more parents vs more variants at
  matched budget) is the most presentable open scientific question in flight
  and is currently unanswered.
- **The same-weight anchor audit is still unexecuted** (dev-log next-step #1).
  Good news found during this audit: `best.pt`/`last.pt` for exactly the
  required seeds 2345/3456/4567 nearest-pooling runs survive locally in
  `runs/parent_followup_20261007/pooling_checkpoints/`, with hash records in
  `pooling_checkpoint_backup.json` and the matched-LR snapshot. The audit
  script demands full original run dirs; check whether those backups satisfy
  its evidence binding, and if not, relax the binding to these verified
  hashes rather than declaring the audit impossible.
- **Local test suite is broken by environment rot, not code:** `.venv` is now
  Python 3.14 with no torch; 110 tests collect, 39 error, and every error is
  `No module named 'torch'` (one missing `pytest`). The runbook's pinned
  Python 3.11 / torch 2.5.1 CPU envs (`.venv-benchmark`, `.venv-abgatr`) do
  not exist locally. Half an hour of env rebuild restores the "64 tests, no
  skips" claim.
- **Nothing committed since Sep 3.** 36 untracked paths and 7 modified
  tracked files — the entire benchmark implementation, all October records,
  and all review documents live only in the working tree. `.gitignore`
  additionally excludes `reports/` (the development log!) and `runs/*`
  (the only surviving fold checkpoints). One disk failure erases two months
  of evidence. This is the single largest operational risk in the project.

---

## C. Reconciliation against the September review corpus

The September panels (Sep 17, Sep 18 ×2, Sep 22 ×2, Sep 28) converged on:

1. **Stay in the aneurysm/CFD field** (explicitly rejected the Turing-foam
   switch; the two Sep 22 "switch fields" scans produced only conditional,
   gated candidates and no GO).
2. **Flagship: "Sketch-then-Correct"** — a coarse-OpenFOAM-conditioned
   multifidelity corrector (coarse solve ≈100 s/case was demonstrated on the
   H100 in July), with
3. **the trust gate ("know when to trust the AI") as pre-registered detection
   arm and day-10 fallback** (gate: some signal with ρ ≥ 0.3 against realized
   error), and
4. the parent-exclusive benchmark as **evaluation hygiene** underneath
   whichever flagship (Sep 28 review's framing).

**What October actually delivered is item 4 — executed to a very high
standard — plus strong-baseline results on it. Items 2 and 3 were never
started.** No OpenFOAM verification gate was ever run against stored Aneumo
fields; no trust-gate signal study exists. The Sep 18 schedule assumed the
corrector gate would finish mid-November with 150+ coarse parents; that
schedule is now unreachable as written. The drift was not wasted — the
benchmark is the harness any flagship needs, and two genuine evaluation bugs
were found — but as of today the project's headline is "a rigorous benchmark
on which everything generalizes poorly," i.e., infrastructure plus a negative
result. The panel's own scoring put that framing at a category-award ceiling.

---

## D. Risk register

| Risk | Severity | Mitigation |
|---|---|---|
| Single-copy artifacts (uncommitted code/docs; checkpoints only on this disk) | **Critical** | Commit + push now; external copy of `runs/` and `reports/` |
| No GPU access; fold-3 cause unknown | High | New pod ≥48 GB VRAM (A6000/L40S class) retires the whole OOM class; 24 GB was marginal at 46k nodes |
| Timeline: ~6–7 experiment weeks left before a late-December freeze | High | Pick ONE flagship via the Nov 14 decision gate below |
| Flagship narrative is currently negative-result-shaped | High | Corrector or trust-gate arm converts it to a positive, method-shaped claim |
| WSS labels still unvalidated (reconstruction from CFD gradients; viscosity-bug history) | Medium | Keep all February claims velocity-only; sac-weighted *velocity* endpoints are fine |
| ISEF continuation + GenAI rules (student-authored plan/abstract/poster/bibliography; AI assistance must be logged) | Medium | Start the student-written draft in December; keep an AI-contribution log; the repo's AI-generated reviews are research input, not submission text |
| Interview ownership: the repo's math (parent-macro rel-L2, equivariance, adjoint talk in proposals) must be explainable by the student | Medium | Rehearse the leakage story and the pooling/anchor bug mechanics; drop anything that can't be owned |
| Fair logistics (example from Sep 18 review: forms ~Jan 20, fair ~Feb 13) | Medium | Confirm the actual affiliated-fair dates and form requirements this week |

If Regeneron STS was ever in scope: its deadline is Nov 5, 2026 — effectively
past. Plan for the February fair only.

---

## E. Calendar that the plan must fit

- **Nov 4–14:** unblock + decision gate (details in F).
- **Nov 14 – Dec 20:** one flagship experiment arc, pre-registered gates,
  confirmation seeds. (~5.5 weeks; holidays eat some of it.)
- **Dec 20 – Jan 5:** freeze; single-shot reserved-parent final test; robustness
  checks.
- **January:** student-written paper, poster, forms, code release; mentor review
  passes. (Every September plan put writing in January; respect that.)
- **February:** fair.

---

## F. Recommended next steps

### F0. This week, no GPU required (do all of these)

1. **Commit and push.** Code, configs, tests, scripts, manifests, benchmark
   records, `research_review/`, and the `.tex`/`.txt` of reports (lift the
   blanket `reports/` ignore for text sources; keep PDFs out if desired).
   Then make one external copy (drive or cloud) of `runs/` (1.5 GB) and
   `benchmarks/` (136 MB) — the fold-0/1/2 checkpoints and predictions exist
   nowhere else on earth.
2. **Rebuild the pinned local envs** per the runbook (`.venv-benchmark`,
   `.venv-abgatr`, Python 3.11, torch 2.5.1 CPU) and get back to green tests.
   The "auditable pipeline" claim should stay literally true.
3. **Run the trust-gate signal study on data you already have.** Folds 0–2
   saved full validation predictions and per-case metrics locally. On CPU,
   correlate candidate reliability signals with realized per-parent error:
   retrieval (Chamfer) distance to nearest training parent, prediction-field
   statistics (e.g., predicted fast-flow fraction, divergence proxies on the
   point cloud), and fold-ensemble disagreement on shared parents. The Sep 18
   gate was ρ ≥ 0.3 or a clean flag-rate curve. This is a few scripts, zero
   training, and it directly executes the panel's fallback arm. Whatever the
   flagship becomes, a working "when to trust it" figure strengthens it.
4. **Confirm fair logistics** (which affiliated fair, form deadlines,
   continuation-project paperwork, AI-use disclosure form wording).
5. **Send mentors (Wang/Lu) a one-page status + the decision gate below.**
   The September plans explicitly deferred solver/tolerance choices to a
   mentor meeting that never got recorded.

### F1. Decision gate — resolve by ~Nov 14

Rent one GPU pod (prefer ≥48 GB VRAM; a 4090 sufficed for everything except
the largest clouds). Then run, in order:

- **(a) Restart the replication queue:** rerun fold-3 preflight under
  `expandable_segments` on the bigger card to learn the real failure cause,
  then let the remaining 25 runs finish. Measured cost: baselines ≈1.5 h,
  diversity runs ≈0.5 h on a 4090 → **≈25–30 GPU-hours total**, days of
  wall-clock, trivial dollars. This completes the 4-fold estimate and the
  diversity answer regardless of what the flagship becomes.
- **(b) OpenFOAM Gate 1 (from the Sep 18 plan):** re-solve 2–3 stored Aneumo
  cases coarse and fine; pass = velocity relative-L2 ≲5% against stored
  fields and mass balance <0.5% on the fine mesh, with coarse solves near the
  July ~100 s/case throughput. This was the never-run day-2 gate.

**If (b) passes by ~Nov 14 → flagship = Sketch-then-Correct** (the panel's
winner): train the existing AB-GATr/Transolver stack to map coarse-solution
features (interpolated onto the benchmark point clouds, added as per-point
inputs) to fine fields, on the frozen 18/6 split, against three pre-registered
comparators: coarse-alone, pure surrogate (the completed baselines), and
retrieval. Endpoints: parent-macro velocity rel-L2 plus a sac-region-weighted
velocity endpoint — **not WSS**. Pre-register the gate before launch (the
Sep 18 version: corrector beats coarse-alone by ≥20% and the pure surrogate
clearly, on held-out parents). The trust-gate study from F0.3 becomes the
detection arm: flag cases where the corrector itself shouldn't be trusted.

**If (b) fails or OpenFOAM access can't be restored quickly → flagship =
the benchmark + diversity + trust story:** "Synthetic anatomy families make
ML aneurysm surrogates look ~6× better than they are: a parent-exclusive
benchmark, what actually moves unseen-anatomy error, and knowing when to
trust the prediction." Components, all already built or cheap: leakage
mechanism and audit; corrected evaluation (both discovered bugs, with
measured sensitivities); 4-fold baselines across three architectures +
retrieval; the wide-vs-narrow diversity verdict with its pre-registered gate;
fast-flow failure-mode diagnostics; the trust gate with parent-level
conformal calibration. If the diversity verdict says independent parents win,
one optional December extension: scale training parents (e.g., 18 → 60–120 ×
1 variant from the HF release — the ancestry mapping covers 427 parents) and
show the learning curve. That is the one data acquisition worth doing.

Do not run both flagships. The gate exists to pick one.

### F2. December discipline

- Freeze method/hyperparameters by ~Dec 20, including the exact final-test
  protocol, before touching the reserved parents.
- Spend the 6 reserved test parents **once**, on the flagship's primary
  endpoint, with confirmation seeds. Report per-parent results and spread.
- Run the same-weight anchor audit when GPU time is idle (checkpoints are
  local; see B). It closes dev-log next-step #1 and tightens the evaluation
  chapter.

### F3. January

Student-written manuscript, poster, and forms (the GenAI authorship rules
make this non-delegable); code and manifest release; interview rehearsal
focused on: why the 12.96% was wrong, what a parent is, why order-sensitivity
mattered, what the gate numbers mean.

---

## G. Scope guards (what *not* to do before February)

- **No WSS claims.** Labels are reconstructions; native traction validation
  is a post-February task. Velocity (optionally sac-weighted) only.
- **No new architecture hunt** and no PIDON/physics-loss novelty claims —
  every review that looked at this said the same thing.
- **No field switch.** The Sep 22 scans produced no unconditional GO, and the
  clock has since consumed their schedules.
- **No final-test peeking**, no split changes, no silently renamed reruns.
  The repo's own guards enforce most of this; keep them on.
- **No maximalist matrix** (flow extrapolation, external cohorts, mesh-shift
  panels). Those are post-fair work. One flagship, finished, beats three
  half-run matrices.

---

## H. Open questions for Isaac / mentors

1. Is the July H100/OpenFOAM pod restorable, or does Gate 1 need a fresh
   OpenFOAM install on a new pod? (Decides how fast F1(b) can run.)
2. Which affiliated fair, and what are its actual form deadlines?
3. Does the fair require any pre-approval for the continuation project
   (Form 7 / research-plan updates) before new experimentation?
4. Budget ceiling for pod rental through December (the remaining compute is
   tens of GPU-hours, so this should be small, but confirm).
