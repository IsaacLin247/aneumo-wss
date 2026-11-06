# Execution plan — 4 Nov 2026 → February fair

> **Replaced on 6 November 2026** by
> [../2026-11-06_holes_audit/PLAN.md](../2026-11-06_holes_audit/PLAN.md). The
> decision gate below rests on premises the later audit found to be wrong.

Companion to [AUDIT.md](AUDIT.md). One flagship is chosen on **Fri Nov 14**
by a pre-registered evidence gate, not by preference. Everything before that
date is common to both branches. Time assumption: 10–15 h/week until winter
break, more during break. All error numbers below are parent-macro
relative-L2 velocity unless said otherwise.

**Deliverable chain:** stabilized repo → completed 28-run replication →
decision gate → one flagship arc with frozen protocol → single-shot final
test on the 6 reserved parents → student-written paper, poster, forms.

---

## Phase 0 — Stabilize (Wed Nov 4 – Sun Nov 9, no GPU)

### P0.1 Commit and back up (first, before anything else)
- [ ] Edit `.gitignore`: keep `data`, `*.pt`, `*.npz`, `runs/*`, venvs ignored;
      **stop ignoring `reports/`** text sources (allow `*.tex`, `*.md`, `*.txt`,
      ignore `reports/**/*.pdf`, `*.png`, aux files if size matters).
- [ ] Logical commits, not one blob:
      1. benchmark/src/tests/configs/scripts (the Oct implementation),
      2. `benchmarks/` records + manifests (JSON/MD only),
      3. `research_review/`, `papers_review_aneumo/`, `research_shift_lit_review/`
         (text + small evidence; skip the 255 MB legacy bundle if the remote
         balks — or use LFS),
      4. `reports/` text sources incl. the development log.
- [ ] Push to the GitHub remote(s).
- [ ] External copy (drive or cloud) of `runs/` (1.5 GB), `benchmarks/`
      (136 MB), and `data/ancestry30_20261004/` (2.1 GB). The fold-0/1/2
      checkpoints and the cohort exist nowhere else. Verify the copy by
      spot-checking two file hashes against
      `runs/parent_recovery_20261012/remote_snapshot/backup_verification.json`.

### P0.2 Rebuild pinned local environments
- [ ] `.venv-benchmark` and `.venv-abgatr` exactly per `BENCHMARK_RUNBOOK.md`
      (Python 3.11, torch 2.5.1 CPU, pinned upstream revisions).
- [ ] `python -m unittest discover -s tests` green (was 64 passed Oct 1;
      110 collect today, 39 env-only errors). Record the result in the dev log.

### P0.3 Trust-gate signal study on existing predictions (CPU only)
Data already local: full validation predictions + per-case metrics for folds
0–2 (54 val cases, 18 distinct held-out parents).
- [ ] Script `scripts/analyze_trust_signals.py` (new, analysis-only — no
      training, no test parents). Per validation case compute candidate
      signals, none requiring the model:
      - centered-wall Chamfer distance to nearest *training* geometry of that
        fold (reuse `run_retrieval.py` machinery),
      - predicted-field statistics from saved npz (fast-flow fraction,
        speed-distribution quantiles, predicted kinetic-energy density),
      - geometry/inlet descriptors already in diagnostics (node count, inlet
        speed, pooling radius).
- [ ] Analysis: Spearman ρ between each signal and realized per-parent error
      (n = 18 parents; bootstrap CI over parents), plus a flag-rate curve
      (fraction of parents flagged vs error mass caught).
- [ ] **Pre-registered read-out (Sep 18 criterion):** a usable gate exists if
      some signal reaches ρ ≥ 0.3 at parent level or a clean monotone
      flag-rate curve. Write the verdict to
      `research_review/2026-11-04_project_audit/trust_signals/RESULTS.md`
      before Phase 1 ends. Either verdict is publishable inside both branches.

### P0.4 Logistics (Isaac personally)
- [ ] Confirm the affiliated fair, registration/form deadlines, continuation
      paperwork (Form 7, research-plan update), and the AI-use disclosure
      wording. Put the dates at the top of this file.
- [ ] One-page status + this plan to Wang and Lu. Ask explicitly: (a) is the
      July H100/OpenFOAM pod restorable, (b) tolerance they'd accept for the
      OpenFOAM re-solve check, (c) 30-minute call before Nov 14.
- [ ] If Regeneron STS was ever intended: deadline was Nov 5 — drop it.

---

## Phase 1 — Unblock and decide (Mon Nov 10 – Fri Nov 14, GPU)

### P1.1 Pod
- [ ] Rent one pod: **≥48 GB VRAM** (L40S / A6000 / A100-class) and ≥16 vCPU
      (OpenFOAM solves are CPU-bound). Budget ≈ $1/h × ~60 h ≈ **$60 cap**
      through November. 24 GB was marginal at 46k-node clouds; 48 GB retires
      the OOM class rather than debugging it.
- [ ] Set up from the committed repo + `requirements-*.txt`; rsync
      `data/ancestry30_20261004/` up; keep SSH details out of committed docs
      this time.

### P1.2 Finish the replication queue (both branches need it)
- [ ] Rerun fold-3 preflight with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`;
      capture its log *before* anything else so the Oct 13 failure cause is
      finally recorded.
- [ ] Import the three verified completed folds (recovery tooling from
      `benchmarks/parent_recovery_20261012/` already does byte-verified
      import), then run the remaining 25 jobs: fold-3 baseline (6,750 updates,
      ~1.5 h) + 24 diversity runs (2,250 updates, ~0.5 h each).
      **≈ 25–30 GPU-hours; target completion Nov 13.**
- [ ] Workstation backup watcher running for the whole window; verify
      `summary.json`/`summary.md` land locally.
- [ ] Read out the pre-registered diversity gate (≥10% mean reduction, ≥16/24
      parents, ≥3/4 folds, wide vs narrow). Do not improvise new analyses
      before recording the declared ones.

### P1.3 OpenFOAM Gate 1 (the never-run Sep 18 day-2 gate) — timeboxed
- [ ] Restore the H100 pod's OpenFOAM v2412 setup or fresh-install on the new
      pod. Re-solve 2–3 stored Aneumo cases on their native meshes and one
      coarsened level each.
- [ ] **Pass =** fine re-solve within ≈5% velocity relative-L2 of stored
      fields and mass imbalance <0.5%, with coarse solves near the July
      ~100 s/case throughput.
- [ ] **Timebox:** 3 working days. If rel-L2 >15%, debug boundary conditions
      for at most 2 more days, then declare FAIL. BC reconstruction is the
      known risk; the stored fields plus `data.csv` conditions are the
      reference.

### P1.4 Decision — Fri Nov 14
Write `DECISION_20261114.md` in this directory *before* any Phase 2 training:
chosen branch, frozen endpoints, gates, LR-screen budget, seeds, and what the
reserved test parents will be spent on. Default if Gate 1 is ambiguous: Branch B
(it is mostly built; the corrector without a verified solver is not honest).

---

## Phase 2A — Flagship: Sketch-then-Correct (Nov 15 – Dec 20, only if Gate 1 PASSES)

Claim shape: *a coarse physics sketch plus a learned correction beats both the
coarse solve and the pure surrogate on unseen anatomies at a fraction of fine-CFD
cost.* Velocity only. The completed baselines are the pure-surrogate comparator;
the benchmark is the harness; the trust study is the detection arm.

- **Week of Nov 17 — coarse pipeline.** Coarse-mesh solves for all 90 cohort
  geometries (~100 s × 90 ≈ 3 h + meshing margin). Interpolate coarse velocity
  (and pressure) onto the benchmark point clouds; store as per-point input
  features through a dataset-adapter extension (bounded change in
  `src/dataset.py` + config flag; synthetic smoke test + the overlap guards
  must stay green). Pre-register the sac-region definition if used
  (aneurysm-removed sibling difference); otherwise parent-macro only.
- **Week of Nov 24 — pilot on fold 0.** Arms: coarse-alone (no learning),
  AB-GATr+coarse-features, pure AB-GATr (existing), retrieval (existing).
  Small declared LR screen, one seed, same budget discipline as October
  (125 passes/geometry). **Pre-registered gate:** corrector beats coarse-alone
  by ≥20% and beats the pure surrogate on ≥4/6 validation parents.
- **Dec 1–12 — confirmation.** 3 seeds on fold 0; replicate across folds 1–3
  at one seed; one coarse-resolution ablation level; cost accounting table
  (coarse solve + inference vs fine CFD per case).
- **Dec 13–20 — integrate trust gate + freeze.** Apply the P0.3 signals to
  corrector outputs (flag cases where correction is unreliable; selective-CFD
  cost curve). Freeze protocol and write `FINAL_TEST_PROTOCOL.md`.

Fallback inside 2A: if the Nov 24 pilot gate fails cleanly, record it and
switch to Branch B with the corrector as a documented negative arm. That is
still a stronger February story than an unfinished corrector.

## Phase 2B — Flagship: benchmark + diversity + trust (Nov 15 – Dec 20, if Gate 1 FAILS)

Claim shape: *synthetic anatomy families make ML aneurysm surrogates look ~6×
better than they are; a parent-exclusive benchmark shows what actually moves
unseen-anatomy error, and a calibrated gate tells you when to trust a
prediction.*

- **Week of Nov 17.** Diversity analysis + writeup from the completed 28 runs
  (declared contrasts only, all 12 draw pairs, all 4 fold means). Same-weight
  anchor audit on the pod using the surviving seed-2345/3456/4567 checkpoints
  in `runs/parent_followup_20261007/pooling_checkpoints/`; if
  `evaluate_anchor_policies.py`'s evidence binding rejects the backup layout,
  relax it to the recorded hashes in `pooling_checkpoint_backup.json` and
  document the relaxation. This closes dev-log next-step #1.
- **Week of Nov 24.** Full trust-gate study: best P0.3 signals + fold-ensemble
  disagreement, parent-level split-conformal bounds, flag-rate/cost curve
  (fraction of parents sent to CFD vs error avoided).
- **Dec 1–12 — one optional extension, only if the diversity gate passed in
  the "more parents win" direction:** scale training parents (18 → ~60 × 1
  variant) from the HF release using the existing acquisition + preparation
  scripts, and measure the parent learning curve at matched budget. Timebox
  the download/preprocess to one week; skip if it slips.
- **Dec 13–20 — freeze.** `FINAL_TEST_PROTOCOL.md` as above.

---

## Phase 3 — Final test and archive (Dec 20 – Jan 5)

- [ ] Execute the frozen protocol **once** on the 6 reserved parents
      (100, 102, 128, 150, 279, 477): flagship primary endpoint, confirmation
      seeds as declared, per-parent reporting with spread. The existing
      one-shot evaluator guard stays on.
- [ ] Robustness extras only if already declared in the protocol.
- [ ] Full archive: final commit, tag, external backup refresh, run inventory.

## Phase 4 — Materials (January)

- [ ] **Student-written** manuscript, abstract, poster, bibliography, and
      forms (ISEF 2027 generative-AI rules make this non-delegable); maintain
      the AI-assistance log alongside.
- [ ] Code + manifest release (strip server IPs/keys from docs).
- [ ] Interview rehearsal: leakage mechanism from first principles; why
      parent-exclusive splits; the two evaluation bugs and their measured
      effects; what parent-macro relative-L2 is; what the gates were and why
      they were set before the runs.
- [ ] Mentor review pass mid-January; fair forms by their deadline
      (fill in exact dates from P0.4).

---

## Standing rules (unchanged from the audit)

No WSS claims. No new architecture hunts or physics-loss novelty claims. No
field switch. No final-test peeking or split edits. One flagship, finished.

## Budget and effort summary

| Item | Estimate |
|---|---|
| GPU: replication finish | 25–30 h (~$30) |
| GPU: Gate 1 + flagship arc | 20–40 h (~$20–40) |
| Isaac hours Nov–Dec | ~10–15 h/wk, writing sprint over break |
| New code | 1 analysis script (P0.3), dataset feature adapter (2A only) |

## Milestones

| Date | Milestone |
|---|---|
| Nov 9 | Repo committed + backed up; tests green; trust-signal verdict drafted |
| Nov 13 | 28/28 replication runs complete; diversity gate read out |
| Nov 14 | Gate 1 verdict + `DECISION_20261114.md` frozen |
| Dec 20 | Flagship frozen; final-test protocol written |
| Jan 5 | Reserved-parent final test done; archive tagged |
| Jan 31 | Student-written draft + poster to mentors |
| Feb | Fair |
