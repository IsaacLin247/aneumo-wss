# Project audit, 6 November 2026: holes, corrections, and what they change

This audit follows the [4 November audit](../2026-11-04_project_audit/AUDIT.md) and
goes after what that one did not check: whether the central claims survive the
current literature, whether the saved numbers support the written conclusions,
whether the code has defects that change a conclusion, and what the ISEF 2027
rules and realistic publication venues demand. The companion [PLAN.md](PLAN.md)
turns the findings into dated steps.

**How to read the labels.** VERIFIED means checked in this session against a
primary source or a saved artifact, with the command in section 7. REPORTED means
found by a delegated reviewer reading the named file and not re-run here.
INFERRED means a reasoned conclusion that a named check would settle.

**Authorship note for ISEF.** This document was produced by an AI assistant
(Claude) at Isaac's request. Under the ISEF 2027 rules it is a resource to cite
and log, not a source of conclusions. Section 4.5 explains why that distinction
is the largest compliance issue in the project.

---

## 1. Bottom line

1. **The benchmark idea has been published by the dataset's own authors.**
   "AneumoBench" (arXiv:2505.14717v2, 30 September 2026) ships a split that
   holds out whole source anatomies, nine baselines, and a study of more
   anatomies versus more variants. The 4 November fallback flagship (benchmark
   plus diversity plus trust gate) no longer has a novelty claim in its first two
   parts. VERIFIED.
2. **The claim that published models are inflated by family leakage is not
   supported for the best published model.** AB-GATr reports 10.9% velocity error
   on Aneumo at the same single flow condition this project uses. Its test set
   has 1,093 geometries. A sibling paper with a shared author states a sequential
   split with test cases 1 to 1,093, chosen "to prevent data leakage". In the
   recovered parent table that block shares no parent with the training block.
   So this project's 55 to 70% error against that 10.9% is, on current evidence,
   a difference of 18 versus about 340 training anatomies, not of leakage.
   Split sizes, quote and parent arithmetic VERIFIED; that AB-GATr used the same
   block is INFERRED and needs the authors' confirmation.
3. **Two fresh papers now disagree by a factor of six on the same dataset.**
   AB-GATr: about 11% on unseen anatomies. AneumoBench: 65 to 100% for nine
   architectures on unseen anatomies. Nobody has reconciled them. This project
   already runs AB-GATr inside an audited, anatomy-exclusive harness, which is
   exactly the instrument needed to reconcile them. This is the opening.
4. **The project's own split leaks through a pair of twin parents.** Parents 185
   and 186 are the same vessel in the same scanner coordinates. One sits in
   training while the other is validated, in two of the three completed folds.
   The split guards compare IDs only and cannot see it. The six reserved test
   parents are clean under the same check. VERIFIED. The dataset authors' own
   redundancy audit checks only exact coordinate equality, so this class of leak
   is unreported and may also sit inside AneumoBench's split.
5. **Several written conclusions outrun their numbers.** The "more parents beat
   more variants" result rests on one draw and one twin parent. The quoted
   train-versus-validation gap pairs two different checkpoints. The pre-set
   trust-gate threshold cannot be told from chance at 18 parents. Parent-count
   gates on six parents pass on seed noise alone. Details in 4.2.
6. **Fold 3 did not fail from memory.** The log survives. The evaluation anchor
   selector refuses near-ties and aborted the queue. A larger GPU does not fix
   it, and the same guard will fire often at larger scale. VERIFIED.
7. **Solver-computed wall shear stress now exists for cases 1 to 1,000.** The
   transient archives on Hugging Face store it. The "labels unvalidated, no wall
   shear stress claims" restriction can be tested on CPU. VERIFIED.
8. **ISEF: the heavy AI authorship is the top risk, and paperwork is late.** The
   2027 rules require AI-written code to be cited with a prompt log, and list AI
   producing conclusions, future steps, research plan, abstract, poster or paper
   as never acceptable. Forms 1, 1A, 1B and the Research Plan are meant to
   predate experimentation, which began in July 2026.
9. **Publication: Nature Machine Intelligence or Nature Communications is under
   about 3% as the study stands** and about 10% even after a threefold
   expansion. Communications Engineering is the realistic Nature-portfolio
   target. The credible fast route is an arXiv preprint and the NeurIPS 2027
   Evaluations and Datasets track. Main-journal Nature stays out of reach, as
   the September panels already concluded.

What survives is real: the audited harness, the recovered ancestry table, a
working AB-GATr adapter, untouched reserved parents, and a documented record of
self-correction. The recommendation in section 6 is to point that instrument at
the open disagreement in item 3 instead of at claims other groups now own.

---

## 2. Since the 4 November audit

| Item from the 4 November plan | State on 6 November |
|---|---|
| Commit and push code, records, reviews, report sources | Done. Three commits on 4 November, `origin/master` current, tree clean. VERIFIED |
| External copy of `runs/`, `benchmarks/`, cohort data | No evidence either way |
| Rebuild pinned Python 3.11 environments, tests green | Not done. `.venv` is still Python 3.14 without torch; no `.venv-benchmark` or `.venv-abgatr` |
| Trust-signal study on saved predictions | Not started |
| Fair logistics, mentor status note | No record in the repo |
| GPU pod, finish replication, OpenFOAM gate | Not started; no file changed since 4 November 09:30 |
| `DECISION_20261114.md` | Not written; due in eight days |

---

## 3. Corrections to the 4 November audit

That audit was written by the same assistant. These statements in it are wrong
or overstated and should not be relied on.

| 4 November statement | Correction | Status |
|---|---|---|
| Fold 3 failure "cause is unrecorded", memory "leading suspect", and "48 GB retires the OOM class" | The traceback is in `runs/parent_recovery_20261012/remote_snapshot/remote_metadata/logs/preflight_fold3_baseline.log`. `AmbiguousAnchorSelection` at farthest-point-sampling step 214: two candidate anchors tied within the relative tolerance and the selector refuses to tie-break (`src/abgatr_anchors.py:97`). Fold 2 was a real out-of-memory error; fold 3 was not | VERIFIED |
| Headline table of results | It mixes validation-selected checkpoints (5 to 8 October rows) with final checkpoints (fold rows). Final-checkpoint values for the October rows are 86.9 / 83.1 / 62.0 / 56.3 / 58.1 / 57.8 ± 4.0 / 58.2 ± 2.0 | REPORTED |
| "Synthetic anatomy families make ML aneurysm surrogates look ~6× better than they are" | Not like-for-like. The 12.96% and the 55 to 70% come from different cohorts, models and training sizes. See 4.1 for why the published comparison points the other way | VERIFIED as unsupported |
| Diversity question "the most presentable open scientific question in flight" | Published by AneumoBench with 280 sources, three seeds and a shared budget. The project's own version cannot pass its gate (4.2, item 2) | VERIFIED / REPORTED |
| Trust-gate criterion "ρ ≥ 0.3 at parent level" on 18 parents | The two-sided 5% critical value at n = 18 is 0.47. An observed 0.3 has a 95% interval of about −0.20 to 0.68. With five candidate signals there is roughly a 46% chance that at least one clears 0.3 with no real signal | INFERRED from standard tables |
| Branch B flagship headline | Scooped in its benchmark and diversity parts (4.1) | VERIFIED |

---

## 4. Holes

### 4.1 The field moved while the project was idle

The newest literature review in the repo is dated 28 September. Both key papers
were revised after that date.

**AneumoBench, arXiv:2505.14717v2, 30 September 2026.** VERIFIED from the arXiv
record and full text.

- 401 retained source geometries (from a 427-surface inventory) linked to 9,693
  edited descendants; steady fields at eight inlet conditions; 9,715 transient
  sequences with velocity, pressure and wall shear stress.
- "Family-disjoint" split: sorted source identifiers shuffled with
  `random.Random(42)`, giving 280 / 42 / 79 training, validation and test
  sources. Descendants inherit the source's partition.
- Nine architectures on the 79 held-out sources. Best steady velocity relative
  L2 per model: GraphSAGE 0.652, Transolver 0.698, Galerkin Transformer 0.815,
  PointNet 0.890. The paper notes a zero-velocity prediction scores about 1.
- A controlled allocation study: at 280 descendants, 280 sources × 1 beats
  35 sources × 8 for GraphSAGE, with three seeds and a shared update budget.
- Its redundancy audit finds 47 groups of exactly identical coordinate arrays.
  It does not test whether two different sources are the same vessel, and it
  states that the archive has no record-level mapping back to the 668-record
  AneuX collection.
- What it does not do: it never measures a random split against a grouped split
  on one model, has no trust or uncertainty component, and includes no
  equivariant model.

**AB-GATr, arXiv:2605.18816v2, 28 September 2026.** VERIFIED from full text.

- Aneumo at mass flow 0.0010 kg/s, the same single condition as this project.
- Split 8,495 / 1,072 / 1,093, described only as "stratified according to the
  underlying base anatomies". No manifests in the repository.
- Velocity relative L2 on the test set: LaB-GATr 10.4%, AB-GATr 10.9%, AB-UPT
  25.5% (13.0% with rotation augmentation), Transolver++ 48.1% (20.0% with
  rotation augmentation).
- AB-GATr on Aneumo: learning rate 1e-4, 50 epochs, 51 hours on one H100,
  6.5 GB memory.
- It reports the same failure mode this project sees: errors grow away from the
  inlet and speed is underestimated.

**Weidner et al., arXiv:2605.08832v3, 14 August 2026.** VERIFIED from full text.
Shared author with AB-GATr (Julian Suk). "To prevent data leakage, we split the
data sequentially (test 1 – 1,093 ...; validation 1,094 – 2,158; training
2,159 – 10,660), as clusters of adjacent samples have similar geometry."

**What the parent table says about that block.** VERIFIED with
`evidence/split_blocks.py`. Case IDs are contiguous within every parent. Cases 1
to 1,093 cover 43 parents (IDs 1 to 52). None of them appears in the training
block. Parent 52 straddles the test and validation blocks with 20 of the 1,093
test cases. The three split sizes in AB-GATr sum to exactly 10,660.

**Consequences.**

1. If AB-GATr used the sequential block, its 10.9% is an honest unseen-anatomy
   number from about 342 training parents. The project's working assumption
   since September, that this number has "unverified ancestry exclusivity", then
   resolves against the leakage story. One email to the authors settles it.
2. The project's 55 to 70% is then mostly a small-data result. The same model
   family goes from roughly 57% at 18 parents to roughly 11% at 342 parents.
   That curve has never been measured by anyone.
3. AneumoBench's 65 to 100% with 280 training sources and AB-GATr's 11% with
   about 342 cannot both describe the difficulty of the task. Candidate
   explanations are architecture (no equivariant model in AneumoBench), training
   recipe (its baselines sit near the zero predictor), task differences (eight
   inlet conditions versus one), and residual leakage in either split. This is
   an open, checkable question.
4. Leakage in the dataset authors' first benchmark is documented and citable.
   Their released DeepONet lists put 8 variants of each of 20 parents in
   training and 2 in validation, so 40 of 40 validation cases have siblings in
   training (`evidence/official_split_overlap.py`, VERIFIED). Their transient
   baseline code holds out the middle variant of each parent and its own comment
   calls that an "interpolation test". So "the original official benchmark
   leaked" is true. "The current best published number leaks" is probably false.

Other points from the literature check, REPORTED with links in the reviewer's
report: a vendor write-up (PhysicsX, March 2026) already quantified the same
sibling leakage in DrivAerNet++; trust gating with conformal calibration exists
for automotive surrogates (NeuroForge, Jia et al., 2026) but not for vascular
flow; conditioning a network on a coarse 3D solve of the same unseen vascular
anatomy has no direct precedent, and the nearest work is Suk et al.
(arXiv:2410.11920), whose group has every ingredient to do it next.

### 4.2 Inside the evidence

**1. Twin parents break the split. HIGH. VERIFIED.**
`evidence/parent_dup_check.py`, wall coordinates only, all 30 cohort parents:

| Comparison (centred wall Chamfer, units of mean wall radius) | Value |
|---|---|
| Siblings of one parent, median | 0.067 |
| Parents 185 and 186, closest variant pair | 0.025 |
| Parents 185 and 186 in raw scanner coordinates, no centring | 0.020 |
| Next closest parent pair (453 and 502) | 0.127 |
| All cross-parent pairs, 1st percentile | 0.173 |
| Each reserved test parent to its nearest other parent | 0.153 to 0.236 |

Parents 185 and 186 are as close as siblings and line up without any centring,
which means the same patient scan. The retrieval baseline confirms it: parent
186 retrieves parent 185 with a best-fit rotation of 0 to 1 degree, where every
other match needs 22 to 178 degrees. Effects on reported numbers, from the
per-parent values:

| Result | Reported | Without the twin parent |
|---|---|---|
| Transolver, sampled context (5 October) | 86.4% | 95.3% |
| Transolver, full context | 81.3% | 88.8% |
| AB-GATr (5 October) | 61.3% | 62.6% |
| Fold 0 final (parent 186 validated, 185 trained) | 60.9% | 64.7% |
| Fold 1 final (parent 185 validated, 186 trained) | 54.8% | 57.1% |

So Transolver sits near the zero-predictor level on clean parents, and the fold
spread narrows. The reserved test parents show no twin, with the limit that this
check does not search over rotations. One twin pair in a random draw of 30 from
427 parents is unlikely unless twins are common: with ten such pairs in the
dataset the chance is about 5%, with one hundred about 38%. INFERRED: expect
many. The split guards (`src/benchmark.py`, `src/train_gen.py`) compare IDs only.

**2. The diversity result is not supported by its own numbers. HIGH. VERIFIED
from `runs/parent_final_20261006/analysis/summary.json`.**
Wide minus narrow at the final checkpoint is −1.6, −0.8 and −11.5 points over
three draws with one optimiser seed. In the −11.5 draw, twin parent 186 alone
moves −25.7 points. The pooled effect is 6.2% relative, below the 10% gate.
Both arms are badly underfit (final training error 43.6% and 39.6%). Each arm
fits its own coordinate and velocity normaliser, which changes inputs, loss
scale and pooling radius along with the parents. If the true effect equals the
5 October estimate, the pre-set gate passes about 5% of the time (REPORTED,
analytic). AneumoBench has published the properly controlled version.

**3. The train-versus-validation gap pairs different checkpoints. MEDIUM.
VERIFIED for seed 2345.** At the selected checkpoint (update 3,150) training is
30.5% and validation 59.4%. At the last checkpoint training is 21.4% and
validation 61.4%. The writeups quote 21% against 57 to 58%.

**4. Six parents cannot carry the comparisons being made. HIGH. REPORTED, with
the per-parent table recomputed from saved predictions.**

- Between-parent standard deviation is 11.9 points; variants within a parent
  differ by 9.1 points pooled. A six-parent mean has a 95% interval near ±12.
- Fold differences are mostly parent composition.
- The smallest detectable paired difference at six parents is about 1.44 times
  the standard deviation of per-parent differences: 23 points for AB-GATr
  against Transolver, 3 to 4 points for the pooling, normalisation and anchor
  comparisons.
- Two runs of the identical configuration with different seeds differ by 5.9
  points with all six parents moving the same way (paired p about 0.003). Any
  single-seed "at least 4 of 6 parents" gate, including the corrector pilot gate
  in the 4 November plan, can pass on seed noise.
- The Wilcoxon and sign tests cannot go below p = 0.031 at six parents, and only
  with all six agreeing.

**5. What the error is made of. VERIFIED on the 54 validation cases of folds 0
to 2 (development parents only).**

| Quantity, parent-macro over 18 parents | Value |
|---|---|
| Model error | 62.0% |
| Zero field | 100% |
| Constant vector at the training mean velocity | 100.0% |
| After the best single rescale of each prediction | 59.3% |
| Share of squared error from speed / from direction | 50% / 50% |
| Error with true speed and predicted direction | 53.7% |
| Error with true direction and predicted speed | 42.7% |
| Fastest 10% of points: share of squared error, predicted/true speed | 30%, 0.73 |
| Slowest 50% of points: share of true energy, share of squared error | 3%, 15% |

The "fast flow is under-predicted" summary in the earlier documents is half the
story. Direction error is the other half, and rescaling buys under 3 points. Any
remedy has to supply flow direction, not only magnitude. Near the wall the
picture is worse: error in the nearest-wall sextile is 78 to 114% on validation
and 75% on training (REPORTED), so the headline metric says little about the
region that sets wall shear stress.

**6. The model comparison is equal-update, not equal-tuning. MEDIUM. REPORTED.**
Learning-rate grids had two points and one seed, with winners on the grid edge.
AB-GATr then received three further validation-guided rounds and Transolver
none. Transolver ran without the Fourier encoding and rotation augmentation
that the published comparison shows matter (48.1% falls to 20.0% with rotation
augmentation in the AB-GATr paper). Retrieval at 124% is misregistration by
design (translation only, no rotation), so it is a strawman; the zero predictor
at 100% is the real floor.

**7. Train and evaluation use different anchors, and paired seeds do not pair.
MEDIUM. REPORTED.** Training uses random anchors on 4,096 points; evaluation
uses farthest-point anchors on 30,000. The same-weight audit that would isolate
this was written and never run. No deterministic flags are set, identical-seed
reruns diverge, and the rerun noise has never been measured, yet differences of
0.4 to 2 points have been interpreted.

**8. The validation parents are spent.** The six fold-0 validation parents
selected learning rates, pooling, anchor policy and normalisation across at
least five rounds. Their numbers are development numbers. This was already
acknowledged; it now matters more because four of the six reserved test parents
(128, 150, 279, 477) fall inside the published training block and two (100,
102) inside the published validation block, which constrains any design that
reuses the published split.

**9. Wall shear stress is not blocked any more. VERIFIED.** The Hugging Face
release has 100 `batch_*` archives covering cases 1 to 1,000 (40 parents). Each
case holds 30 time steps with `internal.vtu` and a `wall.vtp` that stores a
three-component `wallShearStress` array beside `p` and `U`
(`evidence/peek_member.py`). Reconstructing wall shear stress from the stored
velocity with `src/wss.py` and comparing it with the solver's own values is the
independent check the development log asked for. It needs about 15 MB per case
and time step and no GPU.

**10. The final-test guard is narrower than it reads. LOW. REPORTED.** It is
enforced per run directory. A fresh run with `--evaluate-test` bypasses it, and
its source-hash check omits three files that affect evaluation. The queues
themselves do enforce zero test evaluations, and a scan of 1,168 result files
found no metric for any reserved parent.

**Checked and clean. REPORTED.** Every headline number reproduces from per-case
files. Normalisers, pooling radius and retrieval scale are fitted on training
data only. No interior flow leaks into inputs. Boundary identities come from
mesh patches. Checkpoint and learning-rate selection use validation only. The
metric is in physical units and is recomputed independently from saved
predictions.

### 4.3 The Sketch-then-Correct flagship

The September panel chose a coarse-solve-conditioned corrector on the premise
that unseen-anatomy error was 78 to 128% for everything. Several premises have
changed.

- **The target moved.** A pure surrogate already reaches about 11% with enough
  anatomies. A corrector trained on 18 parents would be beating a comparator
  that is weak only because it is starved of data. Its defensible claim shrinks
  to the low-data regime: what a coarse solve is worth, measured in patients.
- **The cost argument is thin on this dataset.** Aneumo case 1 is a 59,250-cell
  mesh. The "fine" solve is itself about a minute. A corrector that needs a
  coarse solve plus meshing saves little, and the stored fields are not known to
  be mesh-converged.
- **The first gate has still never run.** No OpenFOAM re-solve has been compared
  with a stored field. The cohort's volume meshes and surface files were never
  downloaded. The coarse mesher is untried. The earlier 100-second figure came
  from an idealised aorta on a structured mesh in another project.
- **The schedule assumed mid-November results with 150 parents.** None of the
  ten planned working days has happened.
- **A warning from prior work.** Du et al. 2022 found a plain network beat a
  coarse-CFD bi-fidelity model in distribution. The gain must be shown on
  unseen parents specifically.
- **Scoop exposure.** The Suk and Wolterink group has the dataset pipeline, the
  model and a cheap-solve-prior paper.

None of this kills the idea. It makes it a gated stretch arm instead of the
flagship. Section 6 gives the reasoning.

### 4.4 Operations

1. **No GPU.** Both rented servers are gone. Whether the July H100 pod can be
   restored is still unanswered.
2. **The anchor tie rule will stop any larger run.** It raised once in 72 cases
   under a fourth normaliser. At a thousand geometries it will raise routinely.
   It needs a deterministic geometric tie-break and a fresh invariance test
   before any queue restarts.
3. **Environment rot.** No working local environment with torch; tests cannot
   run locally.
4. **Backups unconfirmed.** `runs/` (1.5 GB) and the cohort data hold the only
   copies of checkpoints and predictions.
5. **The public repository still presents withdrawn results.**
   `IsaacLin247/aneurysm-wss-transolver` is public. Its `RESULTS.md`, report and
   commit messages advertise 13.8% "held-out" wall shear stress, the leaked
   figure. A judge or reviewer who searches the name will find it.
6. **Release hygiene.** Five tracked files contain rented-server addresses. The
   parent table and morphometric table were recovered from forks of a repository
   that now returns 404, and the data licence is CC BY-NC-ND 4.0. Split
   manifests, code and aggregate metrics are safe to release. Processed point
   clouds are not. Per-case predicted fields and weights are a grey area.
7. **No author has been contacted.** Two emails would settle the AB-GATr split,
   confirm the parent table, and ask for patient-level identifiers and written
   permission to publish manifests.

### 4.5 ISEF compliance and ownership

Rules quoted here are from the official 2026–2027 rulebook and the Society for
Science AI Use Table. REPORTED from direct reading by the rules reviewer, with
links in section 7.

1. **AI use, the binding constraint.**
   - "AI may be used as a project resource but must be cited and given proper
     acknowledgment ... A student may not use generative AI to write the
     research plan, abstract, poster or to create citations."
   - AI-written code is acceptable "only with explicit citation stating which
     portions of the code were AI generated and with a log of the prompts."
   - "Use AI to produce your conclusions, future steps, etc." and "Use AI to
     collect data" are listed as never acceptable.
   - The new Form 2A requires an attachment naming where AI was used and the
     prompt log, with a signed attestation.

   In this repository most of the code, the experiment orchestration, the
   development log, every review and both audits are AI-produced, and research
   direction was set by AI panels. That has to be disclosed as it is. The
   defensible position is that Isaac owns the question, the design decisions,
   the interpretation and every sentence of the submitted materials, and can
   show it. The interview is 25 of 100 points and scores "degree of
   independence" and "understanding of basic science relevant to project".
2. **Paperwork dates.** Forms 1, 1A, 1B and the Research Plan "must be completed
   ... BEFORE experimentation". Work began in July 2026. No pre-approval was
   required for this project type, so the remedy is truthful dating and early
   contact with the fair's review committee. Backdating would be a fraud issue.
3. **Mentor forms.** Each remote university mentor completes the new Form 2C.
   Mentors may not be named in the abstract or on the display.
4. **No student-authored record is visible.** The repository holds no dated
   notebook in Isaac's words. Judges read the notebook.
5. **The fair is unidentified.** Deadlines differ by fair; Houston's paperwork
   is due 20 January 2027. An affiliated fair may impose a stricter AI policy.
6. **The project freezes at the affiliated fair.** After it, only more data
   with the same methodology is allowed. The method must be final before
   February.
7. **Display limits.** No reference to mentors, institutions, pending
   publications, web addresses or QR codes on the poster.
8. **Human-derived data.** The public de-identified dataset falls under exempt
   study type 2. No ethics board form is needed; the Research Plan must state
   the data source.
9. **Category.** Computational Biology (computational biomodelling), Biomedical
   Engineering (biomechanics), or Robotics and Intelligent Machines (machine
   learning, only if the contribution is the learning method itself).
10. **Regeneron STS 2027 closed on 5 November.** Junior Science and Humanities
    Symposium regional deadlines run from 13 November (Texas) to 27 January.

### 4.6 Publication

REPORTED by the venue reviewer; the odds are that reviewer's judgement.

| Venue | As the study stands | After expansion |
|---|---|---|
| Nature Machine Intelligence, Nature Communications | under 3% | about 10% |
| Communications Engineering | 10 to 15% | 30 to 40% |
| Scientific Reports | about 50% | higher |

- The smallest precedent of this genre in Nature Machine Intelligence (Graber
  et al. 2025) attacked its field's central benchmark, retrained two published
  models, and shipped a fix. McGreivy and Hakim (2024) covered 82 papers and
  re-ran 10. Nature Communications precedents used four datasets.
- Aneumo is not yet a widely used benchmark, which weakens any critique of it.
- Expansion that matters, in order: the full 427-parent evaluation; published
  models retrained under controlled splits; at least two more datasets
  (AneuG-Flow, DrivAerNet++); a count of papers that split at geometry level;
  wall shear stress; the authors' written confirmation of the parent table.
- Fast route: arXiv preprint submitted or endorsed by a mentor, an ICLR 2027
  workshop (suggested deadline 1 February 2027), NeurIPS 2027 Evaluations and
  Datasets track (about May 2027), with TMLR as the rolling fallback.
- Practicalities: OpenReview requires signed parental consent for authors aged
  13 to 17 and takes weeks; a mentor should be corresponding author; Nature
  Portfolio does not treat preprints as prior publication; no ISEF rule against
  a preprint was found.

---

## 5. What still stands

- An evaluation harness with hash-bound manifests, overlap guards, validation-
  only selection and replayable evaluation. Every headline number reproduces.
- The recovered table mapping 10,660 cases to 427 parents, with provenance.
- A working AB-GATr adapter on Aneumo at the same flow condition as the paper.
- Byte-range acquisition that pulls one geometry for about 6 MB. All 427 parents
  at three variants each is about 7.5 GB and four hours
  (`evidence/parents_stats.py`, using the transfer rate in the 4 October log).
- Six reserved test parents that have never been evaluated and show no twin.
- Complete validation predictions with true fields for 54 cases.
- A genuine personal discovery: the project's own 12.96% was a leak, and the
  student caught it. That remains the strongest opening for any presentation.
- Two real evaluation defects found and fixed (order-dependent pooling and
  anchors), each with a replay test.

---

## 6. What the holes imply

These are recommendations for Isaac and the mentors to accept, change or
reject. Under the ISEF rules the decision and its written justification have to
be Isaac's.

**Recommended flagship question.** How many independent patient anatomies does
a blood-flow surrogate need before it generalises to a new patient, and why do
two September 2026 papers disagree by a factor of six?

Why this one:

- It is unanswered. No paper has measured unseen-anatomy error against the
  number of training anatomies for the best architecture, and nobody has
  reconciled 11% with 65 to 100%.
- The project is already built for it: same model, same flow condition, an
  audited anatomy-exclusive harness, and cheap access to all 427 parents.
- Every outcome is a result. If the error falls toward 11% at about 340 parents,
  the project independently confirms the best published number on a verified
  split and shows the benchmark paper's baselines are weak. If it stalls, the
  published number needs an explanation and the project has the tools to find
  it.
- It keeps the personal leakage story as the motivation and tells the truth
  about it: the first official benchmark leaked, the project's own split leaked,
  twin parents still leak, and the best published model probably does not.
- It needs no solver gate and no mesher, so the critical path is compute, not
  new infrastructure.

**Components, in order of value per effort.**

1. **Twin audit of all 427 parents.** One wall file per parent, about 115 MB,
   CPU only. Output: a table of parents that are the same vessel, and a
   corrected grouping. It also shows how many twins straddle AneumoBench's
   seed-42 split and the sequential blocks. This is new, cheap and
   understandable from first principles.
2. **Learning curve.** AB-GATr and one non-equivariant comparator trained on
   18, 54, 150 and about 300 parents, all evaluated on one fixed held-out set,
   with at least two seeds and one shared normaliser. Roughly 100 to 150 GPU
   hours on a 24 to 48 GB card.
3. **Three controls on the same held-out set.** Siblings of held-out parents
   added to training at matched size (the inflation measurement nobody has
   published for this field). Twins left in versus removed. More parents versus
   more variants with a shared normaliser and three seeds.
4. **Trust gate at adequate power.** The same signals planned on 4 November,
   computed on at least 40 held-out parents, with split-conformal calibration.
5. **Wall shear stress validation.** Reconstruction against solver values on
   about ten transient cases, then a decision on a secondary endpoint.
6. **Stretch arm, gated: a physics sketch in the low-data regime.** Only if the
   OpenFOAM reproduction gate passes by 1 December. The claim would be the
   number of patients a coarse solve is worth.

**Recommended test design.** Use cases 1 to 1,093 as the sealed final test so
results are directly comparable with the published 10.9% and with Weidner et
al. Exclude parents 1, 2, 34 and 49, which this project has already used in
development, leaving 39 test parents. Keep the six originally reserved parents
out of all training and validation and report them as a second sealed set.
Solver wall shear stress exists for almost exactly this block.

**Honest expectations.** For ISEF this is a strong, well-controlled science
project with a clear personal narrative. A category award at an affiliated fair
is a realistic target. A grand award at ISEF remains a long shot, as the
September panels judged. For publication the realistic first outcome is a
preprint and a benchmark-track or workshop paper, with Communications
Engineering possible if the study is run at full scale with a second dataset.

**What to drop.** The 24 queued diversity runs in their current form (own
normaliser per arm, one seed, twin parent present, and now published by
others). The 4 November choice between "corrector" and "benchmark plus
diversity plus trust" as framed. Any wording that says published surrogates are
inflated sixfold.

---

## 7. Evidence log

All commands were run on 6 November 2026 from the repository root. Scripts are
in [`evidence/`](evidence/).

| Finding | Check |
|---|---|
| Official DeepONet lists leak 40 of 40 | `python evidence/official_split_overlap.py` (fetches two CSV files from `cloud2009/Aneumo@acd8b2b`, checks SHA-256) |
| Sequential block shares no parent with training | `python evidence/split_blocks.py benchmarks/ancestry_recovery_20261004/parents_all_10660.csv` |
| Twin parents 185 and 186; reserved parents clean | `.venv/bin/python -I evidence/parent_dup_check.py data/ancestry30_20261004/raw benchmarks/ancestry_recovery_20261004/parents_selected_90.csv out.json` (wall coordinates only) |
| Native wall shear stress in transient archives | `python evidence/peek_member.py <hf>/batch_1-10.zip 7.zip 7/0.20/0.20_wall.vtp` with `<hf>` = `https://huggingface.co/datasets/SAIS-Life-Science/Aneumo/resolve/f801adee816c18d3e18b23e6fcb147fe4c264209` |
| Fold 3 cause | `tail runs/parent_recovery_20261012/remote_snapshot/remote_metadata/logs/preflight_fold3_baseline.log` |
| Diversity per-draw deltas | `runs/parent_final_20261006/analysis/summary.json`, keys `selected_delta`, `last_delta` |
| Selected versus last checkpoint | `runs/parent_followup_20261008/completion_snapshot/global_seed2345_geometry_fps/result.json` |
| AneumoBench v2, AB-GATr v2, Weidner v3 | arXiv API record and `arxiv.org/html/` full text for 2505.14717v2, 2605.18816v2, 2605.08832v3 |
| Hugging Face revision unchanged since 19 March 2026 | `https://huggingface.co/api/datasets/SAIS-Life-Science/Aneumo` |
| Public repository contents | `gh api repos/IsaacLin247/aneurysm-wss-transolver/commits` |

Sources for the rules and venue statements:

- ISEF 2027 rulebook: https://sspcdn.blob.core.windows.net/files/Documents/SEP/ISEF/2027/Rules/Book.pdf
- AI Use Table: https://sspcdn.blob.core.windows.net/files/Documents/SEP/ISEF/2026/Rules/Generative-AI-Use-Table.pdf
- Judging criteria: https://www.societyforscience.org/isef/grand-award/criteria/
- NeurIPS Evaluations and Datasets call: https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets
- Graber et al., Nature Machine Intelligence 2025: https://www.nature.com/articles/s42256-025-01124-5
- McGreivy and Hakim, Nature Machine Intelligence 2024: https://www.nature.com/articles/s42256-024-00897-5
- Creative Commons BY-NC-ND 4.0 legal code: https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.en

Not verified in this session: AneumoBench's full appendix tables; whether
AB-GATr's test set is the sequential block; any fair-specific deadline; Aneumo's
citation count; the code-review findings marked REPORTED, which were read from
source by a reviewer without a GPU run.
