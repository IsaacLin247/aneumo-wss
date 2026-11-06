# Plan, 6 November 2026 to the February fair and after

Companion to [AUDIT.md](AUDIT.md). It replaces the
[4 November plan](../2026-11-04_project_audit/PLAN.md), whose decision gate
rested on two premises the audit found to be wrong: that fold 3 failed from
memory, and that the benchmark and diversity results were still unpublished.

**Read this first, Isaac.** The ISEF 2027 AI Use Table lists "Use AI to produce
your conclusions, future steps" as never acceptable. This file is AI-produced
advice. Treat it the way you would treat a mentor's suggestions: check the
evidence, disagree where you disagree, and then write your own decision and your
own Research Plan in your own words. Log this session in your AI prompt log.
Tasks below are tagged by who has to do them:

- **[You]** your own hands and words. Not delegable to an AI under the rules.
- **[AI code]** code may be AI-written if you specify what it must do, cite which
  parts were AI-generated, and keep the prompt log.
- **[Mentor]** needs Sifan Wang or Lu Lu.

All error figures are parent-macro relative L2 velocity error unless stated.

Dates to fill in once known: affiliated fair ________, paperwork deadline
________, fair date ________.

---

## The decision to make by Friday 14 November

Write `DECISION_20261114.md` yourself. Three options:

| Option | Flagship | What it needs | Main risk |
|---|---|---|---|
| **A (recommended)** | How many independent anatomies a surrogate needs, and why two September papers disagree sixfold. Twin audit, learning curve, three controls, trust gate | A GPU for 100 to 150 hours, about 8 GB of data, pipeline repairs in Phase 1 | The curve may be unexciting if it simply lands on the published 11% |
| B | Sketch-then-Correct as chosen by the September panel | OpenFOAM reproduction gate, volume meshes, a coarse mesher, then everything in A as the comparator anyway | Longest critical path; comparator is strong at scale; cost argument is thin on 59k-cell meshes |
| C | Finish the 4-fold replication and add the trust gate on the 30-parent cohort | Least work | Scooped by AneumoBench; statistically underpowered; twin leak inside it |

The audit's reasoning for A is in AUDIT.md section 6. B survives inside A as a
gated stretch arm. If you choose B or C, Phase 0 and Phase 1 below still apply.

---

## Phase 0: this weekend, 6 to 9 November. No GPU. Mostly not delegable

1. **[You] Identify your affiliated fair** at https://findafair.societyforscience.org/
   and get its handbook: paperwork deadline, registration route, whether it has
   its own AI policy, whether it requires a paper or Form 3. Fill in the dates at
   the top of this file.
2. **[You] Email the fair's Scientific Review Committee** (or
   SRC@societyforscience.org). Say that computational work began in July 2026
   before Forms 1, 1A, 1B and the Research Plan were completed, that no
   pre-approval category applies, and ask how they want it documented. Ask how
   they read the AI rules for agent-run experiments. Keep the reply.
3. **[You] Name an Adult Sponsor** and start Forms 1, 1A, 1B with true dates.
4. **[You] Start a dated notebook in your own words today.** First entries: what
   you believed on 4 November, what the audit changed, what you decided and why.
5. **[You] Preserve the AI record.** Export or archive every Codex and Claude
   Code transcript. Start a table of which files and functions were AI-written.
   This becomes the Form 2A attachment.
6. **[You] Message the mentors** with four facts and three asks. Facts:
   AneumoBench v2 exists; AB-GATr's test block appears parent-disjoint; parents
   185 and 186 are twins; fold 3 failed on an anchor tie, not memory. Asks: is
   the July H100 pod restorable; will they contact the two author groups or
   should you; a 30-minute call before 14 November.
7. **[You or Mentor] Contact the authors.** Questions, not a drafted email:
   - AB-GATr group: is the Aneumo split the sequential block (test cases 1 to
     1,093)? Can they share manifests? Which input features and how many epochs?
   - Aneumo group: is `Connection.csv` the authoritative parent table? Do they
     hold patient-level identifiers, or know which sources come from one
     patient? May split manifests and a twin table be published under their
     licence? Are solver wall shear stress values for steady cases available?
8. **[You] Decide what to do about the public repository.**
   `aneurysm-wss-transolver` still advertises 13.8% "held-out" wall shear
   stress. Either add a dated notice that the split leaked, or make it private.
9. **[You] Make an external copy** of `runs/` and `data/ancestry30_20261004/`
   and check two file hashes.
10. **[You] Arrange a GPU**: the mentors' pod, or one rented 48 GB card. Budget
    line below.
11. **Optional [You]:** Junior Science and Humanities Symposium regional
    deadlines run from 13 November (Texas) to 27 January. It needs a
    student-written paper.

---

## Phase 1: 10 to 16 November. CPU work and pipeline repairs

These are worth doing under any option.

1. **Twin audit of all 427 parents.**
   - **[You]** write the specification: one wall file per parent, the distance
     measures (raw-frame, centred, rotation-aligned), the threshold rule, fixed
     before looking at results.
   - **[AI code]** extend `evidence/parent_dup_check.py` and the existing
     byte-range fetcher to all parents. About 115 MB.
   - **[You]** read the result, inspect the top pairs visually, and write the
     finding. Output: `patient_groups.csv` that merges twins into one group.
   - Also count twins that straddle (a) AneumoBench's seed-42 split, rebuilt
     from its stated recipe, (b) the sequential blocks, (c) your 30 parents.
2. **Re-report existing results with parents 185 and 186 as one group.** No
   training. **[AI code]** from saved per-case files; **[You]** interpret.
   Quote last-checkpoint training against last-checkpoint validation.
3. **Repair the anchor selector.** **[AI code]** Replace "raise on a tie" with a
   deterministic rule based on rotation-invariant quantities (for example
   distance to centroid, then summed distance to already chosen anchors), record
   every tie, and keep the row-order and rotation replay tests green. Without
   this no larger run can finish.
4. **Add a geometric overlap guard** to the split checks, using
   `patient_groups.csv`, so ID-only disjointness is never trusted again.
5. **Measure rerun noise once.** Two runs of the identical configuration and
   seed. Until this number exists, do not interpret differences under about 5
   points on a single seed.
6. **Rebuild the pinned environments** (Python 3.11, torch 2.5.1) locally and on
   the GPU machine. Tests green.
7. **Wall shear stress label check.** **[AI code]** fetch about ten transient
   cases from different parents (one time step each, about 15 MB per case),
   reconstruct wall shear stress with `src/wss.py`, compare with the stored
   `wallShearStress`. Mind units: OpenFOAM stores the kinematic value. **[You]**
   decide from the result whether wall shear stress can be a secondary endpoint.
8. **Acquire the scaled cohort.** **[AI code]** three variants for every parent
   (about 7.5 GB, four hours), plus all variants of the test-block parents if
   you adopt the published test block. Freeze the acquisition plan and hashes
   before download, as on 4 October.
9. **[You] Write the learning-curve protocol** before any run. Template below.
   State your own predicted error at each size.
10. **[You] Write `DECISION_20261114.md`.**

Do not spend the trust-gate analysis on the 18 existing parents. At that size a
correlation of 0.3 cannot be told from chance. Build the signal code now and
run it in Phase 3 on the larger held-out set.

---

## Phase 2: 17 to 30 November. Learning curve and controls (option A)

**Protocol template for you to adapt and sign off.**

| Element | Recommendation |
|---|---|
| Groups | `patient_groups.csv` from Phase 1. Twins never straddle partitions |
| Sealed final test | Cases 1 to 1,093, minus parents 1, 2, 34, 49 (already used in development) and any twin of a training parent. About 39 parents. Evaluated once, in Phase 4 |
| Second sealed set | The six originally reserved parents (100, 102, 128, 150, 279, 477). Never trained or validated on |
| Validation | 20 parents drawn by a seeded rule from cases 1,094 to 2,165, three variants each |
| Training pool | Parents in cases 2,166 to 10,660 minus the reserved four. About 335 parents |
| Sizes | 18, 54, 150 and about 300 parents, nested subsets, three variants each |
| Models | AB-GATr with the corrected recipe. One non-equivariant comparator (Transolver with rotation augmentation) at 18, 54 and 150 if budget allows |
| Seeds | Three at 18 and 54. Two at 150 and 300 |
| Normaliser | One, fitted on the largest training set, shared by every arm |
| Budget rule | Equal passes per geometry, with training-error plateau checked at each size and reported |
| Primary endpoint | Last-checkpoint validation error against number of training parents, with parent-bootstrap intervals |
| Reporting | Parent-macro and case-mean, so the result can sit beside the published 10.9% |

**Controls, all on the same validation parents, three seeds each.**

1. **Sibling exposure.** At 54 parents, swap 40 training geometries for
   siblings of the validation parents, never the evaluated variants. The change
   in validation error is the leakage inflation at matched size.
2. **Twin exposure.** If the audit finds twins between pool and validation,
   train with and without them.
3. **Breadth against depth.** 150 parents × 1 variant against 50 parents × 3,
   same geometry count, same normaliser. This tests AneumoBench's GraphSAGE
   finding on an equivariant model.

**Compute.** At the measured 0.8 s per update on a 24 GB card: one AB-GATr seed
across the four sizes is about 44 hours (125 passes over 54, 162, 450 and 900
geometries). The grid above is roughly 100 to 150 GPU hours. Launch sizes 18, 54 and 150 first for an early read by 23 November.

**Read-out on 30 November. [You] write it before choosing what comes next.**

| Validation error at about 300 parents | Meaning | Next |
|---|---|---|
| 20% or lower | The published number holds on a verified split. Benchmark-paper baselines are weak | Finish controls, trust gate, sealed test |
| 20 to 40% | Partly reproduced. Recipe differences matter | One declared recipe-alignment run (features, optimiser, epochs from the paper), then proceed |
| Above 40% | Not reproduced in this harness | Ask the authors for configuration; replicate their setup at one size; report the gap as the finding |

---

## Phase 3: 1 to 13 December. Trust gate, confirmation, stretch arm

1. **Trust gate.** **[You]** write the analysis script yourself; it is short and
   it is the part judges will ask you to explain. Signals: distance from the
   test geometry to its nearest training parent, disagreement between seeds,
   statistics of the predicted field, and a mass-conservation residual. On the
   20 validation parents choose the signal and threshold. Calibrate with
   split-conformal prediction at the patient-group level. Report the curve of
   patients flagged against large errors caught.
2. **Confirmation seeds** for whichever comparison carries your main claim.
3. **Stretch arm, only if its gate passed by 1 December.** The gate is the one
   from September that has never run: re-solve two or three stored cases in
   OpenFOAM and match the stored velocity within about 5%. It needs the volume
   meshes, which have not been downloaded. If it passes, test a coarse-solve
   input at 18 and 54 parents and express the gain as the number of parents it
   is worth on your learning curve. If the gate has not passed by 1 December,
   drop the arm for the fair and say so.
4. **Same-weight anchor audit** on idle GPU time, using the surviving
   checkpoints.

---

## Phase 4: 14 December to 3 January. Freeze and sealed test

1. **[You] Write `FINAL_TEST_PROTOCOL.md`**: models, seeds, endpoints, the exact
   command, and what counts as success. Commit it before touching test data.
2. **Fix the test guard first**: one global lock instead of one per run
   directory, and include the three omitted source files in its hash.
3. **Run the sealed test once.** Both sealed sets. Report per-parent results
   with intervals.
4. **Tag and back up.**

After this point the method is frozen. ISEF allows only more data with the same
methodology after the affiliated fair.

---

## Phase 5: January. Materials, written by you

1. **[You]** Research Plan with the student and mentor split and the AI
   acknowledgment; abstract of 250 words or fewer with no mentor names; poster;
   paper if your fair wants one. AI may check grammar afterwards, and that use
   must be logged.
2. **[You]** check every reference by hand against the source.
3. **[You]** Form 2A with the AI attachment and prompt log. **[Mentor]** Form 2C
   from each mentor.
4. **[You]** figure credits on the poster. No web addresses, QR codes, mentor or
   institution names, or mention of a pending publication.
5. **Interview preparation.** Be able to explain, at a whiteboard and without
   notes: relative L2 and why a zero field scores 100%; what a parent and a twin
   are; why a geometry split leaked; what equivariance means and why it might
   save data; what the learning curve shows; how a conformal threshold is set;
   what you would do next. If you cannot explain a component, cut it or learn it.
6. **Category.** Choose with your sponsor: Computational Biology and
   Bioinformatics if the story is haemodynamic modelling; Robotics and
   Intelligent Machines only if the story is the learning method.

---

## Phase 6: after the fair. Publication

1. **[Mentor]** arXiv preprint submitted or endorsed by a mentor. Open an
   OpenReview profile early; minors need a signed parental consent form.
2. Targets in order: ICLR 2027 workshop (about 1 February), NeurIPS 2027
   Evaluations and Datasets track (about May), TMLR as fallback.
3. For a Nature-portfolio attempt (Communications Engineering is the realistic
   one), add after the fair, using the same methodology: all 427 parents, a
   second dataset with the same family structure (AneuG-Flow or DrivAerNet++),
   wall shear stress, and the authors' written confirmation of the parent table.
4. Release only split manifests, code and aggregate metrics. No processed
   Aneumo geometry.

---

## Gates at a glance

| Date | Gate | If it fails |
|---|---|---|
| 9 Nov | Fair identified, review committee emailed, GPU arranged | Nothing else is more urgent |
| 14 Nov | Your written decision; twin audit specified | Default to option A Phase 1 work, which every option needs |
| 16 Nov | Anchor selector repaired, tests green, cohort acquired | Do not launch; fix first |
| 23 Nov | Early read at 18, 54, 150 parents | Check convergence before buying the 300-parent run |
| 30 Nov | Learning-curve read-out | See the Phase 2 table |
| 1 Dec | OpenFOAM reproduction gate | Drop the stretch arm |
| 20 Dec | Method frozen, test protocol committed | Cut scope, not rigour |
| 3 Jan | Sealed test done | — |
| Fair deadline | Forms and materials | — |

## Budget

| Item | Estimate |
|---|---|
| GPU, learning curve and controls | 100 to 150 hours on a 24 to 48 GB card |
| GPU, trust gate, confirmation, stretch arm | 30 to 60 hours |
| Cost if rented at about $0.50 to $1 per hour | about $100 to $200 through December |
| Data | about 8 GB new download |
| Your time | 10 to 15 hours a week, more over the break; the experiments are compute-bound, the writing is not |

## Standing rules

- No claim that published surrogates are inflated by leakage until the split
  question is answered by the authors or by your own curve.
- No wall shear stress claim until the label check in Phase 1 has passed.
- Twins are grouped. ID-only disjointness is not accepted as proof.
- At least two seeds behind any stated difference; no gate on a single seed.
- Sealed parents stay sealed until the protocol is committed.
- Every AI-written file is recorded as such. Every conclusion is yours.

## What this plan deliberately leaves out

- The 24 queued diversity runs in their October form.
- New architectures, physics losses, extra flow conditions, external cohorts.
- A second dataset before the fair.
- Any attempt at a main-journal Nature submission.
