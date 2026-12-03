**Advisory execution roadmap — 6 November 2026**

This document supplies reviewer suggestions and decision points, not a student-authored ISEF research plan. The student must independently choose the hypothesis, methods, analysis, and future work, record those choices, and write the competition documents. The roadmap does not pre-register anything merely by existing. Any adopted protocol should be dated and frozen before its new results are seen, with sponsor/SRC requirements addressed. See [the audit](AUDIT.md) and [official sources](SOURCES.md).

**Recommended focus:** determine whether a fixed CFD training-data budget is better allocated across more independent base anatomies or more synthetic variants of fewer anatomies. Deliver a complete comparison, reproducible per-parent evidence, and a clear account of when the result applies. Keep the existing model as an instrument for answering the question.

**Evidence clarification added 9 November:** A three-draw, single-seed diversity pilot already completed before the pooling/anchor corrections: final errors were 70.01% for 18 parents × one variant and 74.66% for six parents × three variants. The proposed work confirms and extends that preliminary signal using the corrected pipeline and more development folds. It is not the first execution of any parent-diversity comparison; see the dated correction in the audit.

User constraints: reliable GPU access and 10+ hours/week; Alachua County participation. The district page appears to intend **February 6, 2027**, but prints an inconsistent year. School selection and paperwork may occur much earlier. The calendar below therefore targets a complete core result in early December and an independent final evaluation by mid-December; it must be moved earlier if the school deadline requires it. [District page](https://www.alachuaschools.net/page/science-fair).

**1. Immediate priorities — November 6–10**

| Task | Concrete output | Completion condition |
|---|---|---|
| Confirm school/regional route and dates with the school coordinator | Dated logistics note: school selection, registration, SRC/forms, regional judging, ISEF advancement route | Actual dates replace assumptions; do not wait for regional judging day to address paperwork |
| Establish student ownership and research-year status | Research notebook; AI/mentor contribution log; sponsor review of applicable forms | Prior work and this year's proposed new question are distinguished honestly |
| Verify source and artifact backup | Inventory of code commit, manifests, checkpoints, logs and a second storage location | Restore/read and hash-check sample artifacts from the second copy |
| Restore a supported environment | Pinned Python 3.11 environment per runbook; package/runtime record | Relevant full tests pass or remaining failures are explained; supported preprocessing probe passes |
| Diagnose and amend the anchor selector | Technical failure report and versioned geometry-only evaluation policy | Every development case passes under every planned subset normalizer; physical-anchor consistency checks pass |
| Freeze the adopted comparison and analysis | Student-owned protocol/amendment with endpoints, seeds, draws, exclusions and failure rules | Written before new comparison results; historical records remain unchanged |

No paid compute purchase is assumed. Use the available GPU, record its memory/model, and test the largest eligible cloud. Higher memory can address the earlier OOM, but cannot resolve the known anchor ambiguity.

**2. Repair the blocker without changing the question**

Reproduce the failed FPS selection on the offending development geometry and normalizer. Record the input hash, coordinate precision, top candidate distances, and whether an ambiguity is an exact symmetry/duplicate or a numerical near-tie. Do not choose a tolerance by which setting yields the best model scores, delete the offending case, substitute a parent, or silently choose the first row.

A practical repair is to cache physical anchors using stable source vertex identities. The preparation script already saves native interior IDs as `idx_interior` (`prepare_active_volume_dataset.py:285–297`), but the current loader discards them (`dataset.py:73–77`). Wall data retain original source-row order; assign persistent wall IDs once and bind them to the source hash. Select anchors once on canonical, unnormalized coordinates with float64 distances, preserve FPS spatial coverage, and resolve ties using an explicitly declared stable-ID rule. Cache the ordered IDs in a hash-bound manifest and map them into current rows after permutations or rigid transformations. Geometry selection must never use target fields.

This establishes repeatability for the same source mesh and preserved node identities. It does not establish invariance to remeshing, vertex renumbering without correspondence, or an intrinsically unique geometry-only selector. Current FPS already calculates in float64 after receiving float32-normalized coordinates; merely changing its internal dtype cannot restore lost precision or resolve exact symmetry. A seeded uniform sample of canonical IDs is a simpler fallback, but changes spatial coverage more substantially and needs its own declared policy.

Required checks: repeated evaluation, row permutation with physical IDs carried along, coordinate transform with coordinates/vectors/anchors transformed together, all planned subset normalizers, and a largest-cloud forward/backward smoke. Suggested fixed-weight replay tolerance is relative prediction difference ≤1e-5 for an unchanged physical input, with the actual numeric precision recorded. Rotation rounding and remeshing are separate robustness tests, not interchangeable with row permutation.

Freeze the amendment before viewing new training comparisons. If only deterministic evaluation changes and training/RNG consumption are verified unchanged, reevaluate **all** surviving fold-0/1/2 **last** checkpoints under the new common evaluator before combining them with fold 3; keep old and new scores separate. Changed validation evaluation can change which checkpoint would have been selected, so a replay cannot recover an alternative historical best checkpoint. If inputs, training anchors, optimization, or random-number consumption change, restart the affected training comparisons instead of splicing incompatible results.

Timebox this repair to roughly three focused work sessions. If no defensible general policy passes, stop the queue and reduce the project to a documented evaluation-stability investigation; do not force an accuracy study through inconsistent inputs. That is a fallback with narrower scientific scope, not a claim that the main question has been answered.

**3. Complete the existing development study — approximately November 10–20**

Preserve the already declared experiment in `benchmarks/parent_replication_20261010/protocol.json`, except for a transparent technical amendment required by the blocker.

| Arm | Training composition per fold/draw | Training geometries | Updates | Role |
|---|---|---:|---:|---|
| Full-data reference | 18 parents × three variants | 54 | 6,750 | Context about available-data performance; not a compute-matched diversity arm |
| Wide allocation | 18 parents × one variant | 18 | 2,250 | Main comparator |
| Narrow allocation | Six parents × three variants | 18 | 2,250 | Main comparator |

All arms retain the frozen learning recipe. The main contrast has four development folds and three balanced draws per fold, with seed 1234, 125 passes per training geometry, 4,096 supervised queries per update, and the existing learning rate/schedule. Across draws, each fold's 54 training geometries appears once in each allocation arm. Preserve all sibling and flow ancestry guards.

Complete the missing fold-3 reference and all 24 comparison runs. Import prior results only after artifact/source compatibility is verified. Back up each completed run, its actual checkpoint bytes, resolved configuration, diagnostics, and hashes. An interrupted technical run may be resumed/rerun under the declared recovery rule; it must not be replaced by a different subset because of its score.

Primary endpoint: final-checkpoint parent-macro velocity relative-L2. Validation-selected checkpoint is secondary. Keep each subset's existing training-fitted normalization for this primary study and explicitly call it a **complete-pipeline allocation comparison**. The subsets change not only anatomy coverage but fitted scales and physical pooling radius.

Record GPU-hours, wall-clock time, peak memory, node counts, preprocessing and evaluation costs. Equal update counts and sampled-query counts do not imply equal wall-clock compute when full context meshes differ. Describe this as matched geometry count and optimization budget, and report the remaining cost differences. It does not measure the potentially different costs of obtaining source anatomies or generating their native CFD simulations.

**4. Analyze the declared effect — approximately November 20–24**

For a geometry, calculate the existing point-weighted vector-field error:

`e = sqrt(sum_i ||predicted_velocity_i - reference_velocity_i||² / sum_i ||reference_velocity_i||²)`.

Average geometry errors over the three held-out variants to form a parent error. For each allocation, average its three training draws within that held-out parent, then average parents equally. Report both the percentage-point difference `100 × (E_narrow - E_wide)` and relative reduction `100 × (E_narrow - E_wide) / E_narrow`. Keep this ratio-of-means definition distinct from the mean of parent-wise percentage reductions.

Produce these concrete outputs:

1. A tidy table with parent, fold, variant, training draw, seed, checkpoint, training score, held-out score, run hash, and validity/failure status.
2. All 24 paired parent effects, all four fold means, and all 12 draw-pair contrasts; missing runs remain visible.
3. Learning curves and train/held-out gaps, to distinguish allocation findings from incomplete fitting.
4. A conditional parent-bootstrap interval with its limited interpretation, plus leave-one-parent and leave-one-fold sensitivity. Do not treat overlapping folds/draws as independent replicates or manufacture precision from mesh nodes.
5. Readout of the predeclared progression rule: ≥10% relative reduction, ≥16/24 favorable parents, and ≥3/4 favorable folds. This is a practical gate, not a p-value or competition threshold.

If the effect is promising, confirm it. If mixed/null, still complete the declared seed confirmation and report uncertainty. Do not change the primary endpoint, search for a favorable subgroup, or jump to a different architecture simply because the result is disappointing. A null with poor training fit supports only a statement about this model and budget; it does not demonstrate that independent anatomy is unimportant.

**5. Fresh-seed confirmation and one limited control — approximately November 24–December 7**

A manageable confirmation is to designate **fold 0 in advance**, retain all three paired draws, and repeat both allocation arms with two additional seeds, for example 2345 and 3456. That is **12 new runs** and gives three optimization seeds including the original 1234. Fold 0 is selected for procedural simplicity before comparison outcomes, not because its effect is strongest. This checks optimization sensitivity on one training/validation partition; the original four-fold study supplies the broader development-parent coverage.

Report each seed separately and average only under the frozen rule. Average **errors** across draws/seeds to assess allocation policies. Do not silently average predicted fields into an ensemble, which changes the evaluated method. If ensemble prediction is of independent interest, declare it as a separate endpoint.

If time permits, prioritize one control over several additions:

| Possible control | What it resolves | Bounded version |
|---|---|---|
| Common physical scaling and pooling radius | Whether the result depends strongly on subset-fitted preprocessing | Both arms, all three fold-0 draws, one seed; define scales from physical units or permitted geometry/inlet information, without hidden CFD target fields from omitted parents |
| Second established model | Whether the allocation effect is specific to AB-GATr | Both arms, all three fold-0 draws, one seed, with an equally frozen model recipe |
| Mesh-weight/sampling sensitivity | Whether dense mesh regions dominate the reported effect | Evaluate fixed predictions using predeclared native-volume weights or an explicitly defined sampling rule; preserve point-weighted primary results |

Default priority is the scaling control because it addresses a known confound. Its outcome need not match the complete-pipeline primary result. If it disagrees, narrow the interpretation. An extra model is optional, and its small replication cannot establish architecture-independent behavior.

If learning curves show severe undertraining, a single matched-budget extension of both arms can be declared as a sensitivity analysis. Preserve the original budget's result; extending only the worse arm or only favorable draws would be unfair.

**6. Final confirmation on six reserved parents — freeze by December 7, execute by December 14**

The six reserved parents are 100, 102, 128, 150, 279, and 477. They must not become a tuning or calibration set. Freeze an experiment-level final manifest before opening their target fields.

A concrete, economical final comparison uses the **fold-0 allocation models** from all three draws and all three seeds: two arms × three draws × three seeds = **18 fixed checkpoints**. All use the original 18-parent training pool; none trains on a reserved parent. Retaining this pool preserves the studied intervention and avoids an untested refit policy. The six fold-0 development parents remain development data rather than being silently added to training. Evaluate both allocation arms regardless of which appears better during development.

The final protocol must specify checkpoint hashes, all dependencies, normalization, exact evaluator, case ordering, point/parent aggregation, arithmetic averaging across model errors, any secondary metrics, and technical failure handling. Add genuine `last.pt` support because the current evaluator enforces `best.pt`. Test that it rejects the wrong checkpoint, changed anchor/pooling implementation, altered manifest, and repeated/unlisted test execution using synthetic fixtures.

Use a batch driver and experiment-wide ledger so several predeclared arms can be evaluated as **one frozen comparison**. One-shot means no adaptive method selection after test feedback; it does not mean testing only one model. Save every parent/variant/model result and all technical failures. The primary paired comparison requires complete declared model × case coverage: never improve an arm by averaging fewer models or dropping difficult parents after failures. Report completion rates and mark the full primary result incomplete if necessary; any shared-complete-case sensitivity must be separately labeled. Do not replace a failed parent. A substantive bug fix after labels have been examined must be disclosed as a post-test correction rather than portrayed as untouched confirmation.

Show all six paired parent effects and an explicitly small-sample summary. The development progression rule does not mechanically translate into a final-test pass threshold. A favorable average with reversal across several parents should be discussed as heterogeneous evidence. A contradiction between development and final results narrows the conclusion; it does not trigger further test-guided tuning.

**7. Keep the scientific interpretation modest and useful**

Possible evidence-supported outcomes include an allocation advantage in this tested regime, a heterogeneous effect linked to particular anatomy groups, or failure to resolve an advantage at the available budget. Each requires the actual data. The student should formulate conclusions after inspecting the complete evidence, not copy a predicted conclusion from this roadmap.

The contribution is the controlled result plus a reusable ancestry-aware protocol, not the statement that leakage is bad. A well-executed negative or mixed result can still inform data acquisition, but it needs uncertainty, fit diagnostics, controls, and honest scope. High surrogate error does not invalidate a comparative data study; it does prevent selling the surrogate as clinically useful.

Do not depend on a new OpenFOAM corrector, WSS recovery, formal conformal guarantees, external clinical validation, or a new architecture for this fair cycle. Those are possible later projects with separate evidence requirements. Optional exploratory error indicators must use only information available at inference, distinguish hypothesis generation from validation, and avoid selecting the best of many indicators as a confirmed result.

**8. Competition preparation — start now, reserve December–January**

The official ISEF science rubric emphasizes the research question (10), methodology (15), execution/analysis (20), creativity/impact (20), and presentation (35, including 25 for interview). It does not require a new architecture or journal publication. A student who explains a tightly controlled original question and its limitations is better prepared than one who cannot defend a complicated pipeline. [Judging criteria](https://www.societyforscience.org/isef/grand-award/criteria/).

Administrative work belongs at the start: confirm applicable Forms 1/1A/1B, new Form 2A, institutional/virtual mentoring Form 2C where applicable, and continuation Form 7 if this is prior-year work. Do not backdate approvals. Public preexisting-data research can qualify for the human-participant exemption; confirm the applicable classification with the sponsor/SRC. An exemption does not remove general project paperwork. Florida requires a complete replicable plan and documentation of student/adult roles. Follow the exact timing of each form rather than assuming every signature has the same timing requirement.

Include intended later phases in the approved methodology before the affiliated fair. New methods/amendments after an affiliated fair are restricted; subsequent data collection may follow the existing approved methods. Confirm the applicable rule before adding a new experiment between regional and state/international judging.

Student-created presentation materials should make the following evidence easy to explain: parent/variant ancestry diagram; balanced allocation design; per-parent effects with seed sensitivity; representative flow-field failure; final six-parent confirmation; limitations and contribution statement. Use common color scales and selection rules for illustrative anatomies. Do not choose only the prettiest successful case. The poster must stand alone; Florida's state rules provide no electricity.

Suggested oral checks: explain why 18 variants from six parents are not 18 independent anatomies; what relative-L2 measures; why the full-data reference has a different compute budget; why new seeds are not new patients; how the source/evaluation bugs affected the evidence; why this is velocity rather than WSS or rupture-risk prediction; and exactly what work the student, mentors, and AI performed.

Current official AI guidance permits idea development, coding assistance with attribution/logs, and statistical-tool suggestions. It prohibits AI initially drafting the research plan/abstract/paper/poster, AI-generated conclusions/future steps, and a starter bibliography. Treat these documents as reviewer advice, read the source materials independently, record your own decisions and interpretations, and independently write the submitted material. The advisory label alone does not establish compliance: show the assistance and prompt log to the sponsor/coordinator when resolving local interpretation. The source register here documents the audit's evidence; it is not the student's submission bibliography.

**9. Calendar, effort, and stop rules**

| Target window | Deliverable | If delayed |
|---|---|---|
| Nov 6–10 | Logistics, environment, backups, selector amendment and student decisions | Prioritize correctness; do not start a long queue with a known failing preflight |
| Nov 10–20 | Completed primary development comparison and diagnostics | Cut optional additions; preserve all failed-run evidence |
| Nov 20–24 | Frozen analysis readout and confirmation protocol | Record mixed/null result without changing the question |
| Nov 24–Dec 7 | Fresh-seed confirmation; at most one control | Drop extra model/trust/corrector ideas first |
| Dec 7–14 | Locked final protocol and six-parent comparison | Never rush past source/checkpoint safeguards to meet a cosmetic date |
| Dec 15–Jan 10 | Student-authored analysis/report, figures, forms and mentor review | Earlier school deadlines override this schedule |
| Jan 11–fair | Poster, independent explanation practice, reproducibility archive | No new flagship or adaptive final-test tuning |

Approximate training arithmetic at the October hardware rate: remaining original queue 13.8 GPU-hours; 12 seed-confirmation runs about 6.1 hours; one six-run control about 3.1 hours. Allow **30–50 GPU-hours total** for the scoped program with preflights, replay, evaluation, and repairs, and more if a substantive training change forces restarts. These are planning estimates, not a GPU reservation or quoted rental cost. Pilot timing on the actual machine should replace them.

At 10+ student hours/week, reserve roughly 3–4 hours for reading/design/notebook, 3–4 for execution/analysis, and 2–3 for writing/explanation/logistics. Machine time is not student research effort. Start writing factual methods notes now; student conclusions wait for results.

Completion means: every declared primary run accounted for; paired analysis reproducible; fresh-seed evidence recorded; both policies evaluated under the frozen final protocol; limitations explicit; artifacts backed up; student authorship and applicable paperwork complete. No favorable effect, p-value, low error, or competition placement is guaranteed.
