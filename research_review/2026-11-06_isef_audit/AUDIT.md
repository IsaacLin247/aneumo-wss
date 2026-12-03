**Project audit — 6 November 2026**

**Assessment:** This project has a credible route to a useful, original empirical contribution appropriate to an ISEF-affiliated fair. Its strongest route is a controlled study of how to allocate limited CFD training data across independent base anatomies and synthetic variants. An initial diversity pilot produced promising evidence, but the larger replication under the corrected pipeline is unfinished. A new neural architecture, clinical claim, or Nature-level result is unnecessary for the user's stated objective. Qualification cannot be predicted from a repository review.

**Correction added 9 November 2026:** The original audit overstated the absence of diversity evidence. The October 5–6 comparison completed three paired subset draws on one validation split and one optimization seed, before the pooling and anchor corrections. Mean final-checkpoint error was 70.0117% for 18 parents × one variant versus 74.6639% for six parents × three variants: a 4.6522-percentage-point / 6.23% relative reduction, with all three draw means favoring broader parent coverage. The source is `runs/parent_final_20261006/analysis/summary.json`, under `diversity`. It is the subsequent 24-run, four-fold corrected diversity replication that has not run. This preliminary result warrants confirmation; it does not establish a general scaling law.

This is AI-assisted reviewer feedback for the student's independent consideration, not a competition research plan, abstract, conclusions, or submission text. See the AI-use requirements in [SOURCES.md](SOURCES.md). The student should make and document their own research decisions, read the relevant sources, interpret the results, and independently author competition materials.

Scope: local checkout at `48c097e`, saved experiment artifacts, relevant implementation and synthetic unit checks, prior reviews, and current primary literature and official fair rules. No training or reserved-test target evaluation was performed. Remote GPU availability and off-device backups were not tested. The user confirmed reliable GPU access, 10+ hours/week, and participation through Alachua County. Current evidence takes precedence over older audit/memory statements.

**1. What exists and what remains hypothetical**

The current ancestry mapping covers 10,660 geometries from 427 released base-anatomy IDs. The active cohort has 30 parents and three variants per parent: 18 training, six validation, and six reserved-test parents in the original split. The replication uses four folds of the 24 development parents, holding each parent out once. The current task predicts steady velocity at mass flow 0.001 kg/s. Multiple flow conditions in the full dataset do not imply this experiment evaluates flow-condition transfer.

The implementation has real strengths: authoritative ancestry recovery, disjoint parent partitions, removal of unused exported vertices using native cell connectivity, training-only normalization, validation checkpoint selection, source/manifests/checkpoint hashes, preserved failures, and explicit acknowledgement of limits. The October work also identified sensitivity to capped-neighbor ordering and evaluation-anchor selection. Those are meaningful engineering and reproducibility findings; they are not automatically novel learning algorithms.

The following values were checked directly against saved `result.json` artifacts. All entries are **point-weighted velocity relative-L2, averaged equally across held-out parents**, in percent.

| Development fold | Final checkpoint held-out error | Final checkpoint training error | Validation-selected held-out error |
|---|---:|---:|---:|
| 0 | 60.8777 | 22.6601 | 60.6843 |
| 1 | 54.8226 | 20.6695 | 54.6404 |
| 2 | 70.2033 | 22.1496 | 65.9619 |

Sources: `runs/parent_replication_20261010/remote_snapshot/fold0_baseline/result.json`, the corresponding `fold1_baseline/result.json`, and `runs/parent_recovery_20261012/remote_snapshot/fold2_baseline/result.json`.

The mean final-checkpoint error over the **18 observed held-out parents** is 61.9678%. It is not a completed 24-parent cross-validation result. Fold 3 and all 24 diversity-comparison runs remain unfinished. Saved metadata records zero final-test evaluations for the completed workflows; this is evidence about those workflows, not an absolute guarantee that no person has ever inspected test information.

Saved fast-region diagnostics show predicted/reference speed ratios of approximately 0.668, 0.660, and 0.855, with direction errors of 33.36°, 28.38°, and 37.14° across folds 0–2. These regions are defined using reference speed, so the diagnostics cannot themselves serve as label-free reliability signals. They are also not anatomical jet or aneurysm-sac segmentations.

**2. Findings that change the next action**

| Priority | Finding and evidence | Consequence / repair |
|---|---|---|
| Immediate | Fold 3 stopped on `AmbiguousAnchorSelection`, not unexplained OOM. The preserved `preflight_fold3_baseline.log` reports FPS step 214, gap 3.9204e-10 versus tolerance 4.2835e-10. | More VRAM alone will not unblock it. Investigate the geometry-only selector, document an amendment, verify it on all development cases, and preserve the failed protocol. |
| Immediate | Local `.venv` is Python 3.14.8 / NumPy 2.2.6, without torch, pytest, or YAML. The preparation script explicitly rejects this Python/NumPy combination. | Rebuild the runbook's pinned environment before preprocessing or training. Do not describe the full suite as currently green. |
| High | The initial single-split diversity pilot is promising, but the corrected four-fold replication is incomplete. | Complete the replication before treating the pilot's advantage as robust. |
| High | `evaluate_benchmark.py` hardcodes `best.pt`; the diversity protocol's primary endpoint is the final checkpoint. | Add verified final-checkpoint support or a dedicated audited batch evaluator before final testing. Preserve checkpoint/source checks. |
| High | Final evaluation hashes omit `abgatr_anchors.py` and `abgatr_pooling.py`; its reuse guard is per run directory. | Bind all executed dependencies and add an experiment-wide ledger listing the permitted arms, draws, seeds, checkpoints, and test cohort. |
| High | The November 4 trust proposal combines models from different folds. Three of the other fold models trained on any given held-out parent. | Such disagreement mixes training and held-out predictions. Use same-split fresh seeds for an exploratory signal, or design a separate calibration study. |
| High | Six reused validation parents are neither clean calibration data nor enough for the proposed finite 90% standard split-conformal bound. | Remove calibrated-trust claims from the core project. A new calibration cohort and frozen procedure would be a separate project extension. |
| Medium | The historical “approximately sixfold leakage inflation” headline compares changed cohorts/configurations, with incomplete old raw artifacts. | Remove the numerical causal headline. It requires a controlled sibling-exposure experiment to estimate. |
| Medium | Each diversity subset fits its own scales, changing the physical pooling radius and loss scale. | Interpret the existing protocol as a comparison of complete data-allocation pipelines. Isolating anatomy count requires a separately declared scaling control. |
| Medium | All planned replication runs use one optimization seed; folds and draws overlap. | Add fresh-seed confirmation; do not count draws, mesh nodes, or variants as independent patients. |
| Medium | Training errors remain around 21–23%. | A null diversity result might reflect limited fit or optimization. It cannot prove additional anatomy is useless. |
| Medium | Errors are point-weighted, not native-cell-volume-weighted. | Preserve the primary metric and add a declared sampling/volume-weight sensitivity if feasible. |

Exact failure-log location: `runs/parent_recovery_20261012/remote_snapshot/failed_attempts/20261013T133547Z_17898bae/remote_metadata/logs/preflight_fold3_baseline.log`. Relevant source locations: `src/abgatr_anchors.py:94`, `scripts/prepare_active_volume_dataset.py:40`, `scripts/evaluate_benchmark.py:76`, `:96`, `:122`, and `:153`; `src/train_gen.py:183`; and `benchmarks/parent_replication_20261010/README.md:26` onward.

**3. Corrections to the November 4 audit**

The working tree was clean when this audit started. Commits `312cb64`, `d8ef668`, and `48c097e` preserve the benchmark implementation, reviews, and report sources. Local `master` and the locally recorded `origin/master` agree; a live remote comparison was not performed. The claim that nothing has been committed since September is obsolete. Run/checkpoint artifacts remain ignored by Git, so a verified off-device copy is still needed unless one already exists. Local sizes are approximately 1.5 GB for runs, 136 MB for benchmarks, and 7.2 MB for reports.

The fold-3 failure log survived. The prior instruction to buy a larger GPU and discover the missing failure cause would misdirect effort. An earlier fold-2 OOM was real, but it is a separate incident.

The old plan treated the negative-result benchmark as inherently insufficient and proposed a coarse-CFD corrector or calibrated trust gate as a necessary flagship. That is a judgment, not an ISEF requirement. A completed, well-controlled data-allocation study can advance practice even when it uses established models. The corrector adds solver reproduction, boundary-condition recovery, mesh transfer, feature integration, and additional controls. It is a poor default dependency for this fair cycle.

Measured baseline runs took roughly 1.50–1.58 GPU-hours each. The remaining 60,750 updates are about **13.8 training GPU-hours at the observed rate**, before preflights, diagnostics, evaluator changes, retries, or hardware differences. The old 25–30-hour estimate is a reasonable allowance, not a measured minimum. No current rental-price assumption is needed because the user reports GPU access.

**4. Research novelty: the defensible opening is specific**

The useful question is whether, for a fixed number of simulated training geometries and fixed optimization updates, covering more released base anatomies helps more than adding deformations of fewer anatomies. The practical beneficiary is someone assembling a CFD surrogate dataset with a limited simulation or data-handling budget.

The existing comparison is unusually suitable: **18 parents × one variant versus six parents × three variants**, with three balanced draws in each of four development folds. Across the three draws, every training geometry occurs once in each arm. It tests an allocation policy rather than simply comparing a small dataset with a larger one.

The novelty claim should remain bounded. Group-aware splitting is established; DataSAIL is a direct example of prior leakage-aware evaluation methodology. AB-GATr already studies equivariance for CFD. A recent hemodynamics preprint studies geometry support and data acquisition, and a September 2026 preprint reports an ancestral Aneumo split and external scalar-velocity validation. Therefore “first ancestry-clean aneurysm benchmark,” “first discovery that geometry diversity matters,” and “new equivariant architecture” are not supportable headlines. The targeted search did not establish that the exact balanced parent-versus-variant contrast has already been answered, but absence from this search is not proof of priority. See [SOURCES.md](SOURCES.md) for primary references and access limits.

| Candidate | Main comparator / prior-work challenge | Decision for this cycle |
|---|---|---|
| Matched parent-versus-variant allocation | Same model, same geometry count, updates, and evaluation parents; fresh seeds | Main research question; substantial implementation already exists |
| Controlled sibling-exposure measurement | Same evaluated geometries; replace unrelated training cases with siblings at matched budget | Useful optional follow-up if the student chooses it before seeing its results |
| Calibrated trust gate | Simple geometry-distance ranking; independent calibration; clean seed ensemble | Defer guarantees; small exploratory failure analysis is optional |
| Coarse-CFD learned correction | Coarse solve alone, interpolation, pure surrogate, full cost | Defer; solver compatibility and novelty remain unvalidated |
| New architecture / WSS recovery | Strong existing model and independently validated wall quantities | Defer; unnecessary for the stated question and schedule |

**5. Statistical and physical limits to retain**

Parent exclusivity refers to released base-anatomy IDs. It does not establish that every ID comes from a different patient. The current cohort is small, selected from one data source, and evaluated at one steady flow condition. It does not establish pulsatile, cross-solver, clinical, or rupture-risk performance. CFD labels are the numerical reference, not in-vivo truth. Reconstructed WSS remains outside the proposed core claim.

Average within parent before comparing parents. Show all fold and parent effects. The 12 draw pairs share training pools, the four folds overlap in training parents, and fresh optimization seeds do not create additional anatomies. A parent bootstrap can describe variability conditional on the fitted models, but it does not capture all training-set dependence or selection uncertainty. Do not attach an ordinary independent-fold t-test to those results.

The prespecified 10% relative reduction / 16 of 24 favorable parents / three of four favorable folds is an internal progression criterion, not a statistical significance test, clinical threshold, or ISEF cutoff. A mixed result is scientifically interpretable; a nonsignificant result is not evidence of equivalence.

The six reserved parents provide a small final confirmation. Display each parent's paired result. Do not turn their 18 variants into an effective sample size of 18. If applying standard split conformal at 90% with six calibration parents, the needed rank is ceil(7 × 0.9) = 7, exceeding the six finite scores. More fundamentally, the current six reserved parents are for testing, not calibration. [Conformal reference](https://arxiv.org/html/2107.07511v6).

**6. Verification performed and remaining evidence gaps**

The implementation audit ran 37 synthetic-data unit tests covering manifests, diversity preparation, and replication preparation; all passed. An attempted queue-test import failed because torch is absent. The full numerical/model suite was not validated. No demonstrated current path feeding interior target velocity into the surrogate inputs was found in the reviewed input construction. This is a scoped audit, not a proof of absence of every possible bug.

Still unverified: school selection and paperwork dates; local ISEF allocation; prior-year continuation status; latest off-device backup; GPU model/memory and throughput; full supported-environment tests; selector amendment; completed diversity outcomes; fresh-seed outcomes; final-test outcomes. The [advisory roadmap](PLAN.md) prioritizes these without making the project depend on speculative methods.
