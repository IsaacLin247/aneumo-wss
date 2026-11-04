# Does Codex's Turing-foam reset fit a Nature paper and an ISEF grand prize?

Date: 2026-09-18. Audience: Isaac Lin and mentors. Basis: seven lens evaluations of direction (4) (Nature editor, ISEF judge, pattern-formation expert, feasibility PM, prior-art adversary, strategy analyst, consistency auditor), each major claim checked by two verifiers against the repository and the cited sources; two new proposals; three judges scoring seven candidates; the round-one report on direction (3). Labels: **[verified]** survived both verifiers or checked by me this session; **[not verified]** no vote pass was run; **[contested]** verifiers split, with my resolution; **[estimate]** a judgment expressed as a number.

**One fact discovered this session that changes the framing [verified]:** the reset is no longer uncommitted, and it is no longer the live plan. Commit f041dcc (Sept 18, 01:07) added the reset; commit 96f5857 (Sept 18, 07:45, "Record CS and ML requirement and pause biophysics gate") records that the student told Codex "I want my project to be CS related and use machine learning," pauses the Min-foam gate before implementation, and writes `new_project/RESEARCH_BRIEF.md` requiring an ML-central contribution. `main` is in sync with `origin/main`. So the seven-lens finding that the handoff was uncommitted is stale, and the question below is partly retrospective: it evaluates a direction the student has already set aside. The evaluation still matters, because the brief says the Min question "has not been experimentally falsified" and could be resumed, and because the same reasoning decides what replaces it.

## 1. Bottom line

**Nature: does not fit.** All seven lenses agree, and Codex's own text agrees ("Main Nature would require a breadth and evidential strength not established by this plan"). The single most important reason is that the open question is real but belongs to an active program: the Frey group posed it in Nature Physics 22:94 (2026), has published the scalar-reduction route for a one-conserved-species model (Toffenetti et al., May 2026), a conserved-species onset classification (Weyer-Leung-Frey, Aug 2026), two March 2026 preprints on composition-driven size selection that Codex missed, an announced phase-diagram study, and an in-preparation comprehensive Min reaction-network paper with the Dekker lab **[verified]**. A fully successful student result is a Physical Review E / Physical Review Research / SIADS paper; Nature Physics is the field's ceiling and needs a transferable principle plus priority; main Nature is not reachable by February 2027 under any reframing.

**ISEF grand prize: does not fit; conditional at best.** Five lenses say no, two say conditional. The most important reason is that it is a mid-September switch into a field where neither the student nor either mentor has background, starting from zero code (`new_project/src` contains only `.gitkeep` **[verified]**), with a three-week gate whose most likely outcome by Codex's own stop conditions is "existing scalar physics suffices," and which forbids automatically reverting to the aneurysm work. The right shape for a Physics category entry exists; the probability of any positive result by January is low.

The aneurysm reassessment (direction 3) remains as round one left it: not Nature, not grand prize, a category-level Inverse Problems/ABME-type project whose grid-based reshaping now deserves feasibility about 6/10 rather than 4/10 because the student's OpenFOAM capability is confirmed. What the panel actually recommends: stay in the student's own field and use the confirmed CFD capability. All three judges chose a new proposal, Sketch-then-Correct (a multifidelity corrector conditioned on a seconds-long coarse OpenFOAM solve of the unseen anatomy), with the round-one trust-gate project as the detection arm and day-10 fallback. That recommendation is also the only one of the seven that satisfies the student's new CS/ML requirement without relabeling.

## 2. What Codex's reset actually proposes

Codex retired the aneurysm direction as flagship, searched six other fields, rejected all but one, and proposed a three-week CPU-first gate on this question: in the seven-state Min-protein model of Weyer, Roth and Frey, why do thin MinE-rich branches survive between MinD domains despite an effective interfacial tension that should collapse them into droplets? The authors themselves write "Assuming branch stability" and call deriving the stabilizing "surfactant" an "exciting future challenge" **[verified, published version only; the wording is absent from arXiv 2409.20070v1]**. Codex's hypothesis: branch stability depends on the coupled redistribution of both conserved protein totals (MinD and MinE) plus finite reaction-state relaxation, so a two-potential interface law would predict branch width and loss of stability where a scalar (one-conserved-quantity) reduction cannot. Week 1: transcribe the model, build a stiff conservative solver, reproduce a published 2D foam with junction-angle statistics. Week 2: continuation of a stationary branch at fixed totals, constrained eigenvalue spectra, matched scalar baselines. Week 3: derive the reduced law, test it on one reserved parameter path, decide. Stop if the reference cannot be reproduced, if known front interaction or mass allocation explains the effect, or if only a fitted curve remains. Codex does not claim a Nature or award result and estimates no probabilities.

## 3. Nature fit

**Headline if everything works:** a derived interface law, with coefficients computed from the Min kinetics, that predicts MinE-branch width, relaxation rate and breakup boundary in the published model, transfers to one second reaction network, and shows a one-conserved-species reduction gets the boundary wrong.

**Why that misses the bar [verified unless noted]:**

- Nature's criteria are "outstanding scientific importance" and "interest to an interdisciplinary readership." No paper in the mass-conserving reaction-diffusion lineage (Halatek and Frey 2018; Brauns et al. 2020, 2021; Weyer et al. 2023, 2026) has appeared in main-journal Nature; the ceiling is Nature Physics. One correction to an evaluator: Halatek and Frey 2018 was pure theory, so theory-only work has reached Nature Physics once; the three later Nature Physics papers each carried experimental data, which this plan lacks.
- The originating group is working the adjacent problems from every side. Toffenetti et al. (arXiv 2605.15903) write "AMB- admits localized states in 1D, which we expect to underlie the foam morphologies... their systematic characterisation calls for continuation and bifurcation methods." The Nature Physics Methods say "A parameter study and comparison of the experimental and simulated phase diagrams will be published elsewhere." The Frey-Weyer Annual Review (arXiv 2512.12558) lists a Weyer-Meindlhumer-Yan-...-Dekker-Frey Min reaction-network paper as in preparation. None of these yet answers the two-conserved-species branch question, so the gap is real, but the group holds the model, MIT-licensed COMSOL/Mathematica continuation code, and privileged Schwille/Dekker experimental data.
- The same anchor paper reports Turing foams in the non-mass-conserving FIS model, so a "two conserved totals" law cannot be the general mechanism of foam branches; the reset lists the FIS file only as "Different, nonconserved chemical model" and draws no consequence. Its hypothesis is scoped to Min, so this narrows rather than refutes, but it caps the transfer claim.
- In the published parameters (D_e = 0.001 um^2/s, k_e = 0.001 s^-1) membrane MinE inside a branch is a slow, near-immobile deposit, and Codex's own notes concede persistent membrane binding is already known to be required and "one pool might be slaved." The most probable gate outcome is Codex's own stop condition (explanation 1 or 3).
- The prior-art table omits four literatures that already contain the three candidate mechanisms in generic form: finite-timescale layer and band instabilities (Nishiura-Mimura 1989; Ohta-Mimura-Kobayashi 1989; Hagberg-Meron 1994), mesa-width existence, tail-interaction stability and stripe breakup (Kolokolnikov-Erneux-Wei 2006; Kolokolnikov-Sun-Ward-Wei 2006; Mori-Jilkine-Edelstein-Keshet 2011 on mass-allocated fronts), and the Frey group's own Rasshofer preprints (arXiv 2603.17608, 2603.17690). Two further literatures (nonreciprocal conserved fields, Brauns-Marchetti 2024; "active foam" in Active Model B+, Fausti et al. 2021) were flagged **[not verified]**. The reset does say its scalar width law is "not a novelty claim," so these are missing baselines rather than an unrecognized preemption, but a PRE referee will require them.

**Realistic venue.** Physical Review E or Physical Review Research (the Weyer-Brauns-Frey PRE 2023 template); SIADS or Nonlinearity if the derivation is the content; Biophysical Journal if framed biologically. PRL/PRX only for a surprising, general criterion tested on three or more networks. Nature Physics only with experimental confirmation and a cross-system classification.

**Reframings that raise the ceiling:**

| Reframing | Requires | By Feb 2027? |
|---|---|---|
| General criterion for when a finite branch survives, across MCRD, non-conserved (FIS) and active-matter foams | A pattern-formation theorist; 3+ networks; months | No |
| Same, plus prospective experimental confirmation in reconstituted Min | Schwille/Loose/Dekker-type collaboration | No (multi-year) |
| "One Stripe, Two Budgets": two binary 1D tests (intrinsic vs mass-allocated width; one vs two conserved potentials) with 2D confirmation | 1D scipy BDF + Newton-Krylov + constrained ARPACK; a stationary 1D stripe must exist | Partially; PRE/Chaos/SIADS ceiling, Communications Physics only with a second network |

## 4. ISEF grand-prize fit

**Rubric estimate for a fully executed positive version (ISEF-judge lens) [not verified, judgment]:**

| Criterion | Max | Estimate | Reason |
|---|---|---|---|
| Research question | 10 | 9 | Quotable: "answered a question a Nature Physics paper left open" |
| Design | 15 | 12-13 | Pre-declared controls and stop rules are good |
| Execution | 20 | 13-16 | Model-only, no experiment, no external data |
| Creativity/Impact | 20 | 12-15 | Question owned and actively pursued by the Frey group |
| Poster | 10 | 8 | Turing foams are visually striking; live 2D demo possible |
| Interview | 25 | 13-19 | AI-authored hypothesis; no in-field coach |
| Total | 100 | 67-80 | Category-award band |

**Shape of verified top-award winners [awards table verified by the ISEF lens; the inference is judgment].** Kuribayashi 2026 (Yancopoulos, MCMC origami configuration space; also Physics first), Veselinov 2026 (Young Scientist, meromorphic equations; also Math first), Petkova 2025 (Horvitz, ship wakes with theory plus experiments), Wei 2024 (Young Scientist, SOCP). Theory and simulation projects do win, so the category is not disqualifying. Every verified winner had one positive, self-derived, quotable result; none was a gate outcome or a bounded negative. ISEF 2026 Computational Biology first (category level) went to a Year-3 PINN aneurysm rupture project, which calibrates the surrogate topic's ceiling.

**Ownership, interview and field-switch risk [verified].** The question, hypothesis, three competing explanations, controls, stop criteria and week plan first appear in Codex-authored files created Sept 18 (`PLAN.md` line 3: "proposed, not executed... Created 18 September 2026"; `review.md` line 165: "Proposed hypothesis, not a literature finding"). The ISEF Generative-AI Use Table says AI initially writing the research plan is "Never acceptable"; idea generation is allowed only with a prompt logbook, and no prompt log exists in the repo. Interview is 25 points and scores independence. Neither mentor has pattern-formation publications; they can supervise stiff reaction-diffusion numerics but not the asymptotic interface derivation that Codex itself names as the bottleneck. Switching fields carries no rules penalty (Form 7 is for continuations only; the Jan 2026-May 2027 window accommodates it) **[not verified]**.

**A grand-prize version would need:** the gate passed with explanation 2 or 3 (a mechanism the AMB-minus scalar theory and Goldstein-Muraki-Petrich front repulsion demonstrably miss, with matched-conservation controls); a derived, not fitted, law that predicts a reserved parameter path and transfers to a second network; one quantitative contact with the published Min images; a live demo of a branch surviving versus failing under a predicted perturbation; a student-rewritten research plan with prompt log and the ability to derive the constrained linearization at the board; an in-field reader recruited via the mentors; and no Frey-group paper closing the question before May 2027. Even then the realistic ceiling is a Physics category first.

## 5. Feasibility by February 2027

**Critical path (feasibility-PM lens; part-time student) [not verified; estimates]:**

| Step | Estimate |
|---|---|
| (a) Transcribe model, validate 1D then 2D stiff solver, reproduce one 2D foam regime | 3-5 wk |
| (b) Stationary branch by Newton/continuation at fixed M_D, M_E; mass-allocation controls | 2-3 wk |
| (c) Constrained linear stability, transverse k-scan | 2-3 wk |
| (d) Reduced-law derivation via adjoint solvability; frozen prediction panel | 4-8 wk, may fail honestly |
| (e) Second reaction network | 2-4 wk |
| (f) Reproducible package, student-authored manuscript, fair materials | 3-4 wk |
| Serial total | 16-27 wk vs 19.5 calendar weeks |

**Schedule facts [verified].** The gate is written in working days ("Days 1-5 / 6-10 / 11-15"; "three working weeks") yet its calendar plan says it "ends in early October," which assumes full-time work. No hours budget appears anywhere. If the student gives 10-15 h/week in term (an evaluator assumption; the summer output shows he can work much faster), 120 h of gate work ends between mid-November and mid-December, leaving 6-10 weeks before regional deadlines. Regional dates for this student are not established; the only verified example is SEFH Houston (forms Jan 20, fair Feb 13, 2027). `morphogenesis.md` says a two-week gate while `review.md` and `PLAN.md` say three; `README.md` links a `VALIDATION.md` that does not exist **[not verified]**.

**Week-1 target [contested].** One verifier upheld that reproducing a converged 2D foam with junction statistics in Days 1-5 is under-budgeted by 3-5x (stiff seven-state model, rates spanning about seven decades, 0.3 um interface on a 100 um domain, no integrator in any of the student's repos). The other refuted the step-count argument: diffusion is constant-coefficient and DCT-diagonalizable on the no-flux square, so an IMEX split reaches t = 1e4 s in about 8 CPU-hours or under an hour on one H100, and the integrator is 100-200 lines. My resolution: compute is not the problem; the real week-1 risks are the visually transcribed parameter table (k_dE,l is 0.5e-5 in arXiv Table II versus 1e-5 in `morphogenesis.md` **[not verified]**), unpublished COMSOL tolerances, splitting-error and positivity validation, and the junction-angle check. Expect 8-10 working days, not 5, which still trips Codex's seven-day stop clock.

**Biggest risk.** Step (d) is an open-ended theory derivation with no theorist on the team, in direct proximity to the Frey group's announced follow-ups. Second: a stopped gate in November with no Codex-endorsed fallback (`review.md` line 288 forbids automatic reversion). The student's own Aneumo pipeline is the de facto fallback, which is why the severity is major rather than critical.

**Probabilities by Feb 1 [estimates, not verified]:** any defensible Turing-foam result 35-45%; a derived, prospectively validated branch law 5-10% (PM lens); gate passes with a robust unexplained effect 20-30% (strategy lens). Scoop by the originating group during the window: one lens's 70-85% was refuted as unsupported; the corrected judgment is a substantial, order 35-60% risk of being pre-empted on the continuation or phase-diagram parts and lower on the specific two-conserved-species claim, which is also the part most likely to be simply wrong.

**Re-scored aneurysm options given confirmed OpenFOAM [verified capability; scores are judgments].** `pinn-aaa/cfd/DATA_NOTES.md` documents eight converged simpleFoam v2412 solves on a 1,203,840-cell mesh at 91-112 s each with residuals below 1e-6 (rho 1060, mu 0.00399). Caveats reported by the PM lens: the mesh was gmsh, not snappyHexMesh as the task brief says, the geometry is an idealized AAA, and the pod's root disk is ephemeral so OpenFOAM must be reinstalled per restart **[not verified]**. Consequences: the grid-based "Compatible but different" study moves from 4/10 to about 6/10 (solver install and pipe check vanish; Fluent-mesh conversion, the wall-offset remesh loop, the voxel-averaging MRI operator and a possibly null witness search remain; defensible result 55-65%, positive headline 20-25% **[estimates]**); the Sept 17 reassessment as written moves from 2 to 3; "Know When to Trust the AI" stays about 8 and gains an optional solver-independent error arm (defensible 65-75%, positive 35-45% **[estimates]**). `PROJECT_STATE.md` line 50 and `AGENTS.md` line 16 still carry the "no working CFD solver, assume current files and GPUs only" premise **[verified]**; it was the user's instruction, not a Codex error, but it is now stale and should be edited.

## 6. Where Codex is right, and where it is wrong or incomplete

**Right [verified]:**
- The anchor paper exists as cited and explicitly leaves the branch-stabilization mechanism open; Codex quotes it correctly from the published version.
- Codex is honest: "not yet a replacement flagship"; "No venue or prize probability is estimated"; main Nature "not established by this plan." The stop conditions are well designed.
- Citation hygiene is good: every sampled citation, award entry and quote checked out; the NetFlowV2 smoke test reproduces bit-for-bit; the conservation algebra (s_D.f = s_E.f = 0, potentials eta_D, eta_E, transverse operator) is correct **[not verified as a formal finding, but two lenses checked it independently]**.
- The rejections of capillary networks, cardiac spirals, mechanical memory, hidden-state response, cyclic learning and growing domains rest on specific, credible collisions **[not verified]**.

**Wrong or incomplete [verified]:**
- Competition is named but never converted into a consequence: no scoop stop condition, no timeline contingency, no ownership assessment, and the Rasshofer-Frey March 2026 preprints and the in-preparation Frey-Dekker Min paper were missed.
- Mentor fit is never evaluated, although the plan removes PINNs and neural operators from the critical path and names "theoretical judgment" as the bottleneck.
- The classical finite-timescale layer literature and the mesa-width literature are absent from the competitor table.
- The FIS non-conserved foam in the anchor paper is listed but its consequence for a "two conserved totals" law is never drawn.
- The gate is scheduled in full-time days with no hours budget and no fair-deadline planning.
- The "wider search" never scored candidates in the mentors' own fields or the student's leakage discovery **[not verified]**.

**Contested (verifiers split):**
- "The aneurysm retirement rests on a false CFD premise." One verifier upheld (premise wrong in fact, user-imposed); the other refuted (the premise was instructed, was already in the reassessment, and the retirement rests on novelty proximity). Resolution: the retirement's stated grounds are prior-art proximity and no demonstrated effect, which stand; the CFD premise is stale and distorts only the comparative feasibility ranking, which is what section 5 corrects.
- The Days 1-5 budget, resolved above.

**Did not survive checking (refuted):**
- "Both Nature Physics MCRD papers required new experimental data": Halatek and Frey 2018 was pure theory. The softer conclusion (the field's ceiling is Nature Physics, not Nature) stands.
- "The Frey group has announced the exact next step; 70-85% scoop odds": the announced steps are a phase-diagram study and scalar-model continuation, not the two-conserved-species mechanism; no source supports a number.
- Wording corrections: the group does not "own" the code (MIT-licensed on GitHub); continuation software is publicly available; Bonny et al. 2013 is likely the wrong attribution for persistent-binding labyrinths (one verifier credits Fu et al., Nature Physics 2023).
- "Uncommitted handoff": true when the lenses ran; superseded by commits f041dcc and 96f5857.

**Not verified (no vote pass):** the specialist-advance judgment; the 1D minimal-version design; how the Frey group would receive a student preprint; the H100/mentor non-use finding; the awards-table accuracy claim; the no-rules-penalty claim; the nonreciprocal-field and active-foam prior-art findings; the AMB-minus "stationary foams already reproduced" wording issue; the two-week/three-week inconsistency; the missing `VALIDATION.md` and mislabeled `n_segments` field.

## 7. Integrated ranking

Three judges scored seven candidates on five axes (0-10), shown J1/J2/J3.

| Candidate | ISEF grand odds | Pub ceiling | Feasibility by Feb | Ownership | Mentor fit |
|---|---|---|---|---|---|
| Sketch-then-Correct (new: coarse-OpenFOAM-conditioned multifidelity corrector) | 4.5/4.5/4.5 | 4/4.5/4.5 | 6.5/7/7 | 7/7/7 | 9.5/10/10 |
| Know When to Trust the AI (round-one winner) | 4/4.5/4.5 | 4/4/4 | 8/8/8 | 7/7.5/7.5 | 9/9/9 |
| Anatomy Exchange Rate (round-one runner-up) | 3/3/3 | 3.5/3.5/3.5 | 7/7.5/7.5 | 7.5/8/8 | 7/7/7 |
| Compatible but different (grid CFD, re-scored) | 3.5/3.5/3 | 4.5/4.5/4.5 | 5.5/6/6 | 5.5/5.5/5 | 3.5/4/4 |
| One Stripe, Two Budgets (new: 1D Min stripe tests) | 2.5/2.5/2.5 | 5/4.5/5 | 5/5/5 | 5/5/5 | 2.5/3/3 |
| Codex reassessment (Sept 17) | 2/2/2 | 4.5/4.5/4.5 | 3/3/3 | 3/3.5/3 | 3/3/3 |
| Codex reset (Sept 18, Turing foam) | 1.5/1.5/1.5 | 5/5/4.5 | 2.5/3/3 | 3/3/3 | 1.5/2/2 |

**Winner, all three judges: Sketch-then-Correct**, with the trust gate as the pre-registered detection arm and day-10 fallback and the Exchange Rate factorial as a secondary arm sharing the same readers, splits and coarse solves. Reasons: it converts the student's own verified finding (12.96% within-family versus 78-128% cross-family WSS error) into a one-sentence positive, demoable result; it uses the confirmed OpenFOAM capability; Lu Lu is first author of the multifidelity DeepONet and the reliable-extrapolation recipe and Sifan Wang's loss-balancing work is the physics arm, so the mentors can vouch for method while the student owns every solve, dataset and evaluation; its pre-registered failure (coarse-alone or Richardson already wins) is itself a publishable calibration; and it produces the first mesh-converged WSS reference for Aneumo parents as a by-product.

**Disagreements and my resolution.** J1 rated the trust gate half a point lower on grand odds and Sketch-then-Correct half a point lower on feasibility; the judges are within rounding of each other, and all say the two should run as one program rather than as rivals. I agree, with two cautions the judges under-weighted. First, the new `RESEARCH_BRIEF.md` says "Applying an existing network to a physics question does not automatically satisfy this preference" and asks for "a new principle or capability" rather than "a familiar method applied to new data." Sketch-then-Correct meets that only if H3 (why a coarse solve carries out-of-distribution transfer where geometry-only inputs do not) and H2 (the high-fidelity data-efficiency law) are the headline, and the corrected WSS map is the demonstration. The student should decide whether a substantive finding about what input representations transfer counts as ML-central for him; if not, the trust-gate project (a calibrated trust criterion for operators under family shift) is the more method-shaped of the two. Second, two prior-art items were not read in full (the 2025 "deep learning-based rapid strategy for computing WSS in intracranial aneurysms" and Gladstone-Meidani 2024); the pre-registration must wait for them.

The Turing-foam reset ranks last on every axis except ceiling. Its best reshaping, One Stripe, Two Budgets, is the only defensible form of the idea and is worth at most a capped curiosity sprint after February, never the flagship. Given the student's stated CS/ML requirement, both Min directions are now also out of scope by his own criterion.

## 8. Recommendation

Do not resume the Turing-foam gate for ISEF 2027. Keep the reset as the prior-art and rejection record it now is. Correct `PROJECT_STATE.md` line 50 and `AGENTS.md` line 16 so the CFD capability is recorded as demonstrated (idealized AAA, gmsh mesh, simpleFoam v2412, about 100 s per 1.2M-cell solve), not unconfirmed.

**Next 10 working days (Sketch-then-Correct flagship, trust gate as detection arm and fallback):**
- Day 1: on the pod, reinstall/source OpenFOAM v2412, count CPU cores; convert Aneumo case 1 (Fluent 23.1 ASCII, 59,250 cells, named inlet/outlet/wall zones) with fluent3DMeshToFoam; set plug inlet U = 124.4 m, p = 0 outlet, no-slip wall, rho/mu matching Aneumo's 1050/0.00345 (the AAA runs used 1060/0.00399); solve to residuals below 1e-5.
- Day 2 (Gate 1): compare to stored Aneumo fields; velocity rel-L2 should be under about 5% and mass balance under 0.5%. If above 15%, debug boundary conditions before anything else. This number is the Fluent-vs-OpenFOAM floor for every later claim.
- Day 3: coarse meshes from the shipped STL at about 5k/15k/40k cells (prefer the gmsh route already used; snappyHexMesh is untried); solve all 8 flow conditions; tabulate coarse-alone and Richardson error and time per solve.
- Day 4: one boundary-layer-refined mesh (0.5-1M cells) on case 1; record WSS change versus the 59k mesh, the first mesh-convergence datum for Aneumo.
- Days 5-6: batch driver for coarse solves on the existing 208-geometry/54-parent set; add coarse (u, p, WSS) channels to the dataset reader; freeze parent-level splits.
- Days 7-8: residual multifidelity corrector in the existing trainer; first cross-family table: corrector vs pure surrogate vs coarse-alone vs Richardson, one seed. In parallel, compute the trust-gate signals (physics residual, nearest-parent distance, ensemble variance) on the same held-out cases.
- Day 9: the student writes the one-page pre-registration in his own words (H1-H3, endpoints, thresholds, baselines, HF-ladder decision, contribution ledger, prompt log) and sends it to both mentors, asking each to name the result they would call a negative. Read the two unread prior-art papers first.
- Day 10: decision memo.

**Decision rule at day 10.** Proceed with Sketch-then-Correct if Gate 1 passed, the day-8 corrector beats coarse-alone by at least 20% and the pure surrogate by at least 2x on sac-weighted WSS on held-out parents, and coarse throughput allows 150+ parents by mid-November. If the corrector fails but a trust signal yields a usable gate (Spearman rho at or above 0.3 or a clean flag-rate curve), the trust-gate project becomes the flagship, reusing the coarse solves as its retrieval-floor arm. Run the Exchange Rate factorial as the secondary arm regardless. Reconsider the grid-CFD study only after February or if a CFD-literate advisor joins. Confirm the regional-fair deadline this week and treat it, not February 1, as the science deadline. In every case: state every error as solver-relative until refined labels exist, keep the dated ledger separating student code from mentor method and AI planning, and be able to explain residual multifidelity learning and the family-split protocol without architecture names.

## 9. Sources worth reading

- Anchor paper: Weyer, Roth, Frey, Nature Physics 22:94 (2026) https://www.nature.com/articles/s41567-025-03101-6 ; arXiv v1 (lacks the open-question wording) https://arxiv.org/html/2409.20070v1 ; code (COMSOL/Mathematica, MIT) https://github.com/henrikweyer/Turing-foams
- Frey-group follow-ups: Toffenetti et al. https://arxiv.org/html/2605.15903v1 ; Weyer-Leung-Frey https://arxiv.org/abs/2608.13821 ; Frey-Weyer Annual Review https://arxiv.org/html/2512.12558 ; Rasshofer-Frey https://arxiv.org/abs/2603.17608 and https://arxiv.org/abs/2603.17690 ; Halatek-Frey 2018 https://www.nature.com/articles/s41567-017-0040-5
- Classical prior art the reset omits: Kolokolnikov-Sun-Ward-Wei https://www.mathstat.dal.ca/~tkolokol/papers/gmstrip.pdf ; Kolokolnikov-Erneux-Wei https://www.sciencedirect.com/science/article/abs/pii/S0167278905005038 ; Mori-Jilkine-Edelstein-Keshet https://epubs.siam.org/doi/10.1137/10079118X ; Nishiura-Mimura https://dx.doi.org/10.1137/0149029 ; Ohta-Mimura-Kobayashi https://www.sciencedirect.com/science/article/abs/pii/0167278989902303 ; Hagberg-Meron https://doi.org/10.1103/PhysRevLett.72.2494 ; Brauns-Marchetti https://journals.aps.org/prx/abstract/10.1103/PhysRevX.14.021014 ; Fausti et al. https://link.aps.org/doi/10.1103/PhysRevLett.127.068001
- Nature and ISEF bars: https://www.nature.com/nature/for-authors/editorial-criteria-and-processes ; https://www.societyforscience.org/isef/grand-award/criteria/ ; https://www.societyforscience.org/isef/international-rules/rules-for-all-projects/ ; https://sspcdn.blob.core.windows.net/files/Documents/SEP/ISEF/2026/Rules/Generative-AI-Use-Table.pdf ; https://www.societyforscience.org/press-release/regeneron-isef-2026-full-awards/ ; example regional deadline https://sefhouston.org/general-information/
- For the recommended direction: Lu et al. multifidelity DeepONet https://arxiv.org/abs/2204.06684 ; Howard et al. https://arxiv.org/abs/2204.09157 ; reliable extrapolation https://github.com/lu-group/deeponet-extrapolation ; Gladstone-Meidani https://arxiv.org/abs/2412.15372 ; Rygiel et al. https://arxiv.org/abs/2507.22817 ; npj Digital Medicine 2026 GNN https://www.nature.com/articles/s41746-026-02404-z ; Garnier et al. https://arxiv.org/abs/2512.09013 ; Aneumo https://arxiv.org/abs/2505.14717 ; Brunatova WSS convergence https://arxiv.org/pdf/2501.02987 ; 4D-flow phantom https://zenodo.org/records/14981709 and https://zenodo.org/records/17183575
- Local files: /home/isaaclin/Downloads/aneurysm-measurement-limits/research_shift_lit_review/independent_reset_2026-09-18/review.md ; .../evidence/morphogenesis.md ; /home/isaaclin/Downloads/aneurysm-measurement-limits/new_project/RESEARCH_BRIEF.md ; /home/isaaclin/Downloads/aneurysm-measurement-limits/PROJECT_STATE.md ; /home/isaaclin/Downloads/const_3D_shape/pinn-aaa/cfd/DATA_NOTES.md ; /home/isaaclin/Downloads/aneumo-wss/RESULTS.md ; round-one report /tmp/claude-1000/-home-isaaclin-Downloads-aneumo-wss/b1889ebb-5e5e-4a4a-83ea-d9690a37b1e5/scratchpad/report.md