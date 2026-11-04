# Search protocol, coverage and limits

Review date: 22 September 2026, America/Chicago (some tool timestamps fall on 23 September UTC).

## Objective

Compare research directions for a substantive physics-informed ML/operator contribution in biophysics, with four H100 GPUs, scientific-ML mentors, public data/simulation only, and a February 2027 research target. The user explicitly requested breadth beyond previous aneurysm and rare-event pivots. The review therefore continued across domain families after identifying plausible candidates.

## Search design

Four parallel domain reviews covered vascular/transport and general methods; stochastic/molecular systems; tissue/electrical/imaging inverse problems; and active matter/microbial/metabolic systems. A subsequent challenge to the provisional shortlist added immunity/measurement mechanics, energetics/evolution, and motors/translation/whole-cell resource allocation. Forty consolidated routes in `REVIEW.md` avoid counting overlapping cell-force and morphogenesis routes twice. The domain appendices contain additional distinctions within those routes.

Each domain used combinations of the biological system with `physics informed`, `PINN`, `neural operator`, `DeepONet`, `inverse`, `control`, `identifiability`, `memory`, `uncertainty`, and `public data`. Searches expanded to non-neural numerical inference and control when a candidate depended on those claims. We followed references/companion repositories and explicitly searched competing concepts after a proposal appeared promising.

The root additionally searched classical prediction-profile likelihood, predictive state representations, chemical-master-equation filtering, operator semigroups, residual error correction, Bayesian experimental design and model discrepancy. This was necessary because an apparent gap in biology-specific neural-operator papers can be an old result in statistics, numerical analysis or control.

## Sources and inclusion

- Scientific claims rely on original papers, official proceedings, author-hosted manuscripts, or original data/code deposits. Reviews/aggregators may aid discovery but are not used as independent verification of technical claims.
- Recent work through the date cutoff is included alongside foundational older methods. Preprints and journal pre-proofs remain labeled as such. A preprint may be relevant to novelty without having passed peer review.
- Search-engine relative dates are not treated as publication dates. Where a later journal issue appeared, earlier public availability had to be established before treating it as current prior art.
- Source registers distinguish full-text section inspection, abstract inspection, indexed excerpts, and repository/manifest access. “Full text inspected” does not mean every proof, experiment or code path was checked.
- Current official award/editorial pages were consulted only for criteria and timelines. They do not support prize probabilities or project-specific venue predictions.

## Data-access checks

The review went beyond “data available” statements for selected shortlist resources. It inspected the deepcellcontrol Zenodo archive listing, BioImage Archive S-BIAD1341 study/file manifests, PNAS spatial-resistance Zenodo file inventory, and several GitHub repositories. Further checks inspected immune-force, mechanically stimulated calcium and motor-force archive metadata. Small source spreadsheets for the antibiotic-sequence study were downloaded and decoded to audit accessible trajectory counts and protocol definitions; that is a metadata/table audit, not a reanalysis of its scientific conclusions. No large imaging/trajectory corpus was downloaded or decoded; no literature baseline was reproduced.

Negative access findings affect ranking: mechanical-memory raw data/code were described as available on request; one spatial-resistance deposit contained simulators but no raw image corpus; the hERG multicenter OSF record could not be fetched here. Those conditions are not silently replaced by assumed access.

## Evaluation questions applied to every candidate

1. What is the measured scientific target, and why does it matter?
2. Is the bottleneck missing information, missing physics, computation, or evaluation?
3. What exact existing method is the nearest competitor?
4. What would be the new learning/mathematical principle, beyond combining known modules?
5. Which classical solution might make ML unnecessary?
6. What public experiment, validated simulator or theorem can establish the claim?
7. What is the independent sampling unit, and what shift does the holdout test?
8. What result would stop or downgrade the project?

## Stopping and completeness

Breadth searching stopped after the route atlas covered molecular, intracellular, cellular, tissue, organ and microbial-community scales, and each shortlisted proposal faced additional prior-art and data-access attacks. This is a coverage-based stopping decision, **not** proof of database saturation or exhaustive literature retrieval. The review is not PRISMA-style, did not use a subscription bibliographic index, and did not retain a deduplicated screening record for every rejected search hit. It therefore does not report a fabricated number of all papers screened.

The registries contain selected useful source records; the same scientific work can appear in multiple domain registries or in both paper and code/data records. `SOURCES.md` reports record counts and deduplicates exact URLs for convenience, without equating that with a count of independent papers read in depth.

The final coverage challenge explicitly searched plant/photosynthetic dynamics, immune mechanobiology, mechanosensitive channels, molecular motors and measured antibiotic evolution rather than leaving them as unexplored labels. Depth is still unequal: the photosynthesis and mitochondrial routes received less examination than controlled cells or molecular dynamics. Remaining lower-depth boundaries include biomechanics of whole plants, developmental biology beyond the reviewed patterns, evolutionary biophysics beyond microbial treatment sequences, and specialized single-molecule instrumentation. These are not proven unpromising. The broad scale coverage does not imply exhaustive coverage of each specialty.

## Logs

- [Root vascular/methods searches](evidence/search_log_root.md)
- [Stochastic/molecular searches](evidence/search_log_stochastic.md)
- [Tissue/inverse searches](evidence/search_log_tissue.md)
- [Active/microbial searches](evidence/search_log_active.md)
- Additional queries are recorded inside [immune/mechanics coverage](evidence/coverage_immune_mechanics.md) and [energetics/evolution coverage](evidence/coverage_energy_evolution.md).
- [Mechanochemistry coverage searches](evidence/search_log_mechanochemistry.md)

Search omissions, inaccessible full texts, untested methods and unresolved novelty are part of the result. A further exact claim search is required when a concrete algorithm exists.
