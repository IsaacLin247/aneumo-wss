# Review method and limits

Cutoff: September 17, 2026, America/Chicago (some tool timestamps are September 18 UTC). This is a targeted, critical scoping review supporting a research decision, not a registered systematic review or meta-analysis. No exhaustive retrieval count, PRISMA flow, or formal risk-of-bias score is claimed.

The review combined a read-only audit of the local project with searches of primary publisher pages, author manuscripts, arXiv, conference proceedings/OpenReview, and official dataset repositories. Search results were used to discover papers; technical conclusions rely on primary sources. Recent preprints are included because they matter to novelty, with their status and inspected version identified. Publication status does not itself establish reproducibility or correctness.

Coverage: (1) aneurysm and vascular hemodynamic surrogates and datasets; (2) wall-shear numerical accuracy, segmentation/normalization, and physiological uncertainty; (3) unseen-anatomy, boundary-condition and mesh generalization; (4) goal-oriented error estimation, learned adjoints and residual correction; (5) uncertainty, conformal inference, excursion sets and active learning; (6) nearby inverse-flow and growth directions; (7) current official ISEF requirements relevant to this advisory document.

Queries included combinations of `aneurysm wall shear stress neural operator generalization`, `low shear area surrogate uncertainty`, `wall shear stress finite element numerical evaluation`, `neural operator goal-oriented adjoint`, `neural dual weighted residual`, `residual error corrector neural operator`, `multigoal error estimation PINNs`, `excursion set confidence functional simulator`, `conformal operator learning`, and `hierarchical data conformal inference`, followed by exact-title/DOI/version checks and citation chasing. The companion agent search logs record additional searches and evidence access. Not every search-result item was included.

Inclusion favored direct task overlap, independent evaluation detail, interpretable hemodynamic measurements, and methods that invalidate a tempting novelty claim. Abstract-only evidence is identified in the companion reviews. Sources published or versioned after the cutoff were excluded; a paper with a future print-volume date can be relevant if an accessible manuscript already existed before the cutoff. Web crawl dates were not treated as publication dates.

Important exclusions/corrections:

- arXiv:2411.13479, *Conformal Prediction for Hierarchical Data*, concerns aggregation hierarchies in forecasting. It is not the reference used for dependent observations within anatomical parent groups. Lee, Barber and Willett, arXiv:2306.06342, addresses the relevant grouped-data setting.
- The DOI landing page for Lee et al.'s later journal version was inaccessible in this session. The bibliography cites the inspected author preprint rather than inferring final journal metadata from secondary sites.
- Search results for non-publisher sites resembling ScienceDirect were not treated as Elsevier sources.
- The Aneumo repository's indexed WSS availability claims did not establish an actually downloadable, version-pinned WSS artifact. Access must be tested before any experiment depends on it.
- No failure to retrieve a paper is evidence that a proposed method is the first of its kind.

The PDF distinguishes literature findings, local audit observations, mathematical derivations, and proposed experiments. A proposed effect is not a result. The bibliography is an advisory reading aid; the student should obtain and read sources and independently prepare any competition bibliography, consistent with the official 2027 AI rules.
