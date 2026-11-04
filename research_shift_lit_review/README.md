# Research shift: trustworthy aneurysm shear measurements

**Latest recommendation:** read the [reviewer reassessment PDF](reviewer_reassessment/reassessment.pdf) and its [decision guide](reviewer_reassessment/README.md). A stricter novelty search changes the priority to a short feasibility test of geometry–flow compensation under joint image constraints. The original review below remains intact as the project audit and a narrower fallback; its correction proposal is no longer the preferred main direction.

Read [the literature review PDF](literature_review.pdf). It combines the local project audit, primary literature through September 17, 2026, closest-prior-art comparisons, a proposed numerical method, experimental controls, and a September–February schedule.

**Recommendation:** investigate whether errors in aneurysm-sac shear measurements can be detected and corrected cheaply on unseen anatomies. Begin with normalized sac shear and the area-weighted low-shear threshold curve. Test a conventional numerical correction before building a learned adjoint.

The candidate contribution is a demonstrated wall-measurement failure mechanism and a better complete accuracy–cost tradeoff. Neural adjoints, multigoal estimation, residual correction, conformal WSS uncertainty, excursion-set inference, and adaptive solver fallback already exist. Their combination does not guarantee novelty or publication.

## Start here

1. **Three-week pilot:** pin independent parent identities, physical inputs, a trusted solver, sac/parent masks, and solver-native wall stress. Verify reference stability across mesh refinement on representative development cases.
2. **Test the scientific premise:** measure hard shear curves and spatial low-shear overlap. Establish whether ordinary residual/uncertainty scores miss meaningful endpoint failures.
3. **Compare cheap remedies:** one damped primal correction, fixed solver iterations, coarse CFD, and neural-initialized CFD. One primal correction updates every threshold simultaneously.
4. **Only then learn an estimator:** require value beyond threshold-area diagnostics and direct error regression, including all projection, residual, correction, and fallback costs. Lock independent train/development/calibration/test parents.

The PDF gives falsifiers and scope changes if the pilot does not support the proposed method. February is treated as February 2027; a submission-ready study is a controllable target, journal acceptance is not.

## Files

- [PDF](literature_review.pdf), [LaTeX entry point](literature_review.tex), [section sources](latex/), [assembled bibliography](references.bib).
- [Search protocol](evidence/search_protocol.md), [hemodynamics evidence](evidence/hemodynamics_review.md), [methods evidence](evidence/methods_review.md), [direct forward competitors](evidence/forward_review.md), and source/search logs in [evidence](evidence/).
- [Fresh project workspace](new_project/README.md): no old results presented as new experiments.
- [Legacy archive](legacy/README.md): **348 files / 226.62 MiB**, verified SHA-256 manifest, 27-commit Git bundle, source, scripts, configurations, audits, local data, reports, logs, and surviving weights. Originals remain unchanged.
- [Run inventory](legacy/RUN_INVENTORY.md): seven smoke checkpoints survive; 30 of 35 result-bearing runs lack local weights. Later campaign claims with missing raw artifacts are explicitly labeled report-only.

The full external dataset was not copied; its original symlink is preserved. Missing historical campaign artifacts cannot be recreated by archiving. Read the legacy README before porting code: the original physics/nondimensionalization bug and evaluation limitations are intentionally retained in the snapshot.

## Rebuild or verify

Requires a TeX installation with `latexmk`, `pdflatex`, `biber`, and the packages imported by the main `.tex` file, plus Python 3.

```bash
bash research_shift_lit_review/build.sh
python research_shift_lit_review/legacy/preserve.py --verify
```

The build reassembles `references.bib` from the four source bibliography files. Edit those source files when updating references. The delivered PDF has been compiled and checked; the verification record is in `validation.json`.

This is an **AI-assisted advisory review**, not an ISEF submission document. The [official 2027 rules](https://www.societyforscience.org/isef/international-rules/rules-for-all-projects/) restrict AI authorship of submission plans, abstracts, posters, and citations. Read the sources and independently author submitted materials and bibliography, documenting student, mentor, and AI contributions.
