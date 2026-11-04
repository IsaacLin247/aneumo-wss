# Fresh biophysics research review

Review cutoff: **22 September 2026**. Public data and simulation only; four H100 GPUs, scientific-ML mentorship, and a February 2027 research target.

- **Start with [REVIEW.md](REVIEW.md):** the recommendation, 40-route comparison, six methodological families, five detailed candidates, rejection criteria and timeline.
- **Read everything in one file:** [COMPLETE_REVIEW.html](COMPLETE_REVIEW.html), or its [Markdown source](COMPLETE_REVIEW.md). This includes the main review, seven domain assessments, search protocol and annotated sources.
- **Inspect the evidence:** [SOURCES.md](SOURCES.md) records selected sources, publication status, access depth and use; [sources.json](sources.json) contains the combined machine-readable records.
- **Check scope:** [SEARCH_PROTOCOL.md](SEARCH_PROTOCOL.md) describes searches, lower-depth boundaries and what was not verified.
- **Reproduce the small table inventory:** [antibiotic-sequence audit](evidence/data_audit/evolution_68876/audit.py), with [source/checksum manifest](evidence/data_audit/evolution_68876/manifest.json). Four publisher workbooks are preserved beside it. This inventories accessible data; it does not reproduce a paper's scientific results.

The source count includes papers, preprints, datasets, repositories and official criteria pages. It is not a count of independent papers read in full. No new biological experiment, model training or baseline reproduction was performed. Literature novelty and scientific usefulness remain hypotheses until a specific contribution survives comparison and testing.

## Rebuild

From this directory:

```sh
python build_review.py
```

The Python script uses the standard library, assembles source records and the combined review, invokes Pandoc for HTML export when available, checks source schemas/IDs and local Markdown targets, and writes [REVIEW_MANIFEST.json](REVIEW_MANIFEST.json). Pandoc is required to regenerate the complete HTML artifact. These are document-integrity checks, not scientific validation.

The dated directory was added alongside existing work. Historical project reports were read for context; their training and numerical gates were not rerun or modified.
