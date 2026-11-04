# Independent assessment of Codex's research directions (2026-09-18)

Prepared by Claude (Fable 5.1) at Isaac's request: "go through Codex's new project direction and see if it fits for a Nature paper and an ISEF grand prize winner."

Two multi-agent evaluation rounds (111 agents total: seven lens evaluators per round, two adversarial refuters per major finding, proposers, judges, synthesizer). Each report labels findings as verified, contested, refuted, or not verified.

- `01_aneurysm_reassessment_assessment.md`: Codex's Sept 17 reassessment (measurement-compatible shear ambiguity). Verdict: not Nature, not grand prize; category-level ceiling; infrastructure and ownership are the binding constraints. Four alternative directions scored.
- `02_turing_foam_reset_assessment.md`: Codex's Sept 18 independent reset (Min-protein Turing-foam branch stability). Verdict: not Nature, not grand prize; ranks last of seven candidates on feasibility, ownership, and mentor fit. Integrated ranking of seven candidates by three judges; all three chose "Sketch-then-Correct" (coarse-OpenFOAM-conditioned multifidelity corrector) with the trust-gate project as detection arm and fallback.
- `0*_evaluator_outputs.json`: per-lens summaries, surviving/contested/refuted findings, proposals, and judge scores.

Facts established during the assessment that Codex's documents do not reflect: OpenFOAM v2412 was already run on the H100 pod in July 2026 (pinn-aaa, 1.2M-cell simpleFoam solves, ~100 s each); the shipped Aneumo volume meshes are ANSYS Fluent, not Gmsh; the new repo's PROJECT_STATE.md and AGENTS.md still record CFD capability as unconfirmed.

These are advisory documents. Under ISEF 2027 rules, competition materials and the research plan must be student-authored.
