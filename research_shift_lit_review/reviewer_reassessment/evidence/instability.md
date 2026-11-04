# Adversarial assessment: instability and the validity of steady aneurysm labels

Research cutoff: 17 September 2026. This is a bounded primary-source review to adjudicate a possible project pivot, not a claim of exhaustive coverage. Scientific interpretation and proposed experiments below are our deductions, distinguished from published findings. Bibliography keys refer to `instability.bib`.

## Decision

**Do not select “learn aneurysm instability” or “instability explains our poor steady WSS predictions” as the February main project.** The first has substantial prior art; the second lacks a valid mathematical implication and is partly contradicted by directly relevant simulations. Given only the existing steady data and four H100 GPUs, no validated transient CFD or tangent solver has yet been established. A full patient-specific stability/discovery program would add more technical dependencies than the present evidence justifies.

A narrower **conditional hypothesis** remains worth a small feasibility experiment: can a wall-specific, boundary-forced response calculation identify anatomies and admissible waveforms for which a steady/quasi-steady approximation materially misrepresents a predeclared wall-shear endpoint? The potential contribution would be a validated physical failure mechanism and an out-of-anatomy predictive test, not the mere use of resolvent analysis or machine learning. No such failure has been established in this project. Absent an early reproducible effect, abandon this branch and prioritize the better-supported inverse-identifiability question.

## Five decisive collisions

1. **Steady validity in already unstable aneurysms was tested directly.** Bruneau, Steinman and Valen-Sendstad (2024), `bruneau2024steady`, compare constant-inflow FSI with pulsatile FSI in six aneurysms, five previously exhibiting unstable flow. Their Methods, TAWSS Response and Conclusions report close time-averaged WSS agreement at mean inflow; steady peak-inflow simulations overestimate fluctuation/vibration levels and can cost more. Thus “unstable flow implies inaccurate steady TAWSS” is not supported. Access: publisher abstract plus indexed Methods/Results/Conclusions excerpts; full paywalled article not comprehensively read. Metadata independently verified by PubMed. [Publisher](https://www.sciencedirect.com/science/article/pii/S0021929024003154), [PubMed](https://pubmed.ncbi.nlm.nih.gov/39067183/).

2. **Multicase critical-Reynolds maps are old.** Jain and Mardal (2015), `jain2015critical`, used high-resolution simulations of 12 intracranial aneurysms, varying Reynolds number under both constant and pulsatile inflow. Sections 2–4 distinguish five transitional and seven laminar cases and discuss cycle variation and morphology. Their reference computations used 4096 CPU cores for about four hours per run; this is historical evidence of computational demands, not a runtime estimate for modern GPUs. Access: complete four-page institutional conference PDF. [Primary PDF](https://ris.utwente.nl/ws/files/199712648/Jain2015exploring.pdf).

3. **A simple geometry/pulsatility regime classifier already exists.** Asgharzadeh et al. (2019), `asgharzadeh2019number`, extend the Aneurysm number to nine patient anatomies. The Abstract, Introduction and Conclusions link transport/vortex timescale competition to cavity versus vortex flow, WSS fluctuations and OSI. This is not identical to linear dynamical stability, but it is the mandatory inexpensive comparator for another proposed regime index. Access: full PMC manuscript. [Primary full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC6436177/).

4. **Learning stability/receptivity operators is already explicit prior art.** Wang, Chen and Thuerey (2026), `wang2026stability`, train dynamics emulators and differentiate them to obtain local Jacobians, eigenmodes and resolvent responses. Sections 2 and 4 describe the discrete-to-continuous relation and weighted modal analysis; examples include Lorenz, complex Ginzburg–Landau, channel and cylinder flows. This is a preprint, not evidence of clinical validation. Applying that pipeline to aneurysms alone is weak novelty. Access: full arXiv HTML v1, 21 April 2026. [Primary full text](https://arxiv.org/html/2604.19465v1).

5. **Mean-flow resolvent reconstruction of vascular WSS has appeared.** Villié, Demange and Oberleithner (2026), `villie2026resolvent`, analyze a stenosis using mean-flow stability/resolvent tools, compare against SPOD, and reconstruct turbulent WSS. Sections III and V.2 are the direct collision. The anatomy and regime differ from cerebral aneurysms, leaving room for a new scientific question, but “infer fluctuating WSS from mean flow with resolvent modes” is not a new general method. Access: full arXiv HTML v1, 14 June 2026; preprint. [Primary full text](https://arxiv.org/html/2606.15820v1).

## Additional checks that constrain any remaining claim

- **General steady versus pulsatile WSS:** Geers et al. (2014), `geers2014steady`, compare a two-case waveform sensitivity study and a 20-case cohort, reporting good time-average WSS approximation but weaker instantaneous-phase approximation. A modern failure study must explain its departure from those results instead of presenting the comparison as new. Access: publisher abstract; an author thesis containing the chapter was located but not fully audited. [Publisher](https://www.sciencedirect.com/science/article/pii/S0021929013004880).
- **Non-normal amplification:** Sheard and Blackburn (2010), `sheard2010transient`, explicitly perform global and transient-growth analysis of a fusiform model aneurysm. Their conference Abstract distinguishes transient growth at much lower Reynolds number from modal instability. This is abdominal idealization, not patient cerebral anatomy. Access: author-hosted PDF abstract and institutional metadata; complete PDF fetch timed out. [Author PDF](https://www.flair.monash.edu.au/publications/pdfs/17afmc_Paper_349_Sheard_Blackburn.pdf), [Institutional record](https://research.monash.edu/en/publications/steady-inflow-through-a-model-aneurysm-global-and-transient-stabi).
- **Harmonic-specific instability mechanisms:** Xu et al. (2016), `xu2016harmonics`, investigate four terminal aneurysms and relate low-frequency inflow harmonics to adverse pressure gradients and WSS fluctuations. The publisher Abstract and Discussion excerpts directly pre-empt a generic claim that harmonic content matters. Access: primary publisher abstract and indexed PDF Discussion; full PDF download timed out. [Publisher](https://www.jstage.jst.go.jp/article/jbse/11/3/11_16-00117/_article).
- **Re/Womersley/normalization:** Asgharzadeh and Borazjani (2016), `asgharzadeh2016rewo`, vary Re/Womersley in two idealized and one patient-specific models, discuss vortex transport and OSI, and find relatively small changes in normalized WSS in their tested conditions. Their Sections 4–5 are directly relevant to a proposed relaxation-time or dimensionless predictor. Access: complete PMC text. [Primary full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC5101408/).
- **Prevalence is not clinical prediction:** Khan et al. (2021), `khan2021instability`, analyze 50 bifurcation aneurysms with high-fidelity CFD and spectral power indices. The Abstract reports substantial high-frequency content but no significant rupture-status prediction by high SPI in that cohort. Neither simulated instability nor high WSS variability should be advertised as a validated rupture predictor. Access: full indexed PubMed abstract only. [Primary abstract](https://pubmed.ncbi.nlm.nih.gov/34454331/).
- **Recent resolution/heart-rate validation:** Korte et al. (2026), `korte2026frequency`, compare DNS and lower-resolution calculations with particle tracking velocimetry in one patient-specific model at three heart rates. Their abstract shows that agreement in bulk velocity need not ensure recovery of high-frequency structure. This constrains the validation standard but does not establish a universal instability criterion. Access: author institution's publication record/abstract, not full article. Publication year is 2026 despite the DOI containing 2025. [Institutional primary record](https://pure.psu.edu/en/publications/resolving-high-frequency-fluctuations-in-cerebral-aneurysm-hemody/).
- **Flow-waveform experiments already exist:** Bouillot et al. (2014), `bouillot2014piv`, use PIV in a sidewall model, compare steady/quasi-steady flow and progressively richer waveform harmonics. Changing waveform shape alone is therefore insufficient novelty. Access: institutional complete PDF available; abstract and relevant method excerpts inspected. [Primary PDF](https://infoscience.epfl.ch/bitstreams/513a9116-f8f0-4be2-bcb7-b2504bb1495c/download).

## Two mathematical mistakes to prevent

### A Hopf threshold is not automatically a difficult steady solution map

For a constrained semidiscrete flow system, write

\[
M\dot x=F(x,\theta),\qquad F(x_0,\theta)=0,\qquad A=F_x(x_0,\theta).
\]

Differentiating the steady equation gives

\[
A\,\partial_\theta x_0=-F_\theta.
\]

Static sensitivity is governed by the inverse of the constrained, pressure-gauge-fixed steady Jacobian. Hopf onset instead involves the generalized eigenproblem \(Av=\lambda Mv\) with \(\operatorname{Re}\lambda=0\) at **nonzero** imaginary frequency. It need not make \(A\) singular. The equilibrium can remain a smooth, learnable mathematical branch after it becomes dynamically unstable. A zero-frequency degeneracy, a large zero-frequency resolvent, and a Hopf crossing are different claims requiring different evidence. Large non-normal amplification can also occur without a modal instability. These are elementary deductions, not a proposed new theorem.

### Linear oscillatory gain is not a mean-WSS-bias predictor by itself

A boundary-forced, wall-output transfer operator would have the form

\[
H_\tau(\omega)=C_\tau(i\omega M-A)^{-1}B,
\]

with consistent boundary lifting \(B\), wall-traction extraction \(C_\tau\), and physical input/output norms. Whole-volume kinetic-energy gain does not establish sac-wall stress gain. Around a stable equilibrium, zero-mean first-order forcing produces zero-mean first-order perturbations. Mean-flow changes enter at second order through nonlinear convective terms. Time-averaged WSS additionally averages **the magnitude of the traction vector**, not the traction vector itself; its magnitude and parent normalization introduce further nonlinear terms. Near zero baseline traction, smooth magnitude expansions need special care. Therefore a correlation between an energy-based gain and mean normalized WSS error is an empirical hypothesis, not a mathematical consequence. Time-periodic base flows need a Floquet/harmonic or time-varying formulation; a stationary resolvent is only an approximation.

## A narrow experiment that could still be useful

**Question:** Among aneurysms with matched mean inflow and nominal pulsatility descriptors, can waveform timing and anatomy jointly create reproducible differences in normalized wall-shear phenotype that all instantaneous steady models necessarily miss, and can a physical response calculation predict which cases are affected?

This question is more precise than “does pulsatility matter.” Start with a *mechanistic* endpoint—local traction-vector phase lag or hysteresis—then test whether it has a material consequence for a predeclared *time-averaged* endpoint, such as the area-weighted sac distribution of normalized TAWSS. Do not substitute OSI for the time-average endpoint after an unsuccessful experiment; OSI being absent from a steady solution is expected and not a discovery.

Use two tiers of inputs:

1. Physiologically plausible waveform pairs matched in mean flow, period, extrema and pulsatility as closely as the documented waveform family permits. Explicitly report residual mismatches and outlet/inlet-profile assumptions. Paired changes of acceleration/deceleration or harmonic phase isolate more than a simple heart-rate sweep, but waveform-shape effects themselves have prior art.
2. A deliberately synthetic diagnostic pair \(Q(t)\) and \(Q(T-t)\). These have identical flow-value distributions and Fourier magnitudes, so every memoryless map \(y=g(Q(t))\) predicts identical time-averaged output for both. A converged difference in unsteady output would isolate timing dependence. This invariance argument is elementary. The reversed waveform must not be called physiological without evidence. A negative difference is entirely possible. At weak forcing, equal harmonic powers also remove many leading quadratic effects, so appreciable differences may require nonlinear interactions. This is a diagnostic, not a guaranteed effect or standalone publication.

First compare exact CFD steady-at-mean and a bank of quasi-steady CFD states. This separates failure of the physical approximation from errors in the learned model. Then compare morphology/Re/Womersley/Aneurysm-number predictors, linear wall-output responses, and—only if justified—second-order mean corrections. A learned response model is a final acceleration step, not the central scientific claim. A few cherry-picked cases or a fitted correlation on the discovery cases would not establish generality.

## Feasibility and stopping conditions

The current stored steady labels cannot establish dynamic stability, fluctuation spectra, phase lag or periodic convergence. Four H100s help only if the validated solver actually uses them; they do not supply volume meshes, tangent operators, CPU RAM, numerical expertise or an experimental validation partner. Do not assume mentor access automatically provides these resources.

Within two weeks, require: (a) a reproducible pulsatile volume-CFD case and steady reference with documented BCs; (b) wall-traction verification; (c) independent mesh/time refinement for the chosen endpoint; (d) enough cardiac cycles to quantify phase-conditioned and cycle-to-cycle variation; (e) measured per-run resource cost; and (f) at least one paired effect exceeding numerical and sampling uncertainty. If these are missing, **stop this pivot**. If high-frequency instability is claimed, bulk velocity convergence is insufficient: spectra, fluctuation amplitude and wall outputs need convergence, and imposed waveform harmonics must be separated from aperiodic fluctuations.

If the gate passes, a small mechanistic panel of genuinely distinct anatomies could be run in October, with withheld anatomies and waveforms in November and external-solver or experimental validation by December. The attainable claim would remain numerical and mechanistic without patient measurements or outcomes. February is a realistic manuscript/preprint target only after the pilot demonstrates both a scientific effect and affordable replication; journal acceptance cannot be scheduled or promised.

**Reviewer verdict:** stronger physical motivation than another surrogate architecture, but currently a weaker project choice than inverse ambiguity because the key phenomenon is unproven, relevant literature is crowded, and validation resources are unconfirmed. Retain this as a bounded exploratory branch, not the principal promised result.
