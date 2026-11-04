# Environmental PIDON search log — 2026-09-22

Scope: physics-informed DeepONet with functional branch inputs and trunk query coordinates. Eight routes screened: flood wet/dry interfaces; CO2 multiphase storage; reactive transport; seismic inverse; tsunami/wave inverse; ice/grounding-line/fracture; weather/subgrid closure; unsaturated infiltration. These are coverage categories, not an assertion that all environmental science has been searched.

## Search families actually run

1. `DeepONet shallow water wet dry fronts physics informed 2025 2026`
2. `physics informed DeepONet multiphase carbon dioxide storage operator 2025 2026`
3. `DeepONet seismic inversion tsunami 2025 2026`
4. `physics informed DeepONet ice fracture reactive transport 2025 2026`
5. `DeepONet CO2 2025`; `DeepONet multiphase 2026`
6. `neural operator well-balanced shallow`; `neural operator wetting drying`
7. `DeepONet seismic 2026`; `DeepONet tsunami physics`; `DeepONet ice 2025`; `DeepONet reactive transport`
8. `physics informed DeepONet complementarity`; `DeepONet entropy conservation laws`
9. `DeepONet seismic physics-informed data`; `DeepONet ice sheet`; `physics informed DeepONet weather`; `DeepONet chemical atmospheric`
10. `DeepONet reactive transport equilibrium`; `neural operator precipitation mineral`
11. `DeepONet asymptotic-preserving`; `operator learning complementarity equations`
12. `neural operator well-balanced`; `DeepONet positivity conservation`; `DeepONet shallow water entropy`; `neural operator hydrostatic reconstruction`
13. `SWASHES shallow water benchmark hydrostatic reconstruction`; `A fast and stable well-balanced hydrostatic reconstruction`
14. `neural operator conservation finite volume 2025 2026`
15. `DeepONet ice dynamics multifidelity 2024`; `ClimSim 2025 physics parameterization`
16. `FluidFlower benchmark dataset experiments 2024`; `SPE11 benchmark carbon storage dataset`
17. `U-DeepONet geologic carbon`; `PRT-DeepONet paper`; `GlobalTomo ICLR 2025` (corrected to NeurIPS DB2025 from latest primary arXiv metadata)
18. `ClimSim dataset machine learning high resolution physics climate simulation 2025 nature scientific data` (corrected publication to JMLR2025 from primary paper)
19. `MISMIP+ ice sheet benchmark 2020 grounding line experiment official`
20. `PHREEQC version3 documentation equilibrium transport USGS2013`
21. `Nonlinear reconstruction for operator learning discontinuities DeepONet`
22. `tsunami Monai benchmark NOAA data`; `transported reduced basis shallow water shocks`
23. `Leal on demand machine learning chemical equilibrium reactive transport 2020`
24. `neural mineral complementarity equilibrium`; `neural operator phase appearance`

## Primary-source and access checks

- Opened author/publisher records, primary papers/preprints, official project documents and data repositories. Reviews and aggregator pages were discovery aids only; no recommendation rests on them.
- Recent flood findings: June2026 real-time flood PI-DeepONet, January2026 PI-SWE-DeepONet and August11 2026 WRR. Read primary passages about wet/dry treatment and stated limitations. No independent performance replication was conducted.
- September2026 hybrid multiphase DeepONet date and August2025 Richards PIDON date were checked through Crossref. WRR first-online date corroborated. wPINNs publication checked as March14 2024.
- DOI metadata endpoint for AP convolutional DeepONet returned429; primary publisher abstract remains the access basis. No repeated request loop was performed.
- Recent learned-flux threats: HypNO July2026; modified DeepONet unstructured gradient reconstruction July2025. Also screened GENERIC-FNO June2026, arXiv2606.08343, which includes a DeepONet backbone; generic conservation/thermodynamic structure is not novel.
- Root supplied ICLR2026 local-subspace/GMsFEM operator prior as an additional warning against broad invariant-subspace or multiscale-basis claims. This subagent did not independently read its complete PDF.
- Surfaced October2026 Journal of Hydrology hydrograph-to-field paper (PII S0022169426011145) and November2026 trapping-index article (doi10.1016/j.asoc.2026.116094). Neither was used as dated priority evidence because publication before the cutoff was unverified.

## Independently retrieved inventories

Exact endpoints are in `environment_data_manifest.json`.

- Zenodo18081767 API: HTTP200, five ZIPs, 1,380,029,775bytes. Downloaded Case1.zip and Case2.zip into memory and listed archives/read Python. Each has code, reference text, MATLAB source and model checkpoint. In the inspected steady1D code, residual expressions include a ReLU-based depth factor. These are not a complete 2D wet/dry code audit.
- HydroShare04c9b3550747418fab242c59a302f652 files API: HTTP200, one1,446,326,126byte HydroNet.zip. Archive not downloaded.
- DaRUS DOI10.18419/DARUS-4750 API: HTTP200,77files,28,229,298,449bytes. Archives not downloaded. Paper states18valid contributing groups; these files are not77independent physical experiments.
- Zenodo20974604 API: HTTP200,22files,61,235,441,882bytes. July4 2026 primary repository metadata describes multi-reference, strict bathymetry holdout and OOD suites. Metadata only; code, license details, scenario labels and numerical data not audited. Not proposed as a primary evidence base yet.

## Stop boundaries

No neural training, solver validation, derivative checks, extrapolation benchmark or scientific novelty theorem was completed. The outputs are conditional method gates with explicit falsifiers. Any claimed model improvement must include numerical reference error, appropriate parent-level splits, fair classical timing, and the strongest learned-flux/chemical-reuse comparators. Generic UQ, hidden state, geometry encoding, branch/trunk modifications, AP losses and conservation penalties are not treated as original contributions.
