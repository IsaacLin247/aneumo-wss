# Search log: robust phenotype branch

Search cutoff: 2026-09-17. Search performed during the reviewer reassessment (America/Chicago date 2026-09-17; UTC 2026-09-18). This was a targeted novelty search, not a registered systematic review. Publication dates were checked against journal/arXiv records; crawl dates were not treated as publication dates.

Search interface: web search plus direct primary-source pages. Technical conclusions rely on primary research, not search aggregators. Crossref and DOI content negotiation supplied bibliographic metadata. Aggregator results were used only to locate primary records or cross-check metadata.

## Discovery queries

Queries were issued in independent batches. The principal discovery queries were:

```text
aneurysm hemodynamics "virtual" "parent artery" morphology
aneurysm "transplant" hemodynamics geometry
aneurysm hemodynamics "rank" "boundary conditions" uncertainty
aneurysm "counterfactual" hemodynamics
aneurysm hemodynamics "parent vessel" "curvature" sensitivity study
aneurysm hemodynamics "swapping" geometry
aneurysm hemodynamics "same aneurysm" "different" parent
aneurysm "inflow" "classification" "robustness"
"aneurysm" "hemodynamic" "rank-order" uncertainty
"aneurysm" "morphology" "interaction" "inflow" uncertainty sensitivity
"aneurysm" "sac" "parent" "factorial"
"aneurysm" "shape" "causal" computational hemodynamics
aneurysm flow "bistability" OR "hysteresis" OR "multiple solutions"
aneurysm "flow regime" "critical Reynolds" stability
aneurysm "neck" "inflow" "sufficient" boundary condition modes
aneurysm "rank" "uncertainty quantification"
"A non-dimensional parameter" "aneurysms" "II"
"aneurysm" "bistable"
"aneurysm" "hysteresis" flow
"aneurysm" "vortex formation number" uncertainty
"aneurysm" "aspect ratio" "interaction" "curvature"
"aneurysm" "enlargement" "increase" "wall shear stress" geometry parent
"aneurysm" "geometry" "factorial design" hemodynamics
"aneurysm" "neck" "causal" "morphology" flow
```

The transplantation query produced many irrelevant aortic/transplantation results. Those were excluded. The bistability/hysteresis branch mostly returned wall-mechanical hysteresis and known critical-Reynolds-number transition work; it did not establish a promising, distinct steady-flow phenotype project.

## Targeted verification queries

```text
"Fluid dynamics in intracranial aneurysms treated with flow-diverting stents" doi
"Inter-patient variations in flow boundary conditions" "doi"
"Saccular aneurysms on straight and curved vessels" doi
"Computational fluid dynamics modeling of intracranial aneurysms" "Castro" 2006
"Sarrami-Foroushani" "systemic" "2018" aneurysm
"Stratification of a Population of Intracranial Aneurysms Using Blood Flow Metrics"
"10.1002/cnm.3576"
"Impact of workflow variability on image-based intracranial aneurysm hemodynamics" doi
Sarrami-Foroushani 2018 "variability" aneurysm
"Ranftl" "3576"
aneurysm "systemic flow" "2018" ranking
"Fluid dynamics in intracranial" "Chassagne" 2023
"Effects of arterial geometry on aneurysm growth" 2004 authors
"Sensitivity of hostile hemodynamics" MacDonald authors
"Saccular aneurysms on straight and curved vessels" "1861"
"Computational fluid dynamics modeling" "16971618" authors
"Fluid dynamics in intracranial aneurysms treated" "973" "A30"
```

The last query tested an article-number possibility; DOI metadata resolved Chassagne as **A45**, not A30. No guessed article number was retained.

## Primary sources and access status

| Source | Primary URL/identifier | Evidence actually available |
|---|---|---|
| Castro 2006 | https://pubmed.ncbi.nlm.nih.gov/16971618/ | Indexed primary abstract and metadata; some direct requests produced a browser challenge. |
| Meng 2006 | https://pmc.ncbi.nlm.nih.gov/articles/PMC2754164/ | Indexed primary full-text sections and PubMed abstract; metadata/author initials verified. |
| Hoi 2004 | https://doi.org/10.3171/jns.2004.101.4.0676 | Primary abstract located via PubMed-linked records; DOI metadata verified. |
| Chassagne 2023 | https://doi.org/10.1017/jfm.2023.763 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC12341545/ | Indexed primary methods, results, conclusion; Cambridge search record and DOI metadata. A guessed unqualified Cambridge article URL did not resolve; no claim of having read that failed page. |
| Asgharzadeh 2019 I/II | https://doi.org/10.1063/1.5033942 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC6436177/ | Part II primary abstract/introduction and indexed material; Part I primary indexed description and DOI metadata. |
| MacDonald 2023 | https://www.sciencedirect.com/science/article/pii/S0169260723004285 ; https://demacdo.github.io/files/macdonald_2023_morphing_2023-08-11.pdf | Publisher abstract and extensive indexed sections; primary author manuscript identified. |
| Rajabzadeh-Oghaz 2020 | https://www.sciencedirect.com/science/article/pii/S0010482520301347 | Publisher abstract/indexed results; some direct requests returned 403. DOI metadata verified. |
| Retarekar online 2014/volume 2015 | https://pmc.ncbi.nlm.nih.gov/articles/PMC4261052/ ; DOI 10.1080/10255842.2013.869322 | Author-manuscript abstract and metadata; direct PMC request challenged. Online/volume date distinction preserved. |
| CFD Challenge 2018 | https://pmc.ncbi.nlm.nih.gov/articles/PMC6290689/ | Primary abstract and indexed full-text sections; DOI metadata verified. |
| Sarrami-Foroushani 2016 | https://pubmed.ncbi.nlm.nih.gov/28573970/ | Primary abstract and full bibliographic metadata. Corrected a tentative 2018 label to 2016. |
| Segmentation/outlet 2023 | https://pmc.ncbi.nlm.nih.gov/articles/PMC10602961/ | Primary abstract and methods/introduction sections; DOI metadata. |
| Voß 2025 | https://www.sciencedirect.com/science/article/pii/S0010482525003695 | Publisher abstract/highlights and metadata. |
| Dallavanzi 2026 | https://arxiv.org/abs/2602.21409v1 | arXiv abstract, authors, submission date/version. Preprint; not represented as peer-reviewed evidence. |

The 2013 ASME proceedings at https://mhlw-grants.niph.go.jp/system/files/2013/132031/201308021A/201308021A0015.pdf explicitly discuss putting idealized sacs at different locations on a patient-derived parent artery. This was an additional discovery lead, but it was not necessary for the conclusion or included in the final bibliography because the stronger verified journal precedents suffice.

The numerical critical-Reynolds-number study at https://research.utwente.nl/en/publications/exploring-the-critical-reynolds-number-for-transition-in-intracra/ was inspected as an alternative-mechanism lead. It further weakened the novelty of a generic transition-map project. It was not included in the final phenotype bibliography.

## Metadata verification and exclusion notes

The saved `robust_phenotype_metadata.json` contains selected records obtained from `api.crossref.org/works/<DOI>` or publisher DOI resolution with `Accept: application/vnd.citationstyles.csl+json`. Initial parallel Crossref calls returned 429 for several records; subsequent sequential DOI resolution supplied those records. No full paper content was downloaded by that metadata step.

DOI `10.1002/cnm.3576` resolved to *A Bayesian approach to blood rheological uncertainties in aortic hemodynamics* (online 2022). It is retained in metadata as an explicit scope check but excluded from the direct intracranial-aneurysm bibliography.

No retrieved source after the cutoff was used. A broad 2026 review was discovered but not relied on as primary evidence. Generic reviews, aggregator summaries, social-media material, and unrelated transplant papers were excluded from the substantive conclusions.

The outcome is a **rejection of the broad candidate**, not a proof that all realistic sac/host crossover designs have been published. An exact-match absence claim was deliberately avoided.
