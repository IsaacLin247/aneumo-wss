# Search log: active/ecological branches

Date: 2026-09-22. Web search plus primary publisher/arXiv/PMC/PubMed pages; live public API access for dataset verification. Route exploration was deliberately broad, then followed direct recent prior-art collisions. No author contact, no external messaging, no experiments or model training.

## Search families executed

1. Active matter: `active matter inference cell collective forces neural operator public dataset 2025 2026`; `active nematic learning data inference 2024 2025`; `active matter constitutive learning`; `active nematic neural 2025`; exact titles `Data-Driven Discovery of Active Nematic Hydrodynamics`, `Machine learning active-nematic hydrodynamics`, `Physically informed data-driven modeling of active nematics`; `active nematic physics-informed`; `Inferring activity nematic`.
2. Cell mechanics: `cell force inference machine learning 2025 2026`; `mechanical memory machine learning cells data`; `mechanical memory data availability cells 2025`; `confined migrating cells Data availability`; exact title `The actin cortex acts`; `mechanical memory learning operator cells`.
3. Condensates: `biomolecular phase separation physics informed machine learning inverse public data 2025 2026`; `condensates inverse learning dynamics 2025 2026`; `phase separation learning reaction kinetics biology`; `biomolecular phase separation physics informed`; exact titles `PhaseTransfer phase diagram 2026`, `Mapping high resolution, multidimensional phase diagrams`.
4. Reaction–diffusion: `Min reaction diffusion machine learning infer`; `Min Turing foam 2025 2026`; direct arXiv2601.17382 and arXiv2606.24660; Nature Physics s41567-025-03101-6.
5. Spatial microbes: `biofilm antibiotic data availability spatial 2024 2025`; `biofilm neural operator antibiotic`; `biofilm physics-informed inverse`; `biofilm geometry neural operator`; `microbial identifiability interventions neural`; exact title `Optogenetic patterning generates data code github`.
6. Metabolism: `metabolic neural operator 2025 2026`; `dynamic flux balance machine learning 2024 2025`; `dAMN Bioinformatics 2026`; `Artificial metabolic networks neural`; `flux identifiable neural metabolic`; `dynamic flux balance uncertainty neural`; `metabolic flux polytope learning`; exact article DOI/arXiv follow-ups.
7. Ecosystems: `microbial communities neural differential 2025`; `microbial consumer resource inference 2025 data`; `microbial communities neural differential equations`; `microbial MDSINE2 data`; `microbial perturbations consumer data Nature 2024 2025`; `microbial physics-informed 2025 2026`.
8. Transport and cilia: `cilia neural operator mucus`; `mucociliary machine learning physics`; `intracellular transport machine learning dataset 2025`; `mucociliary data availability 2025 physics`; `cilia inference machine learning 2024 2025`; `cilia flow inference physics informed`; `cilia physics-informed machine learning`.

## Access verification actually performed

- `https://www.ebi.ac.uk/biostudies/api/v1/studies/S-BIAD1341`: HTTP 200. Study title, release date (2024-09-03), CC BY 4.0, biosample and imaging metadata verified.
- `https://www.ebi.ac.uk/biostudies/api/v1/studies/S-BIAD1341/info`: HTTP 200. 348 files, public flag, FTP/HTTP archive location.
- `https://www.ebi.ac.uk/biostudies/files/S-BIAD1341/bioimageArchiveFileList.json`: HTTP 200. Summed bytes and grouped raw paths; descriptions give dose, experiment group, and replicate labels. 162 raw TIFF entries; six groups × 27. Each group = 9 dose/control conditions × 3 replicates. No full TIFF was fetched.
- `https://zenodo.org/api/records/14226310`: HTTP 200. Six file entries: `homelandsimulations_DenkLobnigetal_noflux.m`, `singlerescolonyscaling_biggerneighborhood.m`, `3Dprintingfile_imagingwindow.obj`, `ReadMe_11-2024.rtf`, `rangeexpansionsimulation_DenkLobnigetal.m`, `homelandsimulations_DenkLobnigetal.m`. No experimental image files in record.
- `https://api.github.com/repos/xiaofanjin/biofilmCommunities/git/trees/main?recursive=1`: HTTP 200. Notebook, experimental imaging directories, many simulation sweep CSVs verified. No computation run.
- `https://api.github.com/repos/brsynth/dAMN-main-release/contents/README.md` and `/git/trees/main?recursive=1`: HTTP 200. Base64-decoded README distinguishes OD-only and measured-metabolite modes. `M28_OD_20.csv`, `M28_media.csv`, `Millard_12_1.csv`, `Millard_40_1.csv`, `Millard_media.csv`, `OD_20.csv`, `media_20.csv`, `putida_OD_81.csv`, `putida_media_81.csv`, and SBML networks exist. Names alone are not verified experiment counts.
- `https://orbi.umons.ac.be/bitstream/20.500.12907/53505/1/_2025_60_NaturePhysics.pdf`: HTTP 200, 8,109,394 bytes. Extracted in memory with `pdftotext`; data/code availability explicitly requires requests to authors. Source data are provided with the paper. No raw movies acquired.

## Access difficulties and exclusions

- Several PMC opens returned a browser challenge despite search-indexed full primary text. Used publisher pages where possible, otherwise recorded indexed primary-text access without claiming file reproduction.
- Several Nature `find` calls returned errors even when publisher text was accessible. Followed exact title queries and author-deposited PDF for decisive data-access checks.
- Search returned a metabolic EINN article listed in a March 2027 issue despite 2026 DOI metadata; not used as established prior art because precise online date was not verified.
- Search returned institutional presentations, reviews, conference abstracts, social posts and questionable-scope articles. They were not used as decisive scientific evidence. An INRAE internship notice confirms adjacent interest but is not an evaluated method and was excluded from the source registry.
- No systematic citation-graph export, full text corpus screening, meta-analysis, or proof of absence of prior art was performed. The nine-branch coverage is a broad route atlas, not literal exhaustion of all biophysics.

## Lightweight memory pass

Searched `/home/isaaclin/.codex/memories/MEMORY.md` for Min/Turing/foam/reaction/new_project/rare biochemical. Only prior reaction-operator context was relevant; current science claims were checked live. Registry citation ranges available to parent: MEMORY.md:16–24 and 48–49; associated thread 01a0b284-2823-7e10-8dfa-d66d5aeedef0.
