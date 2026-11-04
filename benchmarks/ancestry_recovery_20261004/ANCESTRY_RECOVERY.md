# Aneumo ancestry recovery and bounded acquisition — 2026-10-04

The original geometry-to-base-case table was recovered from preserved author commits in public GitHub forks. It covers all **10,660 case IDs and 427 base anatomies**. All 40 currently local geometries are covered: cases **1–16 descend from base 1**, and cases **17–40 descend from base 2**. This establishes the local ancestry; it does not make a three-way parent-exclusive experiment possible with those two parents.

**Acquisition is complete:** 30 additional parents, three variants per parent, one fixed flow condition, **90 cases / 540 verified files**. There were zero failures and zero substitutions. The new raw corpus is separate from the original 40-case working set. All three acquisition manifests report `complete: true`; `acquisition_completion.json` records their SHA256 hashes and counts. Total data transfer, including ZIP local headers, was **526,533,510 bytes (~502 MiB)**; extracted content is **1,115,227,114 bytes (~1.04 GiB)**. Metadata probes are additional and recorded separately.

## Source and provenance

- The original `Xigui-Li/Aneumo` repository, repository API, raw `Connection.csv`, and original-author commit endpoint currently return HTTP **404**. A search-engine cached README is not treated as a successful live download. Requests and statuses are recorded in `initial_access.json`, `secondary_access.json`, and `pinned_access.json`.
- Six surviving repositories return byte-identical `Connection.csv`: cloud2009, JK-hqy, newraysoftware, lilux618, limstranger, and baonhitrandang/Aneumo_test. GitHub currently identifies cloud2009/Aneumo as the fork-network source; this does **not** mean cloud2009 authored the dataset.
- Both older and newer preserved histories identify the same introducing commit, [acd8b2b956db0692868e62cddbbc04b6649a5188](https://github.com/cloud2009/Aneumo/commit/acd8b2b956db0692868e62cddbbc04b6649a5188), dated 2025-07-16, attributed by GitHub to `Xigui-Li` / `lixigui@fudan.edu.cn`. The commit is unsigned. The newer fork has no subsequent change to this file. This is preserved dataset-author metadata, rather than an inferred map from case-number spacing or geometric similarity.
- Downloaded immutable source: [Connection.csv at the preserved original commit](https://raw.githubusercontent.com/cloud2009/Aneumo/acd8b2b956db0692868e62cddbbc04b6649a5188/Connection.csv). File size **206,793 bytes**, SHA256 **d309b1b2e845bdcd00875225028ee8c58d75cd9d4c9c0578e1547f81c1f3736e**, Git blob **4c193170e4f520324b93857b2564f32783d29a5b**. `Connection_pinned_api.json` independently records the blob.
- The preserved [author README](https://github.com/newraysoftware/Aneumo/blob/81d9ae6364e5aa5cfe6e4b913e6644ee2d1ca6cb/README.md) explicitly describes `Connection.csv` as the geometry-to-base-case mapping. Every row parses as `case_id, <parent>_deform_<variant>`. Parent ID is the prefix before `_deform_`; all 10,660 case IDs and connection strings are unique, and each parent has 6–30 variants. This identifies base anatomies; it does not independently establish unique patients if the upstream source has multiple anatomies from one person.

## Recovered files and coverage

- `Connection.csv`: unchanged source table.
- `parents_all_10660.csv`, `parents_local_40.csv`, `parents_selected_90.csv`: explicit `case_id,parent_id,ancestry_evidence` tables. Each evidence cell records the immutable source, author commit, source file hash, and source connection string.
- `mapping_coverage.json`: machine-readable coverage and the local `ready_for_parent_exclusive: false` limitation.
- `MPs.csv`: [preserved morphometric table](https://raw.githubusercontent.com/newraysoftware/Aneumo/81d9ae6364e5aa5cfe6e4b913e6644ee2d1ca6cb/MPs.csv), SHA256 **92134b3527e9cce94c83f6ec28a187a5b6771de66e3f7307388c5cecd6d003b8**. It contains **10,652**, rather than 10,660, rows: case 3577 and cases 10654–10660 are missing. All 90 proposed new cases have entries. Columns contain size/shape measurements; there is no anatomical-location category. No location stratification has been invented.

## Official data access and frozen acquisition

The [official Hugging Face release](https://huggingface.co/datasets/SAIS-Life-Science/Aneumo/tree/f801adee816c18d3e18b23e6fcb147fe4c264209) is accessible at immutable revision **f801adee816c18d3e18b23e6fcb147fe4c264209**. The root lists 370 files: 267 numbered steady-state ZIPs, 100 `batch_*` ZIPs, and three small metadata files. Its `data.csv` is an archive URL index, **not an ancestry table**. The numbered steady-state ZIPs total 1,797,821,642,178 bytes. The current HF card records `cc-by-nc-nd-4.0`; the preserved GitHub datasheet states a different license, so the source records should not be conflated.

`provisional_acquisition_plan.json` freezes the selection before inspecting prediction outcomes. Its SHA256 is **d6e4dec4e37b545cd11656d2320ff1b464791d1dbf3d33dcc039d73b36594e97**. Using Python's `random.Random(20261004)`, it samples 30 parent IDs uniformly from the numerically sorted 425 parents excluding the already available parents 1 and 2, then samples three variants per chosen parent. It makes no claim to anatomical stratification or a powered final study. No difficult case may be replaced based on model results.

Selected parents: **34, 49, 62, 88, 100, 102, 107, 125, 128, 139, 150, 156, 185, 186, 194, 201, 207, 226, 258, 279, 282, 341, 371, 425, 453, 477, 502, 528, 536, 584**.

All 90 case selections were verified against their actual ZIP central directories. Each has four NPY members at mass flow **0.001 kg/s**: inlet, outlet, internal, and wall. Example: `1005/npy/m=0.001/array_internal_1005.npy`. The selected payload spans 36 archives; `archive_*_directory.json` files record all directory entries and their sizes, offsets, and CRCs.

| Quantity | Bytes |
|---|---:|
| Selected compressed NPY payload | 500,065,747 (~477 MiB) |
| Extracted NPY payload | 1,044,686,264 (~996 MiB) |
| Directory-probe network payload | 10,007,170 (~9.5 MiB) |
| Whole ZIPs containing these cases | 253,578,586,571 (~236 GiB) |
| Additional selected wall VTP compressed payload | 24,116,168 (~23 MiB) |
| Additional extracted wall VTP payload | 65,265,150 (~62 MiB) |
| Combined selected compressed NPY + VTP payload | 524,181,915 (~500 MiB) |
| Additional selected inlet VTP compressed payload | 2,317,225 (~2.2 MiB) |
| Additional extracted inlet VTP payload | 5,275,700 (~5 MiB) |
| Combined selected compressed NPY + wall + inlet payload | 526,499,140 (~502 MiB) |

HTTP byte ranges were verified with **206** responses and exact `Content-Range`/archive-total matching. `fetch_selected_npy.py` retrieves only the selected NPY members, requires the expected ZIP local filename and compression method, verifies decompressed size and CRC32, and records per-file SHA256. It refuses ignored ranges and has a **2 GiB network-request budget including retries**. This avoids downloading whole archives. The archive LFS hash is recorded as source identity; a whole-archive SHA256 is not recomputed from partial downloads.

Acquisition target: `data/ancestry30_20261004/raw/`, separate from existing data. Completion and per-file evidence are recorded in `data/ancestry30_20261004/raw_acquisition_manifest.json`; **only `complete: true` certifies all 360 members were verified**. Progress is in `acquisition.log`. The repository `data/` path is an existing symlink to `/home/isaaclin/Downloads/DHPO_sifanwang/data`; manifests record the resolved absolute path. Only the new `ancestry30_20261004` directory is used. NPY data are sufficient for the velocity-first task; this acquisition does not establish released CFD WSS labels or validate newly derived WSS.

The existing preprocessing schema additionally needs wall polygon geometry to compute surface normals for its derived WSS routine. The unchanged 90-case selection has all 90 `VTK/m=0.001/wall.vtp` members. `wall_vtp_acquisition_plan.json` freezes that separate addition and records the original NPY-selection hash; `wall_acquisition_manifest.json` beside the raw directory records its checks. The first inspected VTP has native polygon topology and `p`/`U` fields, but **no stored Normals or wallShearStress field**. Computing normals from its actual mesh is possible; any subsequent WSS estimate remains derived, rather than released CFD WSS ground truth. All 90 wall VTPs completed successfully: 24,121,117 network bytes, including local ZIP headers, with zero failures. Additional-download evidence is in `wall_acquisition.log`.

All 90 native `VTK/m=0.001/inlet.vtp` meshes were also downloaded and verified, under the separate `inlet_vtp_acquisition_plan.json`. They allow preprocessing to compute the actual inlet patch area instead of a point-cloud convex-hull approximation. Their verification records are in `inlet_acquisition_manifest.json` beside the raw directory. This small addition preserves the same 90 cases, condition and original selection hash. The NPY manifest SHA256 is **03056816bc2da1374a3d6621877e5d4eb306f55eeee38fc547d91dad6abcd513**; the wall and inlet manifest hashes are recorded in `acquisition_completion.json`.

The following commands reproduce or resume the selection; existing files are reused only after matching the frozen expected size and CRC. The original plan is never regenerated during a resumed download.

```bash
python benchmarks/ancestry_recovery_20261004/fetch_selected_npy.py \
  --output-root data/ancestry30_20261004/raw --workers 6
python benchmarks/ancestry_recovery_20261004/fetch_selected_npy.py \
  --kind wall-vtp --output-root data/ancestry30_20261004/raw \
  --workers 4 --max-network-bytes 134217728
python benchmarks/ancestry_recovery_20261004/fetch_selected_npy.py \
  --kind inlet-vtp --output-root data/ancestry30_20261004/raw \
  --workers 6 --max-network-bytes 20971520
```

## Next use

1. Build a separate working set from the completed, verified acquisition without dropping selected cases. The preprocessing owner has been notified that all required raw inputs and manifests are complete.
2. Freeze train/validation/test whole-parent assignments across the 30 new parents before model tuning. Three variants of a parent must stay together; any added flow conditions inherit that same assignment.
3. Record independent parent counts and parent-macro metrics. The existing two-parent results remain a diagnostic; keep them separate from the new-parent benchmark.
4. Use the recovered morphometrics for descriptive coverage checks or explicitly designed morphology-shift experiments. Do not relabel those measurements as unprovided anatomical categories or treat 30 parents as a justified final sample size.

No authors were contacted, no messages were sent externally, and no training code or historical dataset was altered by this recovery.
