# Recorded outputs, 6 November 2026

Raw output of the checks cited in [../AUDIT.md](../AUDIT.md). Paths with
`data/` and `runs/` refer to the main checkout, where those ignored
directories live.

## official_split_overlap.py

```
train.csv: sha256 024ba47c...c49f (matches the 2026-11-06 record)
val.csv: sha256 f3b44055...831a (matches the 2026-11-06 record)
train cases 160 parents 20
val cases 40 parents 20
val parents also in train: 20 of 20
val cases with a same-parent sibling in train: 40 of 40
train variants per parent: [8]
val variants per parent: [2]
```

## split_blocks.py

```
AB-GATr sizes 1093/1072/8495
  parents: test 43 val 44 train 342
  test/val shared parents ['52']
  val/train shared parents ['115']
  test/train shared parents []
   parent 52 cases 1074 - 1095 n 22
   parent 115 cases 2161 - 2170 n 10
  test cases whose parent appears nowhere else: 1073 of 1093
Weidner train from 2159
  parents: test 43 val 43 train 343
  test/val shared parents ['52']
  val/train shared parents ['114']
  test/train shared parents []
max test parent id 52
reserved six test parents case ranges: {'100': (1950, 1973), '102': (1974, 1993),
 '128': (2353, 2378), '150': (2756, 2781), '279': (5117, 5144), '477': (8585, 8612)}
```

## parent_dup_check.py (wall coordinates only)

```
cases 90 parents 30 mean RMS radius (m) 0.00419
centered Chamfer (units of mean RMS radius)
  within-parent siblings: n 90 min 0.025 median 0.067 max 0.478
  cross-parent pairs:     n 3915 min 0.025 p1 0.173 p5 0.210 median 0.316
closest parent pairs (min over 9 variant pairs)
  parents 185-186  min 0.025  median 0.077  raw-frame min 0.020
  parents 453-502  min 0.127  median 0.145  raw-frame min 0.733
  parents 186-584  min 0.147  median 0.432  raw-frame min 18.943
  parents 453-536  min 0.152  median 0.344  raw-frame min 5.430
  parents 425-502  min 0.153  median 0.201  raw-frame min 4.312
  parents 477-502  min 0.153  median 0.193  raw-frame min 1.927  (test parent 477)
nearest other parent for each reserved-test parent:
  100 -> 371 at 0.173   102 -> 502 at 0.196   128 -> 528 at 0.222
  150 -> 282 at 0.154   279 -> 194 at 0.236   477 -> 502 at 0.153
closest parent pairs in the RAW (uncentered) frame:
  parents 185-186 raw-frame min 0.020 centered min 0.025
  parents 258-371 raw-frame min 0.368 centered min 0.216
raw-frame within-parent siblings: median 0.050
```

The script's "within-parent max" of 0.478 comes from a few sibling pairs that
differ strongly, so the sibling median is the useful reference.

## peek_member.py on batch_1-10.zip, 7.zip, 7/0.20/0.20_wall.vtp

```
member 7/0.20/0.20_wall.vtp bytes 924559
<Piece NumberOfPoints='10184' NumberOfPolys='5097'>
<DataArray type='Float32' Name='p' format='binary'>
<DataArray type='Float32' Name='U' NumberOfComponents='3' format='binary'>
<DataArray type='Float32' Name='wallShearStress' NumberOfComponents='3' format='binary'>
```

Each per-case archive holds 30 time-step folders, each with `internal.vtu`
(about 14 MB compressed) and `wall.vtp` (about 0.43 MB compressed).

## Fold 3 preflight log, last line

```
src.abgatr_anchors.AmbiguousAnchorSelection: Ambiguous geometry FPS step 214:
maximum score gap 3.9204017809879588e-10 <= 4.2835223633854848e-10 (relative
tolerance 1e-10); no row-index or coordinate-axis tie breaking is allowed
```

## Error anatomy, 54 validation cases of folds 0 to 2 (development parents)

Parent-macro, columns fold 0 | fold 1 | fold 2 | all 18 parents.

```
err                          0.6088  0.5482  0.7020 | 0.6197 (sd 0.1186)
zero                         1.0000  1.0000  1.0000 | 1.0000
const_trainmean              1.0018  1.0048  0.9925 | 0.9997
err after best rescale       0.6013  0.5369  0.6421 | 0.5934
cos_point_mean               0.6890  0.7124  0.6284 | 0.6766
cos_energy_weighted          0.8354  0.8748  0.8166 | 0.8422
share_mag                    0.5123  0.5720  0.4160 | 0.5001
share_dir                    0.4877  0.4280  0.5840 | 0.4999
err_speed_only               0.4232  0.4082  0.4494 | 0.4270
err_if_true_speed_pred_dir   0.5482  0.4655  0.5974 | 0.5370
top10_share_sqerr            0.3035  0.3737  0.2173 | 0.2982
top10_speed_ratio            0.6681  0.6603  0.8546 | 0.7277
bottom50_share_sqerr         0.1344  0.1319  0.1773 | 0.1479
bottom50_share_true_energy   0.0355  0.0298  0.0285 | 0.0312
```

Retrieval on fold 0, best-fit rotation between the retrieved and true fields:
parent 186 retrieving parent 185 needs 0 to 1 degree; every other match needs
22 to 178 degrees. Parent-macro retrieval error 124.4%; with an oracle rotation
and rescale it is still 88.9%.

## Per-parent final-checkpoint error, folds 0 to 2

```
fold 0: 107 63.1 | 186 41.9 | 282 71.3 | 341 57.4 | 453 58.8 | 502 72.8
fold 1:  88 64.1 | 125 62.5 | 156 70.0 | 185 43.7 | 371 55.5 | 528 33.1
fold 2:  62 73.3 | 201 68.8 | 226 70.3 | 425 69.3 | 536 75.1 | 584 64.3
```
