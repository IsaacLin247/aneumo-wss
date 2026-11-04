# Independent repaired-data verification

All checks passed. This verification performed no remote writes and loaded no held-out target arrays. The native VTK reader explicitly disabled point and cell fields; only geometry and connectivity were used for the independent mask check.

## Complete geometry inventory

The 90 source volumes contain 17,503,563 exported points. The geometry-only rule retains 16,394,984 vertices incident to a 3-D cell and excludes 1,108,579 unused vertices (6.3334%). All native cells in this cohort are three-dimensional.

For every case, the independent verifier matched the native size, CRC and SHA256; recomputed the active mask; checked its stored hash; verified the 30,000 sampled source indices against the fixed sampling rule; and matched the processed NPZ hash to the frozen manifest. It did not import the preprocessing implementation.

All original parent/case/flow partition identities and all six frozen diversity subset selections remain unchanged. Local backups match all 90 main NPZs, 324 subset files, and six critical metadata records.

Native acquisition used 1,837,578,879 requested bytes against the 2 GiB (2,147,483,648-byte) cap, including the earlier local requests, initial three-case audit and cloud probe. The remaining allowance is 309,904,769 bytes.

## Detailed training cases

| Training case | Unused source vertices removed | Zero-velocity vertices retained in active source geometry | Exact-coordinate conflict floor before correction | After correction |
|---|---:|---:|---:|---:|
| 3518 | 7,803 | 6,661 | 0.914% | 0.000% |
| 6696 | 11,309 | 10,043 | 0.403% | 0.000% |
| 9555 | 17,951 | 15,885 | 0.881% | 0.000% |

All retained zero-velocity vertices in these three cases lie on the native volume boundary. None of the inspected wall or inlet polygon vertices are unused. The rule filters by volume-cell connectivity, never by velocity magnitude.

The conflict floor applies only to deterministic pointwise coordinate-to-velocity prediction; a model using additional index or context information is outside that statement. These sub-1% floors do not explain the previous large model errors.

The repaired dataset passes the separate source-field/processing audit on all 54 training cases. This supports proceeding with implementation and fitting diagnostics; it does not establish CFD accuracy, a WSS reference, or successful model generalization.

Machine-readable checks are in `independent_data_verification_20261005.json` and `independent_local_backup_verification_20261005.json`. The 54-case training-field audit is in `data_audit.json`.

The three completed fitting gates also record the same corrected training file: case 4698, parent 258, condition 0.001, SHA256 `b4c6808a603392b52a67dd4e2046a6fa45cefcbff49404e53ebaca813c05240e`. Their manifest and inventory hashes match the independently verified dataset. This establishes input-file parity, not equivalence of model transforms or optimization.
