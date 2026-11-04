# Training-parent data audit

Gate passed: **False**. Only training targets were opened: 54 geometries / 18 parents.

All checked interior rows preserve XYZ, pressure and velocity together under the stored sampling indices; boundary arrays and source hashes are checked in full.

Source/processing consistency: **True**. Active volume-domain validation: **False**. This validates sampling-domain membership, not the independent accuracy of CFD fields.

## Detailed source checks

| Case | Raw zero points | Raw points | Native VTU fields exact | Zero points unused by cells | Used zero points on native boundary |
|---|---:|---:|---|---:|---:|
| 3518 | 14464 | 114068 | True | 7803 | 6661 |
| 6696 | 21352 | 178498 | True | 11309 | 10043 |
| 9555 | 33836 | 296750 | True | 17951 | 15885 |

## Cautions

- Original internal VTU exports contain unused points that belong to no volume cell, with exact-zero velocity. Source consistency passes, but treating every exported point as a CFD-volume prediction target is not physically validated. Any correction must use source mesh connectivity in a separately versioned dataset; no automatic zero removal was performed.
- Inlet flux supports rho=1050 kg/m3. Existing local Re uses rho=1060 (0.9524% larger); no constants or labels were changed. Viscosity remains a local assumption.
- Exact-zero point velocities originate in released fields; no zeros were removed. Source agreement alone does not prove CFD or interpolation validity.
- Boundary distances here are to vertices, not exact distances to triangle surfaces.
- Stored WSS is reconstructed from velocity and is not independently validated; exclude it from this velocity-only claim.
- Parent IDs identify released base anatomies, not independently verified unique patients.

## Blockers

- {'scope': 'next_physical_velocity_experiment', 'error': 'Prepared interior targets include exact-zero exported points unused by any volume cell. Freeze and apply a geometry-only volume-connectivity policy to a new dataset before parent training.'}

Full values, source hashes, source URLs, and selection rule are in `data_audit.json` and `data_audit_vtu_acquisition*.json`.
