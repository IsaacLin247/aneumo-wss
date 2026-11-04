#!/usr/bin/env python3
"""Audit selector coverage and positive inlet scales on TRAIN/VAL only.

Uses the actual evaluation tensor builder and the fixed TRAIN-fitted reference
normalizer. Loading samples also validates their solution fields, but no model,
accuracy score, optimizer, or final-test fields are used here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


MANIFEST_SHA = '97cc32aacf7e57804d711ba5a02cdcfa61a12b9e1aabd855c91567158594de6d'
CHECKPOINT_SHA = 'a64d1f3518ca73555052f7b83e68947407e2808928d1a2e2e3b9f6ab4c0f153b'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo-root', 'manifest', 'reference-run', 'output'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    repo, manifest_path, run, output = [Path(value).resolve() for value in
        (args.repo_root, args.manifest, args.reference_run, args.output)]
    if output.exists():
        raise FileExistsError(output)
    sys.path.insert(0, str(repo))
    from scripts.run_parent_queue import _source_hashes, load_benchmark
    from scripts.run_parent_fit_gate import load_row
    from src.abgatr_anchors import geometry_fps_indices, geometry_fps_provenance
    from src.dataset import Normalizer, build_tensors
    from src.train_gen import _tensor_options

    if sha(manifest_path) != MANIFEST_SHA or sha(run / 'best.pt') != CHECKPOINT_SHA:
        raise ValueError('Audit requires the frozen manifest and first nearest confirmation')
    sources = _source_hashes(repo)
    manifest = load_benchmark(manifest_path)
    rows = [row for row in manifest['rows'] if row['partition'] in ('train', 'val')]
    if ([sum(row['partition'] == role for row in rows) for role in ('train', 'val')] != [54, 18]
            or len({(row['partition'], row['case_id']) for row in rows}) != 72):
        raise ValueError('Require exactly 54 TRAIN and 18 VAL cases')
    checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    cfg = json.loads((run / 'config.json').read_text())
    if checkpoint['cfg'] != cfg or cfg['train']['field_norm'] != 'global':
        raise ValueError('Reference config/checkpoint mismatch')
    norm = Normalizer()
    for key, value in checkpoint['norm'].items():
        setattr(norm, key, np.asarray(value, dtype=checkpoint['norm_dtypes'].get(key))
                if isinstance(value, list) else value)
    del checkpoint
    start = time.time()
    records = []
    output.parent.mkdir(parents=True, exist_ok=True)
    for row in rows:
        record = {key: row[key] for key in ('case_id', 'parent_id', 'partition')}
        record['source_sha256'] = row['sha256']
        case_start = time.time()
        try:
            sample = load_row(row, ('train', 'val'))
            speed = float(np.linalg.norm(sample['inlet'][:, 4:7], axis=1).mean())
            if not np.isfinite(speed) or speed <= 0:
                raise ValueError('Inlet speed must be finite and positive')
            record['inlet_speed_mps'] = speed
            batch = build_tensors(sample, norm, device=torch.device(args.device), **_tensor_options(cfg))
            record['regions'] = {}
            for region, mask in (('volume', 'interior_mask'), ('surface', 'wall_mask')):
                positions = batch['abgatr_pos'][batch[mask]]
                selected = geometry_fps_indices(positions, cfg['model'][region + '_anchors'])
                indices = selected.cpu().numpy().astype('<i8')
                record['regions'][region] = {'points': len(positions), 'anchors': len(indices),
                    'ordered_indices_sha256': hashlib.sha256(indices.tobytes()).hexdigest()}
            record['passed'] = True
            del sample, batch
        except Exception as exc:
            record.update(passed=False, error_type=type(exc).__name__, error=str(exc))
        record['wall_s'] = time.time() - case_start
        records.append(record)
        print(json.dumps(record, allow_nan=False), flush=True)
    if _source_hashes(repo) != sources:
        raise RuntimeError('Scientific source changed during coverage audit')
    artifacts = {str(path): sha(path) for path in
        (Path(__file__).resolve(), manifest_path, run / 'best.pt', run / 'config.json',
         repo / 'configs/abgatr_geometry_fps.yaml')}
    result = {'schema_version': 1, 'kind': 'abgatr_geometry_anchor_coverage',
        'status': 'complete', 'passed': all(row['passed'] for row in records),
        'source_sha256': sources, 'manifest_sha256': MANIFEST_SHA,
        'artifact_sha256': artifacts, 'checkpoint_sha256': CHECKPOINT_SHA,
        'test_evaluations': 0, 'test_fields_loaded': 0, 'model_forwards': 0, 'optimizer_updates': 0,
        'selector': geometry_fps_provenance(), 'case_records': records, 'wall_s': time.time() - start,
        'scope': 'Actual full-cloud evaluation coordinates for all 54 TRAIN and 18 VAL cases; no accuracy scores. Target scaling does not affect anchor coordinates.',
        'inlet_scale_formula': 'mean(norm(inlet[:,4:7],axis=1)) + 1e-9; record excludes epsilon'}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
