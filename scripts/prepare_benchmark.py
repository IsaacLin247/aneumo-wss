"""Freeze an inventory or prepare an evidence-backed, group-disjoint benchmark.

Examples::

  python scripts/prepare_benchmark.py --dataset-root working_set \
      --inventory-only --output benchmarks/inventory.json
  python scripts/prepare_benchmark.py --dataset-root working_set \
      --mapping-csv parents.csv --split-json groups.json \
      --output benchmarks/parent_v1.json

Parent CSV: case_id,parent_id,ancestry_evidence. Evidence must identify the
authoritative source, version and mapping basis; an inferred shape family is not
parent ancestry. Diagnostic CSV: case_id,group_id,group_evidence; select explicitly
with --mode geometry_cluster_diagnostic. Split JSON contains exactly three
nonempty lists of group IDs: train, val, test. No automatic ancestry inference or
random split occurs. All local NPZ files/conditions are included and hashed.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.benchmark import (BenchmarkError, MODES, build_benchmark,
                           inventory_dataset, write_benchmark)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=MODES, default="parent_exclusive")
    parser.add_argument("--mapping-csv")
    parser.add_argument("--split-json")
    parser.add_argument("--conditions", help="Comma-separated expected conditions; omissions fail")
    parser.add_argument("--inventory-only", action="store_true",
                        help="Freeze files without claiming ancestry or a trainable split")
    args = parser.parse_args(argv)
    conditions = args.conditions.split(",") if args.conditions else None
    if args.inventory_only and (args.mapping_csv or args.split_json):
        parser.error("--inventory-only cannot be combined with mapping or split inputs")
    if not args.inventory_only and (not args.mapping_csv or not args.split_json):
        parser.error("A benchmark requires --mapping-csv and --split-json; use --inventory-only to audit readiness")
    try:
        if args.inventory_only:
            manifest = inventory_dataset(args.dataset_root, conditions=conditions)
        else:
            manifest = build_benchmark(args.dataset_root, args.mapping_csv, args.split_json,
                                       mode=args.mode, conditions=conditions)
        path = write_benchmark(manifest, args.output)
    except (BenchmarkError, OSError, json.JSONDecodeError) as exc:
        parser.exit(2, f"Benchmark preparation failed: {exc}\n")
    print(json.dumps({"output": str(path), "kind": manifest["kind"],
                      "mode": manifest.get("mode"), "samples": len(manifest["rows"]),
                      "cases": len({row["case_id"] for row in manifest["rows"]}),
                      "partitions": dict(Counter(row.get("partition") or "unassigned" for row in manifest["rows"])),
                      "inventory_sha256": manifest["inventory_sha256"],
                      "readiness_blockers": manifest.get("readiness_blockers", [])}, indent=2))


if __name__ == "__main__":
    main()
