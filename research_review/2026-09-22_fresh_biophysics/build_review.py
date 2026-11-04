"""Assemble the source register and check local review links; no scientific tests."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
REQUIRED = {"id", "title", "year", "status", "url", "access_level", "claim", "route"}
GROUPS = {
    "sources_root.json": "Vascular systems, general methods, and official criteria",
    "sources_stochastic.json": "Stochastic and molecular biophysics",
    "sources_tissue.json": "Tissue, electrical measurements, and inverse problems",
    "sources_active.json": "Active matter, microbial systems, and metabolism",
    "sources_immune.json": "Additional coverage: immunity, mechanics, and calcium",
    "sources_energy.json": "Additional coverage: energetics, plants, and evolution",
    "sources_mechanochemistry.json": "Additional coverage: motors, translation, and resource allocation",
}


def main() -> None:
    records = []
    groups = []
    for filename, heading in GROUPS.items():
        path = ROOT / "evidence" / filename
        if not path.exists():
            continue
        entries = json.loads(path.read_text())
        assert isinstance(entries, list), filename
        for entry in entries:
            assert not (REQUIRED - entry.keys()), (filename, entry.get("id"), REQUIRED - entry.keys())
            assert urlparse(entry["url"]).scheme in {"https", "http"}, entry["id"]
            records.append({**entry, "registry": str(path.relative_to(ROOT))})
        groups.append((heading, entries))
    identifiers = [entry["id"] for entry in records]
    assert len(set(identifiers)) == len(identifiers), "Duplicate source IDs"
    url_counts = Counter(entry["url"] for entry in records)
    header = [
        "# Annotated source register",
        "",
        "Review cutoff: 22 September 2026. See [search protocol](SEARCH_PROTOCOL.md) for scope and limitations.",
        "",
        f"**{len(records)} selected source records; {len(url_counts)} distinct exact URLs.** These are not counts of independent papers read in full. A work can have separate paper, code and dataset records or occur in more than one domain. Exact-URL deduplication does not merge versions, DOI redirects, author manuscripts or companion deposits. All records are retained below so their different uses remain visible.",
        "",
        "Publication status and inspection depth are recorded per item. Abstract/indexed-excerpt screening establishes much less than method, proof, code or data reproduction. Reported results remain the authors' claims. Source records also include official competition/editorial pages; these are not scientific papers.",
        "",
        "The machine-readable combined records are in [sources.json](sources.json). Per-domain originals and search logs are in `evidence/`.",
        "",
    ]
    lines = header
    for heading, entries in groups:
        lines.extend([f"## {heading}", ""])
        for entry in entries:
            title = str(entry["title"]).replace("[", "\\[").replace("]", "\\]")
            lines.extend([
                f"### {entry['id']}. [{title}]({entry['url']})",
                "",
                f"- **Year/status:** {entry['year']}; {entry['status']}",
                f"- **Inspected:** {entry['access_level']}",
                f"- **Use in review:** {entry['claim']}",
                f"- **Route:** {entry['route']}",
                "",
            ])
    (ROOT / "SOURCES.md").write_text("\n".join(lines))
    (ROOT / "sources.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")

    parts = [
        "REVIEW.md", "evidence/vascular_methods.md", "evidence/stochastic_molecular.md",
        "evidence/tissue_inverse.md", "evidence/active_ecological.md",
        "evidence/coverage_immune_mechanics.md", "evidence/coverage_energy_evolution.md",
        "evidence/coverage_mechanochemistry.md", "SEARCH_PROTOCOL.md", "SOURCES.md",
    ]
    part_anchors = {(ROOT / name).resolve(): f"part-{i + 1}" for i, name in enumerate(parts)}
    combined = []
    for name in parts:
        path = ROOT / name
        if not path.exists():
            continue

        def combined_link(match: re.Match[str]) -> str:
            target = match.group(1).strip().strip("<>")
            parsed = urlparse(target)
            if parsed.scheme or target.startswith("#"):
                return match.group(0)
            original = Path(unquote(parsed.path))
            if not original.is_absolute():
                original = path.parent / original
            original = original.resolve()
            if original in part_anchors:
                return f"](#{part_anchors[original]})"
            try:
                target = original.relative_to(ROOT).as_posix()
            except ValueError:
                target = original.as_posix()
            return f"]({target})"

        body = re.sub(r"\]\(([^\n]+?)\)", combined_link, path.read_text())
        combined.extend([f'<a id="{part_anchors[path.resolve()]}"></a>', "", body, ""])
    (ROOT / "COMPLETE_REVIEW.md").write_text("\n".join(combined))
    pandoc = shutil.which("pandoc")
    if pandoc:
        subprocess.run([
            pandoc, str(ROOT / "COMPLETE_REVIEW.md"), "--standalone", "--toc", "--toc-depth=2",
            "--metadata", "pagetitle=Physics-informed biophysics research review — 22 September 2026",
            f"--include-in-header={ROOT / 'review-style.html'}",
            "-o", str(ROOT / "COMPLETE_REVIEW.html"),
        ], check=True)

    missing_links = []
    for path in sorted(ROOT.rglob("*.md")):
        for target in re.findall(r"\]\(([^\n]+?)\)", path.read_text()):
            target = target.strip().strip("<>")
            parsed = urlparse(target)
            if parsed.scheme or target.startswith("#"):
                continue
            destination = Path(unquote(parsed.path))
            if not destination.is_absolute():
                destination = path.parent / destination
            if not destination.exists():
                missing_links.append({"file": str(path.relative_to(ROOT)), "target": target})
    manifest = {
        "cutoff": "2026-09-22",
        "source_records": len(records),
        "distinct_exact_urls": len(url_counts),
        "registry_counts": {heading: len(entries) for heading, entries in groups},
        "checks": {
            "source_schema": "passed",
            "unique_source_ids": "passed",
            "local_markdown_targets": "passed" if not missing_links else "failed",
            "missing_targets": missing_links,
        },
        "scientific_validation": "Literature/data-manifest review only. No new model training, numerical baseline reproduction, biological experiment, or statistical validation was performed.",
        "files": {},
    }
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and path.suffix in {".md", ".json", ".py", ".html"} and path.name != "REVIEW_MANIFEST.json":
            data = path.read_bytes()
            manifest["files"][str(path.relative_to(ROOT))] = {
                "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()
            }
    (ROOT / "REVIEW_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "files"}, indent=2))
    if missing_links:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
