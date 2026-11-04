"""Fetch only frozen selected ZIP members; reject ignored ranges and bad CRCs.

Usage: python fetch_selected_npy.py --output-root /new/path/raw
The default network budget is 2 GiB including retries. Existing files are reused
only after checking size and CRC against the frozen ZIP central directory.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path, PurePosixPath
import struct
import threading
import time
import urllib.request
import zlib


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--kind", choices=("npy", "wall-vtp", "inlet-vtp"), default="npy")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-network-bytes", type=int, default=2 * 1024**3)
    args = parser.parse_args()
    plan_path = args.plan or HERE / ("provisional_acquisition_plan.json" if args.kind == "npy"
                                  else args.kind.replace("-", "_") + "_acquisition_plan.json")
    plan = json.loads(plan_path.read_text())
    members = plan["members"]
    archive_meta = {name: json.loads((HERE / ("archive_" + name[:-4] + "_directory.json")).read_text())
                    for name in plan["requested_archives"]}
    expected_members = 360 if args.kind == "npy" else 90
    if len(members) != expected_members or len({x["case_id"] for x in members}) != 90:
        raise ValueError("Frozen cohort has the wrong case/member count")
    if plan["download_compressed_bytes"] > args.max_network_bytes:
        raise ValueError("Frozen selection exceeds the network budget")
    output = Path(args.output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    totals = {"network_bytes": 0, "requested_bytes": 0, "requests": 0}
    failures, records = [], []
    started = time.time()

    def fetch(archive, start, length):
        end = start + length - 1
        size = archive_meta[archive]["archive_bytes"]
        if not 0 <= start <= end < size or length > 128 * 1024**2:
            raise ValueError("Range outside archive or exceeds per-request bound")
        url = ("https://huggingface.co/datasets/SAIS-Life-Science/Aneumo/resolve/"
               + plan["hf_revision"] + "/" + archive + f"?selected_range={start}-{end}")
        last = None
        for attempt in range(3):
            with lock:
                if totals["requested_bytes"] + length > args.max_network_bytes:
                    raise ValueError("Network budget exhausted; refusing another request")
                totals["requested_bytes"] += length
                totals["requests"] += 1
            request = urllib.request.Request(url, headers={
                "Range": f"bytes={start}-{end}",
                "User-Agent": "Aneumo-parent-metadata-audit/1.0",
            })
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    expected = f"bytes {start}-{end}/{size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Server ignored or changed requested byte range")
                    data = response.read(length + 1)
                    with lock:
                        totals["network_bytes"] += len(data)
                    if len(data) != length:
                        raise ValueError("Range response length mismatch")
                    return data
            except ValueError:
                raise
            except Exception as exc:
                last = exc
                time.sleep(attempt + 1)
        raise RuntimeError(f"Range retrieval failed after three attempts: {type(last).__name__}")

    def verified_record(member, data, reused):
        if len(data) != member["uncompressed_bytes"]:
            raise ValueError("Uncompressed member size differs from frozen ZIP directory")
        if zlib.crc32(data) & 0xFFFFFFFF != member["crc32"]:
            raise ValueError("Member CRC32 differs from frozen ZIP directory")
        if args.kind == "npy" and not data.startswith(b"\x93NUMPY"):
            raise ValueError("Selected member is not an NPY file")
        if args.kind != "npy" and b"<VTKFile" not in data[:1024]:
            raise ValueError("Selected member is not a VTK XML file")
        return dict(member, sha256=hashlib.sha256(data).hexdigest(),
                    source_revision=plan["hf_revision"],
                    source_archive_lfs_sha256=archive_meta[member["archive"]]["source_lfs_sha256"],
                    source_url=("https://huggingface.co/datasets/SAIS-Life-Science/Aneumo/resolve/"
                                + plan["hf_revision"] + "/" + member["archive"]),
                    reused_verified_file=reused)

    def download(member):
        parts = PurePosixPath(member["name"])
        if parts.is_absolute() or ".." in parts.parts or len(parts.parts) != 4:
            raise ValueError("Unsafe or unexpected member path")
        expected_name = str(parts)
        region_dir = "npy" if args.kind == "npy" else "VTK"
        if parts.parts[:3] != (member["case_id"], region_dir, "m=0.001"):
            raise ValueError("Member falls outside the frozen case/condition selection")
        if args.kind != "npy" and parts.name != args.kind.split("-")[0] + ".vtp":
            raise ValueError("VTP selection contains an unexpected filename")
        destination = output.joinpath(*parts.parts)
        if destination.exists():
            return verified_record(member, destination.read_bytes(), True)
        offset = member["header_offset"]
        header = fetch(member["archive"], offset, 30)
        h = struct.unpack("<4s5H3I2H", header)
        if h[0] != b"PK\x03\x04" or h[2] & 1 or h[3] != member["compression"]:
            raise ValueError("Local ZIP header disagrees with frozen member")
        name_len, extra_len = h[-2:]
        body = fetch(member["archive"], offset + 30,
                     name_len + extra_len + member["compressed_bytes"])
        actual_name = body[:name_len].decode("utf-8" if h[2] & 2048 else "cp437")
        if actual_name != expected_name:
            raise ValueError("Local ZIP filename differs from frozen directory")
        compressed = body[name_len + extra_len:]
        if member["compression"] == 8:
            inflater = zlib.decompressobj(-15)
            data = inflater.decompress(compressed, member["uncompressed_bytes"] + 1)
            if not inflater.eof or inflater.unconsumed_tail or inflater.unused_data:
                raise ValueError("Malformed or oversized deflate stream")
        elif member["compression"] == 0:
            data = compressed
        else:
            raise ValueError("Unsupported ZIP compression")
        record = verified_record(member, data, False)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".partial")
        partial.write_bytes(data)
        partial.replace(destination)
        return record

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(download, member): member for member in members}
        for future in concurrent.futures.as_completed(pending):
            try:
                records.append(future.result())
            except Exception as exc:
                failures.append({"name": pending[future]["name"], "error": str(exc)})
            if (len(records) + len(failures)) % 24 == 0:
                print(json.dumps({"verified": len(records), "failed": len(failures),
                                  "network_bytes": totals["network_bytes"],
                                  "elapsed_seconds": round(time.time() - started, 1)}), flush=True)
    report = {"source_revision": plan["hf_revision"], "plan_sha256": hashlib.sha256(
        plan_path.read_bytes()).hexdigest(),
        "output_root": str(output), "complete": len(records) == len(members) and not failures,
        "verified_files": sorted(records, key=lambda x: x["name"]), "failures": failures,
        "network": totals, "elapsed_seconds": time.time() - started}
    report_name = ("raw_acquisition_manifest.json" if args.kind == "npy"
                   else args.kind.split("-")[0] + "_acquisition_manifest.json")
    (output.parent / report_name).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("verified_files",)}, indent=2), flush=True)
    if not report["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
