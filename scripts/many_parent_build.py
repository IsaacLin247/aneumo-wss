"""Many-parent dataset build (cross-family generalization data, 2026-08-30).

Aneumo's 10,660 cases are ~25-consecutive-ID morphs of 427 real parent aneurysms, so
consecutive IDs buy almost no shape diversity. This driver downloads 40-case archives whose
START IDs are spread across the whole 1..10,641 range (each archive ≈ 2 distinct parents),
keeps only 6 cases per archive (3 from each parent half-block), selectively extracts just the
npy + VTK members for our 3 viscosity conditions, generates WSS labels, and builds working-set
npz — then deletes the zip. Resumable per-archive via flag files. Pure Python (Windows-safe).

Run from the repo root:  python scripts/many_parent_build.py
"""
import os, sys, subprocess, time, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
EXTR = os.path.join(DATA, "extracted")
FLAGS = os.path.join(ROOT, "runs")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ZIP_STARTS = [401, 1201, 2001, 2801, 3601, 4401, 5201, 6001, 6801, 7601, 8401, 9201, 10001,
              # second wave (2026-09-02): +15 archives -> ~+30 parents (~56 total)
              801, 1601, 2401, 3201, 4001, 4801, 5601, 6401, 7201, 8001, 8801, 9601,
              10201, 10401, 10601]
OFFSETS = [2, 8, 14, 22, 28, 34]          # 6 cases/zip: 3 per parent half-block
CONDS = ["0.001", "0.0035", "0.004"]
PY = sys.executable


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download(zname, dest):
    from huggingface_hub import hf_hub_download
    for a in range(4):
        try:
            hf_hub_download(repo_id="SAIS-Life-Science/Aneumo", repo_type="dataset",
                            filename=zname, local_dir=dest, force_download=(a > 0))
            return True
        except Exception as e:  # noqa: BLE001
            log(f"  retry {a} {zname}: {type(e).__name__} {str(e)[:90]}")
            time.sleep(15)
    return False


def extract_cases(zpath, cases):
    """Extract only npy/ + VTK/ members of our conditions for the chosen cases."""
    prefixes = tuple(f"{c}/{sub}/m={m}/" for c in cases for m in CONDS
                     for sub in ("npy", "VTK"))
    with zipfile.ZipFile(zpath) as z:
        members = [n for n in z.namelist() if n.startswith(prefixes)]
        log(f"  extracting {len(members)} members for cases {cases}")
        for n in members:
            z.extract(n, EXTR)
    return len(members)


def main():
    os.makedirs(EXTR, exist_ok=True)
    os.makedirs(FLAGS, exist_ok=True)
    for start in ZIP_STARTS:
        flag = os.path.join(FLAGS, f"mp_{start}.flag")
        if os.path.exists(flag):
            log(f"zip {start}: already done, skip")
            continue
        cases = [str(start + o) for o in OFFSETS]
        zname = f"{start}.zip"
        log(f"zip {start}: downloading {zname} ...")
        if not download(zname, DATA):
            log(f"zip {start}: DOWNLOAD FAILED, moving on")
            continue
        zpath = os.path.join(DATA, zname)
        try:
            n = extract_cases(zpath, cases)
        finally:
            try:
                os.remove(zpath)
            except OSError:
                pass
        if n == 0:
            log(f"zip {start}: NO MEMBERS MATCHED (layout changed?), moving on")
            continue
        cl = ",".join(cases)
        log(f"zip {start}: generating WSS for {cl}")
        r1 = subprocess.run([PY, os.path.join(ROOT, "scripts", "generate_wss.py"),
                             "--cases", cl, "--conds", ",".join(CONDS), "--workers", "6"],
                            cwd=ROOT).returncode
        log(f"zip {start}: building working-set npz (wss rc={r1})")
        r2 = subprocess.run([PY, os.path.join(ROOT, "scripts", "build_working_set.py"),
                             "--cases", cl, "--skip-existing"], cwd=ROOT).returncode
        if r1 == 0 and r2 == 0:
            open(flag, "w").write("done")
            log(f"zip {start}: DONE")
        else:
            log(f"zip {start}: PARTIAL (wss={r1}, build={r2}) — no flag, will retry on rerun")
    import glob
    n = len(glob.glob(os.path.join(ROOT, "working_set", "*.npz")))
    log(f"ALL DONE: working_set now has {n} npz ({n // 3} geometries)")


if __name__ == "__main__":
    main()
