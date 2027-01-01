"""Run disjoint embedding workers on one GPU, with serialized OOM retries."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

OPS_DIR = Path(__file__).resolve().parent
REPO = OPS_DIR.parents[2]
ROOT = Path(os.environ.get("ROOT", Path.home()))


def atlas_root(root):
    return Path(os.environ.get("ATLAS_ROOT", root / "ATLAS"))


def atomic_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def requested_systems(source, available_only=False):
    rows = {}
    for split in ("train", "eval", "test"):
        with (atlas_root(ROOT) / f"atlas_{split}.csv").open() as f:
            rows.update({r["name"]: r for r in csv.DictReader(f)})
    names = sorted(rows, key=lambda name: (len(rows[name]["seqres"]), name))
    if available_only:
        names = [name for name in names if (atlas_root(ROOT) / "downloads/ATLAS" / name / "protein/.complete").exists()]
    return names



def partition(names, workers):
    return [names[i::workers] for i in range(min(workers, len(names)))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=("atlas",))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--available-only", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--benchmark-dir", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    expected = requested_systems(args.source, args.available_only)
    if args.manifest:
        names = json.loads(args.manifest.read_text())
        if len(names) != len(set(names)) or set(names) - set(expected):
            parser.error("Manifest must contain unique, known system names")
        expected = names
    if not expected:
        parser.error("No systems available")
    work = args.benchmark_dir or ROOT / "state" / f"{args.source}_encode"
    work.mkdir(parents=True, exist_ok=True)
    lock = (work / "encode.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (work / "complete").unlink(missing_ok=True)
    run_dir = work / "workers" / f"{int(time.time())}-{os.getpid()}"
    run_dir.mkdir(parents=True)
    output = (work / "embeddings") if args.benchmark_dir else atlas_root(ROOT) / "embeddings"
    output.mkdir(parents=True, exist_ok=True)
    groups = partition(expected, args.workers)
    # Reserve half of device memory across workers; a system that exceeds its
    # share is retried with the whole device once all concurrent workers exit.
    fraction = 0.5 / len(groups) if len(groups) > 1 else 0
    records = {}
    previous = work / "report.json"
    if previous.exists():
        records = json.loads(previous.read_text()).get("systems", {})
    # A previous report is not proof of a valid file in this run. Workers must
    # revalidate cached tensors before a crashed worker can count as complete.
    records = {name: {**records.get(name, {}), "status": "pending"} for name in expected}
    processes = []
    worker_dirs = []
    logs = []

    def report():
        for folder in worker_dirs:
            path = folder / "report.json"
            if path.exists():
                records.update(json.loads(path.read_text())["systems"])
        counts = {}
        for name in expected:
            state = records[name]["status"]
            counts[state] = counts.get(state, 0) + 1
        atomic_json(work / "report.json", {"source": args.source, "expected": len(expected), "counts": counts, "updated": time.time(), "workers": len(groups), "run_dir": str(run_dir), "systems": records})
        return counts

    def launch(names, label, memory_fraction):
        folder = run_dir / label
        folder.mkdir()
        manifest = folder / "manifest.json"
        atomic_json(manifest, names)
        command = [sys.executable, "-u", str(OPS_DIR / "encode.py"), args.source, "--manifest", str(manifest), "--work-dir", str(folder), "--output-dir", str(output), "--memory-fraction", str(memory_fraction), "--batch-systems", "16"]
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        log = (folder / "worker.log").open("a")
        logs.append(log)
        process = subprocess.Popen(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        processes.append(process)
        worker_dirs.append(folder)
        print(f"Started {label}: pid={process.pid}, systems={len(names)}, memory_fraction={memory_fraction}", flush=True)
        return process

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Stopping coordinator on signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    try:
        for i, group in enumerate(groups):
            launch(group, f"worker-{i}", fraction)
        report()
        while any(process.poll() is None for process in processes):
            time.sleep(5)
            report()
        report()
        oom = [name for name, result in records.items() if result.get("status") == "failed" and ("out of memory" in result.get("error", "").lower() or "OutOfMemoryError" in result.get("error", ""))]
        if oom and len(groups) > 1:
            print(f"Retrying {len(oom)} memory-limited systems with one worker", flush=True)
            process = launch(oom, "memory-retry", 0)
            while process.poll() is None:
                time.sleep(5)
                report()
        counts = report()
        failed = [name for name in expected if records[name]["status"] not in {"ready", "excluded"}]
        print(f"Finished: {counts}", flush=True)
        if failed:
            raise SystemExit(f"{len(failed)} systems need attention; see {work / 'report.json'}")
        if not args.available_only and not args.manifest and not args.benchmark_dir:
            (work / "complete").touch()
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
