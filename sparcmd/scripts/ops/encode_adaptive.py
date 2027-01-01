"""Persistent worker pool targeting device memory use, with OOM backoff."""
import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from encode_parallel import OPS_DIR, ROOT, REPO, atlas_root, atomic_json, requested_systems
from work_queue import WorkQueue
from msa_queue import resolve_waiting

GIB = 2**30


def enforce_retirement(worker, now, grace=30):
    """Native CPU calls can prevent Python's SIGTERM handler from running."""
    requested = worker.get("retire_started")
    if requested is not None and now - requested >= grace and worker["process"].poll() is None and not worker.get("force_killed"):
        worker["process"].kill()
        worker["force_killed"] = True
        return True
    return False


def gpu_memory():
    result = subprocess.run(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0"), "--query-gpu=memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=10)
    total, used, utilization = map(float, result.stdout.strip().split(","))
    processes = subprocess.run(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0"), "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    process_used = {}
    if processes.returncode == 0:
        for line in processes.stdout.splitlines():
            pid, memory = line.split(",")
            if memory.strip().isdigit():
                process_used[int(pid)] = int(memory) * 2**20
    return {"total": int(total * 2**20), "used": int(used * 2**20), "utilization": utilization, "process_used": process_used}


def allocation_fraction(total, used, reserved, worker_count, target):
    external = max(0, used - reserved)
    budget = max(0, total * target - external - 2 * GIB)
    return min(target, budget / max(worker_count, 1) / total)


def worker_fraction(total, used, reserved, worker_count, target):
    # Allow a busy worker to borrow one unused share. Device-wide admission and
    # retirement remain driven by measured usage; one worker can never borrow
    # beyond the entire budget left after other device allocations.
    fair = allocation_fraction(total, used, reserved, worker_count, target)
    whole = allocation_fraction(total, used, reserved, 1, target)
    return min(2 * fair, whole)


def admission_slots(total, used, initializing, peak, active, maximum, target):
    # Reserve expected memory for models still loading so their delayed GPU
    # allocations do not cause the controller to launch too many processes.
    per_worker = max(8 * GIB, peak * 1.25 + GIB)
    projected = used + initializing * per_worker
    slots = max(0, math.floor((total * target - projected - 2 * GIB) / per_worker))
    return min(slots, maximum - active, 8 if active == 0 else 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=("atlas",))
    parser.add_argument("--target-memory", type=float, default=0.80)
    parser.add_argument("--max-workers", type=int, default=48)
    parser.add_argument("--msa-workers", type=int, default=2)
    parser.add_argument("--available-only", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--benchmark-dir", type=Path)
    args = parser.parse_args()
    if not 0.1 <= args.target_memory <= 0.8 or args.max_workers < 1:
        parser.error("Memory target must be between 0.1 and 0.8; max-workers must be positive")
    if not 0 <= args.msa_workers <= 2:
        parser.error("MSA workers must be between zero and two")
    expected = requested_systems(args.source, args.available_only)
    if args.manifest:
        names = json.loads(args.manifest.read_text())
        if len(names) != len(set(names)) or set(names) - set(expected):
            parser.error("Manifest must contain unique, known systems")
        expected = names
    if not expected:
        parser.error("No systems available")
    work = args.benchmark_dir or ROOT / "state" / f"{args.source}_encode"
    work.mkdir(parents=True, exist_ok=True)
    lock = (work / "encode.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (work / "complete").unlink(missing_ok=True)
    run_dir = work / "workers" / f"adaptive-{int(time.time())}-{os.getpid()}"
    run_dir.mkdir(parents=True)
    queue = WorkQueue(run_dir / "queue.sqlite")
    queue.initialize(expected)
    output = work / "embeddings" if args.benchmark_dir else atlas_root(ROOT) / "embeddings"
    output.mkdir(parents=True, exist_ok=True)
    control = run_dir / "control.json"
    workers = []
    msa_workers = []
    msa_crashes = 0
    msa_cache = atlas_root(ROOT) / "msa"
    last_growth = 0
    cooldown_until = 0
    recovery_limit = args.max_workers
    seen_oom = 0
    unexpected_exits = 0
    last_sample = None
    history = (run_dir / "memory.jsonl").open("a")

    def event(message, **details):
        value = {"time": time.time(), "event": message, **details}
        print(json.dumps(value), flush=True)
        with (run_dir / "events.jsonl").open("a") as log:
            log.write(json.dumps(value) + "\n")

    def launch(fraction):
        name = f"worker-{len(workers):03d}"
        folder = run_dir / name
        folder.mkdir()
        log = (folder / "worker.log").open("a")
        command = [sys.executable, "-u", str(OPS_DIR / "encode.py"), args.source, "--queue", str(queue.path), "--control", str(control), "--work-dir", str(folder), "--output-dir", str(output), "--memory-fraction", str(fraction), "--batch-systems", "8"]
        if args.msa_workers:
            command.append("--async-msa")
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        proc = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env)
        workers.append({"name": name, "folder": folder, "process": proc, "log": log, "retiring": False, "reaped": False, "report": {}})
        event("launch", worker=name, pid=proc.pid, memory_fraction=fraction)

    def launch_msa():
        name = f"msa-{len(msa_workers):03d}"
        folder = run_dir / name
        folder.mkdir()
        log = (folder / "worker.log").open("a")
        command = [sys.executable, "-u", str(OPS_DIR / "msa_worker.py"), "--queue", str(queue.path), "--cache-root", str(msa_cache), "--work-dir", str(folder)]
        proc = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2"))
        msa_workers.append({"name": name, "process": proc, "log": log, "reaped": False})
        event("msa_launch", worker=name, pid=proc.pid)

    def retire(worker, urgent=False):
        if not worker["retiring"]:
            worker["retiring"] = True
            worker["retire_started"] = time.time()
            (worker["folder"] / "retire").touch()
            event("retire", worker=worker["name"], urgent=urgent)
        if urgent and worker["process"].poll() is None:
            worker["process"].terminate()

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Stopping adaptive pool on signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    try:
        while True:
            now = time.time()
            crashed = 0
            for worker in workers:
                if enforce_retirement(worker, now):
                    event("forced_retirement", worker=worker["name"])
                code = worker["process"].poll()
                if code is not None and not worker["reaped"]:
                    worker["reaped"] = True
                    queue.recover(worker["name"])
                    worker["log"].close()
                    if code not in (0, 75) and not worker["retiring"]:
                        crashed += 1
                        unexpected_exits += 1
                    event("exit", worker=worker["name"], code=code)
            active = [w for w in workers if w["process"].poll() is None]
            for worker in msa_workers:
                code = worker["process"].poll()
                if code is not None and not worker["reaped"]:
                    worker["reaped"] = True
                    queue.recover_msas(worker["name"])
                    worker["log"].close()
                    msa_crashes += 1
                    event("msa_exit", worker=worker["name"], code=code)
            if msa_crashes >= 8:
                raise RuntimeError("Eight CPU MSA workers exited unexpectedly; inspect their logs")
            resolved, msa_failed = resolve_waiting(queue, msa_cache)
            if resolved or msa_failed:
                event("msa_handoff", ready=resolved, failed=msa_failed)
            for worker in active:
                path = worker["folder"] / "report.json"
                if path.exists():
                    worker["report"] = json.loads(path.read_text())
            counts, results, oom_events = queue.snapshot()
            msa_active = [w for w in msa_workers if w["process"].poll() is None]
            if counts.get("waiting_msa"):
                for _ in range(max(0, args.msa_workers - len(msa_active))):
                    launch_msa()
            if oom_events > seen_oom or crashed:
                ample_free = last_sample and last_sample["used"] < last_sample["total"] * 0.65
                recovery_limit = max(1, len(active) - 1) if ample_free and not crashed else max(1, (len(active) + 1) // 2)
                cooldown_until = now + (30 if ample_free and not crashed else 120)
                event("oom_backoff" if oom_events > seen_oom else "worker_crash_backoff", previous_ooms=seen_oom, oom_events=oom_events, worker_limit=recovery_limit)
                seen_oom = oom_events
            if unexpected_exits >= 8:
                raise RuntimeError("Eight workers exited unexpectedly; inspect worker logs before retrying")
            if now >= cooldown_until:
                recovery_limit = args.max_workers
            if any(v.get("oom_count", 0) >= 2 and v["status"] in {"pending", "running", "oom"} for v in results.values()):
                recovery_limit = 1
                cooldown_until = max(cooldown_until, now + 30)
            if len(active) > recovery_limit:
                eligible = [w for w in reversed(active) if not w["retiring"]]
                excess = len(active) - recovery_limit - sum(w["retiring"] for w in active)
                for worker in eligible[:max(0, excess)]:
                    retire(worker, urgent=True)
            if counts.get("oom") and len(active) <= recovery_limit:
                queue.retry_ooms()
                counts, results, _ = queue.snapshot()
            if not any(counts.get(state, 0) for state in ("pending", "running", "oom", "waiting_msa")):
                final = {"source": args.source, "expected": len(expected), "counts": counts, "updated": now, "workers": 0, "target_memory_fraction": args.target_memory, "run_dir": str(run_dir), "systems": results, "oom_events": oom_events}
                atomic_json(work / "report.json", final)
                if counts.get("failed", 0):
                    raise SystemExit(f"{counts['failed']} systems need attention; see {work / 'report.json'}")
                if not args.available_only and not args.manifest and not args.benchmark_dir:
                    (work / "complete").touch()
                event("complete", counts=counts)
                return
            try:
                sample = gpu_memory()
                last_sample = {**sample, "time": now}
            except Exception as error:
                event("telemetry_unavailable", error=str(error))
                time.sleep(5)
                continue
            # GPU allocations can grow between worker heartbeats. Include the
            # driver's per-process reading rather than treating that growth as
            # unrelated device usage and starving every worker of its quota.
            reserved = sum(max(w["report"].get("gpu_reserved_bytes", 0), sample.get("process_used", {}).get(w["process"].pid, 0) - GIB) for w in active)
            recent = sorted((v for v in results.values() if v.get("peak_gpu_bytes")), key=lambda v: v.get("finished", 0))[-32:]
            peak = max([v["peak_gpu_bytes"] for v in recent] or [3.5 * GIB])
            if sample["used"] > sample["total"] * args.target_memory:
                excess = sample["used"] - sample["total"] * args.target_memory
                count = max(1, math.ceil(excess / max(peak, 4 * GIB)))
                eligible = sorted((w for w in active if not w["retiring"]), key=lambda w: w["report"].get("gpu_reserved_bytes", 0), reverse=True)
                for worker in eligible[:min(count, max(0, len(active)-1))]:
                    retire(worker, urgent=sample["used"] > sample["total"] * (args.target_memory + 0.02))
                last_growth = now
            initializing = sum(not w["report"] for w in active)
            minimum_quota = max(4 * GIB, peak * 1.15)
            capacity = max(1, math.floor(2 * allocation_fraction(sample["total"], sample["used"], reserved, 1, args.target_memory) * sample["total"] / minimum_quota))
            if len(active) > capacity:
                eligible = sorted((w for w in active if not w["retiring"]), key=lambda w: (bool(w["report"]), -int(w["name"].split("-")[-1])))
                excess = len(active) - capacity - sum(w["retiring"] for w in active)
                for worker in eligible[:max(0, excess)]:
                    retire(worker, urgent=not bool(worker["report"]))
            if not counts.get("pending", 0):
                for worker in active:
                    if worker["report"].get("phase") == "idle":
                        retire(worker)
            slots = 0
            if counts.get("pending", 0) and not any(w["retiring"] for w in active) and now - last_growth >= 10:
                slots = admission_slots(sample["total"], sample["used"], initializing, peak, len(active), recovery_limit, args.target_memory)
                slots = min(slots, math.ceil(counts["pending"] / 8), max(0, capacity-len(active)))
            fraction = worker_fraction(sample["total"], sample["used"], reserved, len(active) + slots, args.target_memory)
            if fraction * sample["total"] < 3 * GIB:
                slots = 0
                if len(active) > 1:
                    retire(active[-1], urgent=True)
                fraction = worker_fraction(sample["total"], sample["used"], reserved, max(1, len(active)), args.target_memory)
            pause = len(active) > 1 and fraction * sample["total"] < minimum_quota
            atomic_json(control, {"memory_fraction": max(0.001, fraction), "pause": pause, "stop": False, "updated": now})
            for _ in range(slots):
                launch(fraction)
            if slots:
                last_growth = now
            memory = {"time": now, "used_gib": sample["used"] / GIB, "total_gib": sample["total"] / GIB, "used_fraction": sample["used"] / sample["total"], "gpu_utilization": sample["utilization"], "workers": len(active) + slots, "initializing": initializing + slots, "per_worker_limit_gib": fraction * sample["total"] / GIB, "oom_events": oom_events}
            history.write(json.dumps(memory) + "\n")
            history.flush()
            atomic_json(work / "report.json", {"source": args.source, "expected": len(expected), "counts": counts, "updated": now, "workers": len(active) + slots, "worker_phases": dict(Counter(w["report"].get("phase", "initializing") for w in active)), "msa_workers": sum(w["process"].poll() is None for w in msa_workers), "msa_requests": queue.msa_counts(), "target_memory_fraction": args.target_memory, "memory": memory, "oom_events": oom_events, "run_dir": str(run_dir), "systems": results})
            time.sleep(5)
    finally:
        if control.exists():
            value = json.loads(control.read_text())
            atomic_json(control, {**value, "stop": True})
        for worker in workers + msa_workers:
            if worker["process"].poll() is None:
                worker["process"].terminate()
        for worker in workers + msa_workers:
            try:
                worker["process"].wait(timeout=30)
            except subprocess.TimeoutExpired:
                worker["process"].kill()
                worker["process"].wait()
            if not worker["log"].closed:
                worker["log"].close()
        history.close()
        queue.close()
        lock.close()


if __name__ == "__main__":
    main()
