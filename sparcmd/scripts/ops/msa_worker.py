"""CPU-only, deduplicated MSA search worker for the adaptive encoder."""
import argparse
import json
import signal
import time
import traceback

from encode_parallel import atomic_json
from msa_queue import cache_dir, complete, copy_cache
from work_queue import WorkQueue


def main():
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", required=True, type=Path)
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    owner = args.work_dir.name
    queue = WorkQueue(args.queue)

    def report(phase, **details):
        atomic_json(args.work_dir / "report.json", {"phase": phase, "updated": time.time(), **details})

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    def expired(signum, frame):
        raise TimeoutError("MSA batch exceeded 45 minutes")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    signal.signal(signal.SIGALRM, expired)
    report("initializing")
    # The client imports torch but never initializes CUDA. The supervisor also
    # hides the GPU from this process, so a network wait cannot hold VRAM.
    from scripts.precompute_msa import submit_and_fanout
    try:
        while True:
            sequences = queue.claim_msas(owner, 64)
            if not sequences:
                report("idle")
                time.sleep(5)
                continue
            missing = {}
            for seq in sequences:
                dst = cache_dir(args.cache_root, seq)
                if not complete(dst):
                    for (existing,) in queue.db.execute("SELECT cache_dir FROM job_msas WHERE sequence=?", (seq,)):
                        if complete(existing):
                            copy_cache(existing, dst)
                            break
                if not complete(dst):
                    missing[seq] = {str(dst)}
            error = None
            report("searching", sequences=len(sequences), uncached=len(missing))
            print(json.dumps({"event": "search", "unique_sequences": len(missing), "time": time.time()}), flush=True)
            try:
                if missing:
                    signal.alarm(45 * 60)
                    submit_and_fanout(missing)
            except Exception:
                error = traceback.format_exc()
                print(error, flush=True)
            finally:
                signal.alarm(0)
            for seq in sequences:
                queue.finish_msa(owner, seq, None if complete(cache_dir(args.cache_root, seq)) else error or "Search did not return a complete MSA")
            report("idle", completed=len(sequences))
    finally:
        queue.recover_msas(owner)
        queue.close()


if __name__ == "__main__":
    main()
