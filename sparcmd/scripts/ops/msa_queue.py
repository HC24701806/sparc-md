"""Shared MSA cache and handoff between CPU searches and GPU encoding."""
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import shutil


FILES = ("pairing.a3m", "non_pairing.a3m")


def cache_dir(root, sequence):
    return Path(root) / "_shared" / hashlib.sha256(sequence.encode()).hexdigest() / "0"


def complete(directory):
    directory = Path(directory)
    return all((directory / name).is_file() and (directory / name).stat().st_size > 0 for name in FILES)


def copy_cache(source, destination):
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        tmp = destination / f".{name}.{os.getpid()}.tmp"
        shutil.copyfile(source / name, tmp)
        tmp.replace(destination / name)


def resolve_waiting(queue, cache_root):
    """Only return a job to the GPU queue once every required MSA is present."""
    jobs = defaultdict(list)
    for name, seq, dst, status, error in queue.msa_destinations():
        jobs[name].append((seq, dst, status, error))
    resolved = failed = 0
    for name, requirements in jobs.items():
        errors = []
        ready = True
        for seq, dst, status, error in requirements:
            if complete(dst):
                continue
            src = cache_dir(cache_root, seq)
            if status == "ready" and complete(src):
                copy_cache(src, dst)
            elif status == "failed":
                errors.append(error or "MSA search failed after retries")
            else:
                ready = False
        if errors:
            queue.resolve_msa_job(name, "MSA search failed: " + "; ".join(errors))
            failed += 1
        elif ready:
            queue.resolve_msa_job(name)
            resolved += 1
    return resolved, failed
