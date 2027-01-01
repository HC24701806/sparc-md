"""Transactional claims and recovery for the embedding worker pool."""
import json
from pathlib import Path
import sqlite3
import time


class WorkQueue:
    def __init__(self, path):
        self.path = Path(path)
        self.db = sqlite3.connect(path, timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=60000")
        self.db.execute("CREATE TABLE IF NOT EXISTS jobs (name TEXT PRIMARY KEY, position INTEGER, status TEXT, owner TEXT, attempts INTEGER DEFAULT 0, oom_count INTEGER DEFAULT 0, result TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS msa_requests (sequence TEXT PRIMARY KEY, status TEXT, owner TEXT, attempts INTEGER DEFAULT 0, retry_after REAL DEFAULT 0, error TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS job_msas (name TEXT, sequence TEXT, cache_dir TEXT, PRIMARY KEY(name,sequence,cache_dir))")
        self.db.commit()

    def initialize(self, names):
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO jobs(name,position,status) VALUES(?,?,'pending')", [(name, i) for i, name in enumerate(names)])

    def claim(self, owner, limit):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            # An exclusive memory retry must not first build unrelated ligand
            # topologies or wait for another system's remote MSA search.
            rows = self.db.execute("SELECT name,oom_count FROM jobs WHERE status='pending' AND oom_count>=2 ORDER BY position LIMIT 1").fetchall()
            if not rows:
                rows = self.db.execute("SELECT name,oom_count FROM jobs WHERE status='pending' ORDER BY CASE WHEN json_extract(COALESCE(result,'{}'),'$.msa_ready')=1 THEN 0 ELSE 1 END,position LIMIT ?", (limit,)).fetchall()
            self.db.executemany("UPDATE jobs SET status='running',owner=?,attempts=attempts+1 WHERE name=?", [(owner, name) for name, _ in rows])
            self.db.commit()
            return dict(rows)
        except BaseException:
            self.db.rollback()
            raise

    def finish(self, owner, name, result):
        state = result["status"]
        oom = state == "failed" and ("out of memory" in result.get("error", "").lower() or "OutOfMemoryError" in result.get("error", ""))
        if oom:
            state = "oom"
        with self.db:
            self.db.execute("UPDATE jobs SET status=?,result=?,oom_count=oom_count+? WHERE name=? AND owner=? AND status='running'", (state, json.dumps(result), int(oom), name, owner))

    def defer_msa(self, owner, name, missing):
        """Release a GPU claim while dedicated CPU workers search missing MSAs."""
        if not missing:
            raise ValueError("An MSA deferral must have missing sequences")
        with self.db:
            changed = self.db.execute("UPDATE jobs SET status='waiting_msa',owner=NULL,result=? WHERE name=? AND owner=? AND status='running'", (json.dumps({"status": "waiting_msa", "deferred": time.time()}), name, owner)).rowcount
            if not changed:
                return False
            for sequence, destinations in missing.items():
                self.db.execute("INSERT OR IGNORE INTO msa_requests(sequence,status) VALUES(?,'pending')", (sequence,))
                self.db.executemany("INSERT OR IGNORE INTO job_msas(name,sequence,cache_dir) VALUES(?,?,?)", [(name, sequence, str(dst)) for dst in destinations])
        return True

    def claim_msas(self, owner, limit=64):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            rows = self.db.execute("SELECT sequence FROM msa_requests WHERE status='pending' AND retry_after<=? ORDER BY rowid LIMIT ?", (time.time(), limit)).fetchall()
            self.db.executemany("UPDATE msa_requests SET status='searching',owner=?,attempts=attempts+1 WHERE sequence=?", [(owner, seq) for (seq,) in rows])
            self.db.commit()
            return [seq for (seq,) in rows]
        except BaseException:
            self.db.rollback()
            raise

    def finish_msa(self, owner, sequence, error=None):
        with self.db:
            self.db.execute("UPDATE msa_requests SET status=CASE WHEN ? IS NULL THEN 'ready' WHEN attempts<3 THEN 'pending' ELSE 'failed' END,owner=NULL,error=?,retry_after=? WHERE sequence=? AND owner=? AND status='searching'", (error, error, time.time() + (60 if error else 0), sequence, owner))

    def recover_msas(self, owner):
        with self.db:
            self.db.execute("UPDATE msa_requests SET status=CASE WHEN attempts<3 THEN 'pending' ELSE 'failed' END,owner=NULL,error='MSA worker exited during search' WHERE status='searching' AND owner=?", (owner,))

    def msa_destinations(self):
        return self.db.execute("SELECT j.name,m.sequence,m.cache_dir,r.status,r.error FROM jobs j JOIN job_msas m ON j.name=m.name JOIN msa_requests r ON m.sequence=r.sequence WHERE j.status='waiting_msa'").fetchall()

    def resolve_msa_job(self, name, error=None):
        result = {"status": "failed", "error": error} if error else {"status": "pending", "msa_ready": True}
        with self.db:
            self.db.execute("UPDATE jobs SET status=?,result=? WHERE name=? AND status='waiting_msa'", (result["status"], json.dumps(result), name))

    def msa_counts(self):
        return dict(self.db.execute("SELECT status,COUNT(*) FROM msa_requests GROUP BY status"))

    def recover(self, owner):
        with self.db:
            self.db.execute("UPDATE jobs SET status=CASE WHEN attempts<5 THEN 'pending' ELSE 'failed' END,owner=NULL WHERE owner=? AND status='running'", (owner,))

    def retry_ooms(self):
        with self.db:
            self.db.execute("UPDATE jobs SET status=CASE WHEN oom_count<4 THEN 'pending' ELSE 'failed' END,owner=NULL WHERE status='oom'")

    def snapshot(self):
        counts, results, oom_count = {}, {}, 0
        for name, state, oom, result in self.db.execute("SELECT name,status,oom_count,result FROM jobs ORDER BY position"):
            counts[state] = counts.get(state, 0) + 1
            value = json.loads(result) if result else {}
            results[name] = {**value, "status": state, "oom_count": oom}
            oom_count += oom
        return counts, results, oom_count

    def close(self):
        self.db.close()
