import sqlite3
import threading
import time
from pathlib import Path
from typing import List

from .collector import Snapshot

RETENTION_DAYS = 30
SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    ts REAL PRIMARY KEY, gpu_used INTEGER, gpu_total INTEGER, gpu_util INTEGER,
    gpu_temp INTEGER, gpu_power REAL, cpu_percent REAL, load1 REAL,
    ram_used INTEGER, ram_total INTEGER, reserved INTEGER, leases INTEGER
);
CREATE TABLE IF NOT EXISTS process_samples (
    ts REAL, interval REAL, pid INTEGER, who TEXT, kind TEXT, command TEXT,
    gpu_mib INTEGER, cpu_percent REAL, rss_mib INTEGER
);
CREATE INDEX IF NOT EXISTS process_samples_ts ON process_samples (ts);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, kind TEXT, message TEXT
);
CREATE INDEX IF NOT EXISTS events_ts ON events (ts);
"""


class Store:
    """Resource history and events in SQLite, shared by the monitor and web threads."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript(SCHEMA)

    def add_sample(self, snapshot: Snapshot, interval: float) -> None:
        gpu, host = snapshot.gpu, snapshot.host
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    snapshot.time,
                    gpu.used_mib if gpu else None,
                    gpu.total_mib if gpu else None,
                    gpu.util_percent if gpu else None,
                    gpu.temperature_c if gpu else None,
                    gpu.power_w if gpu else None,
                    host.cpu_percent,
                    host.load1,
                    host.ram_used_mib,
                    host.ram_total_mib,
                    snapshot.reserved_mib,
                    len(snapshot.leases),
                ),
            )
            self.db.executemany(
                "INSERT INTO process_samples VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (
                        snapshot.time,
                        interval,
                        p.pid,
                        # Attribute container jobs to their lease owner, not root.
                        p.lease_owner or p.user,
                        p.kind,
                        p.command[:500],
                        p.gpu_mib,
                        p.cpu_percent,
                        p.rss_mib,
                    )
                    for p in snapshot.gpu_processes + snapshot.heavy_processes
                ],
            )

    def add_event(self, kind: str, message: str) -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO events (ts, kind, message) VALUES (?,?,?)",
                (time.time(), kind, message),
            )

    def history(self, hours: float, points: int = 300) -> List[dict]:
        since = time.time() - hours * 3600
        bucket = max(hours * 3600 / points, 1)
        with self.lock:
            rows = self.db.execute(
                """SELECT CAST(ts / ? AS INTEGER) * ? AS ts,
                          AVG(gpu_used) AS gpu_used, MAX(gpu_total) AS gpu_total,
                          AVG(gpu_util) AS gpu_util, AVG(cpu_percent) AS cpu_percent,
                          AVG(ram_used) AS ram_used, MAX(ram_total) AS ram_total,
                          AVG(reserved) AS reserved
                   FROM samples WHERE ts >= ? GROUP BY 1 ORDER BY 1""",
                (bucket, bucket, since),
            ).fetchall()
        return [dict(row) for row in rows]

    def events(self, limit: int = 100) -> List[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT ts, kind, message FROM events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def usage(self, days: float) -> List[dict]:
        """Per person and kind: GPU memory-time (GiB-hours) and time on the GPU."""
        since = time.time() - days * 86400
        with self.lock:
            rows = self.db.execute(
                """SELECT who, kind,
                          SUM(gpu_mib * interval) / 1024.0 / 3600 AS gib_hours,
                          SUM(CASE WHEN gpu_mib > 0 THEN interval ELSE 0 END) / 3600.0
                              AS gpu_hours,
                          SUM(cpu_percent / 100.0 * interval) / 3600.0 AS cpu_core_hours,
                          MAX(gpu_mib) AS peak_gpu_mib
                   FROM process_samples WHERE ts >= ?
                   GROUP BY who, kind ORDER BY gib_hours DESC""",
                (since,),
            ).fetchall()
        return [dict(row) for row in rows]

    def prune(self, days: float = RETENTION_DAYS) -> None:
        cutoff = time.time() - days * 86400
        with self.lock, self.db:
            for table in ("samples", "process_samples", "events"):
                self.db.execute(f"DELETE FROM {table} WHERE ts < ?", (cutoff,))
