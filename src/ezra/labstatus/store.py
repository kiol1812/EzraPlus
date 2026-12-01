import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from .collector import Snapshot

RETENTION_DAYS = 30
# Events older than this move to events_archive, which keeps them until RETENTION_DAYS.
ARCHIVE_DAYS = 7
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
CREATE TABLE IF NOT EXISTS lease_samples (
    ts REAL, interval REAL, owner TEXT, vram_mib INTEGER
);
CREATE INDEX IF NOT EXISTS lease_samples_ts ON lease_samples (ts);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, kind TEXT, message TEXT
);
CREATE INDEX IF NOT EXISTS events_ts ON events (ts);
CREATE TABLE IF NOT EXISTS events_archive (
    id INTEGER PRIMARY KEY, ts REAL, kind TEXT, message TEXT
);
CREATE INDEX IF NOT EXISTS events_archive_ts ON events_archive (ts);
CREATE TABLE IF NOT EXISTS reservations (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL, name TEXT, note TEXT,
    vram_mib INTEGER, start REAL, "end" REAL, token_hash TEXT
);
CREATE INDEX IF NOT EXISTS reservations_end ON reservations ("end");
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, category TEXT, title TEXT,
    body TEXT, name TEXT, issue_url TEXT DEFAULT '', error TEXT DEFAULT ''
);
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
            self.db.executemany(
                "INSERT INTO lease_samples VALUES (?,?,?,?)",
                [
                    (snapshot.time, interval, lease.owner, lease.vram_mib)
                    for lease in snapshot.leases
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

    def events(
        self,
        limit: int = 100,
        offset: int = 0,
        archived: bool = False,
        kind: Optional[str] = None,
    ) -> List[dict]:
        table = "events_archive" if archived else "events"
        where, params = ("WHERE kind = ?", [kind]) if kind else ("", [])
        with self.lock:
            rows = self.db.execute(
                f"SELECT ts, kind, message FROM {table} {where} "
                "ORDER BY ts DESC, id DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    def event_counts(self, archived: bool = False) -> Dict[str, int]:
        table = "events_archive" if archived else "events"
        with self.lock:
            rows = self.db.execute(
                f"SELECT kind, COUNT(*) AS n FROM {table} GROUP BY kind"
            ).fetchall()
        return {row["kind"]: row["n"] for row in rows}

    def archive(self, days: float = ARCHIVE_DAYS) -> None:
        cutoff = time.time() - days * 86400
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO events_archive SELECT id, ts, kind, message "
                "FROM events WHERE ts < ?",
                (cutoff,),
            )
            self.db.execute("DELETE FROM events WHERE ts < ?", (cutoff,))

    def usage(self, days: float) -> List[dict]:
        """Per person and kind: GPU memory-time (GiB-hours) and time on the GPU,
        and for registered use the memory-time their leases reserved."""
        since = time.time() - days * 86400
        with self.lock:
            reserved = self.db.execute(
                """SELECT owner, SUM(vram_mib * interval) / 1024.0 / 3600 AS gib_hours
                   FROM lease_samples WHERE ts >= ? GROUP BY owner""",
                (since,),
            ).fetchall()
            # Sum each person's processes per sample first, so two processes
            # running side by side count their time once and their memory together.
            rows = self.db.execute(
                """SELECT who, kind,
                          SUM(gpu_mib * interval) / 1024.0 / 3600 AS gib_hours,
                          SUM(CASE WHEN gpu_mib > 0 THEN interval ELSE 0 END) / 3600.0
                              AS gpu_hours,
                          SUM(cpu_percent / 100.0 * interval) / 3600.0 AS cpu_core_hours,
                          MAX(gpu_mib) AS peak_gpu_mib
                   FROM (SELECT ts, MAX(interval) AS interval, who, kind,
                                SUM(gpu_mib) AS gpu_mib, SUM(cpu_percent) AS cpu_percent
                         FROM process_samples WHERE ts >= ? GROUP BY ts, who, kind)
                   GROUP BY who, kind""",
                (since,),
            ).fetchall()
        usage = {(row["who"], row["kind"]): dict(row) for row in rows}
        for row in usage.values():
            row["reserved_gib_hours"] = None
        # A lease can hold memory before (or without) any process using the GPU.
        for row in reserved:
            usage.setdefault(
                (row["owner"], "registered"),
                {
                    "who": row["owner"],
                    "kind": "registered",
                    "gib_hours": 0.0,
                    "gpu_hours": 0.0,
                    "cpu_core_hours": 0.0,
                    "peak_gpu_mib": 0,
                },
            )["reserved_gib_hours"] = row["gib_hours"]
        return sorted(
            usage.values(),
            key=lambda row: max(row["gib_hours"], row["reserved_gib_hours"] or 0),
            reverse=True,
        )

    def add_feedback(self, fields: Dict[str, str]) -> int:
        with self.lock, self.db:
            cursor = self.db.execute(
                "INSERT INTO feedback (ts, category, title, body, name) VALUES (?,?,?,?,?)",
                (
                    time.time(),
                    fields["category"],
                    fields["title"],
                    fields["body"],
                    fields["name"],
                ),
            )
        return int(cursor.lastrowid)

    def feedback(self, feedback_id: int) -> Optional[dict]:
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM feedback WHERE id = ?", (feedback_id,)
            ).fetchone()
        return dict(row) if row else None

    def pending_feedback(self) -> List[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM feedback WHERE issue_url = '' ORDER BY id"
            ).fetchall()
        return [dict(row) for row in rows]

    def recent_feedback(self, limit: int = 20) -> List[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_feedback(
        self, feedback_id: int, issue_url: str = "", error: str = ""
    ) -> None:
        with self.lock, self.db:
            self.db.execute(
                "UPDATE feedback SET issue_url = ?, error = ? WHERE id = ?",
                (issue_url, error, feedback_id),
            )

    def add_reservation(self, item: Dict, token_hash: str) -> int:
        with self.lock, self.db:
            cursor = self.db.execute(
                'INSERT INTO reservations (created, name, note, vram_mib, start, "end", '
                "token_hash) VALUES (?,?,?,?,?,?,?)",
                (
                    time.time(),
                    item["name"],
                    item["note"],
                    item["vram_mib"],
                    item["start"],
                    item["end"],
                    token_hash,
                ),
            )
        return int(cursor.lastrowid)

    def reservations(self, since: Optional[float] = None) -> List[dict]:
        """Reservations that end after `since` (default now), earliest first."""
        with self.lock:
            rows = self.db.execute(
                'SELECT * FROM reservations WHERE "end" > ? ORDER BY start',
                (time.time() if since is None else since,),
            ).fetchall()
        return [dict(row) for row in rows]

    def reservation(self, reservation_id: int) -> Optional[dict]:
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM reservations WHERE id = ?", (reservation_id,)
            ).fetchone()
        return dict(row) if row else None

    def delete_reservation(self, reservation_id: int) -> bool:
        with self.lock, self.db:
            cursor = self.db.execute(
                "DELETE FROM reservations WHERE id = ?", (reservation_id,)
            )
        return cursor.rowcount > 0

    def prune(self, days: float = RETENTION_DAYS) -> None:
        cutoff = time.time() - days * 86400
        with self.lock, self.db:
            for table in (
                "samples",
                "process_samples",
                "lease_samples",
                "events",
                "events_archive",
            ):
                self.db.execute(f"DELETE FROM {table} WHERE ts < ?", (cutoff,))
            self.db.execute('DELETE FROM reservations WHERE "end" < ?', (cutoff,))
