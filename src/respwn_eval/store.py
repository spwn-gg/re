"""SQLite store for labels and features, so replays are cheap to repeat."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from respwn_eval.labels import Label

SCHEMA = """
CREATE TABLE IF NOT EXISTS labels (
  sha TEXT PRIMARY KEY, commit_time INTEGER, risky INTEGER, fixes TEXT, horizon_days INTEGER
);
CREATE TABLE IF NOT EXISTS silver (
  fix_sha TEXT, fix_time INTEGER, bug_sha TEXT, source TEXT, PRIMARY KEY (fix_sha, bug_sha, source)
);
CREATE TABLE IF NOT EXISTS features (
  sha TEXT, extractor TEXT, version INTEGER, data TEXT, PRIMARY KEY (sha, extractor, version)
);
"""


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.executescript(SCHEMA)

    def save_labels(self, labels: list[Label], horizon_days: int) -> None:
        self.db.execute("DELETE FROM labels")
        self.db.executemany(
            "INSERT INTO labels VALUES (?, ?, ?, ?, ?)",
            [(l.sha, l.commit_time, int(l.risky), json.dumps(l.fixes), horizon_days) for l in labels],
        )
        self.db.commit()

    def labels(self, start: int | None = None, end: int | None = None) -> list[Label]:
        q = "SELECT sha, commit_time, risky, fixes FROM labels WHERE 1=1"
        args: list[int] = []
        if start is not None:
            q += " AND commit_time >= ?"
            args.append(start)
        if end is not None:
            q += " AND commit_time < ?"
            args.append(end)
        q += " ORDER BY commit_time"
        return [Label(s, t, bool(r), tuple(json.loads(f))) for s, t, r, f in self.db.execute(q, args)]

    def get_features(self, sha: str, extractor: str, version: int) -> dict[str, float] | None:
        row = self.db.execute(
            "SELECT data FROM features WHERE sha=? AND extractor=? AND version=?", (sha, extractor, version)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put_features(self, sha: str, extractor: str, version: int, data: dict[str, float]) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO features VALUES (?, ?, ?, ?)", (sha, extractor, version, json.dumps(data))
        )

    def commit(self) -> None:
        self.db.commit()

    def save_silver(self, links, source: str) -> None:
        self.db.execute("DELETE FROM silver WHERE source = ?", (source,))
        self.db.executemany(
            "INSERT OR IGNORE INTO silver VALUES (?, ?, ?, ?)",
            [(l.fix_sha, l.fix_time, l.bug_sha, l.source) for l in links],
        )
        self.db.commit()

    def silver_risky(self, sources: tuple[str, ...], horizon_days: int = 365) -> set[str]:
        """Labelled commits that a silver link blames within the label horizon."""
        if not sources:
            return set()
        q = (
            "SELECT DISTINCT s.bug_sha FROM silver s JOIN labels l ON l.sha = s.bug_sha "
            f"WHERE s.source IN ({','.join('?' * len(sources))}) "
            "AND s.fix_time >= l.commit_time AND s.fix_time - l.commit_time <= ?"
        )
        return {r[0] for r in self.db.execute(q, (*sources, horizon_days * 86400))}
