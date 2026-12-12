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
