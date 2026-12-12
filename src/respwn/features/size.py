"""Diff size features, the simplest baseline in the defect prediction literature."""

from __future__ import annotations

from respwn.snapshot import RepoSnapshot


def size_features(snap: RepoSnapshot) -> dict[str, float]:
    added = sum(c.added or 0 for c in snap.changes)
    deleted = sum(c.deleted or 0 for c in snap.changes)
    return {
        "lines_added": float(added),
        "lines_deleted": float(deleted),
        "lines_changed": float(added + deleted),
        "files_changed": float(len(snap.changes)),
    }
