"""Find commits that a fix commit names as the cause of a regression.

Used two ways: by the eval to build labels, and by the core as a history
feature ("how many known regressions came from changes to this file").
The core only ever applies it to commits at or before the snapshot.

Modes (which wording counts as blame):
- ``strict``: "regression in/introduced by/caused by/from <sha>", or a "Fixes: <sha>" trailer line.
- ``breakage``: strict, plus "introduced in/by <sha>" or "caused by <sha>" when the
  text just before it names a failure (crash, broken, bug, error, fail, regression).
- ``any``: any "introduced in/by" or "caused by" reference.
"""

from __future__ import annotations

import re

SHA = r"\s+(?:commit\s+)?([0-9a-f]{7,64})\b"
STRICT = re.compile(
    r"(?:regression\s+(?:in|introduced\s+(?:in|by)|caused\s+by|from)" + SHA + r")"
    r"|(?:^fixes:" + SHA + r")",  # kernel/QEMU trailer: "Fixes: <sha> ("subject")"
    re.IGNORECASE | re.MULTILINE,
)
LOOSE = re.compile(r"(?:introduced\s+(?:in|by)|caused\s+by)" + SHA, re.IGNORECASE)
FAILURE = re.compile(r"regress|crash|break|broke|bug|error|erroneous|fail|incorrect|wrong", re.IGNORECASE)
CONTEXT_CHARS = 120
GREP = r"regression (in|introduced|caused)|introduced (in|by)|caused by|^fixes: [0-9a-f]"
MODES = ("strict", "breakage", "any")
DEFAULT_MODE = "breakage"


def referenced_shas(message: str, mode: str = DEFAULT_MODE) -> list[str]:
    """Abbreviated shas a commit message blames for a regression, deduplicated, in order."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    found: list[tuple[int, str]] = [(m.start(), m.group(1) or m.group(2)) for m in STRICT.finditer(message)]
    if mode != "strict":
        for m in LOOSE.finditer(message):
            if mode == "any" or FAILURE.search(message[max(0, m.start() - CONTEXT_CHARS):m.start()]):
                found.append((m.start(), m.group(1)))
    seen: dict[str, None] = {}
    for _, s in sorted(found):
        seen.setdefault(s.lower(), None)
    return list(seen)
