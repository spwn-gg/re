"""respwn command line: score a change in a local repository."""

from __future__ import annotations

import argparse
import json

from respwn.features.size import size_features
from respwn.snapshot import RepoSnapshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="respwn")
    sub = parser.add_subparsers(dest="cmd", required=True)
    score = sub.add_parser("score", help="show features for one commit (scoring model arrives in milestone 2)")
    score.add_argument("rev")
    score.add_argument("--repo", default=".")
    args = parser.parse_args(argv)

    if args.cmd == "score":
        snap = RepoSnapshot(args.repo, args.rev)
        print(json.dumps({"sha": snap.sha, "subject": snap.commit.subject, "features": size_features(snap)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
