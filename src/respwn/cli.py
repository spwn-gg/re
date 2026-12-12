"""respwn command line: score a change in a local repository."""

from __future__ import annotations

import argparse
import json

from respwn.history import history_features
from respwn.model import RiskModel
from respwn.snapshot import RepoSnapshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="respwn")
    sub = parser.add_subparsers(dest="cmd", required=True)
    score = sub.add_parser("score", help="score one commit from the history before it")
    score.add_argument("rev")
    score.add_argument("--repo", default=".")
    score.add_argument("--model", help="trained model file (respwn-eval train); without it, features only")
    args = parser.parse_args(argv)

    if args.cmd == "score":
        snap = RepoSnapshot(args.repo, args.rev)
        feats = history_features(snap)
        out: dict = {"sha": snap.sha, "subject": snap.commit.subject, "features": feats}
        if args.model:
            out["risk"] = RiskModel.load(args.model).predict([feats])[0]
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
