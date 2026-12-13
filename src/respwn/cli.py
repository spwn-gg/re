"""respwn command line: score a change in a local repository."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="respwn")
    sub = parser.add_subparsers(dest="cmd", required=True)
    score = sub.add_parser("score", help="score one commit: history model plus the LLM verdict")
    score.add_argument("rev")
    score.add_argument("--repo", default=".")
    score.add_argument("--model", help="model file: .json weights (safe to download) or a .pkl you trained yourself")
    score.add_argument("--project", default=None, help="project name shown to the LLM (default: repo folder name)")
    score.add_argument("--no-llm", action="store_true", help="history only; no code leaves the machine")
    args = parser.parse_args(argv)

    from respwn.history import history_features
    from respwn.snapshot import RepoSnapshot

    snap = RepoSnapshot(args.repo, args.rev)
    feats = history_features(snap)
    out: dict = {"sha": snap.sha, "subject": snap.commit.subject}
    if not args.model:
        out["features"] = feats
        print(json.dumps(out, indent=2))
        return 0

    from pathlib import Path

    from respwn.modelfile import load_model

    model = load_model(args.model)
    from respwn.hybrid import HybridModel

    if not isinstance(model, HybridModel):  # plain history RiskModel
        p = model.predict([feats])[0]
        from respwn.hybrid import bucket

        out |= {"probability": p, "bucket": bucket(p), "llm_used": False}
    else:
        answer, err = None, None
        if not args.no_llm:
            from respwn import llm

            try:
                answer = llm.assess_decision(snap, model.llm_model, args.project or Path(args.repo).resolve().name)
            except Exception as e:  # noqa: BLE001 - fall back to history, but say why
                err = str(e)[:300]
        out |= asdict(model.score(feats, answer, err))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
