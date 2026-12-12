"""respwn-eval: build labels and replay baselines on a local benchmark clone."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from respwn_eval import replay
from respwn_eval.labels import build_labels
from respwn_eval.safety import check_clone, check_environment, prepare_clone
from respwn_eval.store import Store

DJANGO_URL = "https://github.com/django/django.git"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="respwn-eval")
    p.add_argument("--repo", default="bench/django", help="local benchmark clone")
    p.add_argument("--db", default="data/django.sqlite")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("clone", help="clone Django locally with pushing disabled")
    lab = sub.add_parser("labels", help="build gold labels from regression-fix commits")
    lab.add_argument("--horizon-days", type=int, default=365)
    for name in ("extract", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("--start", default="2015-01-01")
        sp.add_argument("--end", default="2100-01-01")
        if name == "run":
            sp.add_argument("--recent-from", default="2025-06-01")
            sp.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    check_environment()
    repo = Path(args.repo)
    if args.cmd == "clone":
        prepare_clone(DJANGO_URL, repo)
        print(f"cloned to {repo} with push disabled")
        return 0
    check_clone(repo)
    store = Store(args.db)

    if args.cmd == "labels":
        labels = build_labels(repo, args.horizon_days)
        store.save_labels(labels, args.horizon_days)
        risky = sum(l.risky for l in labels)
        print(f"{len(labels)} labelled commits, {risky} risky ({risky / len(labels):.2%}), horizon {args.horizon_days}d")
    elif args.cmd == "extract":
        n = replay.extract(
            repo, store, replay.ts(args.start), replay.ts(args.end),
            progress=lambda i, t: print(f"  {i}/{t}", file=sys.stderr),
        )
        print(f"extracted features for {n} new commits")
    elif args.cmd == "run":
        report = replay.evaluate(store, replay.ts(args.start), replay.ts(args.end), replay.ts(args.recent_from))
        print(json.dumps(report, indent=2) if args.json else replay.render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
