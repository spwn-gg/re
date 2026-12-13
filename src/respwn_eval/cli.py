"""respwn-eval: build labels and replay baselines on a local benchmark clone."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from respwn_eval import replay
from respwn_eval.labels import build_labels
from respwn_eval.safety import check_environment, guard, prepare_clone
from respwn_eval.store import Store
from respwn.regressions import DEFAULT_MODE, MODES

# Training labels. Test metrics always use gold labels only.
# Mark's decision (2026-12-12): train on gold plus SZZ silver labels.
TRAIN_LABELS = {"gold": (), "gold+szz": ("szz",), "gold+szz+revert": ("szz", "revert")}
DEFAULT_TRAIN_LABELS = "gold+szz"


def _train_label(store, choice):
    extra = store.silver_risky(TRAIN_LABELS[choice])
    return lambda l: l.risky or l.sha in extra


DJANGO_URL = "https://github.com/django/django.git"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="respwn-eval")
    p.add_argument("--repo", default="bench/django", help="local benchmark clone")
    p.add_argument("--db", default="data/django.sqlite")
    p.add_argument("--merges", choices=("first-parent", "no-merges"), default="first-parent",
                   help="which commits are changes: mainline (Django) or every non-merge patch (QEMU)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("clone", help="clone Django locally with pushing disabled")
    lab = sub.add_parser("labels", help="build gold labels from regression-fix commits")
    lab.add_argument("--horizon-days", type=int, default=365)
    lab.add_argument("--mode", choices=MODES, default=DEFAULT_MODE, help="which fix wording counts as blame")
    sub.add_parser("extract-history", help="history features for every labelled commit (one mainline pass)")
    roll = sub.add_parser("rolling", help="milestone 2: rolling yearly eval of logistic and boosted models")
    roll.add_argument("--years", default="2021,2022,2023,2024,2025")
    roll.add_argument("--train-from", default="2015-01-01")
    roll.add_argument("--json", action="store_true")
    roll.add_argument("--train-labels", choices=TRAIN_LABELS, default=DEFAULT_TRAIN_LABELS)
    sv = sub.add_parser("silver", help="build silver links (SZZ blame tracing and reverts), ~1 minute")
    sv.add_argument("--fixes", choices=("keyword", "jev"), default="keyword",
                    help="which commits are bug fixes for SZZ (jev sends commit messages to OpenRouter)")
    tr = sub.add_parser("train", help="train a model on every commit whose label window has closed")
    tr.add_argument("--kind", choices=("logistic", "boosted"), default="logistic")
    tr.add_argument("--out", default="data/model.pkl")
    tr.add_argument("--train-labels", choices=TRAIN_LABELS, default=DEFAULT_TRAIN_LABELS)
    th = sub.add_parser("train-hybrid", help="history model + stacked LLM verdict (needs cached LLM results)")
    th.add_argument("--llm-model", default="baseten/groundhog-1")
    th.add_argument("--out", default="data/hybrid.pkl")
    tg = sub.add_parser("train-general", help="general model for any repo: history + Groundhog stack, pooled over repos")
    tg.add_argument("--dbs", default="data/django.sqlite,data/qemu.sqlite")
    tg.add_argument("--train-from", default="2015-01-01,2018-01-01", help="per db: first year with reliable labels")
    tg.add_argument("--out", default="data/general.pkl")
    ob = sub.add_parser("onboard", help="set up scoring for any repo (general model, or per-repo once it has labels)")
    ob.add_argument("--general", default=None, help="general model file (default: the one bundled with respwn)")
    ob.add_argument("--out", required=True, help="model file to write; .json for safe weights, .pkl otherwise")
    ex = sub.add_parser("export-json", help="convert a model you trained (.pkl) to JSON weights that are safe to share")
    ex.add_argument("model")
    ex.add_argument("out")
    ob.add_argument("--fixes", choices=("keyword", "jev"), default="keyword",
                    help="how to find bug fixes in repos without culprit references (jev sends commit messages to OpenRouter)")
    for name in ("extract", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("--start", default="2015-01-01")
        sp.add_argument("--end", default="2100-01-01")
        if name == "run":
            sp.add_argument("--recent-from", default="2025-06-01")
            sp.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    repo = Path(args.repo)
    if args.cmd in ("clone", "train-general"):
        check_environment()
    if args.cmd == "clone":
        prepare_clone(DJANGO_URL, repo)
        print(f"cloned to {repo} with push disabled")
        return 0
    if args.cmd == "train-general":
        from respwn_eval.general import train_general

        print(train_general(args.dbs.split(","), args.train_from.split(","), args.out))
        return 0
    if args.cmd == "export-json":
        from respwn.modelfile import load_model, save_json

        save_json(load_model(args.model), args.out)
        print(f"wrote {args.out}")
        return 0
    guard(repo)
    store = Store(args.db)

    if args.cmd == "labels":
        labels = build_labels(repo, args.horizon_days, mode=args.mode, merges=args.merges)
        store.save_labels(labels, args.horizon_days)
        risky = sum(l.risky for l in labels)
        print(f"{len(labels)} labelled commits, {risky} risky ({risky / len(labels):.2%}), horizon {args.horizon_days}d")
    elif args.cmd == "extract":
        n = replay.extract(
            repo, store, replay.ts(args.start), replay.ts(args.end),
            progress=lambda i, t: print(f"  {i}/{t}", file=sys.stderr),
        )
        print(f"extracted features for {n} new commits")
    elif args.cmd == "extract-history":
        print(f"extracted history features for {replay.extract_history(repo, store, merges=args.merges)} new commits")
    elif args.cmd == "rolling":
        res = replay.rolling(
            store, [int(y) for y in args.years.split(",")], replay.ts(args.train_from),
            train_label=_train_label(store, args.train_labels),
        )
        print(json.dumps(res, indent=2, default=str) if args.json else replay.render_rolling(res))
    elif args.cmd == "silver":
        from respwn_eval.silver import revert_links, szz_links

        fix_shas = None
        if args.fixes == "jev":
            from respwn_eval import fixclass
            from respwn_eval.labels import mainline

            commits = [s for s, t in mainline(repo, merges=args.merges) if t >= replay.ts("2014-01-01")]
            fix_shas = fixclass.jev_fixes(repo, store, commits)
        szz, rev = szz_links(repo, merges=args.merges, fix_shas=fix_shas), revert_links(repo, merges=args.merges)
        store.save_silver(szz, "szz")
        store.save_silver(rev, "revert")
        print(f"{len(szz)} SZZ links, {len(rev)} revert links")
    elif args.cmd == "train":
        rows = replay._rows(store, 0, 2**40)
        from respwn.model import RiskModel

        from respwn.history import model_features

        names = model_features(rows[0][1])
        label = _train_label(store, args.train_labels)
        y = [label(l) for l, _ in rows]
        gold = [l.risky for l, _ in rows]
        RiskModel(args.kind, names).fit(
            [f for _, f in rows], y, calibrate_to=gold if y != gold else None
        ).save(args.out)
        print(f"trained {args.kind} on {len(rows)} commits -> {args.out}")
    elif args.cmd == "train-hybrid":
        from respwn.history import model_features
        from respwn.hybrid import HybridModel
        from respwn.model import RiskModel
        from respwn_eval import llm_pilot

        llm_pilot.init(store)
        rows = replay._rows(store, 0, 2**40)
        label = _train_label(store, DEFAULT_TRAIN_LABELS)
        y = [label(l) for l, _ in rows]
        hist = RiskModel("logistic", model_features(rows[0][1])).fit(
            [f for _, f in rows], y, calibrate_to=[l.risky for l, _ in rows]
        )
        oot = dict(store.db.execute("SELECT sha, score FROM history_scores"))
        if not oot:
            llm_pilot.save_history_scores(store, label)
            oot = dict(store.db.execute("SELECT sha, score FROM history_scores"))
        stack = [(l, oot[l.sha], llm_pilot.cached(store, l.sha, args.llm_model)) for l, _ in rows if l.sha in oot]
        stack = [(l, h, d) for l, h, d in stack if d]
        model = HybridModel(hist, args.llm_model).fit_stack(
            [h for _, h, _ in stack], [d["signals"]["risk_score"] for _, _, d in stack],
            [d["p"] for _, _, d in stack], [l.risky for l, _, _ in stack],
        )
        from respwn.hybrid import fast_track_cut
        from respwn_eval.fasttrack import rolling_combined_scores

        labelled = [l for l, _ in rows if l.sha in oot]
        model.cut_history = fast_track_cut([oot[l.sha] for l in labelled], [l.risky for l in labelled])
        n_safe = sum(not l.risky for l in labelled)
        s_safe = max(1, sum(not l.risky for l, _, _ in stack))
        comb = rolling_combined_scores([(l, h, d, 1.0 if l.risky else n_safe / s_safe) for l, h, d in stack],
                                       years=sorted({replay.year_of(l.commit_time) for l, _, _ in stack}))
        cl = [l for l, _, _ in stack if l.sha in comb]
        model.cut_combined = fast_track_cut([comb[l.sha] for l in cl], [l.risky for l in cl])
        model.save(args.out)
        print(f"history model on {len(rows)} commits, stack on {len(stack)} commits with {args.llm_model} -> {args.out}")
        print(f"fast-track cut-offs: history {model.cut_history:.4f}, combined {model.cut_combined:.4f}")
    elif args.cmd == "train-general":
        from respwn_eval.general import train_general

        print(train_general(args.dbs.split(","), args.train_from.split(","), args.out))
    elif args.cmd == "onboard":
        from respwn_eval.onboard import onboard

        print(json.dumps(onboard(repo, args.general, args.out, args.db, fixes=args.fixes), indent=2))
    elif args.cmd == "run":
        report = replay.evaluate(store, replay.ts(args.start), replay.ts(args.end), replay.ts(args.recent_from))
        print(json.dumps(report, indent=2) if args.json else replay.render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
