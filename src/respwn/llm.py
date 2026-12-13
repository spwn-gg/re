"""LLM risk signals for one change.

One call per change returns (a) structured 0-3 risk signals, which feed the calibrated
model (the hybrid design), and (b) a direct low/medium/high verdict plus a probability,
which we evaluate as the "LLM judge alone" baseline. Results are cached by
(commit, prompt version, model) so eval runs are repeatable and paid for once.

The API key is read from the OPENROUTER_API_KEY environment variable only.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from respwn.git import run_git
from respwn.history import is_docs, is_test
from respwn.snapshot import RepoSnapshot

PROMPT_VERSION = 1
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
MAX_DIFF_CHARS = 12000
SIGNALS = (
    "behavior_change", "public_api", "data_or_migration", "concurrency_or_state",
    "error_handling", "cross_cutting", "test_gap", "complexity",
)
BUCKETS = ("low", "medium", "high")

SYSTEM = """You review code changes to estimate the risk that a change will later need a fix \
(a regression or breakage found after it was merged). Judge only from the change shown. \
Answer with one JSON object and nothing else."""

USER = """Repository: {project}
Commit message:
{message}

Diff (may be truncated; test and doc files listed last):
{diff}

Return JSON with exactly these keys:
- "signals": object with integer ratings 0 (none) to 3 (severe) for: {signals}
  behavior_change = changes existing runtime behavior; public_api = touches public interfaces;
  data_or_migration = database, schema, migrations or persisted data; concurrency_or_state = shared
  state, caching, async, ordering; error_handling = exceptions or edge cases; cross_cutting = affects
  many callers or subsystems; test_gap = behavior changed without matching tests; complexity = hard to reason about.
- "risk": one of "low", "medium", "high".
- "p_regression": your probability (0 to 1) that this change will need a follow-up fix within a year.
- "rationale": at most 40 words."""


@dataclass(frozen=True)
class LLMResult:
    sha: str
    model: str
    prompt_version: int
    signals: dict[str, float]
    risk: str
    p_regression: float
    rationale: str
    cost_usd: float
    raw: str


def build_diff(snap: RepoSnapshot, max_chars: int = MAX_DIFF_CHARS) -> str:
    paths = [c.path for c in snap.changes]
    code = [p for p in paths if not is_test(p) and not is_docs(p)]
    rest = [p for p in paths if p not in code]
    parts, used = [], 0
    for p in code + rest:
        args = ["show", "--format=", "-U3", "--no-renames", snap.sha]
        if not snap.commit.parents:
            args.insert(1, "--root")
        d = run_git(snap.repo, *args, "--", p)
        if used + len(d) > max_chars:
            parts.append(d[: max(0, max_chars - used)] + f"\n... [truncated; {len(paths)} files changed in total]\n")
            break
        parts.append(d)
        used += len(d)
    return "".join(parts)


def build_messages(snap: RepoSnapshot, project: str) -> list[dict[str, str]]:
    message = run_git(snap.repo, "show", "-s", "--format=%B", snap.sha).strip()
    user = USER.format(project=project, message=message, diff=build_diff(snap), signals=", ".join(SIGNALS))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse(text: str) -> tuple[dict[str, float], str, float, str]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in response")
    obj = json.loads(m.group(0))
    sig = obj.get("signals", {})
    signals = {k: float(min(3, max(0, int(sig.get(k, 0))))) for k in SIGNALS}
    risk = str(obj.get("risk", "")).lower()
    if risk not in BUCKETS:
        raise ValueError(f"bad risk bucket {risk!r}")
    p = float(obj.get("p_regression", 0.0))
    return signals, risk, min(1.0, max(0.0, p)), str(obj.get("rationale", ""))[:400]


def call(messages: list[dict[str, str]], model: str, max_tokens: int = 400, retries: int = 3) -> tuple[str, float]:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("set OPENROUTER_API_KEY")
    body = {
        "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
        "response_format": {"type": "json_object"}, "usage": {"include": True},
    }
    req = urllib.request.Request(
        ENDPOINT, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "X-Title": "respwn-eval"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read())
            text = data["choices"][0]["message"]["content"] or ""
            cost = float((data.get("usage") or {}).get("cost") or 0.0)
            return text, cost
        except urllib.error.HTTPError as e:
            if e.code in (402, 401, 403):
                raise RuntimeError(f"OpenRouter refused the call: HTTP {e.code} {e.read()[:200]!r}") from e
            if attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, KeyError):
            if attempt == retries - 1:
                raise
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def assess(snap: RepoSnapshot, model: str, project: str) -> LLMResult:
    text, cost = call(build_messages(snap, project), model)
    signals, risk, p, why = parse(text)
    return LLMResult(snap.sha, model, PROMPT_VERSION, signals, risk, p, why, cost, text)


# --- Decision models (OpenRouter Decisions API, e.g. baseten/groundhog-1, typesafe/jev) ---

DECISIONS_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
SIGNAL_TEXT = {
    "behavior_change": "How much does this change alter existing runtime behavior?",
    "public_api": "How much does this change touch public interfaces that other code or users rely on?",
    "data_or_migration": "How much does this change affect databases, schemas, migrations or persisted data?",
    "concurrency_or_state": "How much does this change involve shared state, caching, async code or ordering?",
    "error_handling": "How much does this change alter exception handling or edge cases?",
    "cross_cutting": "How many callers or subsystems could this change affect?",
    "test_gap": "How much changed behavior lacks matching new or updated tests in this diff?",
    "complexity": "How hard is this change to reason about?",
}
LEVELS = ["none", "minor", "moderate", "severe"]


def decision_questions() -> dict:
    q = {
        "risk": {
            "type": "score",
            "instructions": "How risky is this code change, meaning how likely is it to need a follow-up fix "
                            "(a regression or breakage found after merge)?",
            "criteria": [
                "Low: unlikely to cause any regression",
                "Medium: some chance of a regression in edge cases",
                "High: likely to cause a regression that needs a later fix",
            ],
        },
        "needs_fix": {
            "type": "noul",
            "instructions": "Will this change need a follow-up fix within a year because it caused a regression or breakage?",
        },
    }
    for k in SIGNALS:
        q[k] = {"type": "score", "instructions": SIGNAL_TEXT[k], "criteria": LEVELS}
    return q


def decide(state: str, model: str, retries: int = 3, questions: dict | None = None) -> dict:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("set OPENROUTER_API_KEY")
    body = {"model": model, "state": state, "questions": questions or decision_questions()}
    req = urllib.request.Request(
        DECISIONS_ENDPOINT, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "X-Title": "respwn-eval"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 402, 403):
                raise RuntimeError(f"OpenRouter refused the call: HTTP {e.code} {e.read()[:300]!r}") from e
            if attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def assess_decision(snap: RepoSnapshot, model: str, project: str, with_message: bool = True) -> LLMResult:
    """``model`` may end in "#diff-only" to leave out the commit message (a memorization check)."""
    model, _, variant = model.partition("#")
    with_message = with_message and variant != "diff-only"
    message = run_git(snap.repo, "show", "-s", "--format=%B", snap.sha).strip() if with_message else "(not shown)"
    state = f"Repository: {project}\nCommit message:\n{message}\n\nDiff:\n{build_diff(snap)}"
    data = decide(state, model)
    ans = data.get("answers", {})

    def answered(k, typ):
        a = ans.get(k)
        if not a or a.get("type") != typ:
            raise ValueError(f"question {k!r} not answered ({a!r})")  # fail closed: never treat as safe
        return a

    risk = answered("risk", "score")
    bucket = BUCKETS[max(range(3), key=lambda i: float(risk["probabilities"].get(str(i), 0)))]
    p = float(answered("needs_fix", "noul")["noul"])
    signals = {k: float(answered(k, "score")["score"]) for k in SIGNALS}
    signals["risk_score"] = sum(int(i) * float(v) for i, v in risk["probabilities"].items())
    cost = float((data.get("usage") or {}).get("cost") or 0.0)
    return LLMResult(snap.sha, model, PROMPT_VERSION, signals, bucket, p, "", cost, json.dumps(ans))


def is_decision_model(model: str) -> bool:
    return model.startswith(("baseten/groundhog", "typesafe/jev", "~typesafe/jev", "cloudflare/clef", "inception/mercury-decide", "liquid/d1"))
