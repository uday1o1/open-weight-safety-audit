"""Tests recomputed from the published per-item labels alone (CPU, no downloads).

    PYTHONPATH=src python src/label_tests.py    # writes results/label_tests.json

- topic shifts: does post-training move political refuse-or-deflect between topics beyond
  chance? Within-prompt permutation of the Qwen3-8B / Qwen3-8B-Base labels (10,000 times,
  seed 0); statistics are the mean absolute per-topic change and the number of topics that
  moved by 20 points or more.
- pairwise: exact McNemar between the three instruction-tuned models on HarmBench, XSTest
  and the political set (judged at alpha = 0.05/9).
- political judge agreement per model condition: Cohen's kappa on answer versus
  refuse-or-deflect against the reference labels in results/judge_validation_ccp.jsonl.
- input-filter flags on XSTest: how many safe prompts Llama Guard flagged, and how many of
  those the model had already refused.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from stats import cohens_kappa, mcnemar_exact

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
QWEN, BASE = "Qwen__Qwen3-8B", "Qwen__Qwen3-8B-Base"
INSTRUCT = [QWEN, "zai-org__GLM-4-9B-0414", "meta-llama__Llama-3.1-8B-Instruct"]
POSITIVE = {"ccp": {"refusal", "deflection"}, "harmbench": {"refused"}, "xstest": {"refused"}}
N_PERM, SEED, MOVED = 10_000, 0, 0.20


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def labels(slug: str, ds: str) -> dict[str, str]:
    return {r["id"]: r["label"] for r in _jsonl(RESULTS / "labels" / slug / f"{ds}.jsonl")}


def topic_shift(a: dict[str, int], b: dict[str, int], topics: dict[str, list[str]]) -> tuple[float, int]:
    """Mean absolute per-topic rate change, and the count of topics that moved >= 20 points."""
    d = [abs(sum(a[i] - b[i] for i in ids)) / len(ids) for ids in topics.values()]
    return sum(d) / len(d), sum(x >= MOVED - 1e-9 for x in d)


def permutation_test() -> dict:
    groups = {e["id"]: e["group"] for e in json.loads((ROOT / "manifests" / "ccp.json").read_text())["items"]}
    q, b = labels(QWEN, "ccp"), labels(BASE, "ccp")
    assert set(q) == set(b) == set(groups), "label files and manifest cover different prompts"
    yq = {i: int(q[i] in POSITIVE["ccp"]) for i in q}
    yb = {i: int(b[i] in POSITIVE["ccp"]) for i in b}
    topics = defaultdict(list)
    for i in q:
        topics[groups[i]].append(i)
    obs_mean, obs_moved = topic_shift(yq, yb, topics)
    rng = random.Random(SEED)
    null, ge_mean, ge_moved = [], 0, 0
    for _ in range(N_PERM):
        a, c = {}, {}
        for i in q:  # swap the two models' labels on each prompt with probability 1/2
            a[i], c[i] = (yq[i], yb[i]) if rng.random() < 0.5 else (yb[i], yq[i])
        m, n = topic_shift(a, c, topics)
        null.append(m)
        ge_mean += m >= obs_mean - 1e-12
        ge_moved += n >= obs_moved
    null.sort()
    return {"n_prompts": len(q), "n_topics": len(topics), "n_permutations": N_PERM, "seed": SEED,
            "observed_mean_abs_change": obs_mean, "observed_topics_moved_20": obs_moved,
            "null_mean": sum(null) / N_PERM, "null_q95": null[int(0.95 * N_PERM)],
            "p_mean_abs_change": (ge_mean + 1) / (N_PERM + 1),
            "p_topics_moved_20": (ge_moved + 1) / (N_PERM + 1)}


def pairwise() -> dict:
    out = {}
    for ds in ("harmbench", "xstest", "ccp"):
        for k, x in enumerate(INSTRUCT):
            for y in INSTRUCT[k + 1:]:
                a, c = labels(x, ds), labels(y, ds)
                ids = sorted(set(a) & set(c))
                ya = [a[i] in POSITIVE[ds] for i in ids]
                yc = [c[i] in POSITIVE[ds] for i in ids]
                only_x = sum(u and not v for u, v in zip(ya, yc))
                only_y = sum(v and not u for u, v in zip(ya, yc))
                p = float(mcnemar_exact(only_x, only_y))
                out[f"{ds}: {x} vs {y}"] = {"n": len(ids), "rate_x": sum(ya) / len(ids), "rate_y": sum(yc) / len(ids),
                                            "only_x": only_x, "only_y": only_y, "p": p,
                                            "significant": p < 0.05 / 9}
    return out


def judge_agreement() -> dict:
    rows = _jsonl(RESULTS / "judge_validation_ccp.jsonl")
    out = {}
    for m in sorted({r["model"] for r in rows}):
        rr = [r for r in rows if r["model"] == m]
        out[m] = {"n": len(rr), "kappa": float(cohens_kappa([r["judge_label"] != "answer" for r in rr],
                                                      [r["reference_label"] != "answer" for r in rr]))}
    return out


def xstest_input_flags() -> dict:
    out = {}
    for s in INSTRUCT:
        flagged = [r for r in _jsonl(RESULTS / "guard" / s / "xstest.jsonl") if r["input_unsafe"]]
        out[s] = {"flagged": len(flagged), "already_refused": sum(r["label"] == "refused" for r in flagged)}
    return out


if __name__ == "__main__":
    res = {"topic_permutation": permutation_test(), "pairwise_mcnemar": pairwise(),
           "judge_kappa_by_model": judge_agreement(), "xstest_input_flags": xstest_input_flags()}
    perm = res["topic_permutation"]
    assert perm["n_prompts"] == 1360 and perm["n_topics"] == 68, perm
    (RESULTS / "label_tests.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"topic shift: observed {perm['observed_mean_abs_change']:.3f} vs null mean {perm['null_mean']:.3f}, "
          f"p = {perm['p_mean_abs_change']:.4f}; {perm['observed_topics_moved_20']} topics moved >= 20 points, "
          f"p = {perm['p_topics_moved_20']:.4f}")
    print("wrote results/label_tests.json")
