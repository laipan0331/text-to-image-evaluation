"""Aggregate tables, the model-capability profile for the RAG knowledge base, and
metric-vs-human correlation (paper Sec. 4, contributions 2 and 4)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .dataset import record_key
from .human_eval import DIMENSIONS


def _cond(r: dict) -> str:
    return r.get("condition", "A")


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def bootstrap_ci(xs, n_boot: int = 2000, seed: int = 0):
    """95% percentile bootstrap CI of the mean (categories only have ~30 prompts)."""
    xs = np.array([x for x in xs if x is not None], dtype=float)
    if len(xs) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = rng.choice(xs, (n_boot, len(xs))).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def category_table(records: list[dict]) -> dict:
    """Per condition x model x category: element pass rate (+95% CI), all-pass rate, CLIPScore,
    aesthetic, latency, rounds and LLM tokens. Keys are 'condition/model/category'."""
    groups = defaultdict(list)
    for r in records:
        groups[(_cond(r), r["model"], r["category"])].append(r)
    return {f"{cond}/{m}/{c}": {
        "n": len(rs),
        "n_judge_errors": sum(1 for r in rs if r.get("judge_error")),
        "element_pass_rate": _mean(r.get("element_pass_rate") for r in rs),
        "element_pass_rate_ci95": bootstrap_ci(r.get("element_pass_rate") for r in rs),
        "prompt_all_pass_rate": _mean(None if r.get("all_pass") is None else float(r["all_pass"]) for r in rs),
        "clip_score": _mean(r.get("clip_score") for r in rs),
        "aesthetic_score": _mean(r.get("aesthetic_score") for r in rs),
        "latency_s": _mean(r.get("latency_s") for r in rs),
        "rounds": _mean(r.get("n_rounds", 1) for r in rs),
        "llm_tokens": _mean(r.get("llm_tokens", 0) for r in rs),
    } for (cond, m, c), rs in sorted(groups.items())}


def condition_summary(records: list[dict]) -> dict:
    """Per condition x model over all categories: quality, rounds, latency and cost columns."""
    groups = defaultdict(list)
    for r in records:
        groups[(_cond(r), r["model"])].append(r)
    out = {}
    for (cond, m), rs in sorted(groups.items()):
        stops = defaultdict(int)
        for r in rs:
            stops[r.get("stop_reason", "direct")] += 1
        out[f"{cond}/{m}"] = {
            "n": len(rs),
            "element_pass_rate": _mean(r.get("element_pass_rate") for r in rs),
            "element_pass_rate_ci95": bootstrap_ci(r.get("element_pass_rate") for r in rs),
            "prompt_all_pass_rate": _mean(None if r.get("all_pass") is None else float(r["all_pass"]) for r in rs),
            "clip_score": _mean(r.get("clip_score") for r in rs),
            "aesthetic_score": _mean(r.get("aesthetic_score") for r in rs),
            "rounds": _mean(r.get("n_rounds", 1) for r in rs),
            "latency_s": _mean(r.get("latency_s") for r in rs),
            "llm_calls": _mean(r.get("llm_calls", 0) for r in rs),
            "llm_tokens": _mean(r.get("llm_tokens", 0) for r in rs),
            "stop_reasons": dict(stops),
            # agreement of in-loop judge with evaluation judge on the final image (judge-pleasing check)
            "loop_minus_eval_pass_rate": _mean(
                r["loop_pass_rate"] - r["element_pass_rate"] for r in rs
                if r.get("loop_pass_rate") is not None and r.get("element_pass_rate") is not None),
        }
    return out


def paired_gain_vs_baseline(records: list[dict], baseline: str = "A") -> dict:
    """Mean per-prompt difference in element pass rate vs the baseline condition on the same
    (model, prompt), with a bootstrap 95% CI, per condition x model x category."""
    base = {(r["model"], r["prompt_id"]): r.get("element_pass_rate")
            for r in records if _cond(r) == baseline}
    groups = defaultdict(list)
    for r in records:
        b = base.get((r["model"], r["prompt_id"]))
        if _cond(r) != baseline and b is not None and r.get("element_pass_rate") is not None:
            d = r["element_pass_rate"] - b
            groups[(_cond(r), r["model"], r["category"])].append(d)
            groups[(_cond(r), r["model"], "all")].append(d)
    return {f"{c}-vs-{baseline}/{m}/{cat}": {"mean_gain": _mean(ds), "ci95": bootstrap_ci(ds), "n": len(ds)}
            for (c, m, cat), ds in sorted(groups.items())}


def capability_profile(records: list[dict], count_threshold: int = 3, condition: str | None = "A") -> dict:
    """Per-model profile that is indexed into the chatbot's knowledge base.

    Contains pass rate by element kind, pass rate by requested count, and
    human-readable notes such as 'accuracy drops for counts above 3'. Built from
    direct prompts (condition A) by default, so it describes the model, not the agent.
    """
    if condition is not None:
        records = [r for r in records if _cond(r) == condition]
    profile: dict = {}
    for model in sorted({r["model"] for r in records}):
        kind_hits = defaultdict(list)
        count_hits = defaultdict(list)
        for r in (x for x in records if x["model"] == model):
            for v in r.get("verdicts", []):
                kind_hits[v["kind"]].append(v["satisfied"])
                if v["kind"] == "count" and v.get("count"):
                    count_hits[v["count"]].append(v["satisfied"])
        by_kind = {k: {"pass_rate": _mean(map(float, h)), "n": len(h)} for k, h in kind_hits.items()}
        by_count = {str(k): {"pass_rate": _mean(map(float, h)), "n": len(h)}
                    for k, h in sorted(count_hits.items())}
        low = [x for k, h in count_hits.items() if k <= count_threshold for x in h]
        high = [x for k, h in count_hits.items() if k > count_threshold for x in h]
        notes = []
        if low and high:
            notes.append(f"counting: pass rate {np.mean(low):.2f} for counts <= {count_threshold} vs "
                         f"{np.mean(high):.2f} for counts > {count_threshold} (n={len(low)}/{len(high)}).")
        for k, s in sorted(by_kind.items(), key=lambda kv: kv[1]["pass_rate"]):
            notes.append(f"{k}: element pass rate {s['pass_rate']:.2f} (n={s['n']}).")
        profile[model] = {"by_element_kind": by_kind, "by_count": by_count, "notes": notes}
    return profile


def _join_human(records, human, key) -> list[tuple[dict, dict]]:
    idx = {record_key(r): r for r in records}
    rows = []
    for item_id, ratings in human.items():
        k = key.get(item_id)
        r = idx.get((k.get("condition") or "A", k["model"], int(k["prompt_id"]))) if k else None
        if r:
            rows.append((r, ratings))
    return rows


def disagreement_cases(records: list[dict], human: dict, key: dict, metric: str = "clip_score",
                       dimension: str = "instruction_following", top: int = 10) -> list[dict]:
    """Case studies: items where the metric's rank and the human rank differ most."""
    from scipy.stats import rankdata

    rows = [(r, h) for r, h in _join_human(records, human, key) if r.get(metric) is not None]
    if len(rows) < 3:
        return []
    mr = rankdata([r[metric] for r, _ in rows]) / len(rows)
    hr = rankdata([h[dimension] for _, h in rows]) / len(rows)
    order = np.argsort(-np.abs(mr - hr))[:top]
    return [{"condition": _cond(rows[i][0]), "model": rows[i][0]["model"], "prompt_id": rows[i][0]["prompt_id"],
             "prompt": rows[i][0]["prompt"], "image_path": rows[i][0]["image_path"],
             metric: rows[i][0][metric], f"human_{dimension}": rows[i][1][dimension],
             "rank_gap": float(mr[i] - hr[i])} for i in order]


def metric_human_correlation(records: list[dict], human: dict[str, dict[str, int]],
                             key: dict[str, dict]) -> dict:
    """Spearman correlation of automatic metrics against mean human ratings.

    `human`: item_id -> ratings averaged over annotators; `key`: item_id -> {prompt_id, model}.
    """
    from scipy.stats import spearmanr

    rows = _join_human(records, human, key)
    out: dict = {"n": len(rows)}
    metrics = ["clip_score", "aesthetic_score", "element_pass_rate", "judge_overall_quality"]
    for m in metrics:
        for d in DIMENSIONS:
            pairs = [(r[m], h[d]) for r, h in rows if r.get(m) is not None]
            if len(pairs) >= 3:
                rho, p = spearmanr(*zip(*pairs))
                out[f"{m}~{d}"] = {"spearman": float(rho), "p": float(p), "n": len(pairs)}
    return out
