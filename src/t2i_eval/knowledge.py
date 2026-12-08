"""Three-part retrieval knowledge base (paper Sec. 4, contribution 2; Sec. 5, component c).

1. Prompt-writing guidelines       data/kb/guidelines.json (hand-written)
2. Model-capability profile         outputs/capability_profile.json (from `analyze`)
3. Failed prompts + successful rewrites   outputs/kb/failure_cases.json (from `kb-build`)

Retrieval is TF-IDF cosine similarity (scikit-learn), filtered to documents whose element
kinds match the failing (or requested) elements. Failure cases harvested from a benchmark
prompt are never retrieved for that same prompt, so the agent cannot copy a known answer.
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_GUIDES = Path(__file__).resolve().parents[2] / "data" / "kb" / "guidelines.json"

_KIND_WORDS = {"count": ["count", "counting"], "relation": ["relation", "spatial"],
               "color": ["color", "binding"], "text": ["text"], "style": ["style"],
               "object": ["object"], "attribute": ["attribute", "background"]}


def _read(path) -> list | dict:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def guideline_docs(path=DEFAULT_GUIDES) -> list[dict]:
    return [{**g, "source": "guide"} for g in _read(path)]


def profile_docs(profile: dict) -> list[dict]:
    """One doc per note of each model's capability profile (e.g. 'counting: 0.81 for <=3 vs 0.32 for >3')."""
    docs = []
    for model, prof in (profile or {}).items():
        for i, note in enumerate(prof.get("notes", [])):
            head = note.split(":", 1)[0].strip().lower()
            kinds = [k for k, words in _KIND_WORDS.items() if head in words or head == k]
            docs.append({"id": f"p-{model}-{i}", "source": "profile", "models": [model],
                         "kinds": kinds, "text": f"[{model}] {note}"})
    return docs


def failure_docs(cases: list[dict]) -> list[dict]:
    return [{"id": f"f-{i}", "source": "failure", "kinds": c.get("kinds", []), "models": [c["model"]],
             "source_prompt_id": c.get("prompt_id"),
             "text": (f"Request: {c['request']}\nFailed prompt: {c['failed_prompt']}\n"
                      f"Failed: {'; '.join(c['failed_elements'])}\nRewrite that passed: {c['fixed_prompt']}")}
            for i, c in enumerate(cases)]


def harvest_failure_cases(records: list[dict]) -> list[dict]:
    """From agent records: pairs (earliest failing round prompt -> later round where those elements passed)."""
    cases = []
    for r in records:
        rounds = r.get("rounds") or []
        for i, a in enumerate(rounds):
            failed = [v for v in a.get("verdicts", []) if not v["satisfied"]]
            if not failed:
                continue
            ids = {v["id"] for v in failed}
            # a later round with a *different* prompt where every previously failed element passes
            # (same prompt passing = seed change or judge noise, not a rewrite worth retrieving)
            fix = next((b for b in rounds[i + 1:]
                        if b.get("verdicts") and b["prompt"].strip() != a["prompt"].strip()
                        and all(v["satisfied"] for v in b["verdicts"] if v["id"] in ids)), None)
            if fix:
                cases.append({"model": r["model"], "prompt_id": r.get("prompt_id"), "request": r["prompt"],
                              "kinds": sorted({v["kind"] for v in failed}),
                              "failed_prompt": a["prompt"], "failed_elements": [v["element"] for v in failed],
                              "fixed_prompt": fix["prompt"]})
                break  # one case per record is enough; avoids near-duplicates
    return cases


class Retriever:
    def __init__(self, docs: list[dict]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.docs = docs
        self._vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self._mat = self._vec.fit_transform([d["text"] for d in docs]) if docs else None

    @classmethod
    def from_paths(cls, guides=DEFAULT_GUIDES, profile_path=None, failures_path=None) -> "Retriever":
        docs = guideline_docs(guides)
        if profile_path:
            docs += profile_docs(_read(profile_path) or {})
        if failures_path:
            docs += failure_docs(_read(failures_path) or [])
        return cls(docs)

    def retrieve(self, elements: list[dict], model: str, k: dict | None = None,
                 exclude_prompt_id=None) -> dict[str, list[str]]:
        """Return {'guide': [...], 'profile': [...], 'failure': [...]} for the given elements."""
        k = {"guide": 4, "profile": 4, "failure": 2, **(k or {})}
        out: dict[str, list[str]] = {s: [] for s in k}
        if not self.docs or not elements:
            return out
        from sklearn.metrics.pairwise import cosine_similarity

        kinds = {e["kind"] for e in elements}
        query = " ".join(f"{e['kind']} {e['text']}" for e in elements)
        sims = cosine_similarity(self._vec.transform([query]), self._mat)[0]
        for idx in sims.argsort()[::-1]:
            d = self.docs[idx]
            src = d["source"]
            if len(out[src]) >= k[src]:
                continue
            if d.get("models") and model not in d["models"]:
                continue
            if d.get("kinds") and not kinds & set(d["kinds"]):
                continue
            if src == "failure" and exclude_prompt_id is not None and d.get("source_prompt_id") == exclude_prompt_id:
                continue
            if src == "failure" and sims[idx] <= 0:
                continue
            out[src].append(d["text"])
        return out
