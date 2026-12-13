"""Requirement parser: multi-turn user text -> structured element checklist (paper Sec. 5, component b).

The checklist uses the benchmark's schema ({objects, relations, text, style}) plus
`attributes`, free-form verifiable constraints such as "the background is warm yellow".
Each new user message updates the current checklist; it does not start from scratch.

`LLMParser` is the real parser. `RuleParser` is a small vocabulary-based fallback for
offline runs and tests; it only knows the benchmark's nouns, colors and relations.
"""
from __future__ import annotations

import json
import re

from .dataset import COLORS, OBJECTS, RELATIONS, STYLES

EMPTY = {"objects": [], "relations": [], "text": [], "style": "", "attributes": []}

PARSER_SYSTEM = """You turn a user's image request into a checklist of visually verifiable elements.
Return JSON only, with exactly these keys:
{"objects": [{"name": str, "count": int, "color": str|null}],
 "relations": [{"subject": str, "relation": str, "object": str}],
 "text": [str],            # exact strings that must be rendered in the image
 "style": str,             # "" if none
 "attributes": [str]}      # other checkable constraints, phrased as statements, e.g. "the background is warm yellow"
Rules: one object entry per distinct object (use count for multiples); subject/object of a relation
must be object names; keep the user's spelling for text; do not invent elements the user did not ask for.
When a current checklist is given, apply the newest message as an edit to it and return the full,
updated checklist (keep everything the user did not change)."""


def normalize_checklist(d: dict) -> dict:
    """Validate an untrusted (LLM) checklist; drop malformed entries instead of failing."""
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in EMPTY.items()}
    for o in d.get("objects") or []:
        if isinstance(o, dict) and str(o.get("name") or "").strip():
            try:
                count = max(int(o.get("count") or 1), 1)
            except (TypeError, ValueError):
                count = 1
            color = str(o.get("color") or "").strip().lower() or None
            name = str(o["name"]).strip().lower()
            if color and name.startswith(color + " "):  # "red cup" + red -> "cup": no "the red cup is red" check
                name = name[len(color) + 1:].strip() or name
            out["objects"].append({"name": name, "count": count, "color": color})
    for r in d.get("relations") or []:
        if isinstance(r, dict) and all(str(r.get(k) or "").strip() for k in ("subject", "relation", "object")):
            out["relations"].append({k: str(r[k]).strip().lower() for k in ("subject", "relation", "object")})
    out["text"] = [str(t) for t in d.get("text") or [] if str(t).strip()]
    out["style"] = str(d.get("style") or "").strip()
    out["attributes"] = [str(a).strip() for a in d.get("attributes") or [] if str(a).strip()]
    return out


class LLMParser:
    def __init__(self, llm):
        self.llm = llm

    def parse(self, history: list[str], current: dict | None = None) -> dict:
        convo = "\n".join(f"User turn {i + 1}: {m}" for i, m in enumerate(history))
        user = (f"Conversation so far:\n{convo}\n\n"
                f"Current checklist:\n{json.dumps(current or EMPTY)}\n\n"
                "Return the updated checklist as JSON.")
        cl = normalize_checklist(self.llm.complete_json(user, system=PARSER_SYSTEM))
        cl["text"] = requested_text(cl["text"], history)
        return cl


_TEXT_CUES = re.compile(r"\b(text|texts|word|words|say|says|saying|read|reads|sign|label|title|caption|headline|"
                        r"logo|letter|letters|lettering|spell|spelled|spelling|write|written|writing|typography)\b")


def requested_text(texts: list[str], history: list[str]) -> list[str]:
    """Keep text elements only when the user asked for text: a quoted string, or a cue such as
    'the word', 'a sign that says'. Small parsers otherwise invent text from plain words
    ('a red apple' -> render the text 'a')."""
    said = " ".join(history)
    if _TEXT_CUES.search(said.lower()):
        return texts
    pairs = re.findall(r"[\"“‘]([^\"”’]+)[\"”’]|(?<!\w)'([^']+)'(?!\w)", said)
    quoted = {(a or b).strip().lower() for a, b in pairs}
    return [t for t in texts if t.strip().lower() in quoted]


# ---------------------------------------------------------------- rule-based fallback
NUMBER_WORDS = {"one": 1, "a": 1, "an": 1, "single": 1, "two": 2, "pair": 2, "three": 3, "four": 4,
                "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
EXTRA_NOUNS = ["sofa", "tree", "car", "house", "flower", "dog", "cat", "bench", "clock", "umbrella"]
NOUNS = sorted(set(OBJECTS + EXTRA_NOUNS))
STYLE_KEYWORDS = {"flat poster": "flat poster style", "watercolor": "watercolor painting",
                  "photorealistic": "photorealistic", "photo": "photorealistic", "isometric": "isometric 3D render",
                  "anime": "anime style", "sketch": "pencil sketch", "pencil": "pencil sketch"}
_STYLE_ALIASES = {s: s for s in STYLES} | STYLE_KEYWORDS
_REL_PATTERNS = sorted(RELATIONS + ["left of", "right of", "above", "below", "under", "in front of"], key=len, reverse=True)
_REL_CANON = {"left of": "to the left of", "right of": "to the right of", "under": "below"}


def _singular(tok: str) -> str | None:
    for cand in (tok, tok[:-1] if tok.endswith("s") else None, tok[:-2] if tok.endswith("es") else None):
        if cand in NOUNS:
            return cand
    return None


class RuleParser:
    """Offline fallback. Recognizes counts, colors, the benchmark relations, quoted text /
    'the word X', known styles, and 'background' phrases. Not a substitute for LLMParser."""

    def parse(self, history: list[str], current: dict | None = None) -> dict:
        cl = json.loads(json.dumps(current or EMPTY))
        for k, v in EMPTY.items():
            cl.setdefault(k, list(v) if isinstance(v, list) else v)
        msg = history[-1] if history else ""
        self._apply(msg, cl)
        return normalize_checklist(cl)

    def _apply(self, msg: str, cl: dict) -> None:
        # text: quoted strings, or "the word(s)/text SALE"
        texts = re.findall(r"[\"'“‘]([^\"'”’]+)[\"'”’]", msg)
        texts += re.findall(r"\b(?:word|words|text|reads|saying)\s+([A-Z][A-Z0-9 ]*[A-Z0-9])\b", msg)
        if texts:
            cl["text"] = list(dict.fromkeys(t.strip() for t in texts))
        rest = re.sub(r"[\"'“‘][^\"'”’]+[\"'”’]", " ", msg)
        low = rest.lower()

        for key in sorted(_STYLE_ALIASES, key=len, reverse=True):
            if re.search(rf"\b{re.escape(key)}\b", low):
                cl["style"] = _STYLE_ALIASES[key]
                break

        bg = re.search(r"background\s+(?:is\s+|to\s+be\s+|should\s+be\s+|in\s+|of\s+)?(?:a\s+|an\s+)?([a-z][a-z\s-]*?)\s*(?:[,.;!]|$| and )", low) \
            or re.search(r"(?:a|an)\s+([a-z][a-z\s-]*?)\s+background", low)
        if bg:
            cl["attributes"] = [a for a in cl["attributes"] if not a.startswith("the background")]
            cl["attributes"].append(f"the background is {bg.group(1).strip()}")
            low = low.replace(bg.group(0), " ")

        toks = re.findall(r"[a-z0-9]+", low)
        found: list[tuple[int, dict]] = []
        for i, t in enumerate(toks):
            name = _singular(t)
            if not name:
                continue
            count, color = None, None
            for back in toks[max(0, i - 3):i]:
                if back.isdigit():
                    count = int(back)
                elif back in NUMBER_WORDS:
                    count = NUMBER_WORDS[back]
                elif back in COLORS:
                    color = back
            for fwd in toks[i + 1:i + 4]:  # "make the cats blue", "the cats should be blue"
                if _singular(fwd):
                    break
                if fwd in COLORS:
                    color = fwd
                    break
            is_ref = i > 0 and toks[i - 1] == "the" and any(o["name"] == name for o in cl["objects"])
            if is_ref and color is None:  # "the sofa": refers to an existing object, changes nothing
                found.append((i, {"name": name, "ref": True}))
                continue
            if is_ref:
                count = None  # "the" + plural noun is not a count
            found.append((i, {"name": name, "count": count, "color": color}))
        for _, o in found:
            if o.get("ref"):
                continue
            old = next((x for x in cl["objects"] if x["name"] == o["name"]), None)
            merged = {"name": o["name"],  # an edit keeps what it does not mention
                      "count": o["count"] or (old["count"] if old else 1),
                      "color": o["color"] or (old["color"] if old else None)}
            cl["objects"] = [x for x in cl["objects"] if x["name"] != o["name"]] + [merged]

        joined = " ".join(toks)
        for rel in _REL_PATTERNS:
            for m in re.finditer(rf"\b{re.escape(rel)}\b", joined):
                pos = len(joined[:m.start()].split())
                before = [o["name"] for i, o in found if i < pos]
                after = [o["name"] for i, o in found if i >= pos + len(rel.split())]
                if before and after:
                    r = {"subject": before[-1], "relation": _REL_CANON.get(rel, rel), "object": after[0]}
                    cl["relations"] = [x for x in cl["relations"] if x["subject"] != r["subject"]
                                       or x["object"] != r["object"]] + [r]
            joined = re.sub(rf"\b{re.escape(rel)}\b", " ".join(["_"] * len(rel.split())), joined)
