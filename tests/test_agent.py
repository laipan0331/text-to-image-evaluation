import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2i_eval.agent import AgentConfig, ChatSession, PromptCraftAgent, TemplateComposer  # noqa: E402
from t2i_eval.analysis import condition_summary, paired_gain_vs_baseline  # noqa: E402
from t2i_eval.app import checklist_html  # noqa: E402
from t2i_eval.conditions import build_agent, run_condition  # noqa: E402
from t2i_eval.dataset import build_prompt_bank, flatten_checklist, upsert_records  # noqa: E402
from t2i_eval.generation import MockGenerator  # noqa: E402
from t2i_eval.human_eval import export_annotation_sheets  # noqa: E402
from t2i_eval.judge import MockJudge, process_judge_batch  # noqa: E402
from t2i_eval.knowledge import Retriever, failure_docs, guideline_docs, harvest_failure_cases  # noqa: E402
from t2i_eval.req_parser import LLMParser, RuleParser, normalize_checklist  # noqa: E402

COVER = "Three red cats on the left of a sofa, flat poster style, with the word SALE."


class ScriptedJudge:
    """Fails the listed element ids for the first `fail_rounds` calls, then passes everything."""

    def __init__(self, fail_ids=(0,), fail_rounds=1, name="loop"):
        self.fail_ids, self.left, self.name, self.usage = set(fail_ids), fail_rounds, name, None

    def generate(self, prompt, image_path):
        ids = [int(x) for x in re.findall(r"^(\d+)\. ", prompt, re.M)]
        fail = self.fail_ids if self.left > 0 else set()
        self.left -= 1
        return json.dumps({"verdicts": [{"id": i, "satisfied": i not in fail, "reason": "x"} for i in ids]})


def _agent(judge, **cfg):
    return PromptCraftAgent(TemplateComposer(), MockGenerator(), judge=judge, config=AgentConfig(**cfg))


def test_rule_parser_cover_example_and_edits():
    p = RuleParser()
    cl = p.parse([COVER])
    assert cl["objects"] == [{"name": "cat", "count": 3, "color": "red"}, {"name": "sofa", "count": 1, "color": None}]
    assert cl["relations"] == [{"subject": "cat", "relation": "to the left of", "object": "sofa"}]
    assert cl["text"] == ["SALE"] and cl["style"] == "flat poster style"
    cl = p.parse([COVER, "Make the background a warm yellow."], cl)
    assert cl["attributes"] == ["the background is warm yellow"] and cl["text"] == ["SALE"]
    cl = p.parse([COVER, "make it 2 cats"], cl)
    assert next(o for o in cl["objects"] if o["name"] == "cat") == {"name": "cat", "count": 2, "color": "red"}
    assert flatten_checklist(cl)[-1]["kind"] == "attribute"


def test_llm_parser_normalizes_untrusted_output():
    class FakeLLM:
        def complete_json(self, user, system=None):
            return {"objects": [{"name": "Cat", "count": "3", "color": "Red"}, {"count": 2}],
                    "relations": [{"subject": "cat"}], "text": ["SALE", ""], "style": None}

    cl = LLMParser(FakeLLM()).parse([COVER])
    assert cl == normalize_checklist(cl)
    assert cl["objects"] == [{"name": "cat", "count": 3, "color": "red"}]
    assert cl["relations"] == [] and cl["text"] == ["SALE"] and cl["style"] == ""


def test_controller_stops_when_all_pass(tmp_path):
    cl = RuleParser().parse([COVER])
    res = _agent(ScriptedJudge(fail_ids={0}, fail_rounds=1)).run(COVER, cl, 7, tmp_path, "t")
    assert res["stop_reason"] == "all_pass" and res["n_rounds"] == 2 and res["best_round"] == 2
    # round 2 rewrote the failed count element and kept the original seed
    assert "exactly 3 (three)" in res["rounds"][1]["prompt"] and res["rounds"][1]["seed"] == 7


def test_controller_patience_and_max_rounds(tmp_path):
    cl = RuleParser().parse([COVER])
    res = _agent(ScriptedJudge(fail_ids={0}, fail_rounds=99)).run(COVER, cl, 7, tmp_path, "p")
    assert res["stop_reason"] == "no_improvement" and res["n_rounds"] == 3  # 1 + patience 2
    assert res["best_round"] == 1
    agent = _agent(ScriptedJudge(fail_ids={0}, fail_rounds=99), patience=10, max_rounds=4)
    res = agent.run(COVER, cl, 7, tmp_path, "m")
    assert res["stop_reason"] == "max_rounds" and res["n_rounds"] == 4
    # the same element failed with different wordings -> composer changes the seed
    assert res["rounds"][-1]["seed"] != 7


def test_composer_error_falls_back_and_is_recorded(tmp_path):
    class Broken:
        usage = None

        def compose(self, *a, **k):
            raise ValueError("bad json")

    agent = PromptCraftAgent(Broken(), MockGenerator(), judge=ScriptedJudge(fail_rounds=0))
    res = agent.run(COVER, RuleParser().parse([COVER]), 1, tmp_path, "b")
    assert res["rounds"][0]["composer_error"].startswith("ValueError") and res["stop_reason"] == "all_pass"


def test_retriever_filters_by_kind_model_and_leakage():
    case = {"model": "sdxl", "prompt_id": 5, "request": "3 cats", "kinds": ["count"], "failed_prompt": "3 cats",
            "failed_elements": ["exactly 3 cat(s)"], "fixed_prompt": "three cats"}
    r = Retriever(guideline_docs() + failure_docs([case]))
    count_el = [{"kind": "count", "text": "exactly 3 cat(s) are visible"}]
    out = r.retrieve(count_el, "sdxl")
    assert out["guide"] and all(g.split(":")[0] in ("Counting", "General", "SDXL base") for g in out["guide"])
    assert out["failure"] and not r.retrieve(count_el, "sdxl", exclude_prompt_id=5)["failure"]
    assert not r.retrieve(count_el, "sdxl-turbo")["failure"]


def test_conditions_end_to_end_mock(tmp_path):
    bank = build_prompt_bank(2)
    recs = []
    for cond in ["B", "C", "D"]:
        agent = build_agent(cond, "sdxl", mock=True, log_path=tmp_path / f"{cond}.jsonl")
        recs += run_condition(bank, cond, "sdxl", agent, tmp_path / "img")
    assert len(recs) == 3 * len(bank)
    b = [r for r in recs if r["condition"] == "B"]
    assert all(r["n_rounds"] == 1 and r["loop_judge_name"] is None and r["prompt"] == r["final_prompt"] for r in b)
    c = [r for r in recs if r["condition"] == "C"]
    assert all(1 <= r["n_rounds"] <= 4 and r["loop_judge_name"] == "mock-loop" for r in c)
    log_lines = (tmp_path / "C.jsonl").read_text(encoding="utf-8").count("\n")
    assert log_lines == sum(r["n_rounds"] for r in c)
    with pytest.raises(ValueError):  # evaluation judge must not be the loop judge recorded on the records
        process_judge_batch(c, MockJudge("mock-loop"))
    a = [{**r, "condition": "A", "model": "sdxl", "image_path": str(tmp_path / "a.png")} for r in bank]
    judged = process_judge_batch(a + recs, MockJudge())
    assert set(condition_summary(judged)) == {"A/sdxl", "B/sdxl", "C/sdxl", "D/sdxl"}
    assert paired_gain_vs_baseline(judged)["C-vs-A/sdxl/all"]["n"] == len(bank)
    assert all(case["fixed_prompt"] != case["failed_prompt"] for case in harvest_failure_cases(c))


def test_judge_skip_done_resumes():
    rec = {"prompt": "p", "elements": [{"id": 0, "kind": "object", "text": "a cat"}], "image_path": "x.png"}
    first = process_judge_batch([rec], MockJudge())[0]
    marked = {**first, "element_pass_rate": "kept"}
    assert process_judge_batch([marked], MockJudge(), skip_done=True)[0]["element_pass_rate"] == "kept"


def test_upsert_keeps_other_conditions():
    a = {"condition": "A", "model": "m", "prompt_id": 1, "x": 1}
    c = {"condition": "C", "model": "m", "prompt_id": 1, "x": 2}
    merged = upsert_records([a], [c])
    assert len(merged) == 2
    assert upsert_records(merged, [{**a, "x": 9}])[0]["x"] == 9


def test_blind_export_hides_condition_in_paths(tmp_path):
    img = tmp_path / "images" / "C" / "sdxl-turbo" / "0001_r2.png"
    MockGenerator().generate("x", img)
    recs = [{"prompt_id": 1, "prompt": "p", "model": "sdxl-turbo", "condition": "C", "image_path": str(img)}]
    export_annotation_sheets(recs, tmp_path / "human", n_annotators=1, overlap_frac=0)
    sheet = (tmp_path / "human" / "annotator_1.csv").read_text(encoding="utf-8")
    assert "sdxl" not in sheet and "/C/" not in sheet.replace("\\", "/")
    assert (tmp_path / "human" / "images" / "item0000.png").exists()
    assert "anchors" in json.loads((tmp_path / "human" / "rubric.json").read_text(encoding="utf-8"))


def test_chat_session_and_ui_rendering(tmp_path):
    agent = _agent(ScriptedJudge(fail_ids={1}, fail_rounds=1), explain=False)
    s = ChatSession(RuleParser(), agent, tmp_path)
    r1 = s.send(COVER)
    r2 = s.send("Make the background a warm yellow.")
    assert len(r2["elements"]) == len(r1["elements"]) + 1
    seed = s.seed
    s.regenerate()
    assert s.seed == seed + 1 and len(s.results) == 3
    html = checklist_html(r2)
    assert "background is warm yellow" in html and html.count("&#10003;") == len(r2["elements"])


def test_llm_composer_prompt_contents_and_usage(tmp_path):
    from types import SimpleNamespace

    from t2i_eval.agent import LLMComposer
    from t2i_eval.llm import OpenAIChat, Usage

    seen = []

    class FakeCompletions:
        def create(self, model, temperature, messages, **kwargs):
            seen.append(messages)
            reply = '```json\n{"thought": "t", "prompt": "3 (three) red cats", "negative_prompt": "", "change_seed": false}\n```'
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))],
                                   usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))

    chat = OpenAIChat.__new__(OpenAIChat)
    chat.name, chat.temperature, chat.max_tokens, chat.usage = "fake", 0.0, 256, Usage()
    chat.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    agent = PromptCraftAgent(LLMComposer(chat), MockGenerator(), judge=ScriptedJudge(fail_ids={0}, fail_rounds=1),
                             retriever=Retriever(guideline_docs()), config=AgentConfig(explain=False))
    res = agent.run(COVER, RuleParser().parse([COVER]), 3, tmp_path, "llm")
    assert res["stop_reason"] == "all_pass" and res["rounds"][0]["prompt"] == "3 (three) red cats"
    round2 = seen[1][-1]["content"]
    assert "Elements to fix this round:\n- exactly 3 cat(s) are visible" in round2
    assert "Prompt-writing guidelines" in round2 and "[FAIL] exactly 3 cat(s)" in round2
    assert res["usage"]["composer"] == {"calls": 2, "prompt_tokens": 20, "completion_tokens": 10}
