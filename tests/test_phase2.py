"""Endpoints, image encoding, aesthetic scorer selection and the chat app's streaming helpers."""
import base64
import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2i_eval import llm  # noqa: E402
from t2i_eval.agent import AgentConfig, ChatSession, PromptCraftAgent, TemplateComposer  # noqa: E402
from t2i_eval.app import bot_message, parsed_message, round_message, run_streaming  # noqa: E402
from t2i_eval.generation import MockGenerator  # noqa: E402
from t2i_eval.judge import MockJudge  # noqa: E402
from t2i_eval.metrics import compute_aesthetic_score  # noqa: E402
from t2i_eval.req_parser import RuleParser  # noqa: E402

COVER = "Three red cats to the left of a sofa, flat poster style, with the word SALE."


def test_resolve_base_url_precedence(monkeypatch):
    for v in [*llm.ROLE_BASE_URL_ENV.values(), "OPENAI_BASE_URL"]:
        monkeypatch.delenv(v, raising=False)
    assert llm.resolve_base_url("judge") is None
    monkeypatch.setenv("OPENAI_BASE_URL", "http://shared/v1")
    assert llm.resolve_base_url("judge") == "http://shared/v1"
    monkeypatch.setenv("PROMPTCRAFT_JUDGE_BASE_URL", "http://judge/v1")
    assert llm.resolve_base_url("judge") == "http://judge/v1"
    assert llm.resolve_base_url("llm") == "http://shared/v1"
    assert llm.resolve_base_url("judge", "http://flag/v1") == "http://flag/v1"


def test_self_hosted_endpoint_needs_no_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    chat = llm.OpenAIChat("qwen", base_url="http://127.0.0.1:8001/v1")
    assert chat.client.api_key == "EMPTY" and str(chat.client.base_url).startswith("http://127.0.0.1:8001")


def test_image_data_url_downscales(tmp_path):
    p = tmp_path / "big.png"
    Image.new("RGB", (1024, 1024), (200, 10, 10)).save(p)
    url = llm.image_data_url(p)
    img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert url.startswith("data:image/png;base64,") and max(img.size) == llm.IMAGE_MAX_SIDE


def test_aesthetic_scorer_selection(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (64, 64), (128, 128, 128)).save(p)
    assert 0.0 <= compute_aesthetic_score(p, "heuristic") <= 1.0
    with pytest.raises(ValueError):
        compute_aesthetic_score(p, "nope")


def _session(tmp_path):
    agent = PromptCraftAgent(TemplateComposer(), MockGenerator(), judge=MockJudge("mock-loop"),
                             config=AgentConfig(max_rounds=3, explain=False))
    return ChatSession(RuleParser(), agent, tmp_path)


def test_streaming_yields_every_round_then_result(tmp_path):
    session = _session(tmp_path)
    events = list(run_streaming(session.send, COVER))
    kinds = [k for k, _ in events]
    assert kinds[-1] == "done" and set(kinds[:-1]) == {"round"}
    res = events[-1][1]
    assert len(kinds) - 1 == res["n_rounds"]
    assert "Round 1" in round_message(events[0][1]) and "Prompt:" in round_message(events[0][1])
    assert "Final prompt" in bot_message(res) and "Done" in bot_message(res)
    assert 'text "SALE"' in parsed_message(session) and "3 x red cat" in parsed_message(session)


def test_streaming_reports_errors_instead_of_raising():
    def boom(on_round=None):
        raise RuntimeError("server down")

    (kind, exc), = list(run_streaming(boom))
    assert kind == "error" and "server down" in str(exc)


def _api_connection_error():
    import httpx
    import openai

    return openai.APIConnectionError(request=httpx.Request("POST", "http://127.0.0.1:1/v1/chat/completions"))


def test_dead_endpoint_stops_the_agent_but_bad_json_falls_back(tmp_path):
    from t2i_eval.llm import EndpointError

    class Dead:
        def compose(self, *a, **k):
            raise _api_connection_error()

    class BadJson:
        def compose(self, *a, **k):
            raise ValueError("not json")

    cl = RuleParser().parse([COVER])
    agent = PromptCraftAgent(Dead(), MockGenerator(), judge=MockJudge("mock-loop"), config=AgentConfig(explain=False))
    with pytest.raises(EndpointError):
        agent.run(COVER, cl, 1, tmp_path, "dead")
    agent = PromptCraftAgent(BadJson(), MockGenerator(), judge=MockJudge("mock-loop"),
                             config=AgentConfig(max_rounds=1, explain=False))
    res = agent.run(COVER, cl, 1, tmp_path, "json")
    assert res["rounds"][0]["composer_error"].startswith("ValueError")


def test_dead_endpoint_stops_the_judge(tmp_path):
    from t2i_eval.judge import judge_record
    from t2i_eval.llm import EndpointError

    class DeadJudge:
        name = "dead"

        def generate(self, prompt, image_path):
            raise _api_connection_error()

    with pytest.raises(EndpointError):
        judge_record({"prompt": "x", "elements": [], "image_path": "x.png"}, DeadJudge())


def test_reset_drops_agent_conditions(tmp_path):
    import json as _json

    from t2i_eval.run_eval import main

    recs = [{"condition": c, "model": "sdxl", "prompt_id": 1} for c in "ABCD"]
    (tmp_path / "records.json").write_text(_json.dumps(recs))
    (tmp_path / "kb").mkdir()
    (tmp_path / "kb" / "failure_cases.json").write_text("[]")
    main(["reset", "--output-dir", str(tmp_path), "--conditions", "B", "C", "D"])
    assert [r["condition"] for r in _json.loads((tmp_path / "records.json").read_text())] == ["A"]
    assert not (tmp_path / "kb" / "failure_cases.json").exists()


def test_clamp_params_keeps_sampler_settings_in_range():
    from t2i_eval.generation import clamp_params

    t = clamp_params("sdxl-turbo", 50, 10.0, "blurry")
    assert (t["steps"], t["guidance"], t["negative_prompt"], t["clamped"]) == (4, 0.0, "", True)
    s = clamp_params("sdxl", 30, 7.0, "blurry")
    assert (s["steps"], s["guidance"], s["negative_prompt"], s["clamped"]) == (30, 7.0, "blurry", False)
    assert clamp_params("sdxl", None, "high", "")["guidance"] is None  # unusable value -> model default
    assert clamp_params("sdxl", 100, 12, "")["steps"] == 50


def test_agent_applies_the_guardrail_and_logs_the_request(tmp_path):
    class Greedy:
        def compose(self, *a, **k):
            return {"thought": "", "prompt": "a cat", "negative_prompt": "dog", "steps": 50, "guidance": 10}

    seen = []

    class Spy(MockGenerator):
        def generate(self, prompt, out_path, **kw):
            seen.append(kw)
            return super().generate(prompt, out_path, **kw)

    cl = RuleParser().parse([COVER])
    for clamp, want in [(True, (4, 0.0, "")), (False, (50, 10, "dog"))]:
        agent = PromptCraftAgent(Greedy(), Spy(), judge=MockJudge("mock-loop"),
                                 config=AgentConfig(model="sdxl-turbo", max_rounds=1, explain=False,
                                                    clamp_params=clamp))
        rnd = agent.run(COVER, cl, 1, tmp_path, f"c{clamp}")["rounds"][0]
        assert (seen[-1]["steps"], seen[-1]["guidance"], seen[-1]["negative_prompt"]) == want
        assert rnd["requested"]["steps"] == 50 and rnd["params_clamped"] is clamp


def test_repeated_action_gets_a_fresh_seed(tmp_path):
    class Stubborn:  # proposes the same prompt every round
        def compose(self, *a, **k):
            return {"thought": "", "prompt": "a cat", "negative_prompt": "", "steps": None, "guidance": None}

    class Fails(MockJudge):  # never satisfied, so the loop keeps going
        def judge(self, prompt, elements, image_path):
            out = super().judge(prompt, elements, image_path)
            return {**out, "verdicts": [{**v, "satisfied": False} for v in out["verdicts"]]}

    cl = RuleParser().parse([COVER])
    for guard in (True, False):
        agent = PromptCraftAgent(Stubborn(), MockGenerator(), judge=Fails("mock-loop"),
                                 config=AgentConfig(max_rounds=3, patience=5, explain=False, repeat_guard=guard))
        rounds = agent.run(COVER, cl, 7, tmp_path, f"g{guard}")["rounds"]
        seeds = [r["seed"] for r in rounds]
        assert len(rounds) == 3
        if guard:
            assert len(set(seeds)) == 3 and [r["repeat_reseeded"] for r in rounds] == [False, True, True]
        else:
            assert seeds == [7, 7, 7] and not any(r["repeat_reseeded"] for r in rounds)


def test_parser_keeps_only_text_the_user_asked_for():
    from t2i_eval.req_parser import requested_text

    assert requested_text(["a"], ["a red apple on a wooden table"]) == []
    assert requested_text(["SALE"], ['a poster that says "SALE"']) == ["SALE"]
    assert requested_text(["OPEN"], ["a shop sign with the word OPEN"]) == ["OPEN"]
    assert requested_text(["Hi"], ["a cake", "write 'Hi' on it"]) == ["Hi"]
    assert requested_text(["Hi", "x"], ["a mug, 'Hi'"]) == ["Hi"]


def test_judge_sees_current_requirements_not_contradicting_history():
    from t2i_eval.agent import TURN_SEP, judge_request

    assert judge_request("a blue cup") == "a blue cup"
    told = judge_request(TURN_SEP.join(["a blue cup next to a book", "now make the cup red"]))
    assert "now make the cup red" in told and "blue" not in told


def test_parser_drops_the_color_from_the_object_name():
    from t2i_eval.req_parser import normalize_checklist

    cl = normalize_checklist({"objects": [{"name": "Red cup", "count": 1, "color": "red"},
                                          {"name": "yellow umbrella", "count": 2, "color": "Yellow"},
                                          {"name": "book", "count": 1, "color": "green"}]})
    assert [(o["name"], o["color"]) for o in cl["objects"]] == [("cup", "red"), ("umbrella", "yellow"),
                                                                 ("book", "green")]
