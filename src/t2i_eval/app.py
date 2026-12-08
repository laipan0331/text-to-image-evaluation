"""Gradio chat front end (paper Sec. 5, component g; layout follows the cover mock-up).

    left: chat          middle: current round's image + all rounds     right: element checklist + design note

Install with `pip install -e .[app]`. Run with `python -m t2i_eval app ...` (see run_eval.py).
"""
from __future__ import annotations

import html


def checklist_html(result: dict | None) -> str:
    """Per-element pass/fail cards for the best round, plus the design note."""
    if not result:
        return "<div style='color:#888'>The element checklist will appear here.</div>"
    best = result["rounds"][result["best_round"] - 1]
    by_id = {v["id"]: v for v in best.get("verdicts", [])}
    cards = []
    for e in result["elements"]:
        v = by_id.get(e["id"])
        ok = bool(v and v["satisfied"])
        color, mark = ("#16a34a", "&#10003;") if ok else ("#dc2626", "&#10007;") if v else ("#9ca3af", "?")
        reason = html.escape(v["reason"]) if v else "not judged"
        cards.append(
            f"<div style='border:1px solid {color};border-radius:8px;padding:6px 10px;margin:6px 0'>"
            f"<b style='color:{color}'>{mark}</b> <b>{html.escape(e['kind'])}</b>: {html.escape(e['text'])}"
            f"<div style='font-size:0.8em;color:#555'>{reason}</div></div>")
    note = result.get("explanation")
    if note:
        cards.append("<div style='background:#fef9c3;border-radius:8px;padding:8px 10px;margin-top:10px'>"
                     f"<b>Design note</b><div style='font-size:0.9em'>{html.escape(note)}</div></div>")
    return "".join(cards)


def round_caption(result: dict, max_rounds: int, model: str) -> str:
    best = result["rounds"][result["best_round"] - 1]
    return (f"Round {result['best_round']} of max {max_rounds} (stopped: {result['stop_reason']}) | "
            f"model {model} | seed {best['seed']}")


def bot_message(result: dict) -> str:
    lines = [f"Parsed {len(result['elements'])} elements. Ran {result['n_rounds']} round(s)."]
    for r in result["rounds"]:
        failed = [v["element"] for v in r.get("verdicts", []) if not v["satisfied"]]
        lines.append(f"Round {r['round']}: " + ("all elements pass." if r.get("all_pass") else
                                               f"failed: {'; '.join(failed) or r.get('judge_error', '?')}"))
    lines.append(f"Final prompt: {result['final_prompt']}")
    return "\n".join(lines)


def launch(session_factory, port: int = 7860) -> None:
    import gradio as gr

    def _chatbot():
        try:
            return gr.Chatbot(type="messages", height=520, label="PromptCraft")
        except TypeError:  # newer Gradio: messages format is the only format
            return gr.Chatbot(height=520, label="PromptCraft")

    def respond(message, chat, state):
        session = state or session_factory()
        if not message.strip():
            return "", chat, state, gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        res = session.send(message)
        return _render(session, res, (chat or []) + [{"role": "user", "content": message}])

    def regenerate(chat, state):
        if state is None or not state.history:
            return "", chat, state, gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        res = state.regenerate()
        return _render(state, res, (chat or []) + [{"role": "user", "content": "(regenerate with a new seed)"}])

    def _render(session, res, chat):
        cfg = session.agent.config
        chat = chat + [{"role": "assistant", "content": bot_message(res)}]
        gallery = [(r["image_path"], f"round {r['round']}: {r.get('element_pass_rate')}") for r in res["rounds"]]
        return ("", chat, session, res["final_image"], round_caption(res, cfg.max_rounds, cfg.model),
                gallery, checklist_html(res), res["final_image"])

    with gr.Blocks(title="PromptCraft") as demo:
        state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=4):
                chat = _chatbot()
                box = gr.Textbox(placeholder="Describe an image, or type a revision...", show_label=False)
                send = gr.Button("Send", variant="primary")
            with gr.Column(scale=4):
                caption = gr.Markdown("Round - of max -")
                image = gr.Image(label="Best round", type="filepath", interactive=False)
                gallery = gr.Gallery(label="All rounds", columns=4, height=140)
                with gr.Row():
                    regen = gr.Button("Regenerate")
                    download = gr.File(label="Download")
            with gr.Column(scale=3):
                gr.Markdown("**Element checklist**")
                checks = gr.HTML(checklist_html(None))
        outs = [box, chat, state, image, caption, gallery, checks, download]
        send.click(respond, [box, chat, state], outs)
        box.submit(respond, [box, chat, state], outs)
        regen.click(regenerate, [chat, state], outs)
    demo.launch(server_port=port)
