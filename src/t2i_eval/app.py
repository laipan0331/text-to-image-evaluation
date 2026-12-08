"""Gradio chat front end (paper Sec. 5, component g; layout follows the cover mock-up).

    left: chat          middle: best round's image + all rounds     right: element checklist + design note

The chat streams each agent round as it finishes (thought -> prompt -> judge verdicts), then posts
the final image and the design note, so the whole user <-> LLM exchange is visible in the chat.

Install with `pip install -e .[app]`. Run with `python -m t2i_eval app ...` (see run_eval.py).
On a remote GPU node use `--host 0.0.0.0` with an SSH tunnel, or `--share` for a public link.
"""
from __future__ import annotations

import html
import queue
import threading

EXAMPLES = [
    "Three red cats to the left of a sofa, flat poster style, with the word SALE.",
    "A blue cup to the right of a green book on a wooden table, product photo.",
    "Two yellow umbrellas above a black bicycle, watercolor.",
]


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


STOP_TEXT = {"all_pass": "every element passed", "max_rounds": "reached the round limit",
             "no_improvement": "no improvement for several rounds", "single_shot": "single shot"}


def round_message(r: dict) -> str:
    """One chat line per agent round: the thought, the prompt it tried, and what the judge said."""
    vs = r.get("verdicts", [])
    head = f"**Round {r['round']}**"
    if vs:
        head += f" | {sum(v['satisfied'] for v in vs)}/{len(vs)} elements pass"
    lines = [head]
    if r.get("thought"):
        lines.append(f"Thought: {r['thought']}")
    lines.append(f"Prompt: `{r['prompt']}`")
    failed = [v["element"] for v in vs if not v["satisfied"]]
    if r.get("judge_error"):
        lines.append(f"Judge error: {r['judge_error']}")
    elif failed:
        lines.append("Still failing: " + "; ".join(failed))
    elif vs:
        lines.append("All elements pass.")
    return "\n\n".join(lines)


def bot_message(result: dict) -> str:
    """Final summary: what was parsed, why the loop stopped, the final prompt and the design note."""
    best = result["rounds"][result["best_round"] - 1]
    vs = best.get("verdicts", [])
    lines = [f"**Done** after {result['n_rounds']} round(s) ({STOP_TEXT.get(result['stop_reason'], result['stop_reason'])}). "
             f"Showing round {result['best_round']}"
             + (f": {sum(v['satisfied'] for v in vs)}/{len(vs)} elements pass." if vs else "."),
             f"Final prompt: `{result['final_prompt']}`"]
    if result.get("explanation"):
        lines.append(f"**Design note:** {result['explanation']}")
    lines.append("_Send a follow-up message to revise, or press Regenerate for a new seed._")
    return "\n\n".join(lines)


def parsed_message(session) -> str:
    """Shows the user how their message was turned into the element checklist."""
    cl = session.checklist or {}
    items = []
    for o in cl.get("objects", []):
        items.append(f"{o.get('count', 1)} x {(o.get('color') + ' ') if o.get('color') else ''}{o['name']}")
    items += [f"{r['subject']} {r['relation']} {r['object']}" for r in cl.get("relations", [])]
    items += [f'text "{t}"' for t in cl.get("text", [])]
    if cl.get("style"):
        items.append(f"style: {cl['style']}")
    items += cl.get("attributes", [])
    return "Checklist: " + ("; ".join(items) if items else "(no verifiable elements found)")


def run_streaming(fn, *args):
    """Run `fn(*args, on_round=cb)` in a thread; yield ('round', r) per round, then ('done', result).

    An exception in `fn` is yielded as ('error', exc) instead of killing the UI.
    """
    q: queue.Queue = queue.Queue()

    def work():
        try:
            q.put(("done", fn(*args, on_round=lambda r: q.put(("round", r)))))
        except Exception as exc:  # noqa: BLE001 - shown to the user
            q.put(("error", exc))

    threading.Thread(target=work, daemon=True).start()
    while True:
        kind, payload = q.get()
        yield kind, payload
        if kind in ("done", "error"):
            return


def build_demo(session_factory):
    import gradio as gr

    def _chatbot():
        try:
            return gr.Chatbot(type="messages", height=560, label="PromptCraft")
        except TypeError:  # Gradio >= 6: messages format is the only format
            return gr.Chatbot(height=560, label="PromptCraft")

    def _stream(session, fn, args, chat):
        """Generator of UI updates: (box, chat, state, image, caption, gallery, checks, download)."""
        skip = gr.update()
        yield "", chat, session, skip, skip, skip, skip, skip
        for kind, payload in run_streaming(fn, *args):
            if kind == "round":
                if len(chat) == 1 or chat[-1]["role"] == "user":
                    chat = chat + [{"role": "assistant", "content": parsed_message(session)}]
                chat = chat + [{"role": "assistant", "content": round_message(payload)}]
                yield "", chat, session, payload["image_path"], f"Round {payload['round']} (running)", skip, skip, skip
            elif kind == "error":
                chat = chat + [{"role": "assistant",
                                "content": f"Something went wrong: {type(payload).__name__}: {payload}"}]
                yield "", chat, session, skip, skip, skip, skip, skip
            else:
                res, cfg = payload, session.agent.config
                chat = chat + [{"role": "assistant", "content": {"path": res["final_image"]}},
                               {"role": "assistant", "content": bot_message(res)}]
                gallery = [(r["image_path"], f"round {r['round']}: {r.get('element_pass_rate')}")
                           for r in res["rounds"]]
                yield ("", chat, session, res["final_image"], round_caption(res, cfg.max_rounds, cfg.model),
                       gallery, checklist_html(res), res["final_image"])

    def respond(message, chat, state):
        chat = list(chat or [])
        if not (message or "").strip():
            yield message, chat, state, *([gr.update()] * 5)
            return
        session = state or session_factory()
        chat.append({"role": "user", "content": message})
        yield from _stream(session, session.send, (message,), chat)

    def regenerate(chat, state):
        chat = list(chat or [])
        if state is None or not state.history:
            yield "", chat, state, *([gr.update()] * 5)
            return
        chat.append({"role": "user", "content": "(regenerate with a new seed)"})
        yield from _stream(state, state.regenerate, (), chat)

    def reset():
        return "", [], None, None, "Round - of max -", [], checklist_html(None), None

    with gr.Blocks(title="PromptCraft") as demo:
        gr.Markdown("## PromptCraft: an evaluation-driven chatbot for text-to-image creation\n"
                    "Describe an image. The agent turns it into an element checklist, writes a prompt, "
                    "generates, checks every element with a vision judge, and rewrites only what failed.")
        state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=4):
                chat = _chatbot()
                box = gr.Textbox(placeholder="Describe an image, or type a revision...", show_label=False)
                with gr.Row():
                    send = gr.Button("Send", variant="primary")
                    new = gr.Button("New chat")
                gr.Examples(EXAMPLES, inputs=box)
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
        new.click(reset, None, outs)
    return demo


def launch(session_factory, port: int = 7860, host: str = "127.0.0.1", share: bool = False) -> None:
    # one job at a time: all sessions share one GPU and one set of diffusion pipelines
    build_demo(session_factory).queue(default_concurrency_limit=1).launch(
        server_name=host, server_port=port, share=share)
