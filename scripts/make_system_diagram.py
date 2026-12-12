"""Final system diagram for the paper: docs/paper/figures/system_diagram.{pdf,png}.

    python scripts/make_system_diagram.py [--out docs/paper/figures]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

TEXT, TEXT2, EDGE = "#191919", "#666666", "#8a8a8a"
AGENT_BG, OFFLINE_BG, ACCENT = "#eef4fc", "#f5f5f5", "#257de0"


def box(ax, x, y, w, h, title, sub="", accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white",
                                ec=ACCENT if accent else EDGE, lw=1.3 if accent else 0.8, zorder=2))
    ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="center", fontsize=6.3, color=TEXT,
            weight="bold", zorder=3)
    if sub:
        ax.text(x + w / 2, y + h - 4.4, sub, ha="center", va="top", fontsize=5.6, color=TEXT2,
                linespacing=1.2, zorder=3)
    cy = y + h / 2
    return {"l": (x, cy), "r": (x + w, cy), "t": (x + w / 2, y + h), "b": (x + w / 2, y)}


def arrow(ax, pts, label="", lpos=None, ha="center"):
    """Polyline through `pts` with an arrow head at the end."""
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x0, x1], [y0, y1], color=TEXT2, lw=0.9, zorder=1, solid_capstyle="round")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=0.9, mutation_scale=7, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*lpos, label, fontsize=5.8, color=TEXT2, ha=ha, va="center", style="italic", zorder=3,
                bbox=dict(fc="white", ec="none", pad=0.6) if ha == "center" else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="docs/paper/figures")
    out = Path(p.parse_args().out)

    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    # bands
    ax.add_patch(FancyBboxPatch((25.5, 26), 74, 22, boxstyle="round,pad=0,rounding_size=1.5",
                                fc=AGENT_BG, ec="none", zorder=0))
    ax.text(26.8, 46.0, "Agent loop (ReAct): up to 4 rounds; early stop on all-pass or no gain in 2 rounds", fontsize=6.0, color=ACCENT, weight="bold", va="center")
    ax.add_patch(FancyBboxPatch((0.5, 0.5), 99, 21.5, boxstyle="round,pad=0,rounding_size=1.5",
                                fc=OFFLINE_BG, ec="none", zorder=0))
    ax.text(1.8, 20.3, "Offline: benchmark and knowledge", fontsize=6.2,
            color=TEXT2, weight="bold", va="center")

    # online path
    user = box(ax, 1, 31, 11, 11, "User", "Gradio chat,\nmulti-turn")
    parser = box(ax, 13.8, 31, 10.4, 11, "Parser", "LLM turns\nrequest into\nchecklist")
    retr = box(ax, 27.5, 30, 12.5, 12, "Retriever", "TF-IDF over KB,\nby element kind\n+ model (C only)")
    comp = box(ax, 41.8, 30, 12.4, 12, "Composer", "Qwen2.5-VL:\nprompt, negative,\nsteps, CFG")
    gen = box(ax, 56, 30, 15.5, 12, "generate_image", "SDXL / SDXL-Turbo;\nguardrail clamps\nsteps / CFG / neg.",
              accent=True)
    judge = box(ax, 73.2, 30, 12.6, 12, "In-loop judge", "Qwen2.5-VL:\nverdict + reason\nper element")
    ctrl = box(ax, 87.6, 30, 11, 12, "Controller", "keeps best\nround; stops\nor retries")

    arrow(ax, [user["r"], parser["l"]])
    arrow(ax, [parser["r"], retr["l"]])
    arrow(ax, [retr["r"], comp["l"]])
    arrow(ax, [comp["r"], gen["l"]])
    arrow(ax, [gen["r"], judge["l"]])
    arrow(ax, [judge["r"], ctrl["l"]])
    arrow(ax, [ctrl["b"], (ctrl["b"][0], 27.6), (retr["b"][0] - 2, 27.6), (retr["b"][0] - 2, 30)],
          "retry: failed elements + verdicts of all earlier rounds", (62.5, 27.6))
    arrow(ax, [ctrl["t"], (ctrl["t"][0], 50.5), (user["t"][0], 50.5), user["t"]],
          "best image + design explanation (which elements were fixed, and how)", (50, 50.5))

    # offline path
    bank = box(ax, 1.5, 4, 13, 12, "Prompt bank", "150 prompts,\n5 categories,\nchecklists, seeds")
    prof = box(ax, 16.4, 4, 10.4, 12, "Profile", "cond. A pass\nrates by kind\nand count")
    kb = box(ax, 28.5, 4, 12.5, 12, "Knowledge base", "22 guidelines,\nprofile notes,\nfailure→fix cases")
    evalj = box(ax, 50, 4, 16, 12, "Evaluation", "InternVL3-8B judge,\nCLIPScore, LAION\naesthetic; cond. A-D")
    logs = box(ax, 70, 4, 14, 12, "Log store", "JSONL: prompt,\nparams, verdicts,\nretrieved docs")
    harvest = box(ax, 86.5, 4, 12, 12, "Harvest", "failure → fix\npairs from logs")

    arrow(ax, [bank["r"], prof["l"]])
    arrow(ax, [prof["r"], kb["l"]])
    arrow(ax, [(retr["b"][0] + 1, 16), (retr["b"][0] + 1, 30)], "retrieved notes", (retr["b"][0] + 2, 22.5),
          ha="left")
    arrow(ax, [(gen["b"][0], 30), (gen["b"][0], 16)], "final images", (gen["b"][0] + 1, 22.5), ha="left")
    arrow(ax, [(judge["b"][0] + 2, 30), (judge["b"][0] + 2, 16)], "every round", (judge["b"][0] + 3, 22.5),
          ha="left")
    arrow(ax, [logs["r"], harvest["l"]])
    arrow(ax, [harvest["b"], (harvest["b"][0], 1.8), (kb["b"][0], 1.8), kb["b"]])
    _ = evalj

    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "system_diagram.pdf", bbox_inches="tight")
    fig.savefig(out / "system_diagram.png", dpi=220, bbox_inches="tight")
    print("wrote", out / "system_diagram.pdf")


if __name__ == "__main__":
    main()
