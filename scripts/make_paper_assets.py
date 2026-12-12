"""Paper tables (LaTeX, booktabs) and figures from the cluster's records.json files.

    python scripts/make_paper_assets.py \
        --main results_cluster/outputs_v100/records.json \
        --ablation none=results_cluster/outputs_v100/records_noclamp.json \
                   clamp=results_cluster/outputs_v100/records_clamponly.json \
                   +reseed=results_cluster/outputs_v100/records.json \
        --small results_cluster/outputs_v100/records.json --large results_cluster/outputs_v100_7b/records.json \
        --out docs/paper

Writes tables/{main,gain,ablation,scale}.tex, figures/gain_by_category.pdf and results_summary.json.
Only records the evaluation judge scored are used (a few judge replies are unparseable JSON).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from t2i_eval.analysis import bootstrap_ci, condition_summary, paired_gain_vs_baseline
from t2i_eval.generation import clamp_params

MODELS = ["sdxl", "sdxl-turbo"]
MODEL_TEX = {"sdxl": "SDXL", "sdxl-turbo": "SDXL-Turbo"}
CONDS = ["A", "B", "C", "D"]
COND_TEX = {"A": "A: direct", "B": "B: one-shot rewrite", "C": "C: agent + RAG", "D": "D: agent, no RAG"}
CATS = ["counting", "spatial", "color_binding", "text_rendering", "compound"]
CAT_TEX = {"counting": "Counting", "spatial": "Spatial", "color_binding": "Color binding",
           "text_rendering": "Text rendering", "compound": "Compound", "all": "All"}


def load(path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def scored(records):
    return [r for r in records if r.get("element_pass_rate") is not None]


def f2(x, nd=2):
    return "--" if x is None else f"{x:.{nd}f}"


def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print("wrote", path)


# ---------------------------------------------------------------- tables
def main_table(summary: dict) -> str:
    rows = []
    for m in MODELS:
        best = max(summary[f"{c}/{m}"]["element_pass_rate"] for c in CONDS if f"{c}/{m}" in summary)
        rows.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{MODEL_TEX[m]}}}}} \\")
        for c in CONDS:
            s = summary.get(f"{c}/{m}")
            if not s:
                continue
            lo, hi = s["element_pass_rate_ci95"]
            pr = f2(s["element_pass_rate"], 3)
            pr = rf"\textbf{{{pr}}}" if s["element_pass_rate"] == best else pr
            rows.append(f"{COND_TEX[c]} & {pr} [{lo:.3f}, {hi:.3f}] & {f2(s['prompt_all_pass_rate'], 3)} & "
                        f"{f2(s['clip_score'], 3)} & {f2(s['aesthetic_score'])} & {f2(s['rounds'])} & "
                        f"{f2(s['latency_s'], 1)} & {s['llm_tokens']:.0f} \\\\")
        rows.append(r"\midrule")
    rows[-1] = r"\bottomrule"
    return "\n".join([
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\begin{tabular}{lccccccc}", r"\toprule",
        r"Condition & Element pass rate [95\% CI] & All-pass & CLIPScore & Aesthetic & Rounds & Latency (s) & LLM tokens \\",
        r"\midrule", *rows, r"\end{tabular}",
        r"\caption{Main results on the 150-prompt benchmark (agent: Qwen2.5-VL-3B; evaluation judge: InternVL3-8B). "
        r"Element pass rate and all-pass rate come from the evaluation judge; the CI is a 95\% bootstrap over prompts. "
        r"Best pass rate per model in bold. Latency is wall-clock time per request, including LLM calls.}",
        r"\label{tab:main}", r"\end{table*}", ""])


def gain_table(gain: dict) -> str:
    head = " & ".join(f"{c}" for _ in MODELS for c in "BCD")
    rows = []
    for cat in CATS + ["all"]:
        cells = []
        for m in MODELS:
            for c in "BCD":
                g = gain.get(f"{c}-vs-A/{m}/{cat}")
                if not g or g["mean_gain"] is None:
                    cells.append("--")
                    continue
                lo, hi = g["ci95"]
                mark = r"$^\dagger$" if lo > 0 or hi < 0 else ""
                cells.append(f"{round(g['mean_gain'], 3) + 0.0:+.3f}{mark}".replace("-", "$-$").replace("+", "$+$"))
        if cat == "all":
            rows.append(r"\midrule")
        rows.append(f"{CAT_TEX[cat]} & " + " & ".join(cells) + r" \\")
    return "\n".join([
        r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\columnwidth}{!}{\begin{tabular}{lcccccc}", r"\toprule",
        r" & \multicolumn{3}{c}{SDXL} & \multicolumn{3}{c}{SDXL-Turbo} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        f"Category & {head} \\\\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}}",
        r"\caption{Paired gain in element pass rate over condition A on the same prompt and seed. "
        r"$^\dagger$: the 95\% bootstrap CI excludes 0.}",
        r"\label{tab:gain}", r"\end{table}", ""])


def clamp_rate(records) -> dict:
    """Share of agent rounds whose requested sampler settings fall outside the model's valid range."""
    out = {}
    for m in MODELS:
        for c in "CD":
            rounds = [x for r in records if r.get("condition") == c and r["model"] == m for x in r.get("rounds", [])]
            if rounds:
                req = [x.get("requested") or {"steps": x.get("steps"), "guidance": x.get("guidance"),
                                              "negative_prompt": x.get("negative_prompt", "")} for x in rounds]
                out[f"{c}/{m}"] = sum(clamp_params(m, **q)["clamped"] for q in req) / len(req)
    return out


def repeat_rate(records) -> dict:
    """Share of retry rounds whose proposal (prompt, negative, steps, CFG) equals the previous round's.

    Measured on the composer's proposal, before any reseeding, so it is comparable across variants."""
    out = {}
    for m in MODELS:
        for c in "CD":
            pairs = [(p, b) for r in records if r.get("condition") == c and r["model"] == m
                     for p, b in zip(r.get("rounds", []), r.get("rounds", [])[1:])]
            if pairs:
                key = lambda x: (x["prompt"], x["negative_prompt"], x["steps"], x["guidance"])  # noqa: E731
                out[f"{c}/{m}"] = sum(key(p) == key(b) for p, b in pairs) / len(pairs)
    return out


def ablation_table(variants: list[tuple[str, list[dict]]]) -> tuple[str, dict]:
    """One row per condition x guard variant: does each tool-side guard help?"""
    stats = {}
    for label, recs in variants:
        stats[label] = {"summary": condition_summary(scored(recs)), "oob": clamp_rate(recs),
                        "repeat": repeat_rate(recs)}
    rows = []
    for m in MODELS:
        rows.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{MODEL_TEX[m]}}}}} \\")
        for c in "CD":
            for label, _ in variants:
                s = stats[label]["summary"].get(f"{c}/{m}")
                if not s:
                    continue
                pct = lambda d: "--" if d.get(f"{c}/{m}") is None else f"{100 * d[f'{c}/{m}']:.0f}\\%"  # noqa: E731
                rows.append(f"{c} & {label} & {f2(s['element_pass_rate'], 3)} & "
                            f"{f2(s['prompt_all_pass_rate'], 3)} & {f2(s['aesthetic_score'])} & "
                            f"{f2(s['latency_s'], 1)} & {pct(stats[label]['oob'])} & "
                            f"{pct(stats[label]['repeat'])} \\\\")
        rows.append(r"\midrule")
    rows[-1] = r"\bottomrule"
    tex = "\n".join([
        r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\columnwidth}{!}{\begin{tabular}{llcccccc}", r"\toprule",
        r"Cond. & Guards & Pass & All-pass & Aesth. & Lat. (s) & Out of range & Repeats \\", r"\midrule",
        *rows, r"\end{tabular}}",
        r"\caption{Tool-side guard ablation (agent: Qwen2.5-VL-3B). \emph{none}: the composer's steps, CFG and "
        r"negative prompt reach the diffusion model unchecked; \emph{clamp}: they are clamped to the model's valid "
        r"range; \emph{+reseed}: a round that repeats an earlier one is given a fresh seed. "
        r"Out of range: rounds whose \emph{requested} settings violate the range. "
        r"Repeats: retry rounds whose proposal is identical to the previous round's.}",
        r"\label{tab:ablation}", r"\end{table}", ""])
    return tex, stats


def scale_table(small: list[dict], large: list[dict], names=("3B", "7B")) -> tuple[str, dict]:
    m = "sdxl-turbo"
    ids = ({r["prompt_id"] for r in scored(large) if r["model"] == m and r.get("condition") == "C"}
           & {r["prompt_id"] for r in scored(small) if r["model"] == m and r.get("condition") == "C"})
    sums = {}
    for name, recs in zip(names, (small, large)):
        sub = [r for r in scored(recs) if r["model"] == m and r["prompt_id"] in ids]
        sums[name] = condition_summary(sub)
    rows = []
    for c in CONDS:
        cells = []
        for name in names:
            s = sums[name].get(f"{c}/{m}")
            gap = f2(s and s["loop_minus_eval_pass_rate"], 3) if c in "CD" else "--"
            gap = gap.replace("-", "$-$", 1) if gap.startswith("-0") else gap
            cells += [f2(s and s["element_pass_rate"], 3), f2(s and s["prompt_all_pass_rate"], 3), gap]
        rows.append(f"{COND_TEX[c]} & " + " & ".join(cells) + r" \\")
    tex = "\n".join([
        r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\columnwidth}{!}{\begin{tabular}{lcccccc}", r"\toprule",
        rf" & \multicolumn{{3}}{{c}}{{Agent {names[0]}}} & \multicolumn{{3}}{{c}}{{Agent {names[1]}}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Condition & Pass & All-pass & Gap & Pass & All-pass & Gap \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}}",
        rf"\caption{{Agent size on SDXL-Turbo: the first 15 prompts of each category that both runs scored "
        rf"({len(ids)} prompts). Gap: in-loop judge pass rate "
        r"minus evaluation-judge pass rate on the final image (positive = the agent's own judge is more lenient).}",
        r"\label{tab:scale}", r"\end{table}", ""])
    return tex, {"n_prompts": len(ids), **sums}


# ---------------------------------------------------------------- figure
SERIES = {"B": ("#257de0", "o"), "C": ("#f47230", "s"), "D": ("#00b894", "^")}  # palette slots 1-3, validated
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def gain_figure(gain: dict, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": TEXT2,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT,
                         "pdf.fonttype": 42})
    cats = CATS + ["all"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    lo_all, hi_all = 0, 0
    for ax, m in zip(axes, MODELS):
        for i, c in enumerate("BCD"):
            color, marker = SERIES[c]
            for j, cat in enumerate(cats):
                g = gain.get(f"{c}-vs-A/{m}/{cat}")
                if not g or g["mean_gain"] is None:
                    continue
                y = j + (i - 1) * 0.24
                lo, hi = g["ci95"]
                lo_all, hi_all = min(lo_all, lo), max(hi_all, hi)
                ax.plot([lo, hi], [y, y], color=color, lw=1.2, solid_capstyle="round", zorder=2)
                ax.plot(g["mean_gain"], y, marker=marker, ms=5, color=color, mec="white", mew=0.8, ls="none",
                        zorder=3, label=COND_TEX[c] if j == 0 else None)
        ax.axvline(0, color=TEXT2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.axhline(len(cats) - 1.5, color=GRID, lw=0.8, zorder=0)  # separates "All" from the categories
        ax.set_title(MODEL_TEX[m], color=TEXT, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Gain in element pass rate vs. A")
    pad = 0.03
    for ax in axes:
        ax.set_xlim(lo_all - pad, hi_all + pad)
    axes[0].set_yticks(range(len(cats)), [CAT_TEX[c] for c in cats])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.02),
               labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print("wrote", path)


# ---------------------------------------------------------------- summary for the text
def details(records) -> dict:
    out = {}
    for m in MODELS:
        for c in "BCD":
            rs = [r for r in records if r.get("condition") == c and r["model"] == m]
            if not rs:
                continue
            best = Counter(r.get("best_round") for r in rs)
            improved = [r for r in rs if r.get("rounds") and r["rounds"][0].get("element_pass_rate") is not None
                        and r.get("loop_pass_rate") is not None]
            out[f"{c}/{m}"] = {
                "best_round": dict(best), "stop": dict(Counter(r.get("stop_reason") for r in rs)),
                "composer_errors": sum(bool(x.get("composer_error")) for r in rs for x in r.get("rounds", [])),
                "loop_round1_pass": sum(r["rounds"][0]["element_pass_rate"] for r in improved) / max(1, len(improved)),
                "loop_final_pass": sum(r["loop_pass_rate"] for r in improved) / max(1, len(improved)),
                "eval_judge_errors": sum(bool(r.get("judge_error")) for r in rs),
                # the in-loop judge declared every element satisfied, the evaluation judge did not
                "loop_allpass_eval_fail": sum(r.get("stop_reason") == "all_pass" and r.get("all_pass") is False
                                              for r in rs),
                "loop_allpass": sum(r.get("stop_reason") == "all_pass" for r in rs),
            }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--main", required=True, help="records of the final system")
    p.add_argument("--ablation", nargs="+", default=[], metavar="LABEL=PATH",
                   help="guard variants in table order, e.g. none=records_noclamp.json clamp=... +reseed=...")
    p.add_argument("--small")
    p.add_argument("--large")
    p.add_argument("--out", default="docs/paper")
    a = p.parse_args()
    out = Path(a.out)
    recs = load(a.main)
    sc = scored(recs)
    summary, gain = condition_summary(sc), paired_gain_vs_baseline(sc)
    write(out / "tables" / "main.tex", main_table(summary))
    write(out / "tables" / "gain.tex", gain_table(gain))
    gain_figure(gain, out / "figures" / "gain_by_category.pdf")
    res = {"summary": summary, "gain": gain, "details": details(recs), "n_unscored": len(recs) - len(sc),
           "out_of_range": clamp_rate(recs), "repeats": repeat_rate(recs)}
    if a.ablation:
        variants = [(spec.split("=", 1)[0], load(spec.split("=", 1)[1])) for spec in a.ablation]
        tex, res["ablation"] = ablation_table(variants)
        for label, recs_v in variants:
            res["ablation"][label]["details"] = details(recs_v)
        write(out / "tables" / "ablation.tex", tex)
    if a.small and a.large:
        tex, res["scale"] = scale_table(load(a.small), load(a.large))
        res["scale"]["repeats"] = {"small": repeat_rate(load(a.small)), "large": repeat_rate(load(a.large))}
        res["scale"]["out_of_range"] = {"small": clamp_rate(load(a.small)), "large": clamp_rate(load(a.large))}
        write(out / "tables" / "scale.tex", tex)
    write(out / "results_summary.json", json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
