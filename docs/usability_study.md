# Usability study protocol (3–5 users)

This is the small usability study from Sec. 4 (contribution 3) of the paper. It is separate from the blind image rating done with `human-export`, which scores images. This study scores the chat experience.

## Participants
3–5 people: at least two designers or digital-media creators, and at least one casual user with no prompt-writing experience. Record each person's prior use of T2I tools (none / occasional / regular).

## Setup
- Run `python -m t2i_eval app --models sdxl --llm-model <llm> --loop-judge-model <judge>` with a fixed `--max-rounds 4`.
- Baseline: the same model with direct prompting, where the participant types prompts and regenerates by hand (condition A, done interactively).
- Counterbalance the order: half the participants use the baseline first, half use PromptCraft first.

## Tasks (about 10 minutes each, the same set for both tools)
1. Sale poster: "three red cats to the left of a sofa, flat poster style, with the word SALE". Then change the background to warm yellow.
2. Product mock-up: two objects with different colors in a specified arrangement (for example a blue cup to the right of a green book).
3. A free task from the participant's own work.

## Measures
| Measure | How |
| --- | --- |
| Task success | The participant says whether the final image is usable for the task (yes / no) |
| Iterations | Messages sent or prompts edited before success or giving up (taken from the logs) |
| Time on task | Stopwatch, or timestamps in `outputs/logs/chat-*.jsonl` |
| Perceived workload | NASA-TLX raw, 6 items |
| Usability | SUS, 10 items |
| Trust in the checklist | "The element checklist matched what I saw in the image" (1–5) |
| Explanation usefulness | "The design note helped me decide what to change" (1–5) |

## Analysis
With n ≤ 5, report per-participant tables and medians, not significance tests. Quote observations, especially where the in-loop judge's checklist disagreed with the participant's own view: these feed the metric-bias analysis.
