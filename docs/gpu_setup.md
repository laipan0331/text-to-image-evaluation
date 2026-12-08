# Running PromptCraft on a university GPU cluster

Everything runs on one GPU node. vLLM serves the open-weight LLM and judges through an
OpenAI-compatible API. Diffusers runs SDXL and SDXL-Turbo in the same job. No paid API is needed.

| Role | Default model | Served as | Port |
| --- | --- | --- | --- |
| Agent LLM, requirement parser, one-shot rewriter (B), in-loop judge, design explainer | `Qwen/Qwen2.5-VL-7B-Instruct` | `qwen2.5-vl-7b` | 8001 |
| Evaluation judge (different model family from the in-loop judge) | `OpenGVLab/InternVL3-8B` | `internvl3-8b` | 8002 |
| Image generation | `stabilityai/stable-diffusion-xl-base-1.0`, `stabilityai/sdxl-turbo` | diffusers, fp16 | n/a |
| CLIPScore / aesthetic | `openai/clip-vit-base-patch32` / LAION aesthetic predictor v2 on `openai/clip-vit-large-patch14` | transformers | n/a |

Using a different model family for the evaluation judge keeps the agent from being scored by
the same model it optimized against. The code refuses to run if the two names are equal.

## 1. Environments (once, on the login node)

vLLM pins its own torch version, so give it a separate environment:

```bash
python -m venv ~/envs/promptcraft && source ~/envs/promptcraft/bin/activate
pip install -e ".[app,test]"            # torch with CUDA: follow pytorch.org for your CUDA version
python -m pytest tests                   # offline tests, no GPU needed

python -m venv ~/envs/vllm && ~/envs/vllm/bin/pip install vllm
export VLLM=~/envs/vllm/bin/vllm         # used by scripts/serve_vllm.sh
export HF_HOME=~/scratch/hf              # ~40 GB of model weights
```

If compute nodes have no internet access, download the weights on the login node first:
`huggingface-cli download <model>` for the four Hugging Face models above. For the LAION
weights, download `sac+logos+ava1-l14-linearMSE.pth` and set `LAION_AESTHETIC_WEIGHTS=/path/to/it`.

## 2. Pilot run, then the full run

```bash
sbatch --export=ALL,LIMIT=5 scripts/phase2.sbatch   # 25 prompts: check logs/phase2-*.out and outputs/
sbatch scripts/phase2.sbatch                        # all 150 prompts x 2 models x 4 conditions
```

`scripts/run_phase2.sh` runs the six stages in order and starts only one vLLM server at a time.
Every stage resumes, so if the job hits its time limit, submit it again. Edit the `#SBATCH` lines
(partition, GPU constraint, time) to match `sinfo` on your cluster.

GPU memory: the agent stage holds Qwen2.5-VL-7B (vLLM, `GPU_UTIL=0.55` of the card) plus both
SDXL pipelines (~14 GB). That fits an A100 40 GB. On an 80 GB card you can raise `GPU_UTIL` to 0.7.
On a 24 GB card, run one model at a time (`MODELS=sdxl`) and use
`AGENT_MODEL=Qwen/Qwen2.5-VL-7B-Instruct-AWQ`.

## 3. Interactive chat (demo video, usability study)

```bash
srun --partition=gpu --gres=gpu:1 --time=02:00:00 --pty bash
source ~/envs/promptcraft/bin/activate
scripts/demo_app.sh                 # vLLM agent server + Gradio on 0.0.0.0:7860
# laptop:  ssh -L 7860:<gpu-node>:7860 <user>@<login-node>   then open http://localhost:7860
# or:      SHARE=1 scripts/demo_app.sh   for a temporary public gradio.live link
```

Run the full pipeline (or at least stages 1–4) first, so the chat retrieves the measured
capability profile and the failure cases.

## Using another model

Any OpenAI-compatible endpoint works. Set the role's URL and pass the served model names:

```bash
export PROMPTCRAFT_LLM_BASE_URL=http://host:8001/v1         # agent LLM + parser
export PROMPTCRAFT_LOOP_JUDGE_BASE_URL=http://host:8001/v1  # in-loop judge + explainer
export PROMPTCRAFT_JUDGE_BASE_URL=http://host:8002/v1       # evaluation judge
```

Each variable can also be passed as a flag (`--llm-base-url`, `--loop-judge-base-url`,
`--judge-base-url`). Without them the code falls back to `OPENAI_BASE_URL`, then to OpenAI itself.
