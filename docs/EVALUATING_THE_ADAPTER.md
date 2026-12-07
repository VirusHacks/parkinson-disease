# Evaluating the released adapter

`parkinsons_Motor.training.adapter_eval` measures what the GRPO LoRA adapter
([`virustechhacks/dbs-grpo-qwen3-4b`](https://huggingface.co/virustechhacks/dbs-grpo-qwen3-4b))
adds over its own base model. Every (task, seed) episode is played twice, with the adapter on
("trained") and off ("base", PEFT's `disable_adapter`). Weights, seeds, prompts and decoding are
otherwise identical, so the per-seed difference is the adapter's effect.

## Protocol

| Setting | Value | Why |
|---|---|---|
| Tasks | easy, medium, hard | the three public tasks |
| Seeds | 101, 202, 303, 404, 505 | `EVAL_SEEDS` in the training notebook |
| Episode length | the task's full length (36, 60, 150 steps) | the grader scores an episode only when it ends; see below |
| Decoding | greedy, `max_new_tokens=256`, thinking off | the repository default; a valid action is a short JSON object |
| Model | `unsloth/Qwen3-4B-unsloth-bnb-4bit` in 4-bit, fp16 compute | the adapter's base; fp16 as on the T4 it was trained on |
| Revisions | adapter `177202c`, base `bbe12eb` | pinned, so the run is reproducible |

**Full-length episodes.** The training notebook evaluated with the training turn caps, including
`hard: 30` of 150 steps. A truncated episode never reaches the grader and scores 0.0 whatever the
policy did, so that evaluation could not measure hard at all. Evaluation now plays every episode
to the end, and `Trajectory.truncated` flags any episode that is cut short.

## Running it

From the repository root, with the Git LFS data pulled (see the README's installation
section), on one GPU (a T4 is enough):

```bash
pip install "openenv-core[core]==0.2.3" "scipy==1.17.1" "transformers==4.57.1" \
    "peft==0.17.1" "accelerate==1.10.1" "bitsandbytes==0.48.1"
python -m parkinsons_Motor.training.adapter_eval --out runs/adapter_eval
```

These are the versions the SageMaker run used, on PyTorch 2.6 with CUDA 12.6.

With two GPUs (for example Kaggle's T4 x2), run one process per GPU on half the seeds and merge:

```bash
CUDA_VISIBLE_DEVICES=0 python -m parkinsons_Motor.training.adapter_eval --out runs/gpu0 --seeds 101 303 505 --port 8000 &
CUDA_VISIBLE_DEVICES=1 python -m parkinsons_Motor.training.adapter_eval --out runs/gpu1 --seeds 202 404 --port 8001 &
wait
python -m parkinsons_Motor.training.adapter_eval --merge runs/gpu0/results.jsonl runs/gpu1/results.jsonl --out runs/adapter_eval
```

Each process starts its own environment server. Finished episodes are appended to
`results.jsonl` as they complete, and a restarted run skips them, so a preempted job loses at most
the episodes in flight. `summary.json` holds each variant's scores per task and the paired
per-seed differences.

`--dry-run` replaces the model with a constant-action stub, which needs no GPU and checks the whole
pipeline in a few seconds.

## Cost and speed

All episodes run concurrently, and the prompts that arrive together are generated as one batch
per variant. Played one at a time on a T4, an episode with the adapter took about 12 s per step:
the adapter often produced output that didn't parse as an action and ran on to the 1,024-token
limit the notebook used. That pace makes the full protocol (2,460 steps) take roughly 8 hours.
Batching and the 256-token default are what make it practical.

Batched greedy decoding can differ from unbatched decoding in rare tokens, because padding
changes low-order bits.

## Results

The full protocol ran on a Kaggle Tesla T4 on 2026-12-07, at commit `fb15dd9`. It took 93 minutes.
Raw episodes are in [`outputs/eval/adapter/results.jsonl`](../outputs/eval/adapter/results.jsonl),
and the summary, with versions and environment, is in
[`outputs/eval/adapter/summary.json`](../outputs/eval/adapter/summary.json). Seeds 101, 202, 303,
404 and 505; greedy decoding; `max_new_tokens=256`; full episode length.

| Task | Adapter on | Adapter off (base) | Paired difference | Adapter better |
|---|---|---|---|---|
| easy | 0.736 ± 0.014, pass 5/5, 5.4 invalid actions | 0.784 ± 0.033, pass 5/5, 0 invalid | −0.048 | 0/5 seeds |
| medium | 0.542 ± 0.010, pass 5/5, 0.4 invalid | 0.525 ± 0.014, pass 4/5, 0 invalid | +0.017 | 4/5 seeds |
| hard | 0.346 ± 0.011, pass 0/5, 9.8 invalid | 0.345 ± 0.003, pass 0/5, 0 invalid | +0.002 | 4/5 seeds |

(± is the sample standard deviation over seeds.)

What this shows:

- **Easy:** the adapter is worse than its own base model on every seed. It also produces invalid
  actions, which the base model never does.
- **Medium:** the adapter is slightly better and passes one more seed. The difference is small
  next to the spread over five seeds.
- **Hard:** the two are indistinguishable, and neither passes.
- **Projections:** these measurements are below the projected scores marked † elsewhere in the
  docs (easy 0.830, medium 0.610, hard 0.480; see
  [#60](https://github.com/VirusHacks/parkinson-disease/issues/60)). Those projections still need
  a committed run to back them.

### Earlier spot check

Four easy episodes played one at a time on a SageMaker T4 (`max_new_tokens=1024`, before the
batched script existed):

| Seed | Adapter on | Adapter off |
|---|---|---|
| 101 | 0.740 (7 invalid actions) | 0.755 (0 invalid) |
| 202 | 0.735 (6 invalid) | 0.832 (0 invalid) |

Both seeds pass the easy threshold either way. On both, the base model scored higher and never
produced an invalid action. Two seeds couldn't establish an effect; the full run above supersedes this check.
