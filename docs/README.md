# MotorAssistEnv documentation

![MotorAssistEnv — Closed-Loop Deep Brain Stimulation RL Benchmark for Parkinson's Disease](./images/social-preview.jpg)

Start with the [project README](../README.md) for an overview, installation and a quick start.

## How the environment works

| Document | What it covers |
|---|---|
| [PROBLEM.md](./PROBLEM.md) | The clinical problem: why adaptive, closed-loop DBS needs a learned controller |
| [ARCHITECTURE.md](./ARCHITECTURE.md) | How the code is organised: calibration, dynamics, events, tasks, graders, server, and [3D viewer guide](./ARCHITECTURE.md#running-and-inspecting-the-3d-viewer) |
| [CALIBRATION.md](./CALIBRATION.md) | How the Fleming et al. (2023) simulation outputs become the environment's ground truth |
| [STATE_ACTION_SPACE.md](./STATE_ACTION_SPACE.md) | Every observation field and action parameter, with units and ranges |
| [TASKS.md](./TASKS.md) | The ten tasks: patient profiles, events, episode lengths, success thresholds |
| [REWARD_DESIGN.md](./REWARD_DESIGN.md) | Reward terms, their clinical motivation, and the reward-hacking audit |

## Evaluation and research context

| Document | What it covers |
|---|---|
| [BENCHMARK_GRADE.md](./BENCHMARK_GRADE.md) | Why the environment is designed as a benchmark: held-out cases, difficulty ladder, baselines |
| [RESEARCH_AND_REFERENCES.md](./RESEARCH_AND_REFERENCES.md) | Annotated bibliography: source models, clinical literature, related RL-for-DBS work |
| [references.bib](./references.bib) | BibTeX for the verified references, for use in papers |
| [GLOSSARY.md](./GLOSSARY.md) | Clinical and machine-learning terms used across the docs |
| [LIMITATIONS.md](./LIMITATIONS.md) | What the simulator and the reported results do **not** establish: read before citing results |

## Results and write-ups

| Document | What it covers |
|---|---|
| [RESULTS.md](./RESULTS.md) | Training narrative: zero-shot baselines, SFT, GRPO runs, plots and scores |
| [LEADERBOARD.md](./LEADERBOARD.md) | Every policy and model with a committed result, with 95% confidence intervals (generated) |
| [EXTENDING.md](./EXTENDING.md) | Adding a policy (and putting it on the leaderboard), a patient profile or a task |
| [RL.md](./RL.md) | Training with standard RL libraries: the Gymnasium interface, spaces, reward modes, seeds |
| [CONTRIBUTOR_START.md](./CONTRIBUTOR_START.md) | Newcomer guide: choosing a first task, claiming issues, running focused tests |
| [CI_TROUBLESHOOTING.md](./CI_TROUBLESHOOTING.md) | Reading failing GitHub Actions logs, mapping CI jobs to local commands, and asking for help |
| [PROJECT_IDEAS.md](./PROJECT_IDEAS.md) | Larger RL, control, neuroscience and tooling projects built on MotorAssistEnv |
| [EVALUATING_THE_ADAPTER.md](./EVALUATING_THE_ADAPTER.md) | How to measure the adapter against its base model: protocol, commands, cost, partial results |
| [MODEL.md](./MODEL.md) | Copy of the model card for the released LoRA adapter (`virustechhacks/dbs-grpo-qwen3-4b`) |
| [BLOG.md](./BLOG.md) | Non-technical write-up of the project |

Saved results and how each was produced: [`outputs/README.md`](../outputs/README.md).
Figures and how each was produced: [`plots/README.md`](../plots/README.md).
Data provenance and licensing of the Fleming model data:
[`parkinsons_Motor/fleming-model-based-brain/README.md`](../parkinsons_Motor/fleming-model-based-brain/README.md).
