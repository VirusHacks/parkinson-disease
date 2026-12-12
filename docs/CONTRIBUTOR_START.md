# Your first contribution

You can help MotorAssistEnv with documentation, Python tests, developer tooling or research
questions. The documentation and scripted-policy tests need no GPU, paid API or medical
background. Scientific changes need supporting evidence and an area maintainer's review.

## Choose a route

| Your interest | Start here | First useful result |
|---|---|---|
| Writing and explaining | [Unassigned documentation issues](https://github.com/VirusHacks/parkinson-disease/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3Adocs) | A verified example or explanation that helps the next reader |
| Python and tests | [Available good first issues](https://github.com/VirusHacks/parkinson-disease/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22good+first+issue%22) | A small fix or regression test with a clear reason |
| Tooling and CI | [CI issues](https://github.com/VirusHacks/parkinson-disease/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3Aci) | A reproducible check or a better development workflow |
| Controllers and research | [Research issues](https://github.com/VirusHacks/parkinson-disease/issues?q=is%3Aissue+is%3Aopen+label%3Aresearch) and [the roadmap](../ROADMAP.md) | A focused question, reproduced result or evidence-backed proposal |

`good first issue` means the scope is bounded and starting points are provided. `help wanted`
can involve design decisions or unfamiliar systems; read the experience note before claiming.
If nothing fits, describe your interests in the
[welcome Discussion](https://github.com/VirusHacks/parkinson-disease/discussions/257).

## Claim one task and ask early

1. Read the issue, existing comments and linked pull requests. Check that nobody is assigned.
2. Comment `/take`. The assignment bot confirms a successful claim. A sentence such as
   "I'd like to work on this" alone does not trigger the bot.
3. Keep one newcomer issue in progress at a time. Returning contributors can choose more
   involved `help wanted` tasks or offer review help, leaving starter work available.
4. Post a short question or approach if anything is uncertain. A draft PR is welcome before
   the implementation is complete.

Assignments are coordination aids, not deadlines. If you need to step away, comment `/untake` on
the issue to release it immediately. To keep starter issues moving, the bot posts a gentle check-in
after 7 days with no linked PR or update and releases the claim after 10 days; we never close
newcomer questions just because they have gone quiet.

## Set up only what you need

You can open the repository directly in **GitHub Codespaces** (the
[dev container](../.devcontainer/devcontainer.json) preinstalls Git LFS, `uv`, Python 3.12 and
runs the smoke tests), or follow [CONTRIBUTING](../CONTRIBUTING.md#development-setup) for local
setup. For a first look at the simulator, use the [10-minute tutorial](./TUTORIAL.md) or the
[5-minute CPU Gymnasium notebook](../notebooks/quickstart_gym_controller.ipynb). Looking for a
larger capstone or research sprint? See [PROJECT_IDEAS.md](./PROJECT_IDEAS.md).

The following commands run from `parkinsons_Motor/`:

```bash
uv sync --locked --extra dev
uv run pytest tests/test_gym_env.py
```

The test file is an example: use the focused command in your issue. For plotting work:

```bash
uv sync --locked --extra dev --extra analysis
uv run pytest tests/test_training_plots.py
```

For documentation links:

```bash
uv run pytest tests/test_docs_links.py
```

From the repository root, `make docs` previews the site. If Make is unavailable, use:

```bash
uvx --with mkdocs-material==9.7.6 mkdocs serve
```

If setup fails, share the command, working directory, Python/OS versions and a short error
excerpt in the issue or [Q&A](https://github.com/VirusHacks/parkinson-disease/discussions/categories/q-a).
Remove credentials and private paths before sharing logs. You do not have to solve setup
problems alone or install a GPU stack for a small documentation or test change.

## Open a reviewable pull request

- Link the issue with `Fixes #<number>` and explain the user-visible problem and resulting behavior.
- Include the commands you ran and their actual results. Distinguish passing, skipped and unrun checks.
- Keep the diff focused. Ask before expanding a starter task into a redesign.
- Follow the existing [AI-assistance guidance](../CONTRIBUTING.md#use-of-ai-assistants): understand
  and verify submitted code, and disclose substantial assistance.
- Changes to dynamics, graders or benchmark results need the additional validation described
  in [CONTRIBUTING](../CONTRIBUTING.md#changes-that-affect-results).
- If a check fails on your pull request, use the
  [CI Check Troubleshooting Guide](./CI_TROUBLESHOOTING.md) to locate the first error, run the
  matching local command, and gather details before asking for help.

Maintainers should distinguish required changes from optional suggestions and explain why a
correction matters. A requested change is part of review, not a rejection of the contributor.
Our response targets and review responsibilities are in [MAINTAINERS](../MAINTAINERS.md).

## Stay involved

After a first contribution, try a related task, reproduce a reported bug or offer a review of
an area you now know. Reviews, documentation, research critiques and reproduction reports
deserve credit alongside code. Maintainer access is discussed based on sustained judgment
and interest, not a fixed PR count.

Share a controller or an experiment in
[Show and tell](https://github.com/VirusHacks/parkinson-disease/discussions/258), including code,
task IDs, seeds and reproduction commands. This remains a research simulator; examples and
benchmark scores are not patient-care guidance.
