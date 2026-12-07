# Maintainers

| GitHub | Areas |
|---|---|
| [@VirusHacks](https://github.com/VirusHacks) | Project account: releases, repository settings, licensing and policy files |
| [@Dash10107](https://github.com/Dash10107) | Environment dynamics, calibration data, tasks, graders, training and evaluation |
| [@wizardsWeb](https://github.com/wizardsWeb) | Server, live demo and 3D viewer |
| [@vinisha1014](https://github.com/vinisha1014) | Contributor with write access |

Review requests are routed automatically by [`.github/CODEOWNERS`](./.github/CODEOWNERS).

## How changes are accepted

- Every change goes through a pull request. Nothing is pushed directly to `main`.
- A pull request is merged when CI passes (lint, tests on Python 3.11–3.13, the Docker image) and a
  maintainer other than the author approves it. Pull requests are squash-merged.
- **Changes that affect results** (environment dynamics, calibration, events, rewards, graders,
  task definitions, or files in `outputs/`) need approval from a maintainer of that area. They
  must state their effect on results (see CONTRIBUTING) and update the golden scores and the
  CHANGELOG deliberately.
- Licensing, third-party material and security policy changes need approval from @VirusHacks.

## Decisions

Design questions that change the benchmark, such as the observation space, seeds or scoring, are
discussed in a GitHub issue before implementation and recorded in the CHANGELOG as a benchmark
version change.

## Becoming a maintainer

Contributors with a record of careful pull requests in an area may be invited to help maintain it.
Open a discussion if you're interested.
