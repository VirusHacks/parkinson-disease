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
- A pull request is merged when CI passes (lint, the supported Python matrix, the Docker image) and a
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

## Supporting contributors

- Aim to acknowledge a new contribution or help request within two working days and give an
  initial PR review within a week. These are community targets, not guaranteed support hours;
  leave an update when availability or a difficult review causes a delay.
- An issue's area contact routes questions; it does not imply that an individual has accepted
  a mentoring commitment. Agree on substantial mentoring work before promising it.
- For starter issues, include the problem, starting files, acceptance criteria and a focused
  verification command. Use `help wanted` when the work needs design or significant experience.
- Encourage one active newcomer issue per person. Check in before releasing an inactive claim,
  and never close a question solely because a newcomer has not replied quickly.
- In reviews, mark what must change and what is optional, with the reason and a useful example.
  Thank contributors for fixes, documentation, reviews and reproduced findings.
- Before a release, credit contributors in the release notes, including non-code work. Ask
  returning contributors whether they want a related task or to help review; access changes
  still require an explicit maintainer decision.
- During periodic triage, look at unanswered questions, waiting reviews and available starter
  tasks. Track first human response time and returning contributors, excluding bot-only replies,
  rather than treating PR volume or stars as the measure of community health.
