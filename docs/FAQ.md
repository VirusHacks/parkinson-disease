# Frequently asked questions

## What is this project for?

This repository contains research code and notebooks for Parkinson disease motor analysis, including scripts, plots and outputs. It is a research project, not a medical device and not a substitute for clinical diagnosis or treatment advice.

## How do I set up the environment?

Follow the README and `CONTRIBUTING.md`. The repository includes a `Makefile`, a dev container configuration and pre-commit settings, so use those before installing tools by hand.

## Where are the notebooks and scripts?

Exploratory work is in `notebooks`, reusable code is in `parkinsons_Motor`, and command line or helper scripts are in `scripts`. Generated figures and results belong in `plots` and `outputs` when the workflow writes them there.

## What if a notebook cannot find data or a module?

Check that you started the notebook from the repository root, that the expected data files are present locally, and that the Python environment matches the project setup. Do not commit private or identifiable health data to make a notebook run.

## How do I check code quality?

Run the formatting, linting and test commands named in `CONTRIBUTING.md` or the `Makefile`. Ruff settings are in `ruff.toml`, and pre-commit hooks are defined in `.pre-commit-config.yaml`.

## Can I use the results for diagnosis?

No. Model outputs and plots in this repository are research artefacts. Any clinical use would need separate validation, regulatory review and qualified medical oversight.

## What should a bug report include?

Include your operating system, Python version, the notebook or script you ran, steps to reproduce, expected behaviour, actual behaviour and the first error message, with personal health data removed.
