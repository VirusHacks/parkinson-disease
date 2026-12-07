"""
Inference Script - Parkinson's Motor (DBS) Environment.

Runs an LLM agent against the public tasks via the live OpenEnv-compatible
environment server (Hugging Face Space or local URL).  No Docker required.

Required environment variables
───────────────────────────────
  ENV_URL          Base URL of the environment server.
                   Default: https://virustechhacks-parkinsons-motor.hf.space

LLM credentials (one of):
  OPENAI_API_KEY   OpenAI-compatible key  →  uses OPENAI_BASE_URL / OPENAI_MODEL
  HF_TOKEN         Hugging Face router    →  uses Qwen/Qwen2.5-72B-Instruct

Optional
────────
  LLM_PROVIDER              auto | openai | hf  (default: auto)
  OPENAI_BASE_URL           OpenAI-compatible base URL
  OPENAI_MODEL              Model name for OpenAI provider
  HF_API_BASE_URL           HF router base URL
  HF_MODEL_NAME             HF model name
  INFERENCE_TASKS           Comma-separated task IDs  (default: easy,medium,hard)
  OPENAI_TEMPERATURE        Sampling temperature      (default: 0.2)
  OPENAI_MAX_TOKENS         Max tokens per LLM call   (default: 300)
  OPENAI_REQUEST_TIMEOUT_SECONDS  (default: 120)
  OPENAI_MAX_RETRIES              (default: 4)
  INFERENCE_REQUEST_SLEEP_SECONDS Delay between steps  (default: 0.5)
  INFERENCE_TASK_SLEEP_SECONDS    Delay between tasks  (default: 2.0)

Everything above is resolved by `main()` (which also loads `<repo>/.env` for
local runs), never at import time: importing this module has no side effects
and needs no credentials, so tests and documentation builds work in CI.
"""

from __future__ import annotations

import asyncio
import json
import os
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

from parkinsons_Motor import ParkinsonsMotorAction, ParkinsonsMotorEnv
from parkinsons_Motor.tasks import get_task

# ── .env loader ────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: str = ".env") -> None:
    env_path = REPO_ROOT / path
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


# ── config ────────────────────────────────────────────────────────────────────

DEFAULT_ENV_URL = "https://virustechhacks-parkinsons-motor.hf.space"
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
HF_ROUTER_DEFAULT_URL = "https://router.huggingface.co/v1"
HF_DEFAULT_MODEL = "Qwen/Qwen2.5-72B-Instruct"

DEFAULT_TASKS = ["easy", "medium", "hard"]


def _resolve_llm_config() -> tuple[str, str, str, str]:
    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()

    openai_key = os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
    hf_key = os.getenv("HF_TOKEN")
    base_url = (
        os.getenv("HF_API_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("API_BASE_URL")
        or ""
    )
    model_name = (
        os.getenv("HF_MODEL_NAME") or os.getenv("OPENAI_MODEL") or os.getenv("MODEL_NAME") or ""
    )

    # If the base URL points to HF router, always use HF mode regardless of
    # which other keys happen to be set.
    url_is_hf = "huggingface.co" in base_url.lower()

    if provider in {"hf", "huggingface"} or (provider == "auto" and (url_is_hf or not openai_key)):
        if not hf_key:
            raise RuntimeError("HF_TOKEN is required for the Hugging Face router.")
        base_url = base_url or HF_ROUTER_DEFAULT_URL
        model_name = model_name or HF_DEFAULT_MODEL
        return "huggingface", hf_key, base_url, model_name

    if provider in {"auto", "openai"} and openai_key:
        base_url = base_url or OPENAI_DEFAULT_BASE_URL
        model_name = model_name or OPENAI_DEFAULT_MODEL
        return "openai", openai_key, base_url, model_name

    raise RuntimeError(
        "Missing LLM credentials. "
        "Set OPENAI_API_KEY (or API_KEY) for OpenAI, or HF_TOKEN for the Hugging Face router."
    )


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw else default


def _resolve_tasks() -> list[str]:
    tasks = [
        t.strip()
        for t in os.getenv("INFERENCE_TASKS", ",".join(DEFAULT_TASKS)).split(",")
        if t.strip()
    ]
    return tasks or list(DEFAULT_TASKS)


@dataclass(frozen=True)
class InferenceConfig:
    """The run configuration `main()` resolves once, after loading `.env`.

    Nothing here is read at import time, so importing this module stays
    side-effect free (no credentials, no `.env`, no `sys.path` changes).
    """

    provider: str
    api_key: str
    base_url: str
    model_name: str
    env_url: str
    tasks: tuple[str, ...]
    temperature: float
    max_tokens: int
    request_timeout_seconds: float
    max_retries: int
    request_sleep_seconds: float
    task_sleep_seconds: float


def _resolve_config() -> InferenceConfig:
    """Resolve the full run configuration. Call after `_load_dotenv()`."""
    provider, api_key, base_url, model_name = _resolve_llm_config()
    return InferenceConfig(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model_name=model_name,
        env_url=os.getenv("ENV_URL", DEFAULT_ENV_URL),
        tasks=tuple(_resolve_tasks()),
        temperature=_env_float("OPENAI_TEMPERATURE", 0.2),
        max_tokens=_env_int("OPENAI_MAX_TOKENS", 300),
        request_timeout_seconds=_env_float("OPENAI_REQUEST_TIMEOUT_SECONDS", 120.0),
        max_retries=_env_int("OPENAI_MAX_RETRIES", 4),
        request_sleep_seconds=_env_float("INFERENCE_REQUEST_SLEEP_SECONDS", 0.5),
        task_sleep_seconds=_env_float("INFERENCE_TASK_SLEEP_SECONDS", 2.0),
    )


def _task_max_steps(task_id: str) -> int:
    """Per-task step limit; INFERENCE_MAX_STEPS_<TASK> overrides the task default."""
    return _env_int(f"INFERENCE_MAX_STEPS_{task_id.upper()}", get_task(task_id).n_steps)


def _task_success_threshold(task_id: str) -> float:
    """Per-task success threshold; INFERENCE_SUCCESS_THRESHOLD_<TASK> overrides it."""
    return _env_float(
        f"INFERENCE_SUCCESS_THRESHOLD_{task_id.upper()}", get_task(task_id).success_threshold
    )


# ── prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
    You are an expert closed-loop DBS controller managing Parkinsonian motor symptoms in real time.
    Every step is a short clinical control decision: suppress pathological beta activity, preserve
    movement, avoid overstimulation, and maintain enough safety budget for the rest of the episode.

    Return JSON only - no explanations, no markdown:
    {"dbs_amplitude": X, "dbs_pulse_width": X, "dbs_frequency": X}

    Clinical meaning of key signals:
    - beta_arv / tremor_arv: pathological activity - lower is better.
    - force_preserved: motor function - keep high.
    - side_effect_load / gamma_arv: overstimulation risk - watch carefully.
    - positive beta_trend / tremor_trend: symptoms worsening - act.
    - positive side_effect_rate: burden still rising - consider reducing.

    Control priorities (in order):
    1. Prevent unsafe overstimulation (gamma_arv high → reduce amplitude).
    2. Treat elevated symptoms actively (beta > 0.60 or tremor > 0.55 → increase).
    3. Restore useful motor function.
    4. Taper toward the lowest effective dose once stable.
""").strip()

_TASK_CONTEXT = {
    "easy": (
        "EASY / Calm Start. Responsive patient, mild early symptoms. "
        "Stabilize quickly without wasting safety budget. Ceiling: 1.5 mA."
    ),
    "medium": (
        "MEDIUM / Rescue Phase. Worsening symptoms, force at risk. "
        "Rescue actively, then taper once recovery begins. Ceiling: 1.8 mA."
    ),
    "hard": (
        "HARD / Full Episode. Long-horizon control through onset, escalation, "
        "peak, and recovery. Keep the patient functional throughout. Ceiling: 2.4 mA."
    ),
}


def _build_user_prompt(step: int, obs: dict, task_id: str, history: list[str]) -> str:
    recent = "\n".join(history[-4:]) if history else "(first step)"
    ctx = _TASK_CONTEXT.get(task_id, f"Task: {task_id}")
    return textwrap.dedent(f"""
        Task: {task_id}  |  Step: {step}
        Context: {ctx}

        Brain state:
          beta_arv:          {obs.get("beta_arv", 0.0):.4f}
          tremor_arv:        {obs.get("tremor_arv", 0.0):.4f}
          force_preserved:   {obs.get("force_preserved", 0.0):.4f}
          side_effect_load:  {obs.get("side_effect_load", 0.0):.4f}
          gamma_arv:         {obs.get("gamma_arv", 0.0):.4f}
          beta_trend:        {obs.get("beta_trend", 0.0):+.4f}
          tremor_trend:      {obs.get("tremor_trend", 0.0):+.4f}
          side_effect_rate:  {obs.get("side_effect_rate", 0.0):+.4f}
          dbs_entrainment:   {obs.get("dbs_entrainment", 0.0):.4f}
          stim_washout:      {obs.get("stim_washout", 0.0):.4f}
          tracking_accuracy: {obs.get("tracking_accuracy", 0.0):.4f}
          target_output:     {obs.get("target_output", 0.0):.4f}

        Recent steps:
        {recent}

        Output JSON only.
    """).strip()


# ── LLM call ──────────────────────────────────────────────────────────────────


def _parse_action(text: str) -> dict | None:
    text = text.strip()
    start, end = text.find("{"), text.rfind("}") + 1
    if start == -1 or end == 0:
        return None
    try:
        return json.loads(text[start:end])
    except json.JSONDecodeError:
        return None


def _action_from_dict(d: dict | None, target_output: float = 0.0) -> ParkinsonsMotorAction:
    if not d:
        return ParkinsonsMotorAction(
            motor_command=float(max(-1.0, min(1.0, target_output))),
            dbs_amplitude=1.0,
            dbs_pulse_width=0.13,
            dbs_frequency=130.0,
        )
    return ParkinsonsMotorAction(
        motor_command=float(max(-1.0, min(1.0, target_output))),
        dbs_amplitude=float(max(0.0, min(5.0, d.get("dbs_amplitude", 1.0)))),
        dbs_pulse_width=float(max(0.06, min(0.20, d.get("dbs_pulse_width", 0.13)))),
        dbs_frequency=float(max(60.0, min(185.0, d.get("dbs_frequency", 130.0)))),
    )


def _call_llm(
    client: OpenAI, step: int, obs: dict, task_id: str, history: list[str], config: InferenceConfig
) -> str:
    for attempt in range(config.max_retries):
        try:
            response = client.chat.completions.create(
                model=config.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _build_user_prompt(step, obs, task_id, history)},
                ],
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                timeout=config.request_timeout_seconds,
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            delay = min(2**attempt, 16)
            print(
                f"[WARN] LLM attempt {attempt + 1}/{config.max_retries} failed: {exc}. "
                f"Retrying in {delay}s…",
                flush=True,
            )
            time.sleep(delay)
    return ""


# ── logging ───────────────────────────────────────────────────────────────────


def log_start(task: str, env_url: str, model: str) -> None:
    print(f"[START] task={task} env={env_url} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: str | None) -> None:
    err = error or "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.4f} done={str(done).lower()} error={err}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: list[float]) -> None:
    rewards_str = ",".join(f"{r:.4f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.4f} rewards=[{rewards_str}]",
        flush=True,
    )


# ── task runner ───────────────────────────────────────────────────────────────


def _episode_score(grader_score: float | None, rewards: list[float]) -> float:
    """Score for one episode.

    Uses the grader's score whenever the grader ran, including a genuine 0.0.
    Only if the episode ended without being graded (e.g. truncated by the step
    cap) does it fall back to the mean step reward, clipped to [0, 1].
    """
    if grader_score is not None and grader_score >= 0:
        return grader_score
    if rewards:
        return min(max(sum(rewards) / len(rewards), 0.0), 1.0)
    return 0.0


async def run_task(
    env: ParkinsonsMotorEnv, client: OpenAI, task_id: str, config: InferenceConfig
) -> tuple[float, bool]:
    max_steps = _task_max_steps(task_id)
    threshold = _task_success_threshold(task_id)
    log_start(task=task_id, env_url=config.env_url, model=config.model_name)

    rewards: list[float] = []
    history: list[str] = []
    steps_taken = 0
    score = 0.0
    success = False
    final_error: str | None = None
    final_grader_score: float | None = None

    try:
        result = await env.reset(task_id=task_id)
        obs = result.observation
        obs_dict = obs.model_dump() if hasattr(obs, "model_dump") else obs.__dict__

        for step in range(1, max_steps + 1):
            if result.done:
                break

            raw_text = _call_llm(client, step, obs_dict, task_id, history, config)
            action_dict = _parse_action(raw_text)
            action = _action_from_dict(
                action_dict, target_output=obs_dict.get("target_output", 0.0)
            )
            action_str = json.dumps(
                {
                    "dbs_amplitude": round(action.dbs_amplitude, 3),
                    "dbs_pulse_width": round(action.dbs_pulse_width, 3),
                    "dbs_frequency": round(action.dbs_frequency, 1),
                    "motor_command": round(action.motor_command, 3),
                }
            )

            try:
                result = await env.step(action)
                obs = result.observation
                obs_dict = obs.model_dump() if hasattr(obs, "model_dump") else obs.__dict__
                reward = float(result.reward or 0.0)
                done = result.done
                error_for_step: str | None = None
            except Exception as exc:
                reward = 0.0
                done = True
                error_for_step = str(exc)
                final_error = error_for_step
                log_step(step, action_str, reward, done, error_for_step)
                steps_taken = step
                break

            rewards.append(reward)
            steps_taken = step
            log_step(step, action_str, reward, done, error_for_step)

            history.append(
                f"step={step} amp={action.dbs_amplitude:.2f} pw={action.dbs_pulse_width:.3f} "
                f"freq={action.dbs_frequency:.0f} → "
                f"beta={obs_dict.get('beta_arv', 0):.3f} tremor={obs_dict.get('tremor_arv', 0):.3f} "
                f"force={obs_dict.get('force_preserved', 0):.3f} se={obs_dict.get('side_effect_load', 0):.3f} "
                f"reward={reward:+.4f}"
            )

            if not done and config.request_sleep_seconds > 0:
                await asyncio.sleep(config.request_sleep_seconds)

            if done:
                grader_score = obs_dict.get("grader_score", -1.0)
                if grader_score >= 0:
                    final_grader_score = grader_score
                break

        score = _episode_score(final_grader_score, rewards)

        success = (final_error is None) and (score >= threshold)

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score, success


# ── main ──────────────────────────────────────────────────────────────────────


async def main() -> None:
    _load_dotenv()
    config = _resolve_config()

    print(f"[INFO] Provider : {config.provider}", flush=True)
    print(f"[INFO] Model    : {config.model_name}", flush=True)
    print(f"[INFO] Env URL  : {config.env_url}", flush=True)
    print(f"[INFO] Tasks    : {list(config.tasks)}", flush=True)

    client = OpenAI(base_url=config.base_url, api_key=config.api_key)

    # Connect directly to the live HF Space (or local server) - no Docker needed.
    env = ParkinsonsMotorEnv(base_url=config.env_url)
    await env.connect()

    all_scores: dict[str, float] = {}
    all_success: dict[str, bool] = {}

    try:
        for idx, task_id in enumerate(config.tasks):
            score, success = await run_task(env, client, task_id, config)
            all_scores[task_id] = score
            all_success[task_id] = success
            if idx < len(config.tasks) - 1 and config.task_sleep_seconds > 0:
                await asyncio.sleep(config.task_sleep_seconds)
    finally:
        try:
            await env.close()
        except Exception as exc:
            print(f"[WARN] env.close() raised: {exc}", flush=True)

    print("\n[SUMMARY]", flush=True)
    for task_id in config.tasks:
        s = all_scores.get(task_id, 0.0)
        ok = all_success.get(task_id, False)
        print(f"  task={task_id:<30} score={s:.4f}  success={str(ok).lower()}", flush=True)
    mean_score = sum(all_scores.values()) / len(all_scores) if all_scores else 0.0
    print(f"  mean_score={mean_score:.4f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
