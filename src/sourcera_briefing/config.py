"""Central configuration loaded from environment variables and defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)


# Reference OpenRouter pricing in USD per 1M tokens (used as fallback when OpenRouter
# does not return an explicit usage.cost field on the response).
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-4.1-nano": (0.10, 0.40),
    "google/gemini-2.5-flash": (0.15, 0.60),
    "google/gemini-2.0-flash-001": (0.10, 0.40),
    "anthropic/claude-3.5-haiku": (0.80, 4.00),
    "anthropic/claude-haiku-4.5": (1.00, 5.00),
    "meta-llama/llama-3.3-70b-instruct": (0.12, 0.30),
    "qwen/qwen-2.5-72b-instruct": (0.15, 0.40),
}


@dataclass(frozen=True)
class Settings:
    """Application settings and safety guardrails."""

    project_root: Path = PROJECT_ROOT
    models_dir: Path = PROJECT_ROOT / "models"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    data_cache_dir: Path = PROJECT_ROOT / "data_cache"

    openrouter_api_key: str | None = os.getenv("OPENROUTER_API_KEY") or None
    openrouter_base_url: str = os.getenv(
        "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
    )
    hf_token: str | None = (
        os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None
    )

    planner_model: str = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    checker_model: str = os.getenv("OPENROUTER_CHECKER_MODEL", "openai/gpt-4o-mini")

    # Guardrails enforced in code so the briefing agent cannot loop forever or overspend
    max_steps: int = int(os.getenv("AGENT_MAX_STEPS", "14"))
    max_tool_calls: int = int(os.getenv("AGENT_MAX_TOOL_CALLS", "24"))
    max_cost_usd: float = float(os.getenv("AGENT_MAX_COST_USD", "0.25"))
    max_rewrites_per_bullet: int = 1
    random_seed: int = 42

    def ensure_dirs(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.data_cache_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return freshly loaded settings (re-reads .env in case keys were added)."""
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    return Settings(
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
        openrouter_base_url=os.getenv(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        ),
        hf_token=os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None,
        planner_model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        checker_model=os.getenv("OPENROUTER_CHECKER_MODEL", "openai/gpt-4o-mini"),
        max_steps=int(os.getenv("AGENT_MAX_STEPS", "14")),
        max_tool_calls=int(os.getenv("AGENT_MAX_TOOL_CALLS", "24")),
        max_cost_usd=float(os.getenv("AGENT_MAX_COST_USD", "0.25")),
    )


def estimate_cost_usd(
    model: str, prompt_tokens: int, completion_tokens: int
) -> float:
    """Fallback token-based cost estimate if OpenRouter omits usage.cost."""
    in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(model, (0.30, 1.20))
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
