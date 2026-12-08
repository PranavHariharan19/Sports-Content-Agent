import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
import yaml
from pydantic import BaseModel, Field

# Automatically load environment variables from .env if present
load_dotenv()


class AppConfig(BaseModel):
    name: str = "Sports Content Studio"
    env: str = "development"
    log_level: str = "INFO"
    database_path: str = "data/sports_shorts.db"
    cache_dir: str = "data/cache"
    assets_dir: str = "data/assets"
    renders_dir: str = "data/renders"
    published_dir: str = "published"


class BrandConfig(BaseModel):
    channel_name: str = "Sports Content Studio"
    tagline: str = "Football • Cricket • F1 — Fact-Checked Daily Shorts"


class ProviderSettings(BaseModel):
    model: str
    daily_request_limit: int = 1000
    rpm_limit: int = 15
    base_url: Optional[str] = None
    model_family: Optional[str] = None
    autonomous_eligible: bool = True
    free_tier_trains_on_data: bool = False


class LLMConfig(BaseModel):
    fallback_order: List[str] = Field(default_factory=lambda: ["groq", "openrouter", "gemini", "ollama"])
    cache_enabled: bool = True
    timeout_seconds: float = 30.0
    max_retries_per_provider: int = 2
    providers: Dict[str, ProviderSettings] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    max_story_age_hours: int = 24
    candidate_stories_count: int = 12
    min_verified_facts: int = 3
    target_duration_seconds: int = 35
    min_words: int = 80
    max_words: int = 120
    fuzzy_evidence_threshold: float = 0.85
    max_script_retries: int = 3


class OriginalityConfig(BaseModel):
    max_source_ngram_overlap: float = 0.45
    max_source_semantic_sim: float = 0.72
    max_channel_similarity: float = 0.78
    lookback_days: int = 60
    entity_cooldown_hours: int = 48


class AutonomousConfig(BaseModel):
    """Zero-cost, monetization-aligned autonomous control flags."""
    enabled: bool = False
    commercial_mode: bool = True
    allow_noncommercial_tts: bool = False
    allow_noncommercial_f1: bool = False
    allow_reddit_discovery: bool = False
    allow_weak_llm_fallback: bool = False
    enforce_cross_family_verifier: bool = True
    single_source_policy: str = "exclude"  # "exclude" | "require_spoken_attribution"
    max_daily_publishes: int = 1
    min_insight_score: float = 40.0
    dry_run_upload: bool = True
    require_signed_snapshots: bool = True
    tts_backend: str = "auto"  # "auto" | "azure_f0" | "kokoro" | "piper" | "edge_tts"


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def is_serverless_env() -> bool:
    """Detect read-only serverless runtimes (Vercel / AWS Lambda) where only /tmp is writable."""
    return bool(
        os.environ.get("VERCEL")
        or os.environ.get("VERCEL_ENV")
        or os.environ.get("AWS_LAMBDA_FUNCTION_NAME")
    )


def _is_serverless_env() -> bool:
    """Backwards-compatible alias for is_serverless_env()."""
    return is_serverless_env()


class RootConfig(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    brand: BrandConfig = Field(default_factory=BrandConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    originality: OriginalityConfig = Field(default_factory=OriginalityConfig)
    autonomous: AutonomousConfig = Field(default_factory=AutonomousConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RootConfig":
        file_path = Path(path)
        if not file_path.is_file():
            candidate = PROJECT_ROOT / file_path
            if candidate.is_file():
                file_path = candidate
            else:
                raise FileNotFoundError(f"Configuration file not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        app_data = data.setdefault("app", {})

        # Allow environment variable overrides for database_path, log_level, etc.
        if "DATABASE_PATH" in os.environ:
            app_data["database_path"] = os.environ["DATABASE_PATH"]
        if "LOG_LEVEL" in os.environ:
            app_data["log_level"] = os.environ["LOG_LEVEL"]
        if "APP_ENV" in os.environ:
            app_data["env"] = os.environ["APP_ENV"]

        # On Vercel / Lambda, force any relative storage paths (including DATABASE_PATH=data/...) into writable /tmp
        if _is_serverless_env():
            tmp_base = Path("/tmp/sports_content_studio")
            rel_defaults = {
                "database_path": str(tmp_base / "sports_shorts.db"),
                "cache_dir": str(tmp_base / "cache"),
                "assets_dir": str(tmp_base / "assets"),
                "renders_dir": str(tmp_base / "renders"),
                "published_dir": str(tmp_base / "published"),
            }
            for key, tmp_target in rel_defaults.items():
                cur = str(app_data.get(key, "") or "")
                if not cur or not Path(cur).is_absolute():
                    app_data[key] = tmp_target

            # Keep LLM fallback responsive inside serverless execution limits
            llm_data = data.setdefault("llm", {})
            llm_data["timeout_seconds"] = min(float(llm_data.get("timeout_seconds", 15.0) or 15.0), 15.0)
            llm_data["max_retries_per_provider"] = min(int(llm_data.get("max_retries_per_provider", 1) or 1), 1)
            if not os.environ.get("OLLAMA_BASE_URL") and "fallback_order" in llm_data:
                llm_data["fallback_order"] = [p for p in llm_data["fallback_order"] if p != "ollama"]
            pipeline_data = data.setdefault("pipeline", {})
            pipeline_data["max_script_retries"] = min(int(pipeline_data.get("max_script_retries", 2) or 2), 2)

        return cls.model_validate(data)


def load_config(config_path: Optional[str] = None) -> RootConfig:
    """Load configuration from the provided path or default location."""
    path = config_path or os.environ.get("CONFIG_PATH", "config/config.yaml")
    return RootConfig.from_yaml(path)
