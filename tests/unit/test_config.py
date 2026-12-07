import os
from pathlib import Path
import pytest
from schemas.config import RootConfig, load_config


def test_load_default_config():
    """Verify loading default config/config.yaml."""
    cfg = load_config("config/config.yaml")
    assert cfg.app.name == "Sports Content Studio"
    assert cfg.brand.channel_name == "Sports Content Studio"
    assert "gemini" in cfg.llm.fallback_order
    assert "groq" in cfg.llm.fallback_order
    assert cfg.llm.providers["gemini"].model == "gemini-3.5-flash-lite"
    assert cfg.pipeline.min_verified_facts >= 3


def test_missing_config_raises_file_not_found(tmp_path: Path):
    """Verify FileNotFoundError is raised for a nonexistent config path."""
    with pytest.raises(FileNotFoundError):
        load_config(str(tmp_path / "nonexistent.yaml"))


def test_env_var_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify environment variables override config values."""
    custom_db = str(tmp_path / "custom.db")
    monkeypatch.setenv("DATABASE_PATH", custom_db)
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("APP_ENV", "testing")

    cfg = load_config("config/config.yaml")
    assert cfg.app.database_path == custom_db
    assert cfg.app.log_level == "DEBUG"
    assert cfg.app.env == "testing"


def test_vercel_serverless_redirects_paths_to_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify VERCEL=1 redirects relative data/published paths to writable /tmp even from another CWD."""
    from fastapi.testclient import TestClient
    from app.main import create_app
    from pipeline.sources_trust import SourceTrustManager

    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("DATABASE_PATH", "data/sports_shorts.db")
    monkeypatch.setenv("CONFIG_PATH", "config/config.yaml")
    monkeypatch.setenv("SOURCES_CONFIG_PATH", "config/sources.yaml")
    monkeypatch.chdir(tmp_path)

    cfg = load_config()
    assert cfg.app.database_path.startswith("/tmp/sports_content_studio/")
    assert cfg.app.assets_dir.startswith("/tmp/sports_content_studio/")
    assert cfg.app.renders_dir.startswith("/tmp/sports_content_studio/")
    assert cfg.app.published_dir.startswith("/tmp/sports_content_studio/")

    trust = SourceTrustManager()
    assert len(trust.get_rss_feeds(__import__("schemas.common", fromlist=["SportType"]).SportType.F1)) > 0

    app = create_app(cfg)
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/static/brand/logo_avatar.png").status_code == 200
