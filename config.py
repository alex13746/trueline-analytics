from pathlib import Path
from typing import Literal
import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Access & web
    access_mode: Literal["CLOSED_BETA", "PUBLIC"] = "CLOSED_BETA"
    app_host: str = "0.0.0.0"
    app_port: int = 8090
    secret_key: str = "trueline-dev-secret-change-in-prod"
    admin_email: str = "admin@trueline.local"
    admin_password: str = "change_me_admin_pass"

    # Database
    database_url: str = "sqlite+aiosqlite:///./data/trueline.db"

    # Primary Data Provider: auto (Bzzoiro if key set, else SStats) | bzzoiro | sstats
    data_provider: Literal["auto", "bzzoiro", "sstats"] = "auto"

    # Bzzoiro Sports Data API v2 (Primary Portal Engine)
    bzzoiro_api_key: str = ""
    bzzoiro_base_url: str = "https://sports.bzzoiro.com"
    bzzoiro_rate_limit_per_min: int = 50

    # SStats.net API (Historical Walk-Forward Backtester & Fallback)
    sstats_api_key: str = ""
    sstats_base_url: str = "https://api.sstats.net"
    sstats_rate_limit_per_min: int = 25

    # Optional Sharp Line (The Odds API — Pinnacle Sharp vs Soft)
    the_odds_api_key: str = ""
    oddspapi_api_key: str = ""

    # Worker intervals
    sync_matches_interval_sec: int = 1800
    sync_odds_interval_sec: int = 600
    settle_interval_sec: int = 900

    # Math engine & risk thresholds
    min_ev_pct: float = 3.5
    max_ev_pct: float = 15.0
    max_bookie_margin_pct: float = 10.5
    min_odds: float = 1.35
    max_odds: float = 5.50
    steam_drop_threshold_pct: float = 6.0
    kelly_fraction: float = 0.25
    max_stake_pct: float = 0.03

    # AI Scout (Shadow C)
    ai_scout_enabled: bool = False
    llm_api_key: str = ""
    llm_base_url: str = "https://api.aitunnel.ru/v1/"
    llm_fast_model: str = "deepseek-chat"
    llm_smart_model: str = "deepseek-chat"
    llm_max_tokens_day: int = 35000

    # Telegram Notary
    tg_notary_enabled: bool = False
    tg_bot_token: str = ""
    tg_notary_chat_id: str = ""

    leagues_config_path: str = "leagues.yaml"

    def active_provider(self) -> str:
        if self.data_provider == "bzzoiro":
            return "bzzoiro" if self.bzzoiro_api_key.strip() else "sstats"
        if self.data_provider == "sstats":
            return "sstats"
        return "bzzoiro" if self.bzzoiro_api_key.strip() else "sstats"

    def load_leagues_config(self) -> dict:
        p = Path(self.leagues_config_path)
        if not p.exists():
            return {"leagues": [], "data_quality": {"min_matches_played": 5}, "sports_rss": []}
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


settings = Settings()
