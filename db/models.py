from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20), default="FREE")  # ADMIN | BETA | FREE | PRO
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class InviteCode(Base):
    __tablename__ = "invite_codes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    role_granted: Mapped[str] = mapped_column(String(20), default="BETA")
    max_uses: Mapped[int] = mapped_column(Integer, default=1)
    uses_count: Mapped[int] = mapped_column(Integer, default=0)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_by: Mapped[str] = mapped_column(String(255), default="system")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class SystemSetting(Base):
    __tablename__ = "system_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class Match(Base):
    __tablename__ = "matches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_id: Mapped[int] = mapped_column(Integer, unique=True, index=True)
    provider: Mapped[str] = mapped_column(String(24), default="sstats", index=True)
    league_id: Mapped[int] = mapped_column(Integer, index=True)
    league_name: Mapped[str] = mapped_column(String(160))
    country: Mapped[str] = mapped_column(String(100), default="")
    season: Mapped[int] = mapped_column(Integer, default=2026)

    home_team_id: Mapped[int] = mapped_column(Integer, index=True)
    home_team: Mapped[str] = mapped_column(String(160))
    away_team_id: Mapped[int] = mapped_column(Integer, index=True)
    away_team: Mapped[str] = mapped_column(String(160))

    kickoff_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    status: Mapped[str] = mapped_column(String(32), default="SCHEDULED", index=True)
    referee: Mapped[str] = mapped_column(String(140), default="")

    # Scores (filled when FINISHED)
    home_goals: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_goals: Mapped[int | None] = mapped_column(Integer, nullable=True)
    home_corners: Mapped[int | None] = mapped_column(Integer, nullable=True)
    away_corners: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_cards: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Pre-match ratings & expected metrics (from SStats Glicko-2 / stats)
    home_glicko: Mapped[float | None] = mapped_column(Float, nullable=True)
    away_glicko: Mapped[float | None] = mapped_column(Float, nullable=True)
    home_xg_avg: Mapped[float | None] = mapped_column(Float, nullable=True)
    away_xg_avg: Mapped[float | None] = mapped_column(Float, nullable=True)
    home_xga_avg: Mapped[float | None] = mapped_column(Float, nullable=True)
    away_xga_avg: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Split stats (Home at home / Away away — BIKBOT & FootyStats style)
    home_ppg_home: Mapped[float | None] = mapped_column(Float, nullable=True)
    away_ppg_away: Mapped[float | None] = mapped_column(Float, nullable=True)
    home_ppg_all: Mapped[float | None] = mapped_column(Float, nullable=True)
    away_ppg_all: Mapped[float | None] = mapped_column(Float, nullable=True)
    home_btts_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    away_btts_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    home_over25_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    away_over25_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    home_matches_played: Mapped[int] = mapped_column(Integer, default=0)
    away_matches_played: Mapped[int] = mapped_column(Integer, default=0)

    # Context JSON (injuries, streaks, math breakdown)
    injuries_json: Mapped[str] = mapped_column(Text, default="[]")
    model_json: Mapped[str] = mapped_column(Text, default="{}")

    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class OddsSnapshot(Base):
    __tablename__ = "odds_snapshots"
    __table_args__ = (
        Index("ix_odds_match_market_time", "match_id", "market", "captured_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(Integer, ForeignKey("matches.id", ondelete="CASCADE"), index=True)
    bookmaker: Mapped[str] = mapped_column(String(80), default="consensus")
    market: Mapped[str] = mapped_column(String(40))  # 1X2 | OU_2_5 | BTTS
    selection: Mapped[str] = mapped_column(String(32))  # HOME | DRAW | AWAY | OVER | UNDER | YES | NO
    odds: Mapped[float] = mapped_column(Float)
    is_closing: Mapped[bool] = mapped_column(Boolean, default=False)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class ShadowPrediction(Base):
    """
    Неизменяемый (append-only) журнал прогнозов для доказательства правдивости.
    Каждый прогноз подписывается SHA-256 с привязкой к prev_hash (цепочка целостности).
    """
    __tablename__ = "shadow_predictions"
    __table_args__ = (
        UniqueConstraint("match_id", "portfolio", "market", "selection", name="uq_shadow_pred_key"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(Integer, ForeignKey("matches.id", ondelete="CASCADE"), index=True)
    external_match_id: Mapped[int] = mapped_column(Integer, index=True)
    provider: Mapped[str] = mapped_column(String(24), default="sstats", index=True)
    league_name: Mapped[str] = mapped_column(String(160), index=True)
    match_label: Mapped[str] = mapped_column(String(255))
    kickoff_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)

    # A/B portfolios: SHADOW_A (Math), SHADOW_B (Math+Steam), SHADOW_C (Math+Steam+AI)
    portfolio: Mapped[str] = mapped_column(String(24), index=True)
    market: Mapped[str] = mapped_column(String(40))
    selection: Mapped[str] = mapped_column(String(32))

    # Locked strictly BEFORE kickoff
    model_prob: Mapped[float] = mapped_column(Float)
    bookie_novig_prob: Mapped[float] = mapped_column(Float)
    odds_at_signal: Mapped[float] = mapped_column(Float)
    ev_pct: Mapped[float] = mapped_column(Float)
    kelly_stake_pct: Mapped[float] = mapped_column(Float, default=0.01)
    steam_drop_pct: Mapped[float] = mapped_column(Float, default=0.0)
    ai_verdict: Mapped[str] = mapped_column(String(24), default="N/A")  # BET | VETO | N/A
    reasoning: Mapped[str] = mapped_column(Text, default="")

    # Closing line (filled ~5 min before kickoff for CLV)
    closing_odds: Mapped[float | None] = mapped_column(Float, nullable=True)
    closing_novig_odds: Mapped[float | None] = mapped_column(Float, nullable=True)
    clv_pct: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Settlement (filled after FINISHED)
    status: Mapped[str] = mapped_column(String(20), default="PENDING", index=True)  # PENDING | WON | LOST | VOID
    outcome: Mapped[int | None] = mapped_column(Integer, nullable=True)  # 1 or 0
    flat_pnl: Mapped[float | None] = mapped_column(Float, nullable=True)  # +odds-1 or -1.0

    # Proof-of-Truth chain & Telegram Notary receipt
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    prev_hash: Mapped[str] = mapped_column(String(64), default="GENESIS")
    record_hash: Mapped[str] = mapped_column(String(64), index=True)
    notary_message_id: Mapped[str | None] = mapped_column(String(64), nullable=True)


class NewsSignal(Base):
    __tablename__ = "news_signals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    uid: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    source: Mapped[str] = mapped_column(String(80))
    team_name: Mapped[str] = mapped_column(String(140), index=True)
    title: Mapped[str] = mapped_column(String(300))
    summary: Mapped[str] = mapped_column(Text, default="")
    impact_score: Mapped[float] = mapped_column(Float, default=0.0)  # -1..+1
    category: Mapped[str] = mapped_column(String(40), default="general")  # injury | rotation | coach | motivation
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class LlmUsageLog(Base):
    __tablename__ = "llm_usage_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    day_utc: Mapped[str] = mapped_column(String(10), index=True)  # YYYY-MM-DD
    model: Mapped[str] = mapped_column(String(80))
    purpose: Mapped[str] = mapped_column(String(40))  # shadow_c | manual_review
    tokens_used: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
