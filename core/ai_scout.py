from datetime import datetime, timezone
import json
import re
from openai import AsyncOpenAI
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from config import settings
from db.models import LlmUsageLog


class AIScout:
    """
    Контур Shadow C и ручной AI-разбор матча.
    Контролирует суточный бюджет токенов (LLM_MAX_TOKENS_DAY) в БД.
    """

    def __init__(self):
        self.enabled = bool(settings.ai_scout_enabled and settings.llm_api_key)
        self.client = (
            AsyncOpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
            if settings.llm_api_key
            else None
        )

    @staticmethod
    def _extract_json(raw: str) -> str:
        text = (raw or "").strip()
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
        if m:
            return m.group(1)
        s, e = text.find("{"), text.rfind("}")
        return text[s : e + 1] if (s != -1 and e > s) else text

    async def get_today_tokens_used(self, db: AsyncSession) -> int:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        res = await db.execute(
            select(func.coalesce(func.sum(LlmUsageLog.tokens_used), 0)).where(LlmUsageLog.day_utc == day)
        )
        return int(res.scalar_one() or 0)

    async def review_signal(
        self,
        match_label: str,
        league: str,
        market: str,
        selection: str,
        model_prob: float,
        odds: float,
        ev_pct: float,
        steam_drop_pct: float,
        injuries: list[dict],
        recent_news: list[str],
        extra_context: str = "",
        db: AsyncSession | None = None,
        purpose: str = "shadow_c",
        force_allow: bool = False,
    ) -> dict:
        if not self.client or (not self.enabled and not force_allow):
            return {
                "verdict": "N/A",
                "confidence": 0.0,
                "reasoning": "AI-контур отключён (укажите LLM_API_KEY и AI_SCOUT_ENABLED=true в .env)",
                "tokens_used": 0,
            }

        if db is not None:
            used_today = await self.get_today_tokens_used(db)
            if used_today >= settings.llm_max_tokens_day:
                return {
                    "verdict": "N/A",
                    "confidence": 0.0,
                    "reasoning": f"Достигнут суточный лимит токенов LLM ({used_today}/{settings.llm_max_tokens_day})",
                    "tokens_used": 0,
                }

        inj_text = "; ".join(
            f"{i.get('player', i.get('playerName', '?'))} ({i.get('team', i.get('teamName', '?'))}: {i.get('reason', 'injury')})"
            for i in injuries[:8]
        ) or "нет данных"
        news_text = "\n".join(f"- {n}" for n in recent_news[:5]) or "нет свежих новостей"

        prompt = (
            f"Ты спортивный риск-аналитик. Проверь математический сигнал на наличие скрытой ловушки.\n"
            f"Матч: {match_label} ({league})\n"
            f"Рынок: {market} -> {selection} | Кэф: {odds} | Вероятность модели: {model_prob*100:.1f}% | EV: +{ev_pct:.1f}%\n"
            f"Движение линии (прогруз): {steam_drop_pct:+.1f}%\n"
            f"Травмы/дисквалификации: {inj_text}\n"
            f"Доп. контекст (тактика/погода/мотивация/Polymarket): {extra_context or 'нет'}\n"
            f"Новости:\n{news_text}\n"
            "Если есть критическая травма лидера, ротация или конфликт против нашего выбора — верни VETO. Иначе BET.\n"
            'Верни СТРОГО JSON: {"verdict":"BET|VETO","confidence":0.0..1.0,"reasoning":"<=30 слов на русском"}'
        )

        try:
            resp = await self.client.chat.completions.create(
                model=settings.llm_smart_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            tokens = int(getattr(getattr(resp, "usage", None), "total_tokens", 0) or 350)
            if db is not None:
                db.add(
                    LlmUsageLog(
                        day_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                        model=settings.llm_smart_model,
                        purpose=purpose,
                        tokens_used=tokens,
                    )
                )
                await db.flush()

            data = json.loads(self._extract_json(resp.choices[0].message.content or "{}"))
            verdict = str(data.get("verdict", "BET")).upper()
            if verdict not in ("BET", "VETO"):
                verdict = "BET"
            return {
                "verdict": verdict,
                "confidence": float(data.get("confidence", 0.6)),
                "reasoning": str(data.get("reasoning", ""))[:280],
                "tokens_used": tokens,
            }
        except Exception as e:
            return {"verdict": "N/A", "confidence": 0.0, "reasoning": f"Ошибка LLM: {str(e)[:120]}", "tokens_used": 0}
