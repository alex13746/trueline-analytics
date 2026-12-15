import json
import re
from openai import AsyncOpenAI
from config import settings


class AIScout:
    """
    Контур Shadow C: подключается ТОЛЬКО к отобранным математикой валуйным матчам,
    чтобы проверить новости/травмы/мотивацию и при необходимости наложить VETO.
    При AI_SCOUT_ENABLED=false тратит 0 токенов.
    """

    def __init__(self):
        self.enabled = bool(settings.ai_scout_enabled and settings.llm_api_key)
        self.client = (
            AsyncOpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
            if self.enabled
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
    ) -> dict:
        if not self.enabled or not self.client:
            return {
                "verdict": "N/A",
                "confidence": 0.0,
                "reasoning": "AI-контур отключён (AI_SCOUT_ENABLED=false)",
            }

        inj_text = "; ".join(
            f"{i.get('player', '?')} ({i.get('team', '?')}: {i.get('reason', 'injury')})"
            for i in injuries[:8]
        ) or "нет данных"
        news_text = "\n".join(f"- {n}" for n in recent_news[:5]) or "нет свежих новостей"

        prompt = (
            f"Ты спортивный риск-аналитик. Проверь математический сигнал на наличие скрытой ловушки.\n"
            f"Матч: {match_label} ({league})\n"
            f"Рынок: {market} -> {selection} | Кэф: {odds} | Вероятность модели: {model_prob*100:.1f}% | EV: +{ev_pct:.1f}%\n"
            f"Движение линии (прогруз): {steam_drop_pct:+.1f}%\n"
            f"Травмы/дисквалификации: {inj_text}\n"
            f"Новости:\n{news_text}\n"
            "Если есть критическая травма лидера, ротация или конфликт против нашего выбора — верни VETO. Иначе BET.\n"
            'Верни СТРОГО JSON: {"verdict":"BET|VETO","confidence":0.0..1.0,"reasoning":"<=25 слов на русском"}'
        )

        try:
            resp = await self.client.chat.completions.create(
                model=settings.llm_smart_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            data = json.loads(self._extract_json(resp.choices[0].message.content or "{}"))
            verdict = str(data.get("verdict", "BET")).upper()
            if verdict not in ("BET", "VETO"):
                verdict = "BET"
            return {
                "verdict": verdict,
                "confidence": float(data.get("confidence", 0.6)),
                "reasoning": str(data.get("reasoning", ""))[:260],
            }
        except Exception as e:
            return {"verdict": "N/A", "confidence": 0.0, "reasoning": f"Ошибка LLM: {str(e)[:120]}"}
