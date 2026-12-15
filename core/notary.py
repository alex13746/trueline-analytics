import aiohttp
from config import settings


class TelegramNotary:
    """
    Публикует зафиксированные теневые прогнозы в Telegram-канал СТРОГО до начала матча.
    Независимая метка времени Telegram служит внешним доказательством правдивости.
    """

    async def publish_prediction(
        self,
        session: aiohttp.ClientSession,
        portfolio: str,
        match_label: str,
        league: str,
        market: str,
        selection: str,
        model_prob: float,
        odds: float,
        ev_pct: float,
        kickoff_utc: str,
        record_hash: str,
    ) -> str | None:
        if not (settings.tg_notary_enabled and settings.tg_bot_token and settings.tg_notary_chat_id):
            return None

        text = (
            f"🔒 <b>TrueLine Proof-of-Truth [{portfolio}]</b>\n"
            f"⚽ {match_label} ({league})\n"
            f"🕒 Старт (UTC): {kickoff_utc}\n"
            f"📊 Выбор: <b>{market} → {selection}</b> @ <b>{odds:.2f}</b>\n"
            f"🧮 Модель: {model_prob*100:.1f}% | EV: +{ev_pct:.1f}%\n"
            f"🔑 SHA-256: <code>{record_hash[:16]}</code>"
        )
        url = f"https://api.telegram.org/bot{settings.tg_bot_token}/sendMessage"
        try:
            async with session.post(
                url,
                json={
                    "chat_id": settings.tg_notary_chat_id,
                    "text": text,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
                return str(data.get("result", {}).get("message_id", ""))
        except Exception:
            return None
