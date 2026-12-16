from datetime import datetime, timedelta, timezone
import hashlib
import re

try:
    import aiohttp
except ImportError:
    aiohttp = None  # type: ignore

try:
    import feedparser
except ImportError:
    feedparser = None  # type: ignore

try:
    from config import settings
except Exception:
    class _FallbackSettings:
        def load_leagues_config(self):
            return {"sports_rss": []}
    settings = _FallbackSettings()  # type: ignore

BROWSER_HEADERS = {
    "User-Agent": "TrueLineAnalytics/2.3 (+https://trueline.local)",
    "Accept": "application/rss+xml, application/xml, text/xml, */*",
}

# Ключевые слова-триггеры (0 токенов LLM): травмы, дисквалификации, ротация, отставка тренера
CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "injury": [
        "injury", "injured", "ruled out", "sidelined", "hamstring", "knee", "ankle",
        "surgery", "fitness", "doubt", "miss", "misses", "absent", "blow", "concussion",
        "травм", "поврежден", "выбыл", "пропустит", "не сыграет", "лазарет", "операци",
        "восстановлен", "под вопросом", "мышечн", "крест", "голеностоп",
    ],
    "suspension": [
        "suspended", "suspension", "red card", "banned", "ban ", "yellow cards",
        "дисквалиф", "удален", "красн", "отстранен", "перебор желт",
    ],
    "rotation": [
        "rotate", "rotation", "rested", "rest ", "second string", "lineup", "starting xi",
        "ротаци", "второй состав", "резервн", "даст отдохнуть", "основа",
    ],
    "coach": [
        "sacked", "fired", "resign", "new manager", "interim", "caretaker", "coach leaves",
        "уволен", "отставк", "новый тренер", "главный тренер покинул", "конфликт в раздевалке",
    ],
}

# Стоп-слова: отсекаем трансферные слухи, рекламу, прогнозы журналистов и оффтоп
NOISE_KEYWORDS: list[str] = [
    "transfer rumour", "transfer gossip", "linked with", "wants to sign", "bid for",
    "erid", "реклама", "промокод", "фрибет", "букмекер", "ставка дня", "прогноз на матч",
    "women's super league", "wsl ", "женск",
]

# Частые сокращения/синонимы топ-клубов (для точного матчинга английских и русских заголовков)
TEAM_ALIASES: dict[str, list[str]] = {
    "manchester united": ["man utd", "man united", "манчестер юнайтед", "мю"],
    "manchester city": ["man city", "манчестер сити"],
    "tottenham hotspur": ["tottenham", "spurs", "тоттенхэм"],
    "arsenal": ["арсенал"],
    "liverpool": ["ливерпуль"],
    "chelsea": ["челси"],
    "newcastle united": ["newcastle", "ньюкасл"],
    "aston villa": ["астон вилла"],
    "real madrid": ["реал мадрид", "реал "],
    "barcelona": ["barca", "барселон"],
    "atletico madrid": ["atletico", "атлетико"],
    "juventus": ["ювентус"],
    "ac milan": ["milan", "милан"],
    "inter": ["inter milan", "интер"],
    "napoli": ["наполи"],
    "as roma": ["roma", "рома"],
    "bayern munich": ["bayern", "бавари"],
    "borussia dortmund": ["dortmund", "боруссия дортмунд"],
    "paris saint germain": ["psg", "псж", "пари сен-жермен"],
    "zenit": ["зенит"],
    "spartak moscow": ["спартак"],
    "cska moscow": ["цска"],
    "dynamo moscow": ["динамо"],
    "lokomotiv moscow": ["локомотив"],
    "krasnodar": ["краснодар"],
}

GENERIC_TEAM_WORDS = {
    "fc", "cf", "ac", "sc", "as", "ss", "us", "cd", "ud", "rc", "rcd", "fk", "sk",
    "club", "united", "city", "town", "athletic", "atletico", "real", "sporting",
    "saint", "de", "la", "el", "al", "afc", "cfc", "bfc", "wfc", "calcio", "sport",
    "football", "team", "youth", "reserves", "ii", "b",
}


def classify_news_item(title: str, summary: str) -> tuple[str | None, float]:
    """
    Классифицирует новость по триггерам без LLM (0 токенов).
    Возвращает (category, impact_score) или (None, 0.0) если новость — шум.
    """
    blob = f"{title} {summary}".lower()
    if any(n in blob for n in NOISE_KEYWORDS):
        return None, 0.0

    for cat, words in CATEGORY_KEYWORDS.items():
        if any(w in blob for w in words):
            score = -0.8 if cat in ("injury", "suspension") else (-0.6 if cat == "coach" else -0.45)
            return cat, score
    return None, 0.0


def build_team_search_tokens(team_name: str) -> list[str]:
    """Строит набор поисковых токенов и алиасов для команды."""
    clean = re.sub(r"[^a-zа-яё0-9\s-]", " ", (team_name or "").lower()).strip()
    clean = re.sub(r"\s+", " ", clean)
    if not clean:
        return []

    tokens: list[str] = [clean]
    if clean in TEAM_ALIASES:
        tokens.extend(TEAM_ALIASES[clean])
    else:
        for canonical, aliases in TEAM_ALIASES.items():
            if canonical in clean or clean in canonical:
                tokens.append(canonical)
                tokens.extend(aliases)

    # Значимые слова названия (длина >= 4 и не общие суффиксы вроде FC/United)
    words = [w for w in clean.split() if len(w) >= 4 and w not in GENERIC_TEAM_WORDS]
    if words:
        # Берём самое длинное/отличительное слово, если оно >= 5 символов
        longest = max(words, key=len)
        if len(longest) >= 5:
            tokens.append(longest)

    # Убираем дубликаты
    seen: set[str] = set()
    unique: list[str] = []
    for t in tokens:
        t = t.strip()
        if t and len(t) >= 3 and t not in seen:
            seen.add(t)
            unique.append(t)
    return unique


def text_mentions_team(text: str, team_name: str) -> bool:
    blob = (text or "").lower()
    for tok in build_team_search_tokens(team_name):
        if len(tok) <= 3:
            if re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", blob):
                return True
        elif tok in blob:
            return True
    return False


class SportsNewsCollector:
    """Асинхронный сборщик футбольных новостей о травмах, дисквалификациях и ротации из RSS."""

    def __init__(self, session):
        self.session = session

    async def fetch_all_feeds(self) -> tuple[list[dict], dict]:
        cfg = settings.load_leagues_config()
        feeds = cfg.get("sports_rss") or []
        if not feeds or feedparser is None:
            return [], {"feeds_total": len(feeds), "feeds_ok": 0, "items_matched": 0}

        matched_items: list[dict] = []
        feeds_ok = 0

        for feed in feeds:
            name = str(feed.get("name") or "rss")
            url = str(feed.get("url") or "").strip()
            if not url:
                continue
            try:
                async with self.session.get(
                    url,
                    headers=BROWSER_HEADERS,
                    timeout=aiohttp.ClientTimeout(total=12),
                ) as resp:
                    if resp.status != 200:
                        continue
                    raw = await resp.text(errors="ignore")
                    feeds_ok += 1
            except Exception:
                continue

            parsed = feedparser.parse(raw)
            for entry in parsed.entries[:35]:
                title = (entry.get("title") or "").strip()
                summary = re.sub(r"<[^>]+>", " ", (entry.get("summary") or entry.get("description") or "")).strip()
                summary = re.sub(r"\s+", " ", summary)[:400]
                if not title:
                    continue

                cat, impact = classify_news_item(title, summary)
                if not cat:
                    continue

                uid = hashlib.sha256(f"{name}:{title.lower()}".encode("utf-8")).hexdigest()[:32]
                matched_items.append({
                    "uid": uid,
                    "source": name,
                    "title": title[:290],
                    "summary": summary,
                    "category": cat,
                    "impact_score": impact,
                    "published_at": datetime.now(timezone.utc),
                })

        stats = {
            "feeds_total": len(feeds),
            "feeds_ok": feeds_ok,
            "items_matched": len(matched_items),
        }
        return matched_items, stats


async def sync_sports_news_to_db(session, db) -> dict:
    """Сохраняет новые релевантные новости (травмы/ротация/тренеры) в таблицу news_signals."""
    from sqlalchemy import select
    from db.models import NewsSignal

    collector = SportsNewsCollector(session)
    items, stats = await collector.fetch_all_feeds()
    inserted = 0

    for it in items:
        res = await db.execute(select(NewsSignal.id).where(NewsSignal.uid == it["uid"]))
        if res.scalar_one_or_none() is not None:
            continue
        db.add(
            NewsSignal(
                uid=it["uid"],
                source=it["source"],
                team_name="football",
                title=it["title"],
                summary=it["summary"],
                impact_score=it["impact_score"],
                category=it["category"],
                published_at=it["published_at"],
            )
        )
        inserted += 1

    await db.commit()
    stats["inserted"] = inserted
    return stats


async def find_match_news(db, home_team: str, away_team: str, hours_back: int = 72, limit: int = 6) -> list[dict]:
    """Ищет свежие новости о травмах/ротации, упоминающие хозяев или гостей матча."""
    from sqlalchemy import desc, select
    from db.models import NewsSignal

    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours_back)
    res = await db.execute(
        select(NewsSignal)
        .where(NewsSignal.published_at >= cutoff)
        .order_by(desc(NewsSignal.published_at))
        .limit(250)
    )
    rows = res.scalars().all()
    found: list[dict] = []

    for r in rows:
        blob = f"{r.title} {r.summary}"
        matched_side = None
        if text_mentions_team(blob, home_team):
            matched_side = home_team
        elif text_mentions_team(blob, away_team):
            matched_side = away_team

        if matched_side:
            found.append({
                "source": r.source,
                "team": matched_side,
                "category": r.category,
                "title": r.title,
                "summary": r.summary[:180],
                "published_at": r.published_at.isoformat() if r.published_at else "",
            })
            if len(found) >= limit:
                break
    return found
