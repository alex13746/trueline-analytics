# TrueLine Analytics (MVP v1)

Публичная платформа количественной футбольной аналитики с архитектурой **Proof-of-Truth** (доказательство правдивости моделей без реальных ставок).

## Что внутри MVP v1
1. **Фундамент публичного сервиса с закрытым бета-шлюзом (`ACCESS_MODE=CLOSED_BETA / PUBLIC`):**
   - FastAPI + SQLAlchemy 2.0 Async (**PostgreSQL** в Docker или SQLite для локальных тестов).
   - Роли (`ADMIN`, `BETA`, `FREE`, `PRO`), авторизация по PBKDF2-SHA256 + подписанные HttpOnly сессии, генератор инвайт-кодов для бета-тестеров.
2. **Коннектор `SStats.net API` (`collectors/sstats.py`):**
   - Матчи, лиги, Glicko-2, xG, травмы (`/Games/injuries`), коэффициенты (`/Odds/{gameId}`), проверка лимитов (`/Account/Info`) и встроенный rate-limiter.
3. **Математический движок (`core/math_engine.py`, 0 токенов LLM):**
   - Двумерный Пуассон с поправкой Диксона-Коулза + блендинг xG и Glicko-2.
   - Очистка букмекерской маржи (No-Vig), расчёт честных коэффициентов, EV% и дробного Келли.
4. **Технология тестирования правдивости (`core/truth_engine.py` + `core/backtester.py`):**
   - Неизменяемый журнал `shadow_predictions` с **SHA-256 цепочкой целостности** и античитом (`created_at < kickoff_at`).
   - 3 параллельных A/B портфеля: `SHADOW_A` (Математика), `SHADOW_B` (+Движение линии), `SHADOW_C` (+AI Scout).
   - Метрики: **Brier Score (Модель vs БК)**, **Skill Score**, **Log-Loss**, **CLV%**, **Flat Yield%**, **Max Drawdown**, **p-value**, **кривая калибровки** и **Walk-Forward бэктестер (Zero-Leakage)**.
   - Опциональный **Telegram-нотариус** (`core/notary.py`) для внешнего заверения прогнозов до стартового свистка.

## Быстрый запуск на VPS (рядом с существующими проектами)
```bash
cp .env.example .env
nano .env   # Укажите SSTATS_API_KEY, ADMIN_PASSWORD, SECRET_KEY и POSTGRES_PASSWORD
docker compose up -d --build
docker compose logs -f --tail=40
```
Откройте `http://<IP-вашего-VPS>:8090`, войдите под учёткой `ADMIN_EMAIL` / `ADMIN_PASSWORD` из `.env`.

## Проверка без ключей (Walk-Forward и автотесты)
```bash
python -m tests.test_core
```
