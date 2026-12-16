import asyncio
import traceback
import aiohttp
import uvicorn
from config import settings
from core.auth import ensure_admin_and_defaults
from core.pipeline import AnalyticsPipeline
from db.session import AsyncSessionLocal, init_db
from web.app import create_app


async def background_worker_loop() -> None:
    """Фоновый воркер: единый экземпляр на весь публичный сервис."""
    async with aiohttp.ClientSession() as http:
        pipeline = AnalyticsPipeline(http)
        last_matches_sync = 0.0
        last_odds_sync = 0.0
        last_settle_sync = 0.0
        last_news_sync = 0.0

        while True:
            now = asyncio.get_running_loop().time()

            if now - last_matches_sync >= settings.sync_matches_interval_sec:
                try:
                    async with AsyncSessionLocal() as db:
                        res = await pipeline.sync_upcoming_matches(db)
                        print(f"[WORKER] Matches synced: {res}", flush=True)
                    last_matches_sync = now
                except Exception as e:
                    print(f"[WORKER ERROR matches] {e}\n{traceback.format_exc()}", flush=True)

            if now - last_odds_sync >= settings.sync_odds_interval_sec:
                try:
                    async with AsyncSessionLocal() as db:
                        res = await pipeline.sync_odds_and_generate_predictions(db)
                        print(f"[WORKER] Odds & Shadow preds: {res}", flush=True)
                    last_odds_sync = now
                except Exception as e:
                    print(f"[WORKER ERROR odds] {e}\n{traceback.format_exc()}", flush=True)

            if now - last_settle_sync >= settings.settle_interval_sec:
                try:
                    async with AsyncSessionLocal() as db:
                        res = await pipeline.settle_finished_matches(db)
                        print(f"[WORKER] Settlement: {res}", flush=True)
                    last_settle_sync = now
                except Exception as e:
                    print(f"[WORKER ERROR settle] {e}\n{traceback.format_exc()}", flush=True)

            if now - last_news_sync >= 900:
                try:
                    async with AsyncSessionLocal() as db:
                        res = await pipeline.sync_sports_news(db)
                        print(f"[WORKER] Sports RSS news: {res}", flush=True)
                    last_news_sync = now
                except Exception as e:
                    print(f"[WORKER ERROR news] {e}\n{traceback.format_exc()}", flush=True)

            await asyncio.sleep(30)


async def run() -> None:
    await init_db()
    async with AsyncSessionLocal() as db:
        await ensure_admin_and_defaults(db)

    app = create_app()
    worker_task = asyncio.create_task(background_worker_loop())

    config = uvicorn.Config(
        app,
        host=settings.app_host,
        port=settings.app_port,
        log_level="info",
    )
    server = uvicorn.Server(config)
    try:
        await server.serve()
    finally:
        worker_task.cancel()


if __name__ == "__main__":
    asyncio.run(run())
