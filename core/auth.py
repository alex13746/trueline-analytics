import secrets
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from config import settings
from core.security import (
    COOKIE_NAME,
    create_session_token as _create_token,
    decode_session_token as _decode_token,
    hash_password,
    verify_password,
)
from db.models import InviteCode, SystemSetting, User


def create_session_token(user_id: int, email: str, role: str) -> str:
    return _create_token(user_id, email, role, settings.secret_key)


def decode_session_token(token: str | None) -> dict | None:
    return _decode_token(token, settings.secret_key)


async def ensure_admin_and_defaults(db: AsyncSession) -> None:
    res = await db.execute(select(User).where(User.email == settings.admin_email.lower()))
    admin = res.scalar_one_or_none()
    if not admin:
        admin = User(
            email=settings.admin_email.lower(),
            password_hash=hash_password(settings.admin_password),
            role="ADMIN",
            is_active=True,
        )
        db.add(admin)

    mode_res = await db.execute(select(SystemSetting).where(SystemSetting.key == "access_mode"))
    if not mode_res.scalar_one_or_none():
        db.add(SystemSetting(key="access_mode", value=settings.access_mode))

    await db.commit()


async def get_access_mode(db: AsyncSession) -> str:
    res = await db.execute(select(SystemSetting).where(SystemSetting.key == "access_mode"))
    row = res.scalar_one_or_none()
    return row.value if row else settings.access_mode


async def set_access_mode(db: AsyncSession, mode: str) -> str:
    clean = "PUBLIC" if mode.upper() == "PUBLIC" else "CLOSED_BETA"
    res = await db.execute(select(SystemSetting).where(SystemSetting.key == "access_mode"))
    row = res.scalar_one_or_none()
    if row:
        row.value = clean
    else:
        db.add(SystemSetting(key="access_mode", value=clean))
    await db.commit()
    return clean


async def create_invite(db: AsyncSession, created_by: str, role: str = "BETA", max_uses: int = 1) -> InviteCode:
    code = f"TL-{secrets.token_hex(4).upper()}"
    inv = InviteCode(code=code, role_granted=role, max_uses=max_uses, created_by=created_by)
    db.add(inv)
    await db.commit()
    await db.refresh(inv)
    return inv


async def get_shadow_top_leagues_only(db: AsyncSession) -> bool:
    res = await db.execute(select(SystemSetting).where(SystemSetting.key == "shadow_top_leagues_only"))
    row = res.scalar_one_or_none()
    if not row:
        return False
    return row.value.strip().lower() == "true"


async def set_shadow_top_leagues_only(db: AsyncSession, enabled: bool) -> bool:
    val = "true" if enabled else "false"
    res = await db.execute(select(SystemSetting).where(SystemSetting.key == "shadow_top_leagues_only"))
    row = res.scalar_one_or_none()
    if row:
        row.value = val
    else:
        db.add(SystemSetting(key="shadow_top_leagues_only", value=val))
    await db.commit()
    return enabled
