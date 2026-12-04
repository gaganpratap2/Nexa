import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import create_access_token
from app.models.refresh_token import RefreshToken
from app.models.user import User

def _hash_refresh_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()

def _unauthorized():
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired refresh token",
    )

def issue_refresh_token(db:Session , user_id, family_id= None) -> tuple[str , RefreshToken]:
    settings = get_settings()

    raw_token = secrets.token_urlsafe(48)

    record = RefreshToken(
        user_id = user_id,
        token_hash =_hash_refresh_token(raw_token),
        family_id=family_id or uuid4(),
        expires_at=datetime.now(timezone.utc)
        + timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS),
    )

    db.add(record)
    db.flush()

    return raw_token, record

def rotate_refresh_token( db: Session , raw_token: str) -> dict :
    now = datetime.now(timezone.utc)
    token_hash = _hash_refresh_token(raw_token)

    record = (
        db.query(RefreshToken)
        .filter(RefreshToken.token_hash == token_hash)
        .with_for_update()
        .first()
    )

    if record is None:
        raise _unauthorized()

    # A revoked token being presented again may indicate theft.
    if record.revoked_at is not None:
        (
            db.query(RefreshToken)
            .filter(RefreshToken.family_id == record.family_id)
            .filter(RefreshToken.revoked_at.is_(None))
            .update(
                {RefreshToken.revoked_at: now},
                synchronize_session=False,
            )
        )
        db.commit()
        raise _unauthorized

    if record.expires_at <= now:
        record.revoked_at = now
        db.commit()
        raise _unauthorized()

    user = (
        db.query(User)
        .filter(User.id == record.user_id)
        .with_for_update()
        .first()
    )

    if user is None or not user.is_active:
        record.revoked_at = now
        db.commit()
        raise _unauthorized()

    new_raw_token, new_record = issue_refresh_token(
        db=db,
        user_id=user.id,
        family_id=record.family_id,
    )

    record.revoked_at = now
    record.replaced_by_token_id = new_record.id

    settings = get_settings()

    db.commit()

    return {
        "access_token": create_access_token(user.id),
        "refresh_token": new_raw_token,
        "token_type": "bearer",
        "expires_in": settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        "refresh_expires_in": settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400,
    }

def revoke_refresh_token(
        db:Session,
        raw_token: str
) -> None:
    now = datetime.now(timezone.utc)

    record = (
        db.query(RefreshToken)
        .filter(
            RefreshToken.token_hash == _hash_refresh_token(raw_token)
        )
        .with_for_update()
        .first()
    )

    if record is not None and record.revoked_at is None:
        record.revoked_at = now

    db.commit()