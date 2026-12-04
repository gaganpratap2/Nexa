from datetime import datetime, timedelta, timezone
from uuid import UUID
import jwt

from pwdlib import PasswordHash

from app.core.config import get_settings

password_hasher = PasswordHash.recommended()

def hash_password(password: str) -> str:
    """Return a secure one-way password hash."""
    return password_hasher.hash(password)

def verify_password(password: str, hashed_password: str) -> bool:
    """Verify a password against its stored hash."""
    return password_hasher.verify(password, hashed_password)

def create_access_token(user_id: UUID) -> str:
    """Create a short-lived JWT access token."""
    settings = get_settings()

    now = datetime.now(timezone.utc)

    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(
            minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES
        ),
        "type": "access",
    }

    return jwt.encode(
        payload,
        settings.JWT_SECRET_KEY,
        algorithm="HS256",
    )

def decode_access_token(token: str) -> dict:
    """Validate and decode an access token."""
    settings = get_settings()

    payload = jwt.decode(
        token,
        settings.JWT_SECRET_KEY,
        algorithms=["HS256"],
        options={"require": ["sub", "iat", "exp", "type"]},
    )

    if payload.get("type") != "access":
        raise jwt.InvalidTokenError("Invalid token type")

    return payload