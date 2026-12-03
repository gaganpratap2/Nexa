# SQLAlchemy allows Python to communicate with PostgreSQL.
from sqlalchemy import create_engine , text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.core.config import get_settings

settings = get_settings()

engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
)

SessionLocal = sessionmaker(
    bind = engine,
    autoflush=False,
    expire_on_commit=False,
)

class Base(DeclarativeBase):
    pass

def check_database_connection() -> bool:
    with engine.connect() as connection:
        connection.execute(text("Select 1"))

    return True