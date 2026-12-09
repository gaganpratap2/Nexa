
import os
import sys
from pathlib import Path

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import make_url

# Add backend directory to Python import path
BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.core.database import Base
import app.models  # noqa: F401

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

settings = get_settings()

# Select database based on Alembic environment argument
x_args = context.get_x_argument(as_dictionary=True)
environment = x_args.get("environment", "development")

if environment == "test":
    database_url = os.getenv("NEXA_TEST_DATABASE_URL")

    if not database_url:
        raise RuntimeError(
            "NEXA_TEST_DATABASE_URL is not configured."
        )

    # Safety check: never run test migrations against another database.
    database_name = make_url(database_url).database

    if database_name != "nexa_test_db":
        raise RuntimeError(
            f"Refusing test migration against database: {database_name}"
        )
else:
    database_url = settings.DATABASE_URL

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = create_engine(
        database_url,
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()

    connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
