from alembic import context
from sqlalchemy import create_engine

from app import settings
from backend import models  # noqa: F401  (registers the tables on Base.metadata)
from backend.db import Base

config = context.config
target_metadata = Base.metadata
# LangGraph's checkpoint tables are in a different file (settings.CHECKPOINT_DB), so autogenerate never sees them.


def run_migrations_online() -> None:
    engine = create_engine(config.get_main_option("sqlalchemy.url") or settings.DB_URL)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata, render_as_batch=True)  # batch: SQLite cannot ALTER most things
        with context.begin_transaction():
            context.run_migrations()


run_migrations_online()  # no offline (SQL script) mode: nobody asked for it
