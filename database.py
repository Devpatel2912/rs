import os
from pathlib import Path

from dotenv import load_dotenv
from sshtunnel import SSHTunnelForwarder
from sqlalchemy import URL, create_engine

from config import SSH_COMPRESSION

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

tunnel = None
engine = None


def get_engine():
    global tunnel, engine

    if engine is not None:
        return engine

    try:
        tunnel = SSHTunnelForwarder(
            (os.getenv("SSH_HOST"), int(os.getenv("SSH_PORT", "22"))),
            ssh_username=os.getenv("SSH_USER"),
            ssh_password=os.getenv("SSH_PASSWORD"),
            remote_bind_address=(
                os.getenv("DB_REMOTE_HOST", "127.0.0.1"),
                int(os.getenv("DB_REMOTE_PORT", "5432")),
            ),
            local_bind_address=("127.0.0.1", 0),
            compression=SSH_COMPRESSION,
        )
        tunnel.start()

        database_url = URL.create(
            "postgresql+psycopg2",
            username=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
            host="127.0.0.1",
            port=tunnel.local_bind_port,
            database=os.getenv("DB_NAME"),
        )

        engine = create_engine(
            database_url,
            pool_pre_ping=True,
            future=True,
        )
        return engine

    except Exception:
        close_connection()
        raise


def close_connection():
    global tunnel, engine

    if engine is not None:
        engine.dispose()
        engine = None

    if tunnel is not None:
        tunnel.stop()
        tunnel = None
