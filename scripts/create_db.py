"""Creates the conversation-state database (POSTGRES_DB or DATABASE_URL) if it does not exist."""

from psycopg import connect, sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from agent.config import settings


def create_database(database_url: str) -> None:
    name = conninfo_to_dict(database_url)["dbname"]
    with connect(make_conninfo(database_url, dbname="postgres"), autocommit=True) as server:
        if not server.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone():
            server.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
            print(f"Created database {name}")


if __name__ == "__main__":
    create_database(settings.database_url)
