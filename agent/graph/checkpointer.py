"""Persistence: LangGraph saves the state after every node, one thread per customer per page."""

from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from agent.config import settings


def thread_id(page_id: str, sender_id: str) -> str:
    return f"{page_id}:{sender_id}"


@contextmanager
def postgres_checkpointer():
    # autocommit and prepare_threshold=0 are what PostgresSaver expects from a pool
    with ConnectionPool(settings.database_url, kwargs={"autocommit": True, "prepare_threshold": 0}) as pool:
        saver = PostgresSaver(pool)
        saver.setup()  # creates or migrates the checkpoint tables; safe to run on every start
        yield saver
