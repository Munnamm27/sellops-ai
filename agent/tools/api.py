"""The agent's only door into the SellOps API. Signs in as the page's bot user and turns failures into
messages the LLM can act on."""

import logging
import time
from typing import Any, Dict, Tuple

import httpx
from langchain_core.tools import ToolException

from agent.config import settings

logger = logging.getLogger(__name__)

# backend access tokens live 15 minutes; renew a little early
TOKEN_SECONDS = 10 * 60


class SellOpsAPI:
    def __init__(self):
        self.http = httpx.Client(timeout=15)
        self._tokens: Dict[str, Tuple[str, float]] = {}  # page id -> (token, renew after)

    def request(self, page_id: str, method: str, path: str, **kwargs) -> Any:
        response = None
        for fresh in (False, True):
            headers = {"Authorization": f"Bearer {self._token(page_id, fresh)}"}
            response = self._send(method, path, headers=headers, **kwargs)
            if response.status_code != 401:  # an expired or revoked token gets one fresh try
                break
        if response.status_code >= 500 or response.status_code == 401:
            logger.error("SellOps %s %s -> %s", method, path, response.status_code)
            raise ToolException("The shop system is not responding right now.")
        if response.status_code >= 400:
            raise ToolException(_detail(response))
        return response.json()

    def _token(self, page_id: str, fresh: bool) -> str:
        cached = self._tokens.get(page_id)
        if cached and not fresh and cached[1] > time.monotonic():
            return cached[0]
        response = self._send(
            "POST",
            "/auth/bot-token",
            json={"page_id": page_id},
            headers={"X-Bot-Secret": settings.bot_service_secret or ""},
            safe_to_repeat=True,
        )
        if response.status_code != 200:
            logger.error("Bot token for page %s refused: %s", page_id, response.status_code)
            if response.status_code >= 500:
                raise ToolException("The shop system is not responding right now.")
            raise ToolException("This page is not connected to a shop right now.")
        token = response.json()["access_token"]
        self._tokens[page_id] = (token, time.monotonic() + TOKEN_SECONDS)
        return token

    def _send(self, method: str, path: str, safe_to_repeat: bool = False, **kwargs) -> httpx.Response:
        """One retry. Reads repeat on any failure; writes only when the request never left,
        so a slow server can never get the same order twice."""
        repeatable = safe_to_repeat or method == "GET"
        for attempt in (1, 2):
            try:
                response = self.http.request(method, settings.sellops_api_url + path, **kwargs)
            except httpx.ConnectError:
                if attempt == 2:
                    raise ToolException("The shop system is not reachable right now.")
                continue
            except httpx.TransportError:
                if attempt == 2 or not repeatable:
                    raise ToolException("The shop system is not responding right now.")
                continue
            if response.status_code < 500 or attempt == 2 or not repeatable:
                return response


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except ValueError:
        return f"Request refused ({response.status_code})."
    if isinstance(detail, list):  # FastAPI validation errors
        return "; ".join(f"{'.'.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg')}" for e in detail)
    return str(detail)


api = SellOpsAPI()
