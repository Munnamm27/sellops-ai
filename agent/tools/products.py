"""Product tools: what the shop sells, by name, by description or by the customer's photo."""

from typing import Annotated, List, Optional
from urllib.parse import urlparse

import httpx
from langchain_core.tools import ToolException, tool
from langgraph.prebuilt import InjectedState

from agent.config import settings
from agent.tools.api import api

MAX_PHOTO_BYTES = 5 * 1024 * 1024
# photo and description searches call CLIP on Replicate, a few times for a screenshot; on a low-credit
# account Replicate starts one call at a time, so a search can take ~40s. Other SellOps calls keep 15s
SEARCH_TIMEOUT = 60
# redirects are followed by hand, so every hop is checked against IMAGE_HOSTS
photos = httpx.Client(timeout=15, follow_redirects=False)


def brief(product: dict, similarity: Optional[float] = None) -> dict:
    """What a customer may know about a product. Never cost prices or exact stock."""
    out = {
        "product": product["name"],
        "photo": {"image": product.get("image"), "url": product.get("image_url")} if product.get("image_url") else None,
        "description": product["description"],
        "options": [
            {
                "variant_uuid": v["uuid"],
                "name": v["name"],
                "price": v["discounted_price"],
                "regular_price": v["price"] if v["discounted_price"] != v["price"] else None,
                "in_stock": v["stock_quantity"] - v["reserved_quantity"] > 0,
            }
            for v in product["variants"]
        ],
    }
    if similarity is not None:
        out["similarity"] = similarity
    return out


@tool
def search_products(query: str, page_id: Annotated[str, InjectedState("page_id")]) -> List[dict]:
    """Find products on sale whose name contains the query, e.g. "watch" or "Anker".
    Use short English product words."""
    found = api.request(page_id, "GET", "/products", params={"search": query, "limit": 10})["items"]
    return [brief(p) for p in found if p["is_active"]]


@tool
def find_products_by_description(
    description: str, page_id: Annotated[str, InjectedState("page_id")]
) -> List[dict]:
    """Find products whose photo matches a description in English, e.g. "black wireless earbuds".
    Similarity is low on this scale: the right product usually scores 0.2 to 0.3."""
    found = api.request(page_id, "GET", "/products/search/text", params={"q": description}, timeout=SEARCH_TIMEOUT)
    return [brief(m["product"], m["similarity"]) for m in found]


@tool
def find_products_by_photo(
    page_id: Annotated[str, InjectedState("page_id")],
    image_url: Annotated[Optional[str], InjectedState("image_url")],
) -> List[dict]:
    """Find products that look like the photo the customer just sent, best first.
    A screenshot of the shop's own post works too. Trust the first result when it leads
    the second by about 0.05 or more; scores alone vary (0.65 to 0.99 for the right product)."""
    if not image_url:
        raise ToolException("The customer has not sent a photo.")
    files = {"file": ("photo.jpg", download_photo(image_url))}
    found = api.request(page_id, "POST", "/products/search/image", files=files, timeout=SEARCH_TIMEOUT)
    return [brief(m["product"], m["similarity"]) for m in found]


def download_photo(url: str) -> bytes:
    return download(url, MAX_PHOTO_BYTES, "photo")


def download(url: str, max_bytes: int, what: str) -> bytes:
    """A customer's file (photo, voice note), only from Messenger's own hosts, following at most 3 redirects, each checked."""
    for _ in range(4):
        host = urlparse(url).hostname or ""
        if urlparse(url).scheme != "https" or not any(
            host == allowed or host.endswith("." + allowed) for allowed in settings.image_hosts
        ):
            raise ToolException(f"That {what} link is not from Messenger.")
        try:
            with photos.stream("GET", url) as response:
                if response.is_redirect:
                    url = str(response.next_request.url)
                    continue
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_bytes():
                    data += chunk
                    if len(data) > max_bytes:
                        raise ToolException(f"The {what} is too large.")
                return bytes(data)
        except httpx.HTTPError:
            raise ToolException(f"Could not download the {what}.")
    raise ToolException(f"Could not download the {what}.")
