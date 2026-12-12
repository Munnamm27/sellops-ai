"""The tools against a fake SellOps API: auth, retries, error messages, and what reaches the LLM."""

import json

import httpx
import pytest
from langchain_core.tools import ToolException

from agent.tools import api as api_module
from agent.tools import (
    create_order,
    create_payment_link,
    find_orders,
    find_products_by_description,
    find_products_by_photo,
    get_delivery_charge,
    search_products,
)
from agent.tools import products as products_module

PAGE = {"page_id": "1000000001"}
LINK = "http://localhost:5173/payment/gateway?t=signed.link.token"

WATCH = {
    "uuid": "p-watch", "name": "Smart Watch", "description": "AMOLED", "is_active": True,
    "variants": [{
        "uuid": "v-black", "name": "Black", "price": "5000.00", "discounted_price": "4500.00",
        "cost_price": "3000.00", "stock_quantity": 7, "reserved_quantity": 2,
    }],
}
OLD = {**WATCH, "uuid": "p-old", "name": "Old Watch", "is_active": False}
EARBUDS = {**WATCH, "uuid": "p-buds", "name": "Earbuds"}
ORDER = {
    "uuid": "2e5172b0-1013-4d11-b316-37dbb4c909d2", "status": "placed", "created_at": "2026-12-10T10:00:00Z",
    "items": [{"product_name": "Smart Watch", "variant_name": "Black", "quantity": 1}],
    "thana": "Dhanmondi", "district": "Dhaka", "delivery_charge": "60.00", "total": "4560.00",
    "payment_mode": "pay_now", "paid": "0.00", "due": "4560.00", "estimated_delivery_date": "2026-12-13",
}


FAQS = [{"uuid": "f1", "question": "Delivery koto din lage?", "answer": "Dhaka-y 1-2 din, baire 3-5 din.", "created_at": "x"}]


class FakeSellOps:
    """Answers like sellops-backend. Tests change `fail` to make it misbehave."""

    def __init__(self):
        self.calls = []
        self.params = []
        self.read_timeouts = {}  # (method, path) -> seconds the agent waits for the answer
        self.turns = []  # turn records the agent saved
        self.tokens_issued = 0
        self.fail = {}  # (method, path) -> list of status codes or exceptions to return first

    def __call__(self, request: httpx.Request):
        key = (request.method, request.url.path.removeprefix("/api/v1"))
        self.calls.append(key)
        self.params.append(dict(request.url.params))
        self.read_timeouts[key] = request.extensions["timeout"]["read"]
        queued = self.fail.get(key)
        if queued:
            outcome = queued.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return httpx.Response(outcome, json={"detail": "boom"})

        if key == ("POST", "/auth/bot-token"):
            if request.headers.get("X-Bot-Secret") != "test-bot-secret":
                return httpx.Response(401, json={"detail": "Unknown caller"})
            if json.loads(request.content)["page_id"] != PAGE["page_id"]:
                return httpx.Response(404, json={"detail": "No active page with this id"})
            self.tokens_issued += 1
            return httpx.Response(200, json={"access_token": f"token-{self.tokens_issued}"})

        if not request.headers.get("Authorization", "").startswith("Bearer token-"):
            return httpx.Response(401, json={"detail": "Invalid or expired token"})
        if key == ("POST", "/conversations/turns"):
            self.turns.append(json.loads(request.content))
            return httpx.Response(201, json={})
        if key == ("GET", "/products"):
            search = request.url.params.get("search", "").lower()
            return httpx.Response(200, json={"items": [p for p in (WATCH, OLD) if search in p["name"].lower()]})
        if key == ("GET", "/products/search/text"):
            return httpx.Response(200, json=[{"product": WATCH, "similarity": 0.27}, {"product": EARBUDS, "similarity": 0.15}])
        if key == ("POST", "/products/search/image"):
            return httpx.Response(200, json=[{"product": WATCH, "similarity": 0.93}])
        if key == ("GET", "/faqs"):
            return httpx.Response(200, json=FAQS)
        if key == ("GET", "/delivery-charges"):
            return httpx.Response(200, json={
                "default_charge": "120.00",
                "districts": [{"district": "Dhaka", "charge": "60.00"}, {"district": "Sylhet", "charge": None}],
            })
        if key == ("POST", "/orders"):
            body = json.loads(request.content)
            if body["customer_phone"] == "123":
                return httpx.Response(422, json={"detail": [
                    {"loc": ["body", "customer_phone"], "msg": "String should match pattern"},
                ]})
            return httpx.Response(201, json={**ORDER, "payment_mode": body["payment_mode"]})
        if key == ("POST", f"/orders/{ORDER['uuid']}/payments/link"):
            return httpx.Response(200, json={"url": LINK, "amount": ORDER["due"], "expires_at": "2026-12-14T00:00:00Z"})
        if key == ("GET", "/orders"):
            wanted = request.url.params.get("number", "").lstrip("#").lower()
            paid = request.url.params.get("number") == "#PAIDPAID"
            if paid:
                return httpx.Response(200, json={"items": [{**ORDER, "paid": "4560.00", "due": "0.00"}]})
            hit = ORDER["uuid"].startswith(wanted) or request.url.params.get("phone")
            return httpx.Response(200, json={"items": [ORDER] if hit else []})
        return httpx.Response(404, json={"detail": "Not Found"})


@pytest.fixture
def sellops(monkeypatch):
    fake = FakeSellOps()
    fresh = api_module.SellOpsAPI()
    fresh.http = httpx.Client(transport=httpx.MockTransport(fake), timeout=fresh.http.timeout)  # the real 15s
    monkeypatch.setattr(api_module, "api", fresh)
    for module in ("agent.tools.products", "agent.tools.orders", "agent.tools.faqs", "agent.transcript"):
        monkeypatch.setattr(f"{module}.api", fresh)
    return fake


def test_products_reach_the_llm_without_cost_price_or_stock_counts(sellops):
    found = search_products.invoke({"query": "watch", **PAGE})
    assert found == [{
        "product": "Smart Watch", "photo": None, "description": "AMOLED",  # the branch takes the photo out before the LLM
        "options": [{"variant_uuid": "v-black", "name": "Black", "price": "4500.00",
                     "regular_price": "5000.00", "in_stock": True}],
    }]  # the inactive product is left out too


def test_the_bot_token_is_reused_and_renewed_once_when_refused(sellops):
    search_products.invoke({"query": "watch", **PAGE})
    search_products.invoke({"query": "watch", **PAGE})
    assert sellops.tokens_issued == 1

    sellops.fail[("GET", "/products")] = [401]  # token expired or revoked
    search_products.invoke({"query": "watch", **PAGE})
    assert sellops.tokens_issued == 2


def test_an_unconnected_page_gets_a_clear_message(sellops):
    with pytest.raises(ToolException, match="not connected to a shop"):
        search_products.func(query="watch", page_id="999")


def test_reads_retry_once_but_an_order_is_never_sent_twice(sellops):
    sellops.fail[("GET", "/products")] = [503]
    assert search_products.invoke({"query": "watch", **PAGE})
    assert sellops.calls.count(("GET", "/products")) == 2

    order = dict(customer_name="Rahim", customer_phone="01711111111", district="Dhaka", thana="Dhanmondi",
                 address="House 1", items=[{"variant_uuid": "v-black", "quantity": 1}], payment_mode="cod", **PAGE)
    sellops.fail[("POST", "/orders")] = [httpx.ReadTimeout("slow")]
    with pytest.raises(ToolException, match="not responding"):
        create_order.func(**order)
    assert sellops.calls.count(("POST", "/orders")) == 1

    # the request never reached the server, so sending it again is safe
    sellops.fail[("POST", "/orders")] = [httpx.ConnectError("refused")]
    assert create_order.invoke(order)["order_number"] == "#2E5172B0"


def test_validation_errors_come_back_as_text_the_llm_can_fix(sellops):
    reply = create_order.invoke(dict(
        customer_name="Rahim", customer_phone="123", district="Dhaka", thana="Dhanmondi", address="House 1",
        items=[{"variant_uuid": "v-black", "quantity": 1}], payment_mode="pay_now", **PAGE,
    ))
    assert reply == "customer_phone: String should match pattern"


def test_delivery_charge_by_district_with_the_shop_default(sellops):
    assert get_delivery_charge.invoke({"district": " dhaka ", **PAGE}) == {"district": "Dhaka", "delivery_charge": "60.00"}
    assert get_delivery_charge.invoke({"district": "Sylhet", **PAGE})["delivery_charge"] == "120.00"
    assert "Unknown district" in get_delivery_charge.invoke({"district": "Gotham", **PAGE})


def test_orders_and_the_payment_link(sellops):
    assert "phone number or order number" in find_orders.invoke(PAGE)
    assert find_orders.invoke({"phone": "01711111111", **PAGE})[0]["due"] == "4560.00"
    link = create_payment_link.invoke({"order_number": "#2E5172B0", **PAGE})
    assert link == {"order_number": "#2E5172B0", "amount": "4560.00",
                    "url": LINK}
    assert "already paid" in create_payment_link.invoke({"order_number": "#PAIDPAID", **PAGE})
    assert "No order" in create_payment_link.invoke({"order_number": "#00000000", **PAGE})


def test_photos_download_only_from_messenger_hosts(sellops, monkeypatch):
    def cdn(request):
        if request.url.host == "lookaside.fbsbx.com":  # Messenger links redirect to the CDN
            return httpx.Response(302, headers={"Location": "https://scontent.xx.fbcdn.net/p.jpg"})
        if request.url.host == "scontent.xx.fbcdn.net":
            return httpx.Response(200, content=b"jpeg-bytes")
        return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data"})

    monkeypatch.setattr(products_module, "photos", httpx.Client(transport=httpx.MockTransport(cdn)))
    found = find_products_by_photo.invoke({"image_url": "https://lookaside.fbsbx.com/x", **PAGE})
    assert found[0]["similarity"] == 0.93

    for url in ("http://scontent.xx.fbcdn.net/p.jpg", "https://evil.com/p.jpg", "https://fbcdn.net.evil.com/p.jpg"):
        assert "not from Messenger" in find_products_by_photo.invoke({"image_url": url, **PAGE})
    # a Messenger host that redirects elsewhere is refused at the hop
    assert "not from Messenger" in find_products_by_photo.invoke({"image_url": "https://cdn.fbcdn.net/r", **PAGE})
    assert "has not sent a photo" in find_products_by_photo.invoke({"image_url": None, **PAGE})


def test_searches_that_call_replicate_wait_longer_than_other_requests(sellops, monkeypatch):
    monkeypatch.setattr("agent.tools.products.download_photo", lambda url: b"jpeg")
    find_products_by_photo.invoke({"image_url": "https://lookaside.fbsbx.com/x", **PAGE})
    find_products_by_description.invoke({"description": "black watch", **PAGE})
    search_products.invoke({"query": "watch", **PAGE})
    assert sellops.read_timeouts[("POST", "/products/search/image")] == 60
    assert sellops.read_timeouts[("GET", "/products/search/text")] == 60
    assert sellops.read_timeouts[("GET", "/products")] == 15
