from typing import List, Optional

from psycopg.conninfo import make_conninfo
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # hide_input_in_errors: a bad .env must not print secrets into logs
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    # Facebook app: verify token for webhook setup, app secret to check signatures
    fb_verify_token: Optional[str] = None
    fb_app_secret: Optional[str] = None
    # shortcut: one page token for every page; move to the backend's page → org table when we add orgs
    fb_page_token: Optional[str] = None
    # the test chat posts to the same webhook without a Facebook signature; keep off in production
    playground_enabled: bool = False
    cors_origins: List[str] = ["http://localhost:5173"]

    # the SellOps API the agent's tools will call
    sellops_api_url: str = "http://localhost:8000/api/v1"
    # same value as BOT_SERVICE_SECRET in sellops-backend
    bot_service_secret: Optional[str] = None
    # customer photos are downloaded only from these hosts (and their subdomains);
    # r2.cloudflarestorage.com: photos uploaded in the SellOps test chat
    image_hosts: List[str] = ["fbcdn.net", "fbsbx.com", "r2.cloudflarestorage.com"]
    # shortcut: dummy checkout page until there is a payment gateway
    payment_link_base: str = "https://pay.example.com/sellops"

    # chat model: OpenAI when LLM_BASE_URL is empty, otherwise any OpenAI-compatible server
    llm_model: str = "gpt-5.4-mini"
    llm_base_url: Optional[str] = None
    llm_api_key: Optional[str] = None
    # USD per million tokens, to show what each chat costs; 0 for a local model
    llm_input_cost_per_1m: float = 0.0
    llm_output_cost_per_1m: float = 0.0
    llm_cached_input_cost_per_1m: Optional[float] = None  # unset: cached input costs the full input price

    # voice notes: transcribed by OpenAI; the key falls back to LLM_API_KEY
    # picked on real voice notes: Bangla in Bangla script, English kept English, silence comes back empty
    transcribe_model: str = "gpt-transcribe"
    transcribe_api_key: Optional[str] = None
    # ISO-639-1; left to guess, models often hear Bangla as Hindi or Urdu. Empty: auto-detect.
    # whisper-1 rejects "bn", so it is never sent one
    transcribe_language: Optional[str] = "bn"
    voice_max_bytes: int = 25 * 1024 * 1024  # OpenAI's limit per file
    voice_cost_per_minute: float = 0.0045  # USD, gpt-transcribe's price, to show what each chat costs

    # a burst of messages is answered once the customer is quiet this long, at most max_wait after its first message
    message_quiet_seconds: float = 5.0
    message_max_wait_seconds: float = 10.0
    # a person replied from the Page: the bot stays quiet in that chat until this long after their last message
    staff_pause_seconds: float = 300.0

    # shortcut: from the dev catalogue (same product ~0.9-1.0 by photo, ~0.27 by words); tune on real chats
    product_photo_match: float = 0.8
    product_text_match: float = 0.22

    # conversation state lives in its own database, next to the backend's
    postgres_host: str = "localhost"
    postgres_port: int = 5527
    postgres_user: str = "postgres"
    postgres_password: str = ""
    postgres_db: str = "sellops_ai"
    # overrides the POSTGRES_* values when set
    database_url: Optional[str] = None

    @model_validator(mode="after")
    def build_database_url(self):
        if not self.database_url:
            # make_conninfo quotes special characters in the password
            self.database_url = make_conninfo(
                host=self.postgres_host,
                port=self.postgres_port,
                user=self.postgres_user,
                password=self.postgres_password or None,
                dbname=self.postgres_db,
            )
        return self


settings = Settings()
