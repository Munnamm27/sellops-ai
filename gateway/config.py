from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # hide_input_in_errors: a bad .env must not print secrets into logs
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    # Facebook app: verify token for webhook setup, app secret to check signatures
    fb_verify_token: Optional[str] = None
    fb_app_secret: Optional[str] = None
    # shortcut: one page token for every page; move to the backend's page → org table when we add orgs
    fb_page_token: Optional[str] = None

    agent_url: str = "http://localhost:8002"
    internal_token: str = Field(min_length=16)

    # the test chat posts to the same webhook without a Facebook signature; keep off in production
    playground_enabled: bool = False
    cors_origins: List[str] = ["http://localhost:5173"]


settings = Settings()
