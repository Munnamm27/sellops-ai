from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # hide_input_in_errors: a bad .env must not print secrets into logs
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    cors_origins: List[str] = ["http://localhost:5173"]
    # the main SellOps API the agent's tools will call
    sellops_api_url: str = "http://localhost:8000/api/v1"


settings = Settings()
