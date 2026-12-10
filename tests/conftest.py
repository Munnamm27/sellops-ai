import os

# set before the services import their settings; env vars win over .env
os.environ.update(
    INTERNAL_TOKEN="test-internal-token-0123456789",
    FB_VERIFY_TOKEN="verify-me",
    FB_APP_SECRET="app-secret",
    FB_PAGE_TOKEN="",
    PLAYGROUND_ENABLED="true",
    # same Postgres server as dev (password from .env), separate database
    POSTGRES_DB="sellops_ai_test",
    DATABASE_URL="",
)
