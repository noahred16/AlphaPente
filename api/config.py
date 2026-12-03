from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """API settings, loaded from environment variables / the root .env file."""

    redis_url: str = "redis://localhost:6379/0"
    book_db_path: str = "book.db"
    # The book builder frontend (docs/js/book.js) itself - README's own
    # documented Tailscale address for it. Only used to build a clickable
    # link to a position in worker startup/log messages (see
    # api/tasks/book.py's _reset_queue_registry_on_startup); never hit by
    # the API/worker themselves, so a wrong value here can't break a real
    # request - just a convenience link that wouldn't resolve.
    book_ui_base_url: str = "http://100.108.225.5:8080"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
