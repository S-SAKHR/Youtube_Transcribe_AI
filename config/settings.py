"""Application configuration loaded from environment variables."""

import os
from dotenv import load_dotenv

load_dotenv()

AVAILABLE_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
)

DEFAULT_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def get_gemini_api_key() -> str:
    """Return GEMINI_API_KEY from environment variables or an empty string."""
    return os.getenv("GEMINI_API_KEY", "").strip()
