"""Utilities for validating YouTube URLs and extracting 11-character video IDs."""

import re
from urllib.parse import parse_qs, urlparse

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
}

SHORT_HOSTS = {
    "youtu.be",
    "www.youtu.be",
}

PATH_PREFIXES = {"shorts", "embed", "live", "v"}


class InvalidYouTubeURLError(ValueError):
    """Raised when a string is not a valid YouTube video URL."""


def extract_video_id(url: str) -> str:
    """Validate a YouTube URL and return its 11-character video ID."""
    if not isinstance(url, str) or not url.strip():
        raise InvalidYouTubeURLError("URL must be a non-empty string.")

    parsed = urlparse(url.strip())

    if parsed.scheme not in {"http", "https"}:
        raise InvalidYouTubeURLError("URL must start with http:// or https://.")

    host = parsed.netloc.lower()
    path_parts = [part for part in parsed.path.split("/") if part]
    candidate: str | None = None

    if host in SHORT_HOSTS:
        if len(path_parts) == 1:
            candidate = path_parts[0]
    elif host in YOUTUBE_HOSTS:
        if path_parts == ["watch"]:
            query_values = parse_qs(parsed.query).get("v")
            if query_values:
                candidate = query_values[0]
        elif len(path_parts) == 2 and path_parts[0] in PATH_PREFIXES:
            candidate = path_parts[1]
    else:
        raise InvalidYouTubeURLError(f"Unsupported domain: '{host}'.")

    if not candidate or not VIDEO_ID_PATTERN.fullmatch(candidate):
        raise InvalidYouTubeURLError(f"Could not extract a valid 11-character video ID from '{url}'.")

    return candidate


def is_valid_youtube_url(url: str) -> bool:
    """Return True if the URL contains a valid YouTube video ID, else False."""
    try:
        extract_video_id(url)
        return True
    except InvalidYouTubeURLError:
        return False
