"""Unit tests for utils/youtube_parser.py."""

import pytest

from utils.youtube_parser import (
    InvalidYouTubeURLError,
    extract_video_id,
    is_valid_youtube_url,
)


@pytest.mark.parametrize(
    "url, expected_id",
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL123&t=90s", "dQw4w9WgXcQ"),
        ("https://m.youtube.com/watch?v=aBc_123-XYZ", "aBc_123-XYZ"),
        ("https://youtu.be/dQw4w9WgXcQ?si=sharetoken", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/live/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ],
)
def test_extract_video_id_valid_urls(url: str, expected_id: str) -> None:
    assert extract_video_id(url) == expected_id
    assert is_valid_youtube_url(url) is True


@pytest.mark.parametrize(
    "invalid_url",
    [
        "",
        "   ",
        "not-a-url",
        "https://vimeo.com/123456789",
        "https://notyoutube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=too_short",
        "https://www.youtube.com/channel/UC1234567890",
        "https://youtu.be/dQw4w9WgXcQ/extra",
    ],
)
def test_extract_video_id_invalid_urls(invalid_url: str) -> None:
    with pytest.raises(InvalidYouTubeURLError):
        extract_video_id(invalid_url)
    assert is_valid_youtube_url(invalid_url) is False
