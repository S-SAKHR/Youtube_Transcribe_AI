"""Unit tests for transcription/youtube_extractor.py (offline, deterministic)."""

import json
from pathlib import Path

import pytest
import requests
from youtube_transcript_api._errors import NoTranscriptFound, TranscriptsDisabled

from transcription.youtube_extractor import (
    TranscriptExtractionError,
    TranscriptUnavailableError,
    extract_transcript,
    save_transcript_json,
)
from utils.youtube_parser import InvalidYouTubeURLError


class FakeFetchedTranscript:
    def __init__(self, video_id: str, language: str, language_code: str, is_generated: bool, rows: list[dict]):
        self.video_id = video_id
        self.language = language
        self.language_code = language_code
        self.is_generated = is_generated
        self._rows = rows

    def to_raw_data(self) -> list[dict]:
        return self._rows


class FakeTrack:
    def __init__(self, fetched: FakeFetchedTranscript):
        self._fetched = fetched

    def fetch(self) -> FakeFetchedTranscript:
        return self._fetched


class FakeClientSuccess:
    def fetch(self, video_id: str, languages: list[str]) -> FakeFetchedTranscript:
        return FakeFetchedTranscript(
            video_id=video_id,
            language="English",
            language_code="en",
            is_generated=False,
            rows=[
                {"start": 0.0, "duration": 3.5, "text": "Cardiac output equals heart rate times stroke volume."},
                {"start": 3.5, "duration": 4.0, "text": "Preload is determined by end-diastolic volume."},
            ],
        )


class FakeClientFallback:
    def fetch(self, video_id: str, languages: list[str]) -> FakeFetchedTranscript:
        raise NoTranscriptFound(video_id, languages, [])

    def list(self, video_id: str) -> list[FakeTrack]:
        arabic = FakeFetchedTranscript(
            video_id=video_id,
            language="Arabic",
            language_code="ar",
            is_generated=True,
            rows=[{"start": 1.2, "duration": 2.8, "text": "مقدمة في فسيولوجيا القلب"}],
        )
        return [FakeTrack(arabic)]


class FakeClientDisabled:
    def fetch(self, video_id: str, languages: list[str]) -> FakeFetchedTranscript:
        raise TranscriptsDisabled(video_id)


class FakeClientNetworkError:
    def fetch(self, video_id: str, languages: list[str]) -> FakeFetchedTranscript:
        raise requests.ConnectionError("Network unreachable")


def test_extract_transcript_success() -> None:
    result = extract_transcript(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        api_client=FakeClientSuccess(),
    )
    assert result.video_id == "dQw4w9WgXcQ"
    assert result.language_code == "en"
    assert result.is_generated is False
    assert len(result.segments) == 2
    assert result.segments[0].start == 0.0


def test_extract_transcript_falls_back_to_available_language() -> None:
    result = extract_transcript(
        "https://youtu.be/dQw4w9WgXcQ",
        languages=["en"],
        fallback_to_any=True,
        api_client=FakeClientFallback(),
    )
    assert result.language_code == "ar"
    assert result.is_generated is True
    assert "فسيولوجيا" in result.segments[0].text


def test_extract_transcript_disabled_captions_raises_unavailable() -> None:
    with pytest.raises(TranscriptUnavailableError):
        extract_transcript(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            api_client=FakeClientDisabled(),
        )


def test_extract_transcript_network_error_raises_extraction_error() -> None:
    with pytest.raises(TranscriptExtractionError):
        extract_transcript(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            api_client=FakeClientNetworkError(),
        )


def test_extract_transcript_rejects_invalid_url() -> None:
    with pytest.raises(InvalidYouTubeURLError):
        extract_transcript("https://example.com/not-youtube", api_client=FakeClientSuccess())


def test_save_transcript_json_preserves_utf8(tmp_path: Path) -> None:
    result = extract_transcript(
        "https://youtu.be/dQw4w9WgXcQ",
        api_client=FakeClientFallback(),
    )
    saved_path = save_transcript_json(result, output_dir=tmp_path)

    assert saved_path.exists()
    data = json.loads(saved_path.read_text(encoding="utf-8"))
    assert data["video_id"] == "dQw4w9WgXcQ"
    assert data["segments"][0]["text"] == "مقدمة في فسيولوجيا القلب"
