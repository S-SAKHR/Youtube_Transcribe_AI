"""Offline unit tests for the 3-tier YouTube extraction pipeline."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from database.db_manager import DatabaseManager
from transcription.audio_transcriber import extract_with_three_tiers, transcribe_via_gemini
from transcription.youtube_extractor import (
    ExtractedTranscript,
    TranscriptExtractionError,
    TranscriptSegment,
)


def _sample_transcript(video_id: str = "med12345678", text: str = "Myocardium is cardiac muscle.") -> ExtractedTranscript:
    return ExtractedTranscript(
        video_id=video_id,
        url=f"https://www.youtube.com/watch?v={video_id}",
        language="English",
        language_code="en",
        is_generated=False,
        segments=[TranscriptSegment(start=0.0, duration=5.0, text=text)],
    )


def test_tier1_hits_sqlite_cache_without_network(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "cache.db")
    db.save_video_transcript(_sample_transcript(), title="Cached Lecture")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Network tier should not be called when Tier 1 cache hits.")

    result = extract_with_three_tiers(
        url="https://youtu.be/med12345678?si=share",
        db=db,
        tier2_extractor=fail_if_called,
        tier3_transcriber=fail_if_called,
    )
    assert result.tier == 1
    assert result.cached_bundle is not None
    assert result.cached_bundle["title"] == "Cached Lecture"


def test_tier2_returns_captions_without_calling_tier3(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "empty.db")

    def fake_tier2(url, languages, fallback_to_any):
        return _sample_transcript()

    def fail_tier3(*args, **kwargs):
        raise AssertionError("Tier 3 should not run when Tier 2 succeeds.")

    result = extract_with_three_tiers(
        url="https://www.youtube.com/watch?v=med12345678",
        db=db,
        tier2_extractor=fake_tier2,
        tier3_transcriber=fail_tier3,
    )
    assert result.tier == 2
    assert result.transcript.video_id == "med12345678"


def test_tier3_recovers_when_tier2_is_ip_blocked(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "empty.db")

    def blocked_tier2(*args, **kwargs):
        raise TranscriptExtractionError("RequestBlocked: YouTube is blocking requests from your IP")

    def fake_tier3(url, api_key, model):
        return _sample_transcript(text="Recovered by Gemini direct YouTube fallback.")

    result = extract_with_three_tiers(
        url="https://www.youtube.com/watch?v=med12345678",
        db=db,
        api_key="fake-key",
        tier2_extractor=blocked_tier2,
        tier3_transcriber=fake_tier3,
    )
    assert result.tier == 3
    assert "RequestBlocked" in result.fallback_reason
    assert "Recovered by Gemini" in result.transcript.segments[0].text


def test_transcribe_via_gemini_parses_structured_json() -> None:
    payload = {
        "language": "English",
        "language_code": "en",
        "segments": [
            {"start_seconds": 0.0, "duration_seconds": 12.0, "text": "Myocardial infarction blocks coronary flow."},
            {"start_seconds": 12.0, "duration_seconds": 10.0, "text": "The myocardium is the muscular wall of the heart."},
        ],
    }

    class FakeModels:
        def generate_content(self, model, contents, config):
            # Verify canonical YouTube URL was passed in FileData
            assert contents.parts[0].file_data.file_uri == "https://www.youtube.com/watch?v=med12345678"
            return SimpleNamespace(text=json.dumps(payload))

    fake_client = SimpleNamespace(models=FakeModels())
    transcript = transcribe_via_gemini(
        "https://youtu.be/med12345678?si=xyz",
        api_client=fake_client,
    )
    assert transcript.video_id == "med12345678"
    assert transcript.language_code == "en"
    assert len(transcript.segments) == 2
    assert transcript.segments[1].start == 12.0
