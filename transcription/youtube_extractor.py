"""Extract and save timestamped transcripts from YouTube videos."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import requests
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApiException,
)

from utils.youtube_parser import extract_video_id

DEFAULT_LANGUAGES: tuple[str, ...] = ("en", "en-US", "ar")


class TranscriptExtractionError(RuntimeError):
    """Base error for transcript extraction failures."""


class TranscriptUnavailableError(TranscriptExtractionError):
    """Raised when a video has no accessible captions (triggers Phase 3 fallback)."""


@dataclass
class TranscriptSegment:
    """Single timestamped caption segment."""

    start: float
    duration: float
    text: str


@dataclass
class ExtractedTranscript:
    """Structured transcript payload ready for storage and downstream processing."""

    video_id: str
    url: str
    language: str
    language_code: str
    is_generated: bool
    segments: list[TranscriptSegment]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_transcript(
    url: str,
    languages: Sequence[str] = DEFAULT_LANGUAGES,
    fallback_to_any: bool = True,
    api_client: Any | None = None,
) -> ExtractedTranscript:
    """Fetch a YouTube transcript with timestamps and language metadata."""
    video_id = extract_video_id(url)
    client = api_client or YouTubeTranscriptApi()
    lang_list = list(languages)

    try:
        fetched = client.fetch(video_id, languages=lang_list)
    except NoTranscriptFound as exc:
        if not fallback_to_any:
            raise TranscriptUnavailableError(
                f"No transcript found for video '{video_id}' in languages {lang_list}."
            ) from exc
        fetched = _fetch_first_available(client, video_id)
    except TranscriptsDisabled as exc:
        raise TranscriptUnavailableError(
            f"Captions are disabled for video '{video_id}'."
        ) from exc
    except VideoUnavailable as exc:
        raise TranscriptExtractionError(
            f"Video '{video_id}' is unavailable or private."
        ) from exc
    except (YouTubeTranscriptApiException, requests.RequestException) as exc:
        raise TranscriptExtractionError(
            f"Failed to retrieve transcript for video '{video_id}': {exc}"
        ) from exc

    raw_segments = fetched.to_raw_data()
    segments = [
        TranscriptSegment(
            start=float(item["start"]),
            duration=float(item["duration"]),
            text=str(item["text"]),
        )
        for item in raw_segments
    ]

    return ExtractedTranscript(
        video_id=video_id,
        url=url.strip(),
        language=str(fetched.language),
        language_code=str(fetched.language_code),
        is_generated=bool(fetched.is_generated),
        segments=segments,
    )


def _fetch_first_available(client: Any, video_id: str) -> Any:
    """Fall back to the first available caption track when preferred languages are absent."""
    try:
        transcript_list = client.list(video_id)
        for track in transcript_list:
            return track.fetch()
    except (YouTubeTranscriptApiException, requests.RequestException) as exc:
        raise TranscriptExtractionError(
            f"Could not list available transcripts for '{video_id}': {exc}"
        ) from exc

    raise TranscriptUnavailableError(
        f"No caption tracks exist for video '{video_id}'."
    )


def save_transcript_json(
    transcript: ExtractedTranscript,
    output_dir: Path | str = Path("data/transcripts"),
) -> Path:
    """Save an extracted transcript to a UTF-8 JSON file preserving Arabic and English text."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = target_dir / f"{transcript.video_id}.json"

    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(transcript.to_dict(), handle, ensure_ascii=False, indent=2)

    return file_path
