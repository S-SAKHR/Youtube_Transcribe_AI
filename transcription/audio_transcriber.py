"""3-Tier YouTube extraction pipeline with Gemini direct-URL audio fallback."""

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from config.settings import DEFAULT_MODEL, get_gemini_api_key
from database.db_manager import DatabaseManager
from transcription.youtube_extractor import (
    DEFAULT_LANGUAGES,
    ExtractedTranscript,
    TranscriptExtractionError,
    TranscriptSegment,
    extract_transcript,
)
from utils.youtube_parser import extract_video_id

TRANSCRIBE_PROMPT = (
    "Transcribe all spoken audio in this YouTube video in its exact spoken language. "
    "Return logical 10-25 second segments with accurate start_seconds and duration_seconds. "
    "Preserve technical and medical terms accurately without summarizing."
)


class GeminiSegmentSchema(BaseModel):
    start_seconds: float = Field(description="Segment start time in seconds.")
    duration_seconds: float = Field(description="Segment duration in seconds.")
    text: str = Field(description="Spoken text in this segment.")


class GeminiTranscriptSchema(BaseModel):
    language: str = Field(description="Language name, e.g. English or Arabic.")
    language_code: str = Field(description="ISO 639-1 code, e.g. en or ar.")
    segments: list[GeminiSegmentSchema] = Field(description="Timestamped segments.")


@dataclass
class PipelineResult:
    tier: int
    source_label: str
    transcript: ExtractedTranscript
    cached_bundle: dict[str, Any] | None = None
    fallback_reason: str = ""


def transcribe_via_gemini(
    url: str,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    api_client: Any | None = None,
) -> ExtractedTranscript:
    """Tier 3: Transcribe a public YouTube URL directly via Gemini FileData."""
    video_id = extract_video_id(url)
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"

    if api_client is None:
        resolved_key = (api_key or get_gemini_api_key()).strip()
        if not resolved_key:
            raise TranscriptExtractionError(
                "Tier 3 fallback requires GEMINI_API_KEY in .env or the sidebar."
            )
        client = genai.Client(api_key=resolved_key)
    else:
        client = api_client

    try:
        response = client.models.generate_content(
            model=model,
            contents=types.Content(
                parts=[
                    types.Part(file_data=types.FileData(file_uri=canonical_url)),
                    types.Part(text=TRANSCRIBE_PROMPT),
                ]
            ),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GeminiTranscriptSchema,
                temperature=0.1,
            ),
        )
    except Exception as exc:
        raise TranscriptExtractionError(
            f"Tier 3 Gemini transcription failed for '{video_id}': {exc}"
        ) from exc

    raw_json = getattr(response, "text", None)
    if not raw_json:
        raise TranscriptExtractionError(
            f"Tier 3 Gemini returned an empty response for '{video_id}'."
        )

    try:
        parsed = GeminiTranscriptSchema.model_validate_json(raw_json)
    except Exception as exc:
        raise TranscriptExtractionError(
            f"Tier 3 Gemini returned invalid JSON for '{video_id}': {exc}"
        ) from exc

    segments = [
        TranscriptSegment(
            start=max(0.0, float(seg.start_seconds)),
            duration=max(0.0, float(seg.duration_seconds)),
            text=" ".join(seg.text.split()),
        )
        for seg in parsed.segments
        if seg.text.strip()
    ]

    if not segments:
        raise TranscriptExtractionError(
            f"Tier 3 Gemini found no spoken segments for '{video_id}'."
        )

    return ExtractedTranscript(
        video_id=video_id,
        url=canonical_url,
        language=parsed.language.strip() or "Unknown",
        language_code=parsed.language_code.strip().lower() or "unknown",
        is_generated=True,
        segments=segments,
    )


def extract_with_three_tiers(
    url: str,
    db: DatabaseManager | None = None,
    languages: Sequence[str] = DEFAULT_LANGUAGES,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    force_refresh: bool = False,
    tier2_extractor: Callable[..., ExtractedTranscript] = extract_transcript,
    tier3_transcriber: Callable[..., ExtractedTranscript] = transcribe_via_gemini,
) -> PipelineResult:
    """Run Tier 1 (SQLite) -> Tier 2 (Captions) -> Tier 3 (Gemini Direct YouTube)."""
    video_id = extract_video_id(url)

    if db is not None and not force_refresh:
        cached = db.load_video_bundle(video_id)
        if cached is not None:
            return PipelineResult(
                tier=1,
                source_label="Tier 1: SQLite Cache (0 network calls)",
                transcript=cached["transcript"],
                cached_bundle=cached,
            )

    tier2_error_msg = ""
    try:
        transcript = tier2_extractor(url, languages=languages, fallback_to_any=True)
        return PipelineResult(
            tier=2,
            source_label="Tier 2: YouTube Captions API",
            transcript=transcript,
        )
    except TranscriptExtractionError as exc:
        tier2_error_msg = str(exc)

    try:
        transcript = tier3_transcriber(url, api_key=api_key, model=model)
        return PipelineResult(
            tier=3,
            source_label=f"Tier 3: Gemini Direct YouTube ({model})",
            transcript=transcript,
            fallback_reason=tier2_error_msg,
        )
    except TranscriptExtractionError as tier3_exc:
        raise TranscriptExtractionError(
            f"All tiers failed. Tier 2: {tier2_error_msg} | Tier 3: {tier3_exc}"
        ) from tier3_exc
