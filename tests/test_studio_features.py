"""Offline tests for SQLite storage and PDF export."""

from pathlib import Path

from database.db_manager import DatabaseManager
from transcription.youtube_extractor import ExtractedTranscript, TranscriptSegment
from utils.pdf_exporter import build_transcript_pdf


def _sample_transcript() -> ExtractedTranscript:
    return ExtractedTranscript(
        video_id="med12345678",
        url="https://www.youtube.com/watch?v=med12345678",
        language="English",
        language_code="en",
        is_generated=False,
        segments=[
            TranscriptSegment(start=0.0, duration=5.0, text="Myocardial infarction is necrosis of the myocardium."),
            TranscriptSegment(start=5.0, duration=5.0, text="The myocardium is the muscular middle layer of the heart wall."),
        ],
    )


def test_database_save_load_qa_and_delete(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "test_studio.db")
    transcript = _sample_transcript()

    db.save_video_transcript(
        transcript=transcript,
        title="Myocardial Infarction Pathophysiology",
        channel="Cardiology Lectures",
        organized_markdown="### Overview [00:00 - 00:10]\nMyocardium is the muscular wall of the heart.",
    )
    db.save_qa("med12345678", "What is myocardium?", "The muscular middle layer of the heart wall [00:05].")

    videos = db.list_videos()
    assert len(videos) == 1
    assert videos[0]["title"] == "Myocardial Infarction Pathophysiology"

    bundle = db.load_video_bundle("med12345678")
    assert bundle is not None
    assert len(bundle["transcript"].segments) == 2
    assert "muscular wall" in bundle["organized_markdown"]
    assert len(bundle["messages"]) == 2

    db.delete_video("med12345678")
    assert db.load_video_bundle("med12345678") is None


def test_pdf_exporter_returns_valid_pdf_bytes() -> None:
    pdf_bytes = build_transcript_pdf(
        transcript=_sample_transcript(),
        title="Myocardial Infarction Pathophysiology",
        channel="Cardiology Lectures",
        organized_markdown="### Key Concept\n**Myocardium** is the cardiac muscle layer.",
        messages=[
            {"role": "user", "content": "What is myocardium?"},
            {"role": "assistant", "content": "It is the muscular middle layer of the heart wall [00:05]."},
        ],
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000
