"""SQLite database manager for storing videos, transcripts, and Q&A history."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from transcription.youtube_extractor import ExtractedTranscript, TranscriptSegment

DEFAULT_DB_PATH = Path("data/studio.db")


class DatabaseManager:
    """Handles persistent SQLite storage for YouTube Transcribe AI Studio."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    video_id TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    title TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    language TEXT NOT NULL,
                    language_code TEXT NOT NULL,
                    is_generated INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'Completed',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS transcripts (
                    video_id TEXT PRIMARY KEY,
                    segments_json TEXT NOT NULL,
                    organized_markdown TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (video_id) REFERENCES videos(video_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS questions (
                    question_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (video_id) REFERENCES videos(video_id) ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def save_video_transcript(
        self,
        transcript: ExtractedTranscript,
        title: str,
        channel: str = "Unknown Channel",
        organized_markdown: str = "",
    ) -> None:
        """Insert or update a video and its raw transcript segments."""
        now = self._utc_now()
        segments_json = json.dumps(
            [asdict(seg) for seg in transcript.segments],
            ensure_ascii=False,
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO videos (
                    video_id, url, title, channel, language, language_code, is_generated, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Completed', ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    url = excluded.url,
                    title = excluded.title,
                    channel = excluded.channel,
                    language = excluded.language,
                    language_code = excluded.language_code,
                    is_generated = excluded.is_generated,
                    status = 'Completed'
                """,
                (
                    transcript.video_id,
                    transcript.url,
                    title,
                    channel,
                    transcript.language,
                    transcript.language_code,
                    int(transcript.is_generated),
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO transcripts (video_id, segments_json, organized_markdown, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    segments_json = excluded.segments_json,
                    organized_markdown = CASE
                        WHEN excluded.organized_markdown != '' THEN excluded.organized_markdown
                        ELSE transcripts.organized_markdown
                    END,
                    updated_at = excluded.updated_at
                """,
                (transcript.video_id, segments_json, organized_markdown, now),
            )

    def save_organized_transcript(self, video_id: str, organized_markdown: str) -> None:
        """Persist the AI-organized transcript for an existing stored video."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE transcripts
                SET organized_markdown = ?, updated_at = ?
                WHERE video_id = ?
                """,
                (organized_markdown, self._utc_now(), video_id),
            )

    def save_qa(self, video_id: str, question: str, answer: str) -> None:
        """Store a user question and Gemini's grounded answer."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO questions (video_id, question, answer, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (video_id, question, answer, self._utc_now()),
            )

    def list_videos(self) -> list[dict[str, Any]]:
        """Return all stored videos ordered from newest to oldest."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT v.video_id, v.title, v.channel, v.language_code, v.created_at,
                       CASE WHEN t.organized_markdown != '' THEN 1 ELSE 0 END AS is_organized
                FROM videos v
                JOIN transcripts t ON v.video_id = t.video_id
                ORDER BY v.created_at DESC
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def load_video_bundle(self, video_id: str) -> dict[str, Any] | None:
        """Reload a stored video, its ExtractedTranscript, organized notes, and Q&A history."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT v.*, t.segments_json, t.organized_markdown
                FROM videos v
                JOIN transcripts t ON v.video_id = t.video_id
                WHERE v.video_id = ?
                """,
                (video_id,),
            ).fetchone()
            if row is None:
                return None

            raw_segments = json.loads(row["segments_json"])
            segments = [
                TranscriptSegment(
                    start=float(item["start"]),
                    duration=float(item["duration"]),
                    text=str(item["text"]),
                )
                for item in raw_segments
            ]

            transcript = ExtractedTranscript(
                video_id=row["video_id"],
                url=row["url"],
                language=row["language"],
                language_code=row["language_code"],
                is_generated=bool(row["is_generated"]),
                segments=segments,
            )

            qa_rows = conn.execute(
                """
                SELECT question, answer, created_at
                FROM questions
                WHERE video_id = ?
                ORDER BY question_id ASC
                """,
                (video_id,),
            ).fetchall()

            messages: list[dict[str, str]] = []
            for qa in qa_rows:
                messages.append({"role": "user", "content": qa["question"]})
                messages.append({"role": "assistant", "content": qa["answer"]})

            return {
                "title": row["title"],
                "channel": row["channel"],
                "transcript": transcript,
                "organized_markdown": row["organized_markdown"],
                "messages": messages,
            }

    def delete_video(self, video_id: str) -> None:
        """Delete a video and all linked transcripts and Q&A records."""
        with self._connect() as conn:
            conn.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))
