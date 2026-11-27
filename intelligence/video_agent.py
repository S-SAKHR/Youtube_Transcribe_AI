"""Gemini-powered AI agent for organizing, summarizing, and querying YouTube transcripts."""

from pathlib import Path
from typing import Sequence

from google import genai
from google.genai import types
import requests

from config.settings import DEFAULT_MODEL, get_gemini_api_key
from transcription.youtube_extractor import (
    DEFAULT_LANGUAGES,
    ExtractedTranscript,
    extract_transcript,
    save_transcript_json,
)

QA_SYSTEM_PROMPT = """You are YouTube Transcribe AI, a rigorous medical and scientific study assistant.
Answer the user's question strictly from the provided timestamped YouTube transcript.
Rules:
1. Respond in the same language as the user's question (English or Arabic) unless asked otherwise.
2. Cite exact timestamps from the transcript in [MM:SS] or [HH:MM:SS] format for every factual claim.
3. If the user asks about a term (for example, "What is myocardium?" during a lecture on myocardial infarction):
   - First extract every mention, definition, or clinical context of that term from the transcript with timestamps.
   - If the speaker mentions the term without defining it directly, explicitly state what context the video provides and note that the speaker did not give a standalone definition in the script.
4. Never fabricate facts that are not supported by the transcript.
5. Format explanations cleanly using bold key terms and concise bullet points."""

ORGANIZE_SYSTEM_PROMPT = """You are an expert academic editor transforming raw YouTube captions into a clean, readable, study-ready document.
Rules:
1. Preserve 100% of the speaker's technical accuracy and meaning; never invent new facts.
2. Fix fragmented caption line breaks and punctuation into smooth, readable paragraphs.
3. Group the content into logical sections with clear Markdown headings (### Section Title [MM:SS - MM:SS]).
4. Include a short "Executive Overview" at the top and a "Key Concepts & Terminology" bullet list at the end with [MM:SS] citations.
5. Write in the exact same language as the video transcript (Arabic for Arabic videos, English for English videos)."""


def format_seconds(seconds: float) -> str:
    """Convert raw seconds into MM:SS or HH:MM:SS."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def build_timestamped_transcript(transcript: ExtractedTranscript) -> str:
    """Render transcript segments as timestamped lines for display and AI context."""
    lines: list[str] = []
    for seg in transcript.segments:
        clean = " ".join(seg.text.replace("\n", " ").split())
        if clean:
            lines.append(f"[{format_seconds(seg.start)}] {clean}")
    return "\n".join(lines)


def fetch_video_metadata(video_id: str) -> tuple[str, str]:
    """Fetch video title and channel name via YouTube oEmbed without requiring an API key."""
    fallback = (f"YouTube Lecture ({video_id})", "Unknown Channel")
    try:
        response = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
            timeout=5,
        )
        response.raise_for_status()
        payload = response.json()
        title = str(payload.get("title", "")).strip() or fallback[0]
        channel = str(payload.get("author_name", "")).strip() or fallback[1]
        return title, channel
    except Exception:
        return fallback


class YouTubeKnowledgeAgent:
    """Connects YouTube transcript extraction with the Gemini Developer API."""

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL) -> None:
        resolved_key = (api_key or get_gemini_api_key()).strip()
        if not resolved_key:
            raise ValueError(
                "Missing GEMINI_API_KEY. Add it to .env or paste it in the Studio sidebar."
            )
        self.model = model
        self.client = genai.Client(api_key=resolved_key)

    def fetch_and_store_video(
        self,
        url: str,
        languages: Sequence[str] = DEFAULT_LANGUAGES,
    ) -> tuple[ExtractedTranscript, Path]:
        """Extract a YouTube transcript and save it locally as UTF-8 JSON."""
        transcript = extract_transcript(url, languages=languages, fallback_to_any=True)
        saved_path = save_transcript_json(transcript)
        return transcript, saved_path

    def organize_transcript(
        self,
        transcript: ExtractedTranscript,
        title: str = "",
    ) -> str:
        """Transform a raw caption transcript into a beautifully structured study document."""
        transcript_text = build_timestamped_transcript(transcript)
        prompt = (
            f"Video Title: {title or transcript.video_id}\n"
            f"Language: {transcript.language} ({transcript.language_code})\n\n"
            f"RAW TIMESTAMPED TRANSCRIPT:\n{transcript_text}"
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=ORGANIZE_SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )
        return response.text or "Could not organize transcript."

    def ask_question(
        self,
        question: str,
        transcript: ExtractedTranscript,
        chat_history: list[dict[str, str]] | None = None,
    ) -> str:
        """Answer a user question grounded strictly in the video transcript."""
        transcript_text = build_timestamped_transcript(transcript)

        recent_turns = ""
        if chat_history:
            formatted = [
                f"{msg['role'].upper()}: {msg['content']}"
                for msg in chat_history[-6:]
            ]
            recent_turns = "\n\nRecent conversation:\n" + "\n".join(formatted)

        prompt = (
            f"Video ID: {transcript.video_id}\n"
            f"Transcript Language: {transcript.language} ({transcript.language_code})\n\n"
            f"TRANSCRIPT:\n{transcript_text}"
            f"{recent_turns}\n\n"
            f"USER QUESTION:\n{question}"
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=QA_SYSTEM_PROMPT,
                temperature=0.15,
            ),
        )
        return response.text or "No response returned by Gemini."
