"""Gemini-powered AI agent for extracting, summarizing, and querying YouTube transcripts."""

from pathlib import Path
from typing import Sequence

from google import genai
from google.genai import types

from config.settings import DEFAULT_MODEL, get_gemini_api_key
from transcription.youtube_extractor import (
    DEFAULT_LANGUAGES,
    ExtractedTranscript,
    extract_transcript,
    save_transcript_json,
)

SYSTEM_PROMPT = """You are YouTube Transcribe AI, a precise research and study assistant.
Answer the user's question using ONLY the provided timestamped YouTube transcript.
Rules:
1. Respond in the same language as the user's question (English or Arabic) unless asked otherwise.
2. Always cite exact timestamps from the transcript in [MM:SS] or [HH:MM:SS] format to support your answer.
3. If the transcript does not contain the answer, clearly state that the video does not cover that topic—never invent facts.
4. Structure medical, scientific, or technical explanations clearly with concise bullet points."""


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
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )
        return response.text or "No response returned by Gemini."

    def summarize_video(self, transcript: ExtractedTranscript) -> str:
        """Produce structured study notes and timestamped chapters for the lecture."""
        prompt = (
            "Create structured study notes from this lecture transcript:\n"
            "1. Core Objective (2 sentences)\n"
            "2. Key Concepts & Definitions (bullet points with [MM:SS] timestamps)\n"
            "3. Timestamped Chapter Outline\n"
            "Write in the same language as the transcript."
        )
        return self.ask_question(prompt, transcript)
