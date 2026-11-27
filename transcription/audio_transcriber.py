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

TRANSCRIBE_PROMPT = """Listen carefully to the spoken audio in this YouTube video and produce an accurate, complete timestamped transcript.
Requirements:
1. Transcribe in the exact spoken language of the video (e.g., Arabic for Arabic speech, English for English speech).
2. Break the speech into logical segments of roughly 10 to 25 seconds each with accurate start_seconds and duration_seconds.
3. Preserve medical, scientific, and technical terminology accurately.
4. Do not summarize or skip sections—transcribe what is actually spoken."""


class GeminiSegmentSchema(BaseModel):
    start_seconds: float = Field(description="Segment start time in seconds from video start.")
    duration_seconds: float = Field(description="Approximate segment duration in seconds.")
    text: str = Field(description="Spoken text in this segment.")


class GeminiTranscriptSchema(BaseModel):
    language: str = Field(description="Human-readable language name, e.g. English or Arabic.")
    language_code: str = Field(description="ISO 639-1 language code, e.g. en or ar.")
    segments: list[GeminiSegmentSchema] = Field(description="Ordered timestamped transcript segments.")


@dataclass
class PipelineResult:
    """Result returned by the 3-tier extraction pipeline."""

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
                "Tier 3 fallback requires GEMINI_API_KEY in .env or the Studio sidebar."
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
            f"Tier 3 Gemini direct-YouTube transcription failed for '{video_id}': {exc}"
        ) from exc

    raw_json = getattr(response, "text", None)
    if not raw_json:
        raise TranscriptExtractionError(
            f"Tier 3 Gemini returned an empty response for video '{video_id}'."
        )

    try:
        parsed = GeminiTranscriptSchema.model_validate_json(raw_json)
    except Exception as exc:
        raise TranscriptExtractionError(
            f"Tier 3 Gemini returned invalid transcript JSON for '{video_id}': {exc}"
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
            f"Tier 3 Gemini found no spoken segments for video '{video_id}'. Confirm the video is public."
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
    """Run Tier 1 (SQLite) -> Tier 2 (YouTube Captions) -> Tier 3 (Gemini Direct YouTube)."""
    video_id = extract_video_id(url)

    # Tier 1: SQLite Cache (0 network calls)
    if db is not None and not force_refresh:
        cached = db.load_video_bundle(video_id)
        if cached is not None:
            return PipelineResult(
                tier=1,
                source_label="Tier 1: SQLite Cache (instant, 0 network calls)",
                transcript=cached["transcript"],
                cached_bundle=cached,
            )

    # Tier 2: YouTube Transcript API (fast, 0 Gemini tokens)
    tier2_error_msg = ""
    try:
        transcript = tier2_extractor(url, languages=languages, fallback_to_any=True)
        return PipelineResult(
            tier=2,
            source_label="Tier 

cat << 'EOF' > app.py
"""YouTube Studio AI — 3-Tier Extraction, AI Organization, SQLite, PDF Export & Q&A."""

import json
import streamlit as st

from config.settings import AVAILABLE_MODELS, DEFAULT_MODEL, get_gemini_api_key
from database.db_manager import DatabaseManager
from intelligence.video_agent import (
    YouTubeKnowledgeAgent,
    build_timestamped_transcript,
    fetch_video_metadata,
    format_seconds,
)
from transcription.audio_transcriber import extract_with_three_tiers
from transcription.youtube_extractor import TranscriptExtractionError, save_transcript_json
from utils.pdf_exporter import build_transcript_pdf
from utils.youtube_parser import InvalidYouTubeURLError

st.set_page_config(
    page_title="YouTube Studio AI",
    page_icon="🎬",
    layout="wide",
)

db = DatabaseManager()

for key, default in (
    ("transcript", None),
    ("video_title", ""),
    ("video_channel", ""),
    ("organized_markdown", ""),
    ("messages", []),
    ("extraction_source", ""),
):
    if key not in st.session_state:
        st.session_state[key] = default

st.title("YouTube Studio AI")
st.caption(
    "3-Tier YouTube Extraction (SQLite Cache → Captions → Gemini Direct Fallback) "
    "with AI Organization, PDF Export, and Script-Grounded Q&A."
)

with st.sidebar:
    st.header("1. Extract New Video")

    youtube_url = st.text_input(
        "YouTube Video URL",
        placeholder="https://www.youtube.com/watch?v=...",
    )

    preferred_lang = st.selectbox(
        "Preferred Caption Language",
        options=["Auto (en, ar)", "en", "ar"],
    )

    default_idx = AVAILABLE_MODELS.index(DEFAULT_MODEL) if DEFAULT_MODEL in AVAILABLE_MODELS else 0
    selected_model = st.selectbox("Gemini Model", options=list(AVAILABLE_MODELS), index=default_idx)

    env_key = get_gemini_api_key()
    api_key_input = st.text_input(
        "Gemini API Key (optional if set in .env)",
        value="",
        type="password",
        placeholder="Loaded from .env" if env_key else "Paste GEMINI_API_KEY",
    )
    active_api_key = api_key_input.strip() or env_key

    auto_organize = st.checkbox("Auto-organize transcript with AI", value=True)
    force_refresh = st.checkbox("Force re-extract (bypass SQLite cache)", value=False)

    if st.button("Extract & Save Video", type="primary", use_container_width=True):
        if not youtube_url.strip():
            st.error("Please paste a YouTube URL first.")
        else:
            langs = ("en", "en-US", "ar") if preferred_lang.startswith("Auto") else (preferred_lang,)
            with st.spinner("Running 3-tier extraction pipeline..."):
                try:
                    result = extract_with_three_tiers(
                        url=youtube_url,
                        db=db,
                        languages=langs,
                        api_key=active_api_key,
                        model=selected_model,
                        force_refresh=force_refresh,
                    )

                    if result.tier == 1 and result.cached_bundle is not None:
                        bundle = result.cached_bundle
                        st.session_state.transcript = bundle["transcript"]
                        st.session_state.video_title = bundle["title"]
                        st.session_state.video_channel = bundle["channel"]
                        st.session_state.organized_markdown = bundle["organized_markdown"]
                        st.session_state.messages = bundle["messages"]
                        st.session_state.extraction_source = result.source_label
                        st.success(f"Loaded '{bundle['title']}' from {result.source_label}.")
                    else:
                        transcript = result.transcript
                        save_transcript_json(transcript)
                        title, channel = fetch_video_metadata(transcript.video_id)

                        organized = ""
                        if auto_organize and active_api_key:
                            with st.spinner("Organizing transcript with Gemini..."):
                                agent = YouTubeKnowledgeAgent(api_key=active_api_key, model=selected_model)
                                organized = agent.organize_transcript(transcript, title=title)

                        db.save_video_transcript(
                            transcript=transcript,
                            title=title,
                            channel=channel,
                            organized_markdown=organized,
                        )

                        bundle = db.load_video_bundle(transcript.video_id)
                        st.session_state.transcript = bundle["transcript"]
                        st.session_state.video_title = bundle["title"]
                        st.session_state.video_channel = bundle["channel"]
                        st.session_state.organized_markdown = bundle["organized_markdown"]
                        st.session_state.messages = bundle["messages"]
                        st.session_state.extraction_source = result.source_label

                        if result.tier == 3:
                            st.info(
                                "YouTube captions were blocked or unavailable — automatically recovered "
                                "via Tier 3 (Gemini Direct YouTube)."
                            )
                        st.success(
                            f"Saved '{title}' ({len(transcript.segments)} segments) via {result.source_label}."
                        )
                except (InvalidYouTubeURLError, TranscriptExtractionError) as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Unexpected error: {exc}")

    st.divider()
    st.header("2. Saved Library (SQLite)")
    saved_videos = db.list_videos()

    if not saved_videos:
        st.caption("No videos stored yet.")
    else:
        video_options = {
            f"{v['title'][:42]} ({v['language_code']})": v["video_id"]
            for v in saved_videos
        }
        chosen_label = st.selectbox("Select a saved lecture", options=list(video_options.keys()))
        chosen_id = video_options[chosen_label]

        col_load, col_del = st.columns(2)
        with col_load:
            if st.button("Load", use_container_width=True):
                bundle = db.load_video_bundle(chosen_id)
                if bundle:
                    st.session_state.transcript = bundle["transcript"]
                    st.session_state.video_title = bundle["title"]
                    st.session_state.video_channel = bundle["channel"]
                    st.session_state.organized_markdown = bundle["organized_markdown"]
                    st.session_state.messages = bundle["messages"]
                    st.session_state.extraction_source = "Tier 1: SQLite Cache (Saved Library)"
                    st.rerun()
        with col_del:
            if st.button("Delete", use_container_width=True):
                db.delete_video(chosen_id)
                if st.session_state.transcript and st.session_state.transcript.video_id == chosen_id:
                    st.session_state.transcript = None
                    st.session_state.organized_markdown = ""
                    st.session_state.messages = []
                    st.session_state.extraction_source = ""
                st.rerun()

if st.session_state.transcript is None:
    st.info(
        "Open the sidebar, paste any YouTube lecture URL, and click **Extract & Save Video** "
        "(or load a previously saved lecture from your **Saved Library**)."
    )
else:
    transcript = st.session_state.transcript
    title = st.session_state.video_title
    channel = st.session_state.video_channel
    full_text = build_timestamped_transcript(transcript)

    st.subheader(title)
    source_badge = f" | Source: **{st.session_state.extraction_source}**" if st.session_state.extraction_source else ""
    st.caption(
        f"Channel: **{channel}** | Video ID: `{transcript.video_id}` | "
        f"Language: `{transcript.language_code}` | Segments: **{len(transcript.segments)}**{source_badge}"
    )

    tab_organized, tab_chat, tab_script, tab_export = st.tabs(
        ["Organized Transcript", "AI Q&A Agent", "Timestamped Script", "Store & Export PDF"]
    )

    with tab_organized:
        col_org, col_pdf = st.columns([1, 1])
        with col_org:
            btn_label = "Re-organize Transcript with AI" if st.session_state.organized_markdown else "Organize Transcript with AI"
            if st.button(btn_label, type="primary", use_container_width=True):
                if not active_api_key:
                    st.error("Add your GEMINI_API_KEY in .env or the sidebar first.")
                else:
                    with st.spinner("Structuring lecture transcript with Gemini..."):
                        try:
                            agent = YouTubeKnowledgeAgent(api_key=active_api_key, model=selected_model)
                            organized = agent.organize_transcript(transcript, title=title)
                            st.session_state.organized_markdown = organized
                            db.save_organized_transcript(transcript.video_id, organized)
                            st.success("Organized transcript saved to SQLite.")
                        except Exception as exc:
                            st.error(f"Gemini error: {exc}")

        with col_pdf:
            pdf_bytes = build_transcript_pdf(
                transcript=transcript,
                title=title,
                channel=channel,
                organized_markdown=st.session_state.organized_markdown,
                messages=st.session_state.messages,
                include_raw_script=True,
            )
            st.download_button(
                "Download Full Study PDF",
                data=pdf_bytes,
                file_name=f"{transcript.video_id}_study_notes.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        st.divider()
        if st.session_state.organized_markdown:
            st.markdown(st.session_state.organized_markdown)
        else:
            st.info("Click **Organize Transcript with AI** above to turn the raw captions into a clean, chaptered study document.")

    with tab_chat:
        st.caption("Ask any question about the lecture (e.g., *'What is myocardium according to this video?'*). Answers are grounded in the script and saved automatically.")
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_question = st.chat_input("Ask a question about this video (English or Arabic)...")
        if user_question:
            if not active_api_key:
                st.error("Missing GEMINI_API_KEY. Set it in .env or paste it in the sidebar.")
            else:
                st.session_state.messages.append({"role": "user", "content": user_question})
                with st.chat_message("user"):
                    st.markdown(user_question)

                with st.chat_message("assistant"):
                    with st.spinner("Searching transcript and generating answer..."):
                        try:
                            agent = YouTubeKnowledgeAgent(api_key=active_api_key, model=selected_model)
                            answer = agent.ask_question(
                                question=user_question,
                                transcript=transcript,
                                chat_history=st.session_state.messages[:-1],
                            )
                            st.markdown(answer)
                            st.session_state.messages.append({"role": "assistant", "content": answer})
                            db.save_qa(transcript.video_id, user_question, answer)
                        except Exception as exc:
                            st.error(f"Gemini request failed: {exc}")

    with tab_script:
        search_term = st.text_input("Search inside transcript", placeholder="e.g., myocardial, preload, قلب...")
        for seg in transcript.segments:
            clean = " ".join(seg.text.replace("\n", " ").split())
            if not clean:
                continue
            if search_term and search_term.lower() not in clean.lower():
                continue
            ts_label = format_seconds(seg.start)
            jump_url = f"https://www.youtube.com/watch?v={transcript.video_id}&t={int(seg.start)}s"
            st.markdown(f"[`{ts_label}`]({jump_url}) {clean}")

    with tab_export:
        st.write("Your video, organized transcript, and Q&A history are stored locally in **`data/studio.db`**.")
        include_raw = st.checkbox("Include full raw timestamped transcript inside the PDF", value=True)
        custom_pdf = build_transcript_pdf(
            transcript=transcript,
            title=title,
            channel=channel,
            organized_markdown=st.session_state.organized_markdown,
            messages=st.session_state.messages,
            include_raw_script=include_raw,
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.download_button(
                "Download PDF",
                data=custom_pdf,
                file_name=f"{transcript.video_id}_transcript.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
        with c2:
            st.download_button(
                "Download TXT",
                data=full_text,
                file_name=f"{transcript.video_id}_transcript.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with c3:
            st.download_button(
                "Download JSON",
                data=json.dumps(transcript.to_dict(), ensure_ascii=False, indent=2),
                file_name=f"{transcript.video_id}_transcript.json",
                mime="application/json",
                use_container_width=True,
            )
