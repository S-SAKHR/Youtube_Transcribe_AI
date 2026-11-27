"""Streamlit Studio for YouTube Transcribe AI."""

import json
import streamlit as st

from config.settings import AVAILABLE_MODELS, DEFAULT_MODEL, get_gemini_api_key
from intelligence.video_agent import (
    YouTubeKnowledgeAgent,
    build_timestamped_transcript,
    format_seconds,
)
from transcription.youtube_extractor import (
    TranscriptExtractionError,
    extract_transcript,
    save_transcript_json,
)
from utils.youtube_parser import InvalidYouTubeURLError

st.set_page_config(
    page_title="YouTube Transcribe AI Studio",
    page_icon="🎬",
    layout="wide",
)

if "transcript" not in st.session_state:
    st.session_state.transcript = None
if "saved_path" not in st.session_state:
    st.session_state.saved_path = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "summary" not in st.session_state:
    st.session_state.summary = ""

st.title("YouTube Transcribe AI Studio")
st.caption("Paste any YouTube lecture URL, inspect its timestamped transcript, and ask Gemini questions grounded in the video.")

with st.sidebar:
    st.header("1. Video & AI Setup")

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
        value="" if env_key else "",
        type="password",
        placeholder="Loaded from .env" if env_key else "Paste GEMINI_API_KEY",
    )
    active_api_key = api_key_input.strip() or env_key

    load_clicked = st.button("Extract Transcript", type="primary", use_container_width=True)

    if load_clicked:
        if not youtube_url.strip():
            st.error("Please paste a YouTube URL first.")
        else:
            langs = ("en", "en-US", "ar") if preferred_lang.startswith("Auto") else (preferred_lang,)
            with st.spinner("Extracting transcript from YouTube..."):
                try:
                    transcript = extract_transcript(youtube_url, languages=langs, fallback_to_any=True)
                    saved_path = save_transcript_json(transcript)
                    st.session_state.transcript = transcript
                    st.session_state.saved_path = str(saved_path)
                    st.session_state.messages = []
                    st.session_state.summary = ""
                    st.success(f"Loaded {len(transcript.segments)} segments ({transcript.language_code}).")
                except (InvalidYouTubeURLError, TranscriptExtractionError) as exc:
                    st.error(str(exc))

    if st.session_state.transcript is not None:
        st.divider()
        st.subheader("Active Video")
        t = st.session_state.transcript
        st.write(f"**Video ID:** `{t.video_id}`")
        st.write(f"**Language:** {t.language} (`{t.language_code}`)")
        st.write(f"**Segments:** {len(t.segments)}")

        if st.button("Generate Lecture Summary", use_container_width=True):
            if not active_api_key:
                st.error("Add your GEMINI_API_KEY in .env or the sidebar first.")
            else:
                with st.spinner("Generating study summary with Gemini..."):
                    try:
                        agent = YouTubeKnowledgeAgent(api_key=active_api_key, model=selected_model)
                        st.session_state.summary = agent.summarize_video(t)
                    except Exception as exc:
                        st.error(f"Gemini error: {exc}")

if st.session_state.transcript is None:
    st.info("Open the sidebar (top-left arrow on mobile), paste a YouTube URL, and click **Extract Transcript**.")
else:
    transcript = st.session_state.transcript
    full_text = build_timestamped_transcript(transcript)

    tab_chat, tab_transcript, tab_summary = st.tabs(
        ["AI Q&A Agent", "Full Transcript", "Lecture Summary"]
    )

    with tab_chat:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_question = st.chat_input("Ask any question about this video (English or Arabic)...")
        if user_question:
            if not active_api_key:
                st.error("Missing GEMINI_API_KEY. Set it in .env or paste it in the sidebar.")
            else:
                st.session_state.messages.append({"role": "user", "content": user_question})
                with st.chat_message("user"):
                    st.markdown(user_question)

                with st.chat_message("assistant"):
                    with st.spinner("Thinking with Gemini..."):
                        try:
                            agent = YouTubeKnowledgeAgent(api_key=active_api_key, model=selected_model)
                            answer = agent.ask_question(
                                question=user_question,
                                transcript=transcript,
                                chat_history=st.session_state.messages[:-1],
                            )
                            st.markdown(answer)
                            st.session_state.messages.append({"role": "assistant", "content": answer})
                        except Exception as exc:
                            st.error(f"Gemini request failed: {exc}")

    with tab_transcript:
        search_term = st.text_input("Filter transcript by keyword", placeholder="Type a word to search...")
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "Download TXT",
                data=full_text,
                file_name=f"{transcript.video_id}_transcript.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with col2:
            st.download_button(
                "Download JSON",
                data=json.dumps(transcript.to_dict(), ensure_ascii=False, indent=2),
                file_name=f"{transcript.video_id}_transcript.json",
                mime="application/json",
                use_container_width=True,
            )

        st.divider()
        for seg in transcript.segments:
            clean = " ".join(seg.text.replace("\n", " ").split())
            if not clean:
                continue
            if search_term and search_term.lower() not in clean.lower():
                continue
            ts_label = format_seconds(seg.start)
            jump_url = f"https://www.youtube.com/watch?v={transcript.video_id}&t={int(seg.start)}s"
            st.markdown(f"[`{ts_label}`]({jump_url}) {clean}")

    with tab_summary:
        if st.session_state.summary:
            st.markdown(st.session_state.summary)
        else:
            st.info("Click **Generate Lecture Summary** in the sidebar to create structured notes with timestamps.")
