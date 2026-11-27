from transcription.audio_transcriber import extract_with_three_tiers
"""YouTube Studio AI — Extract, Organize, Store, Export to PDF, and Query Videos."""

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
from transcription.youtube_extractor import (
    TranscriptExtractionError,
    extract_transcript,
    save_transcript_json,
)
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
):
    if key not in st.session_state:
        st.session_state[key] = default

st.title("YouTube Studio AI")
st.caption("Extract YouTube transcripts, organize them cleanly with Gemini, save them to SQLite, export to PDF, and ask script-grounded questions.")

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

    if st.button("Extract & Save Video", type="primary", use_container_width=True):
        if not youtube_url.strip():
            st.error("Please paste a YouTube URL first.")
        else:
            langs = ("en", "en-US", "ar") if preferred_lang.startswith("Auto") else (preferred_lang,)
            with st.spinner("Extracting transcript and metadata..."):
                try:
                    result = extract_with_three_tiers(url=youtube_url, db=db, languages=langs, api_key=active_api_key, model=selected_model)
                    transcript = result.transcript
                    st.info(f"Source: {result.source_label}")
                    save_transcript_json(transcript)
                    title, channel = fetch_video_metadata(transcript.video_id)

                    organized = ""
                    if auto_organize and active_api_key and result.tier != 1:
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
                    st.success(f"Saved '{title}' ({len(transcript.segments)} segments).")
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
                    st.rerun()
        with col_del:
            if st.button("Delete", use_container_width=True):
                db.delete_video(chosen_id)
                if st.session_state.transcript and st.session_state.transcript.video_id == chosen_id:
                    st.session_state.transcript = None
                    st.session_state.organized_markdown = ""
                    st.session_state.messages = []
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
    st.caption(
        f"Channel: **{channel}** | Video ID: `{transcript.video_id}` | "
        f"Language: `{transcript.language_code}` | Segments: **{len(transcript.segments)}** | Stored in SQLite"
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
        st.write("Your video, organized transcript, and Q&A history are already stored locally in **`data/studio.db`**.")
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
