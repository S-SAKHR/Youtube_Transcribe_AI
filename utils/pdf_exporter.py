"""Generate formatted PDF study documents from YouTube transcripts and Q&A history."""

from datetime import datetime, timezone
import html
import markdown
from weasyprint import HTML

from transcription.youtube_extractor import ExtractedTranscript


def _format_ts(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours > 0 else f"{minutes:02d}:{secs:02d}"


def build_transcript_pdf(
    transcript: ExtractedTranscript,
    title: str,
    channel: str = "Unknown Channel",
    organized_markdown: str = "",
    messages: list[dict[str, str]] | None = None,
    include_raw_script: bool = True,
) -> bytes:
    """Render video metadata, organized notes, Q&A, and raw script to PDF bytes."""
    is_rtl = transcript.language_code.lower().startswith("ar")
    direction = "rtl" if is_rtl else "ltr"
    align = "right" if is_rtl else "left"
    exported_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    organized_html = ""
    if organized_markdown.strip():
        rendered_md = markdown.markdown(
            organized_markdown,
            extensions=["tables", "fenced_code", "nl2br"],
        )
        organized_html = f"""
        <section class="block" dir="auto">
            <h2>Organized Study Transcript</h2>
            <div class="markdown-body">{rendered_md}</div>
        </section>
        """

    qa_html = ""
    if messages:
        qa_items: list[str] = []
        for idx in range(0, len(messages), 2):
            q_text = html.escape(messages[idx]["content"])
            a_raw = messages[idx + 1]["content"] if idx + 1 < len(messages) else ""
            a_html = markdown.markdown(a_raw, extensions=["tables", "nl2br"])
            qa_items.append(
                f"""
                <div class="qa-card" dir="auto">
                    <div class="qa-question">Q: {q_text}</div>
                    <div class="qa-answer">{a_html}</div>
                </div>
                """
            )
        qa_html = f"""
        <section class="block">
            <h2>AI Q&amp;A Study Notes</h2>
            {''.join(qa_items)}
        </section>
        """

    raw_html = ""
    if include_raw_script:
        rows: list[str] = []
        for seg in transcript.segments:
            clean = " ".join(seg.text.replace("\n", " ").split())
            if not clean:
                continue
            ts = _format_ts(seg.start)
            rows.append(
                f"<p class='seg' dir='auto'><span class='ts'>[{ts}]</span> {html.escape(clean)}</p>"
            )
        raw_html = f"""
        <section class="block">
            <h2>Complete Timestamped Transcript</h2>
            {''.join(rows)}
        </section>
        """

    html_doc = f"""<!DOCTYPE html>
<html lang="{html.escape(transcript.language_code)}" dir="{direction}">
<head>
<meta charset="utf-8" />
<style>
@page {{
    size: A4;
    margin: 16mm 14mm;
    @bottom-right {{
        content: "Page " counter(page) " of " counter(pages);
        font-family: "DejaVu Sans", sans-serif;
        font-size: 8.5pt;
        color: #64748b;
    }}
}}
* {{ box-sizing: border-box; }}
body {{
    margin: 0;
    padding: 0;
    font-family: "DejaVu Sans", sans-serif;
    font-size: 10pt;
    line-height: 1.55;
    color: #1e293b;
    text-align: {align};
}}
header {{
    background: #0f172a;
    color: #f8fafc;
    padding: 16px 20px;
    border-radius: 6px;
    margin-bottom: 18px;
}}
header h1 {{
    margin: 0 0 8px 0;
    font-size: 15pt;
    line-height: 1.3;
}}
.meta {{
    font-size: 8.5pt;
    color: #cbd5e1;
}}
h2 {{
    font-size: 12.5pt;
    color: #0f172a;
    border-bottom: 2px solid #2563eb;
    padding-bottom: 4px;
    margin: 20px 0 10px 0;
    page-break-after: avoid;
}}
h3 {{
    font-size: 11pt;
    color: #1d4ed8;
    margin: 14px 0 6px 0;
    page-break-after: avoid;
}}
.qa-card {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 10px 12px;
    margin-bottom: 10px;
    page-break-inside: avoid;
}}
.qa-question {{
    font-weight: bold;
    color: #0f172a;
    margin-bottom: 6px;
}}
.seg {{
    margin: 4px 0;
}}
.ts {{
    font-weight: bold;
    color: #2563eb;
    font-size: 9pt;
}}
ul, ol {{
    padding-inline-start: 20px;
}}
</style>
</head>
<body>
    <header dir="auto">
        <h1>{html.escape(title)}</h1>
        <div class="meta">
            Channel: {html.escape(channel)} &nbsp;|&nbsp;
            Video ID: {html.escape(transcript.video_id)} &nbsp;|&nbsp;
            Language: {html.escape(transcript.language)} ({html.escape(transcript.language_code)}) &nbsp;|&nbsp;
            Exported: {exported_at}
        </div>
    </header>
    {organized_html}
    {qa_html}
    {raw_html}
</body>
</html>
"""
    return HTML(string=html_doc).write_pdf()
