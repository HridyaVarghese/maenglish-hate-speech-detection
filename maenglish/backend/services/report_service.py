import io
from collections import Counter

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def generate_analysis_pdf(
    title: str,
    source_name: str,
    records: list[dict],
    summary: dict | None = None,
) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    pdf.setTitle(title)
    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(48, height - 60, "MaEnglish Analysis Report")
    pdf.setFont("Helvetica", 10)
    pdf.drawString(48, height - 82, f"Source: {source_name}")
    pdf.drawString(48, height - 96, f"Records: {len(records)}")

    if summary:
        pdf.setFont("Helvetica", 8)
        status_lines = [
            (
                f"Comments: {summary.get('comments_analyzed', 0)} fetched "
                f"({summary.get('comments_status', 'not reported')}), "
                f"{summary.get('comments_pasted', 0)} pasted"
            ),
            f"Image OCR: {summary.get('image_status', 'not reported')}",
            f"Video: {summary.get('video_status', 'not reported')}",
            f"Transcription: {summary.get('transcription_status', 'not reported')}",
        ]
        retrieval_note = summary.get("retrieval_note")
        if isinstance(retrieval_note, str) and retrieval_note:
            status_lines.append(f"Retrieval: {retrieval_note}")
        for index, status_line in enumerate(status_lines):
            pdf.drawString(48, height - 112 - index * 11, status_line[:140])

    predictions = Counter(
        record.get("offensive_prediction", "Unknown")
        for record in records
    )
    hate_predictions = Counter(
        record.get("hate_prediction") or "Uncertain"
        for record in records
    )
    y = height - (
        166
        + (11 if summary.get("retrieval_note") else 0)
        if summary
        else 140
    )
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(48, y, "Summary")
    y -= 22
    pdf.setFont("Helvetica", 11)
    for label, count in predictions.items():
        pdf.drawString(48, y, f"{label}: {count}")
        y -= 18
    for label, count in hate_predictions.items():
        pdf.drawString(48, y, f"Hate {label}: {count}")
        y -= 18

    y -= 10
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(48, y, "Individual results")
    y -= 22
    pdf.setFont("Helvetica", 9)

    for index, record in enumerate(records, start=1):
        if y < 70:
            pdf.showPage()
            y = height - 50
            pdf.setFont("Helvetica", 9)

        original = str(record.get("original_text", "")).replace("\n", " ")
        original = original[:180] + ("..." if len(original) > 180 else "")
        lines = [
            f"{index}. {record.get('comment_id', 'C000')}",
            (
                f"Content source: {record.get('content_source', 'unknown')}"
                + (
                    f" at {float(record['timestamp_seconds']):.2f}s"
                    if record.get("timestamp_seconds") is not None
                    else ""
                )
            ),
            f"Text: {original}",
            (
                "Language: "
                f"{record.get('detected_language', 'Unknown')} | "
                "Offensive: "
                f"{record.get('offensive_prediction', 'Unknown')} | "
                f"Hate: {record.get('hate_prediction') or 'Uncertain'}"
            ),
        ]
        if record.get("review_required"):
            lines.append("Review required")
        if record.get("parent_comment_id"):
            lines.append(f"Parent comment: {record['parent_comment_id']}")
        if record.get("published_at"):
            lines.append(f"Published at: {record['published_at']}")
        confidence = record.get("confidence")
        if confidence is not None:
            lines.append(f"Confidence: {float(confidence):.3f}")
        for line in lines:
            pdf.drawString(48, y, line)
            y -= 13
        y -= 8

    pdf.setFillColorRGB(0.35, 0.35, 0.35)
    pdf.setFont("Helvetica", 8)
    pdf.drawString(
        48,
        36,
        "Automated baseline predictions require human review.",
    )
    pdf.save()
    buffer.seek(0)
    return buffer.read()
