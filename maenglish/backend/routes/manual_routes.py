import io
import uuid
from collections import Counter

import httpx
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse

from maenglish.backend.schemas import (
    MediaAnalysisResponse,
    ManualAnalysisRequest,
    ManualAnalysisResponse,
    PostAnalysisRequest,
    SourceAnalysisRequest,
)
from maenglish.backend.services.manual_demo_service import analyse_demo_comment
from maenglish.backend.services.manual_model_service import (
    analyse_baseline_comment,
)
from maenglish.backend.services.image_service import extract_text_easyocr
from maenglish.backend.services.video_service import analyse_video_bytes
from maenglish.backend.services.report_service import generate_analysis_pdf
from maenglish.backend.services.analysis_store import (
    save_analysis,
    get_analysis as get_stored_analysis,
)
from maenglish.backend.services.social_link_service import (
    ExtractedText,
    SocialContentUnavailable,
    extract_social_content,
    identify_social_platform,
    looks_like_url,
)


router = APIRouter(prefix="/api/analyze", tags=["analysis"])


@router.post("/manual", response_model=ManualAnalysisResponse)
def analyze_manual(request: ManualAnalysisRequest) -> ManualAnalysisResponse:
    return analyse_baseline_comment(request.text)


@router.post("/manual/demo", response_model=ManualAnalysisResponse)
def analyze_manual_demo(request: ManualAnalysisRequest) -> ManualAnalysisResponse:
    return analyse_demo_comment(request.text)


@router.post(
    "/source",
    response_model=ManualAnalysisResponse | MediaAnalysisResponse,
)
async def analyze_source(
    request: SourceAnalysisRequest,
) -> ManualAnalysisResponse | MediaAnalysisResponse:
    platform = identify_social_platform(request.text)
    if platform is None and not looks_like_url(request.text):
        return analyse_baseline_comment(request.text)

    try:
        content = await extract_social_content(request.text)
    except SocialContentUnavailable as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=502,
            detail=(
                "Unable to retrieve this public post right now. "
                "Paste its caption or comments into the same box."
            ),
        ) from error

    pasted_comments = [
        ExtractedText(text=line.strip(), source="pasted_comment")
        for line in request.comments_text.splitlines()
        if line.strip()
    ]
    analysis_items = [*content.items, *pasted_comments]
    results = _manual_list(analysis_items)
    retrieval_note = content.note
    if pasted_comments:
        retrieval_note += (
            f" {len(pasted_comments)} manually pasted comment(s) were analyzed."
        )
    analysis_id = f"AN-{uuid.uuid4().hex[:10]}"
    record = {
        "analysis_id": analysis_id,
        "source_name": f"{content.platform} public link",
        "extracted_text": [item.text for item in analysis_items],
        "comments": [result.model_dump() for result in results],
        "summary": {
            **_summary(results),
            "platform": content.platform,
            "retrieval_note": retrieval_note,
            "comments_retrieved": content.comments_retrieved,
            "comments_analyzed": content.comments_analyzed,
            "comments_pasted": len(pasted_comments),
            "comments_status": content.comments_status,
            "image_status": content.image_status,
            "video_status": content.video_status,
            "transcription_status": content.transcription_status,
            "frames_processed": content.frames_processed,
        },
    }
    save_analysis(record)
    return MediaAnalysisResponse(**record)


def _manual_list(
    texts: list[str] | list[ExtractedText],
) -> list[ManualAnalysisResponse]:
    results = []
    for index, item in enumerate(texts, start=1):
        if isinstance(item, ExtractedText):
            text = item.text
            source = item.source
            timestamp_seconds = item.timestamp_seconds
            comment_id = item.comment_id or f"C{index:03d}"
            parent_comment_id = item.parent_comment_id
            published_at = item.published_at
        else:
            text = item
            source = None
            timestamp_seconds = None
            comment_id = f"C{index:03d}"
            parent_comment_id = None
            published_at = None
        cleaned = text.strip()
        if cleaned:
            result = analyse_baseline_comment(cleaned)
            result = result.model_copy(
                update={
                    "comment_id": comment_id,
                    "parent_comment_id": parent_comment_id,
                    "published_at": published_at,
                    "content_source": source,
                    "timestamp_seconds": timestamp_seconds,
                }
            )
            results.append(result)
    return results


def _summary(results: list[ManualAnalysisResponse]) -> dict[str, object]:
    return {
        "total": len(results),
        "offensive": sum(
            result.offensive_prediction == "Offensive" for result in results
        ),
        "non_offensive": sum(
            result.offensive_prediction == "Non-offensive" for result in results
        ),
        "hate": sum(result.hate_prediction == "Hate" for result in results),
        "non_hate": sum(
            result.hate_prediction == "Non-Hate" for result in results
        ),
        "offensive_not_hate": sum(
            result.offensive_prediction == "Offensive"
            and result.hate_prediction == "Non-Hate"
            for result in results
        ),
        "uncertain_hate": sum(
            result.hate_prediction == "Uncertain" for result in results
        ),
        "review_required": sum(result.review_required for result in results),
        "languages": dict(
            Counter(result.detected_language for result in results)
        ),
    }


@router.post("/post", response_model=MediaAnalysisResponse)
def analyze_post(request: PostAnalysisRequest) -> MediaAnalysisResponse:
    source_texts = []
    if request.caption:
        source_texts.append(request.caption)
    if request.text:
        source_texts.append(request.text)
    source_texts.extend(request.comments)

    results = _manual_list(source_texts)
    analysis_id = f"AN-{uuid.uuid4().hex[:10]}"
    record = {
        "analysis_id": analysis_id,
        "source_name": "Manual post submission",
        "extracted_text": source_texts,
        "comments": [result.model_dump() for result in results],
        "summary": _summary(results),
    }
    save_analysis(record)
    return MediaAnalysisResponse(**record)


@router.post("/image", response_model=MediaAnalysisResponse)
async def analyze_image(file: UploadFile = File(...)) -> MediaAnalysisResponse:
    allowed = {"image/jpeg", "image/png", "image/webp"}
    if file.content_type not in allowed:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WebP image.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(file_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image size exceeds 10 MB.")

    extracted, method = extract_text_easyocr(file_bytes)
    results = _manual_list(extracted)
    analysis_id = f"AN-{uuid.uuid4().hex[:10]}"
    record = {
        "analysis_id": analysis_id,
        "source_name": file.filename or "uploaded-image",
        "extracted_text": extracted,
        "comments": [result.model_dump() for result in results],
        "summary": {
            **_summary(results),
            "ocr_method": method,
        },
    }
    save_analysis(record)
    return MediaAnalysisResponse(**record)


@router.post("/video", response_model=MediaAnalysisResponse)
async def analyze_video(file: UploadFile = File(...)) -> MediaAnalysisResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="The video filename is missing.")

    file_bytes = await file.read()
    if len(file_bytes) > 100 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Video size exceeds 100 MB.")

    video = analyse_video_bytes(file_bytes, file.filename)
    if video["error"]:
        raise HTTPException(status_code=422, detail=video["error"])

    extracted = list(dict.fromkeys([*video["ocr_text"], *video["transcript"]]))
    results = _manual_list(extracted)
    analysis_id = f"AN-{uuid.uuid4().hex[:10]}"
    record = {
        "analysis_id": analysis_id,
        "source_name": file.filename,
        "extracted_text": extracted,
        "comments": [result.model_dump() for result in results],
        "summary": {
            **_summary(results),
            "duration_seconds": video["duration_seconds"],
            "frames_processed": video["frames_processed"],
            "transcription_status": video["transcription_status"],
        },
    }
    save_analysis(record)
    return MediaAnalysisResponse(**record)


@router.get("/{analysis_id}")
def get_analysis(analysis_id: str) -> dict[str, object]:
    record = get_stored_analysis(analysis_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return record


@router.get("/{analysis_id}/pdf")
def download_analysis_pdf(analysis_id: str):
    record = get_stored_analysis(analysis_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    pdf_bytes = generate_analysis_pdf(
        title="MaEnglish Analysis Report",
        source_name=str(record["source_name"]),
        records=list(record["comments"]),
        summary=dict(record["summary"]),
    )
    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{analysis_id}.pdf"'
            )
        },
    )
