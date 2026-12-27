from pydantic import BaseModel, Field


class ManualAnalysisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class SourceAnalysisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    comments_text: str = Field(default="", max_length=50000)


class ManualAnalysisResponse(BaseModel):
    comment_id: str
    parent_comment_id: str | None = None
    published_at: str | None = None
    original_text: str
    detected_language: str
    offensive_prediction: str
    content_source: str | None = None
    timestamp_seconds: float | None = None
    hate_prediction: str = "Uncertain"
    hate_confidence: float | None = None
    hate_notice: str = "Hate classification is unavailable."
    hate_category: str | None
    review_required: bool = False
    confidence: float | None = None
    explanation: dict[str, object]
    model_verified: bool = False
    notice: str


class PostAnalysisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=50_000)
    caption: str | None = Field(default=None, max_length=50_000)
    comments: list[str] = Field(default_factory=list, max_length=10_000)


class MediaAnalysisResponse(BaseModel):
    analysis_id: str
    source_name: str
    extracted_text: list[str]
    comments: list[ManualAnalysisResponse]
    summary: dict[str, object]
