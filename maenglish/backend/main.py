from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from maenglish.backend.routes.manual_routes import router as manual_router
from maenglish.backend.services.manual_model_service import models_loaded


load_dotenv(Path(__file__).resolve().parent / "services" / ".env")

app = FastAPI(
    title="MaEnglish",
    description="Multilingual hate speech analysis API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:5174",
        "http://localhost:5174",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(manual_router)


@app.get("/api/health")
def health() -> dict[str, str]:
    loaded = models_loaded()
    return {
        "status": "ok",
        "model_status": "baseline_loaded" if loaded else "not_loaded",
    }
