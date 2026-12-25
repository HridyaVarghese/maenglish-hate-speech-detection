import os
import subprocess
import tempfile
from pathlib import Path

import cv2

from maenglish.backend.services.image_service import extract_text_easyocr


def analyse_video_bytes(
    file_bytes: bytes,
    filename: str,
    frame_interval_seconds: float = 5.0,
    max_frames: int = 30,
) -> dict:
    suffix = Path(filename).suffix.lower() or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
        temp.write(file_bytes)
        temp_path = temp.name

    try:
        capture = cv2.VideoCapture(temp_path)
        if not capture.isOpened():
            return {
                "frames_processed": 0,
                "ocr_text": [],
                "transcript": [],
                "error": "The uploaded video could not be opened.",
            }

        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        interval_frames = max(1, int(fps * frame_interval_seconds))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_seconds = frame_count / fps if fps else 0

        ocr_results = []
        frame_texts = []
        frame_positions = []
        frame_index = 0
        while len(frame_positions) < max_frames:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                break
            encoded = cv2.imencode(".jpg", frame)[1].tobytes()
            extracted, _ = extract_text_easyocr(encoded)
            second = round(frame_index / fps, 2)
            for text in extracted:
                if text not in ocr_results:
                    ocr_results.append(text)
                frame_texts.append({"text": text, "second": second})
            frame_positions.append(
                {"second": second, "frame": frame_index}
            )
            frame_index += interval_frames
        capture.release()

        transcript = []
        transcript_segments = []
        if os.environ.get("MAENGLISH_TRANSCRIPTION", "0") == "1":
            audio_path = None
            try:
                import whisper
                import imageio_ffmpeg

                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio:
                    audio_path = audio.name
                result = subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-i",
                        temp_path,
                        "-vn",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        audio_path,
                    ],
                    capture_output=True,
                    timeout=300,
                    check=False,
                )
                if result.returncode == 0:
                    model = whisper.load_model("base")
                    transcription = model.transcribe(audio_path)
                    transcript_segments = [
                        {
                            "text": segment["text"].strip(),
                            "start": float(segment.get("start", 0.0)),
                        }
                        for segment in transcription.get("segments", [])
                        if segment.get("text", "").strip()
                    ]
                    transcript = [
                        segment["text"] for segment in transcript_segments
                    ]
                    transcription_status = (
                        "Whisper base model transcription completed."
                    )
                else:
                    transcription_status = (
                        "Whisper transcription failed: audio extraction failed."
                    )
            except ImportError:
                transcription_status = (
                    "Whisper transcription unavailable: optional packages are not installed."
                )
            except Exception as error:
                transcription_status = (
                    f"Whisper transcription unavailable: {type(error).__name__}"
                )
            finally:
                if audio_path is not None:
                    Path(audio_path).unlink(missing_ok=True)
        else:
            transcription_status = (
                "Whisper transcription disabled. Set "
                "MAENGLISH_TRANSCRIPTION=1 to enable."
            )

        return {
            "duration_seconds": round(duration_seconds, 2),
            "frames_processed": len(frame_positions),
            "frame_positions": frame_positions,
            "frame_texts": frame_texts,
            "ocr_text": ocr_results,
            "transcript": transcript,
            "transcript_segments": transcript_segments,
            "transcription_status": transcription_status,
            "error": None,
        }
    finally:
        Path(temp_path).unlink(missing_ok=True)
