#Cric-analytics/Backend/main.py

"""CrickIQ API."""
import base64
import logging
import time
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

import analysis_engine
import pose
import video
from images import MAX_BYTES, ImageError, decode_image

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("crickiq")


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    pose.close_landmarker()


app = FastAPI(title="CrickIQ API", version="2.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def error(status: int, code: str, message: str) -> JSONResponse:
    # "detail" is kept because the old API returned errors under that key.
    return JSONResponse(
        status_code=status,
        content={"success": False, "error": code, "message": message, "detail": message},
    )


@app.exception_handler(ImageError)
def _image_error(_: Request, exc: ImageError):
    return error(exc.status, exc.code, exc.message)


@app.exception_handler(pose.PoseNotDetected)
def _no_pose(_: Request, exc: pose.PoseNotDetected):
    return error(422, "NO_POSE", str(exc))


@app.exception_handler(pose.PoseUnavailable)
def _pose_down(_: Request, exc: pose.PoseUnavailable):
    return error(503, "POSE_MODEL_UNAVAILABLE", "Pose analysis is temporarily unavailable.")


@app.exception_handler(RequestValidationError)
def _bad_request(_: Request, exc: RequestValidationError):
    for err in exc.errors():
        if "file" in err.get("loc", ()):
            return error(400, "MISSING_FILE", "Please attach an image in the 'file' field.")
    return error(400, "VALIDATION_ERROR", "Invalid request parameters.")


@app.exception_handler(StarletteHTTPException)
def _http_error(_: Request, exc: StarletteHTTPException):
    return error(exc.status_code, "REQUEST_ERROR", str(exc.detail))


app.include_router(video.router)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "CrickIQ API",
        "model": analysis_engine.MODEL_NAME,
        "mediapipe_model": pose.MODEL_PATH.is_file(),
    }


# Plain "def": FastAPI runs it in a thread pool, so inference does not block the server.
@app.post("/analyze")
def analyze(
    file: UploadFile = File(...),
    player_type: str = Form("batsman"),
    handedness: str = Form("right"),
):
    start = time.time()
    selected = player_type.strip().lower()
    if selected not in ("batsman", "bowler"):
        return error(400, "INVALID_PLAYER_TYPE", "player_type must be 'batsman' or 'bowler'.")
    hand = handedness.strip().lower()
    if hand not in ("right", "left"):
        return error(400, "INVALID_HANDEDNESS", "handedness must be 'right' or 'left'.")

    try:
        img = decode_image(file.file.read(MAX_BYTES + 1), file.filename, file.content_type)
        features = pose.extract_pose(img)
        if selected == "bowler" and not analysis_engine.has_bowling_arm(features):
            return error(
                422,
                "NOT_BOWLING_POSE",
                "No bowling arm action found. Upload a delivery-stride photo, "
                "or switch to Batsman if this is a batting photo.",
            )
        posture = analysis_engine.detect_posture(features)
        analysis = analysis_engine.analyze(features, selected, hand)
        ok, buf = cv2.imencode(
            ".jpg", pose.draw_skeleton(img, features), [cv2.IMWRITE_JPEG_QUALITY, 88]
        )
        if not ok:
            raise RuntimeError("JPEG encoding failed")
    except (ImageError, pose.PoseNotDetected, pose.PoseUnavailable):
        raise
    except Exception:
        log.exception("Analysis failed")
        return error(500, "ANALYSIS_FAILED", "Something went wrong while analysing the image.")

    return {
        "success": True,
        "elapsed_seconds": round(time.time() - start, 2),
        "annotated_image": "data:image/jpeg;base64," + base64.b64encode(buf).decode(),
        "features": {
            "joint_angles": features["joint_angles_deg"],
            "body_metrics": features["body_metrics"],
        },
        "selected_player_type": selected,
        "handedness": hand,
        "unavailable_metrics": features["unavailable"],
        "detected_posture": posture,
        "warning": analysis["mismatch_warning"],
        "analysis": analysis,
    }
