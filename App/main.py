from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import uuid
from typing import Dict

# ==============================
# IMPORT YOUR MODULES
# ==============================
from Source.frame_extractor import extract_frames
from Source.face_detector import detect_faces
from Source.Person_detector import detect_persons
from Source.Object_detector import detect_objects
from Source.behaviour_logic import analyze_behavior

# ==============================
# FASTAPI APP
# ==============================
app = FastAPI(title="Smart Exam Proctoring API (Production)")

# ==============================
# CORS
# ==============================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==============================
# PATHS
# ==============================
BASE_DIR = os.path.abspath(os.getcwd())

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
FRAMES_DIR = os.path.join(BASE_DIR, "Data_Set", "Extracted_frames")
REPORTS_DIR = os.path.join(BASE_DIR, "Outputs", "reports")
ANNOTATIONS_DIR = os.path.join(BASE_DIR, "Data_Set", "Annotations")
FLAGGED_DIR = os.path.join(REPORTS_DIR, "evidence")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(FRAMES_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ==============================
# IN-MEMORY JOB STORE
# (Later we can move to Redis)
# ==============================
jobs: Dict[str, dict] = {}


# =========================================================
# BACKGROUND PIPELINE
# =========================================================
def process_video_pipeline(job_id: str, video_path: str):
    try:
        jobs[job_id]["status"] = "processing"
        jobs[job_id]["progress"] = 5

        # 1️⃣ Frame extraction
        frames_output = extract_frames(
            video_path,
            FRAMES_DIR,
            desired_fps=0.5
        )
        jobs[job_id]["progress"] = 30

        # 2️⃣ Face detection
        detect_faces(frames_output)
        jobs[job_id]["progress"] = 50

        # 3️⃣ Person detection
        detect_persons(frames_output)
        jobs[job_id]["progress"] = 70

        # 4️⃣ Object detection
        detect_objects(frames_output)
        jobs[job_id]["progress"] = 90

        # 5️⃣ Behavior analysis
        summary = analyze_behavior(
            None,
            None,
            None,
            annotations_dir=ANNOTATIONS_DIR,
            frames_folder=frames_output,
            flagged_folder=FLAGGED_DIR
        )

        jobs[job_id]["status"] = "completed"
        jobs[job_id]["progress"] = 100
        jobs[job_id]["result"] = summary

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        print("❌ Background job failed:", e)


# =========================================================
# ROOT
# =========================================================
@app.get("/")
def root():
    return {"message": "Smart Exam Proctoring API running 🚀"}


# =========================================================
# UPLOAD ENDPOINT (NON-BLOCKING)
# =========================================================
@app.post("/analyze-video/")
async def analyze_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    try:
        job_id = str(uuid.uuid4())
        video_path = os.path.join(UPLOAD_DIR, f"{job_id}.mp4")

        # save file
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # create job entry
        jobs[job_id] = {
            "status": "queued",
            "progress": 0,
            "result": None
        }

        # run in background
        background_tasks.add_task(
            process_video_pipeline,
            job_id,
            video_path
        )

        return {
            "status": "accepted",
            "job_id": job_id,
            "message": "Video uploaded. Processing started."
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================
# JOB STATUS ENDPOINT
# =========================================================
@app.get("/job/{job_id}")
def get_job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    return jobs[job_id]


# =========================================================
# HEALTH
# =========================================================
@app.get("/health")
def health():
    return {"status": "ok"}