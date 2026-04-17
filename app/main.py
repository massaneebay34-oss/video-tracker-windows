import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from .jobs_store import create_job, update_job, get_job
from .video_processor import process_video, generate_spaghetti_map
from .calibration_updater import compute_homography_with_distances

# Determine base directory and data directories
if getattr(sys, 'frozen', False):
    BUNDLE_DIR = Path(sys._MEIPASS)
    exe_path = Path(sys.executable)
    if ".app/Contents/MacOS" in str(exe_path):
        BASE_DATA_DIR = exe_path.parent.parent.parent.parent / "video-tracker-data"
    else:
        BASE_DATA_DIR = exe_path.parent / "video-tracker-data"
        
    STATIC_DIR = BUNDLE_DIR / "app" / "static"
    if (BUNDLE_DIR / "_internal" / "app" / "static").exists():
        STATIC_DIR = BUNDLE_DIR / "_internal" / "app" / "static"
else:
    BASE_DIR = Path(__file__).resolve().parent.parent  # /Users/francktourrel/Desktop/Hermes/video-tracker-windows_V2/
    BASE_DATA_DIR = BASE_DIR  # Utiliser le même répertoire que BASE_DIR
    STATIC_DIR = BASE_DIR / "app" / "static"

VIDEOS_DIR = BASE_DATA_DIR / "videos" / "uploads"
RESULTS_DIR = BASE_DATA_DIR / "app" / "static" / "results"

# Ajout de logs de débogage pour les chemins
print(f"DEBUG: BASE_DIR = {BASE_DIR}")
print(f"DEBUG: VIDEOS_DIR = {VIDEOS_DIR}")
print(f"DEBUG: Liste des vidéos dans VIDEOS_DIR: {[f.name for f in VIDEOS_DIR.glob('*')]}")
print(f"DEBUG: RESULTS_DIR = {RESULTS_DIR}")

VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

class AnalyzeLocalRequest(BaseModel):
    file_path: str
    time_step_s: float = 0.1
    min_group_dist_m: float = 1.0
    max_people: int = 10
    model_name: str = "yolo11m.pt"

class SaveTextRequest(BaseModel):
    content: str
    target_path: str

class ExportCSVRequest(BaseModel):
    source_filename: str
    target_path: str

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- ROUTES API (Définies AVANT les mounts statiques) ---

@app.get("/")
def root():
    return RedirectResponse(url="/static/index.html")

@app.post("/api/save-text")
def save_text(req: SaveTextRequest):
    try:
        print(f"DEBUG: Tentative de sauvegarde vers {req.target_path}")
        path = Path(req.target_path)
        path.write_text(req.content, encoding="utf-8")
        return {"status": "success", "message": f"Fichier enregistré sous {req.target_path}"}
    except Exception as e:
        print(f"DEBUG ERROR: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erreur d'enregistrement: {str(e)}")

@app.post("/api/export-csv")
def export_csv(req: ExportCSVRequest):
    source_path = RESULTS_DIR / req.source_filename
    if not source_path.exists():
        raise HTTPException(status_code=404, detail="Fichier source non trouvé")
    try:
        print(f"DEBUG: Exportation de {req.source_filename} vers {req.target_path}")
        shutil.copy(str(source_path), req.target_path)
        return {"status": "success", "message": f"Fichier exporté vers {req.target_path}"}
    except Exception as e:
        print(f"DEBUG ERROR: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erreur d'exportation: {str(e)}")

@app.post("/upload")
async def upload_video(
    file: UploadFile = File(...),
    time_step_s: float = Form(0.1),
    min_group_dist_m: float = Form(1.0),
    max_people: int = Form(10),
    model_name: str = Form("yolo11m.pt")
) -> Dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in [".mp4", ".avi", ".mov", ".mkv"]:
        raise HTTPException(status_code=400, detail="Format vidéo non supporté")
    video_path = VIDEOS_DIR / file.filename
    with video_path.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk: break
            f.write(chunk)
    await file.close()
    job_id = create_job(str(video_path))
    async def run_job():
        try:
            def progress_callback(p: float): update_job(job_id, progress=p)
            result = await run_in_threadpool(
                process_video, str(video_path), str(RESULTS_DIR),
                time_step_s=time_step_s, min_group_dist_m=min_group_dist_m,
                max_people=max_people, model_name=model_name, on_progress=progress_callback
            )
            update_job(job_id, status="DONE", result=result, progress=1.0)
        except Exception as e: update_job(job_id, status="FAILED", error=str(e))
    import asyncio
    asyncio.create_task(run_job())
    return {"job_id": job_id}

@app.post("/analyze-local")
async def analyze_local(req: AnalyzeLocalRequest) -> Dict:
    video_path = Path(req.file_path)
    if not video_path.exists():
        raise HTTPException(status_code=400, detail=f"Fichier non trouvé: {video_path}")
    job_id = create_job(str(video_path))
    async def run_job():
        try:
            def progress_callback(p: float): update_job(job_id, progress=p)
            result = await run_in_threadpool(
                process_video, str(video_path), str(RESULTS_DIR),
                time_step_s=req.time_step_s, min_group_dist_m=req.min_group_dist_m,
                max_people=req.max_people, model_name=req.model_name, on_progress=progress_callback
            )
            update_job(job_id, status="DONE", result=result, progress=1.0)
        except Exception as e: update_job(job_id, status="FAILED", error=str(e))
    import asyncio
    asyncio.create_task(run_job())
    return {"job_id": job_id}

@app.get("/jobs/{job_id}")
def job_status(job_id: str) -> Dict:
    job = get_job(job_id)
    if job is None: raise HTTPException(status_code=404, detail="Job not found")
    return {"status": job["status"], "error": job["error"], "progress": job.get("progress", 0.0), "has_result": job["result"] is not None}

@app.get("/jobs/{job_id}/results")
def job_results(job_id: str) -> Dict:
    job = get_job(job_id)
    if job is None: raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "DONE" or job["result"] is None: raise HTTPException(status_code=400, detail="Job not finished")
    return job["result"]

class SpaghettiRequest(BaseModel):
    trajectories_json: str
    min_group_dist_m: float = 1.0
    selected_track_ids: List[str] = None
    show_background: bool = True

@app.post("/api/generate-spaghetti")
async def api_generate_spaghetti(req: SpaghettiRequest):
    json_path = RESULTS_DIR / req.trajectories_json
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="Fichier trajectoires non trouvé")
    
    bg_suffix = "bg" if req.show_background else "nobg"
    output_filename = f"spaghetti_{int(req.min_group_dist_m*10)}_{bg_suffix}.png"
    output_path = RESULTS_DIR / output_filename
    
    try:
        filename = await run_in_threadpool(
            generate_spaghetti_map,
            json_path,
            output_path,
            min_group_dist_m=req.min_group_dist_m,
            selected_track_ids=req.selected_track_ids,
            show_background=req.show_background
        )
        return {"map_image": filename}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/results/map/{filename}")
def get_map(filename: str):
    path = RESULTS_DIR / filename
    if not path.exists(): raise HTTPException(status_code=404, detail="Map not found")
    return FileResponse(path)

@app.get("/results/csv/{filename}")
def get_csv(filename: str):
    path = RESULTS_DIR / filename
    if not path.exists(): raise HTTPException(status_code=404, detail="CSV not found")
    return FileResponse(path, media_type="text/csv", filename=filename)

@app.get("/videos")
def list_videos():
    print(f"DEBUG: Checking VIDEOS_DIR: {VIDEOS_DIR}")
    all_files = list(VIDEOS_DIR.iterdir())
    print(f"DEBUG: All items in VIDEOS_DIR: {[f.name for f in all_files]}")
    
    videos = [
        f.name for f in all_files
        if f.is_file() and f.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]
    ]
    print(f"DEBUG: Detected video files: {videos}")
    return {"videos": sorted(videos)}

# --- Endpoints de Calibration ---

@app.get("/calibration/frame")
def get_calibration_frame(video_name: str = None, full_file_path: str = None):
    """
    Retourne une frame de calibration (première frame d'une vidéo ou image par défaut).
    Peut prendre soit un `video_name` (dans VIDEOS_DIR) soit un `full_file_path` absolu.
    """
    print(f"DEBUG: Requête reçue avec video_name={video_name}, full_file_path={full_file_path}")

    video_path = None
    if full_file_path:
        video_path = Path(full_file_path)
        print(f"DEBUG: Utilisation du chemin absolu: {video_path}")
        if not video_path.exists():
            print(f"ERREUR: Fichier vidéo introuvable au chemin absolu: {full_file_path}")
            raise HTTPException(status_code=404, detail=f"Fichier vidéo non trouvé: {full_file_path}")
    elif video_name:
        video_path = VIDEOS_DIR / video_name
        print(f"DEBUG: Recherche de la vidéo dans VIDEOS_DIR: {video_path}")
        if not video_path.exists():
            print(f"ERREUR: Vidéo introuvable dans VIDEOS_DIR: {video_name}")
            raise HTTPException(status_code=404, detail=f"Vidéo non trouvée dans le dossier d'uploads: {video_name}")
    # ... (le reste de la fonction reste inchangé pour la gestion de l'image par défaut) ...
    # Cas 3 : Aucun paramètre n'est fourni → chercher une vidéo par défaut
    else:
        example_videos = (
            list(VIDEOS_DIR.glob("*.mp4")) +
            list(VIDEOS_DIR.glob("*.avi")) +
            list(VIDEOS_DIR.glob("*.mov")) +
            list(VIDEOS_DIR.glob("*.mkv"))
        )
        video_path = example_videos[0] if example_videos else None

    # Si aucune vidéo n'est trouvée, créer une image par défaut
    if not video_path or not video_path.exists():
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img.fill(128)  # Gris
        cv2.putText(
            img,
            "Upload une video dans /videos/uploads/",
            (50, 360),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )
        calib_img = RESULTS_DIR / "calibration_frame.jpg"
        cv2.imwrite(str(calib_img), img)
        print(f"DEBUG: Image par défaut générée à {calib_img}")
        return {
            "image_url": "/static/results/calibration_frame.jpg",
            "message": "Aucune video trouvée. Upload une video d'abord."
        }

    # Lire la première frame de la vidéo
    print(f"DEBUG: Lecture de la vidéo: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print(f"ERREUR: Impossible de lire la vidéo: {video_path}")
        raise HTTPException(status_code=500, detail=f"Impossible de lire la vidéo: {video_path.name}")

    # Récupérer les dimensions originales
    height, width = frame.shape[:2]

    # Redimensionnement systématique en 1280x720 pour cohérence avec le processeur vidéo
    frame_resized = cv2.resize(frame, (1280, 720))
    
    # Sauvegarder l'image
    calib_img = RESULTS_DIR / "calibration_frame.jpg"
    cv2.imwrite(str(calib_img), frame_resized)
    print(f"DEBUG: Image de calibration sauvegardée à {calib_img}")

    response_data = {
        "image_url": "/static/results/calibration_frame.jpg",
        "video_name": video_path.name,
        "original_width": width,
        "original_height": height,
        "scaled_width": 1280,
        "scaled_height": 720
    }
    print(f"DEBUG: Returning image data: {response_data}")
    return response_data
@app.get("/calibration/ui")
def calibration_ui():
    """Endpoint pour afficher l'interface de calibration."""
    return FileResponse(Path(__file__).parent / "static" / "calibration.html")

@app.get("/calibration")
def get_calibration():
    """Retourne la calibration actuelle."""
    calib_path = Path(__file__).parent / "calibration.json"
    if not calib_path.exists():
        return {"status": "error", "message": "Aucune calibration trouvée"}
    return json.loads(calib_path.read_text(encoding="utf-8"))

@app.post("/calibration")
def set_calibration(calib_data: Dict):
    """
    Endpoint pour enregistrer la calibration.
    """
    print("Données reçues pour calibration:", json.dumps(calib_data, indent=2))  # Debug
    
    # Vérifier la présence des champs requis
    if "image_points" not in calib_data:
        raise HTTPException(status_code=400, detail="image_points est requis")
    
    # Vérifier que image_points contient 4 points valides
    if len(calib_data["image_points"]) != 4:
        raise HTTPException(status_code=400, detail="Exactement 4 points sont requis")
    
    # Cas 1 : Format classique (world_points fourni)
    if "world_points" in calib_data:
        if len(calib_data["image_points"]) < 4 or len(calib_data["world_points"]) < 4:
            raise HTTPException(status_code=400, detail="Il faut au moins 4 points")
        
        # Sauvegarder directement
        calib_path = Path(__file__).parent / "calibration.json"
        calib_path.write_text(json.dumps(calib_data, indent=2), encoding="utf-8")
        return {"status": "calibration saved"}
    
    # Cas 2 : Nouveau format (real_distances fourni)
    elif "real_distances" in calib_data:
        try:
            # Les points sont déjà envoyés comme un dictionnaire par le frontend
            image_points = calib_data["image_points"]
            
            # S'assurer que les clés sont bien A, B, C, D si c'est une liste
            if isinstance(image_points, list):
                image_points = {
                    'A': image_points[0],
                    'B': image_points[1],
                    'C': image_points[2],
                    'D': image_points[3]
                }
            
            # Calculer l'homographie et les world_points
            result = compute_homography_with_distances(image_points, calib_data["real_distances"])
            
            if not result["valid"]:
                raise Exception(result["error"])
            
            # Préparer les données à sauvegarder
            calibration_data = {
                "image_points": [
                    image_points["A"],
                    image_points["B"],
                    image_points["C"],
                    image_points["D"]
                ],
                "world_points": [
                    result["world_points"]["A"],
                    result["world_points"]["B"],
                    result["world_points"]["C"],
                    result["world_points"]["D"]
                ],
                "real_distances": calib_data["real_distances"],
                "homography_matrix": result["homography_matrix"],
                "scale_factors": result["scale_factors"]
            }
            
            # Sauvegarder
            calib_path = Path(__file__).parent / "calibration.json"
            calib_path.write_text(json.dumps(calibration_data, indent=2), encoding="utf-8")
            
            return {"status": "calibration saved with distance-based homography"}
            
        except Exception as e:
            import traceback
            print(f"EXCEPTION dans set_calibration: {str(e)}")
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"Erreur lors du calcul de l'homographie : {str(e)}")    
    else:
        raise HTTPException(status_code=400, detail="Format invalide : il faut soit world_points, soit real_distances")

# --- MOUNTS (Définis APRES les routes API) ---
app.mount("/static/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")