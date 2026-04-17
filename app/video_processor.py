"""Traitement vidéo : YOLO + tracking natif, support multi-personnes et métriques détaillées."""

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Callable, Optional

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO


def resource_path(relative_path: str) -> Path:
    """ Get absolute path to resource, works for dev and for PyInstaller """
    if getattr(sys, 'frozen', False):
        base_path = Path(sys._MEIPASS)
        internal_path = base_path / "_internal" / relative_path
        if internal_path.exists():
            return internal_path
        return base_path / relative_path
    return Path(__file__).resolve().parent.parent / relative_path


CALIB_PATH = Path(__file__).parent / "calibration.json"
_LOADED_MODELS: Dict[str, YOLO] = {}

def get_model(model_name: str) -> YOLO:
    if model_name not in _LOADED_MODELS:
        model_path = resource_path(model_name)
        _LOADED_MODELS[model_name] = YOLO(str(model_path))
    return _LOADED_MODELS[model_name]


def load_homography() -> np.ndarray:
    """Charge la matrice d'homographie depuis calibration.json.
    
    Si le fichier contient une matrice pré-calculée (homography_matrix), l'utilise directement.
    Sinon, calcule la matrice à partir des points image/monde.
    """
    if not CALIB_PATH.exists():
        raise RuntimeError("Fichier calibration.json introuvable")
    
    with CALIB_PATH.open("r", encoding="utf-8") as f:
        calib = json.load(f)
    
    # Si une matrice pré-calculée existe, l'utiliser
    if "homography_matrix" in calib:
        return np.array(calib["homography_matrix"], dtype=np.float32)
    
    # Sinon, calculer la matrice à partir des points
    img_pts = np.array(calib["image_points"], dtype=np.float32)
    wrd_pts = np.array(calib["world_points"], dtype=np.float32)
    H, _ = cv2.findHomography(img_pts, wrd_pts)
    return H


def pixel_to_world(H: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    pts = np.array([[[x, y]]], dtype=np.float32)
    dst = cv2.perspectiveTransform(pts, H)
    X, Y = dst[0, 0, 0], dst[0, 0, 1]
    return float(X), float(Y)


def compute_direction(dx: float, dy: float) -> str:
    norm = float(np.hypot(dx, dy))
    if norm < 0.2: return "immobile"
    angle = float(np.degrees(np.arctan2(dy, dx)))
    if -22.5 <= angle < 22.5: return "est"
    if 22.5 <= angle < 67.5: return "nord-est"
    if 67.5 <= angle < 112.5: return "nord"
    if 112.5 <= angle < 157.5: return "nord-ouest"
    if angle >= 157.5 or angle < -157.5: return "ouest"
    if -157.5 <= angle < -112.5: return "sud-ouest"
    if -112.5 <= angle < -67.5: return "sud"
    return "sud-est"


def euclidean(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def smooth_trajectory(points: List[Tuple[float, float, float]], window_size: int = 5) -> np.ndarray:
    if len(points) < window_size:
        return np.array([[p[1], p[2]] for p in points])
    pts = np.array([[p[1], p[2]] for p in points])
    smoothed = np.copy(pts)
    for i in range(len(pts)):
        start = max(0, i - window_size // 2)
        end = min(len(pts), i + window_size // 2 + 1)
        smoothed[i] = np.mean(pts[start:end], axis=0)
    return smoothed


def generate_spaghetti_map(
    trajectories_json_path: Path,
    output_image_path: Path,
    min_group_dist_m: float = 1.0,
    selected_track_ids: List[str] = None,
    show_background: bool = True
) -> str:
    """Diagramme Spaghetti sur la photo d'origine (vue perspective)."""
    with trajectories_json_path.open("r", encoding="utf-8") as f:
        trajectories_data = json.load(f)
    if not selected_track_ids: selected_track_ids = list(trajectories_data.keys())
    
    # Charger l'homographie inverse (Monde -> Pixel)
    try:
        H = load_homography() # Pixel -> Monde
        H_inv = np.linalg.inv(H)
    except Exception as e:
        print(f"Erreur inversion homographie: {e}")
        H_inv = None

    # Format HD 1280x720 (coordonnées de calibration)
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100)
    
    if show_background:
        results_dir = trajectories_json_path.parent
        calib_frame_path = results_dir / "calibration_frame.jpg"
        if calib_frame_path.exists():
            img = cv2.imread(str(calib_frame_path))
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                # On affiche l'image telle quelle, en 1280x720
                ax.imshow(img_rgb, extent=[0, 1280, 720, 0], alpha=0.6, zorder=1)
    
    # Définir les limites sur la taille de l'image (1280x720)
    ax.set_xlim(0, 1280)
    ax.set_ylim(720, 0) # Inversé pour l'image
    ax.set_aspect("equal")

    cmap = plt.colormaps["tab20"]
    for i, tid in enumerate(selected_track_ids):
        if tid not in trajectories_data: continue
        track = trajectories_data[tid]
        raw_pts = track["points"] # (t, X, Y) en mètres
        if len(raw_pts) < 2: continue
        
        # Convertir les points du monde vers les pixels
        pixel_pts = []
        for p in raw_pts:
            if H_inv is not None:
                # p[1], p[2] sont X, Y monde
                world_pt = np.array([[[p[1], p[2]]]], dtype=np.float32)
                img_pt = cv2.perspectiveTransform(world_pt, H_inv)
                px, py = img_pt[0, 0, 0], img_pt[0, 0, 1]
                pixel_pts.append((px, py))
            else:
                # Fallback (ne devrait pas arriver si calib ok)
                pixel_pts.append((0, 0))

        all_px = [pt[0] for pt in pixel_pts]
        all_py = [pt[1] for pt in pixel_pts]
        
        color = cmap(i % 20)
        ax.plot(all_px, all_py, color=color, linewidth=2, alpha=0.8, label=track.get("name"), zorder=3)
        # Point de départ (vert) et fin (rouge)
        ax.scatter(all_px[0], all_py[0], color="lime", s=60, marker="o", edgecolors="black", zorder=5)
        ax.scatter(all_px[-1], all_py[-1], color="red", s=80, marker="X", edgecolors="black", zorder=5)

    ax.set_title("Diagramme Spaghetti (Vue Perspective)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    
    fig.savefig(output_image_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    return output_image_path.name


def save_calibration_debug(results_path: Path, traj_sample: List[Tuple[float, float, float]]) -> str:
    debug_path = results_path / "calibration_debug.csv"
    with debug_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t_sec", "x_m", "y_m", "dx_m", "dy_m", "dist_m"])
        prev = None
        for t, x, y in traj_sample:
            if prev is None: writer.writerow([round(t, 3), round(x, 3), round(y, 3), "", "", ""])
            else:
                dx, dy = x - prev[1], y - prev[2]
                writer.writerow([round(t,3), round(x,3), round(y,3), round(dx,3), round(dy,3), round(float(np.hypot(dx, dy)), 3)])
            prev = (t, x, y)
    return debug_path.name


def process_video(
    video_path: str,
    results_dir: str,
    model_name: str = "yolo11m.pt",
    conf_threshold: float = 0.25,
    min_segment_m: float = 0.5,
    time_step_s: float = 0.1,
    min_group_dist_m: float = 1.0,
    max_people: int = 10,
    max_match_distance_px: float = 150.0,
    max_missed_frames: int = 20,
    min_frames_per_track: int = 2,
    on_progress: Optional[Callable[[float], None]] = None,
) -> Dict:
    H = load_homography()
    model = get_model(model_name)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): raise RuntimeError(f"Erreur vidéo: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_step = max(1, int(round(time_step_s * fps)))

    tracks: Dict[int, Dict] = {}
    frame_idx, max_simultaneous, total_unique, seen_ids = 0, 0, 0, set()

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Redimensionnement systématique en 1280x720 pour cohérence avec la calibration
        frame = cv2.resize(frame, (1280, 720))
        
        if frame_idx % frame_step != 0:
            frame_idx += 1
            continue
        results = model.track(frame, persist=True, verbose=False, conf=conf_threshold, classes=[0], imgsz=1024)
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().tolist()
            ids = results[0].boxes.id.int().cpu().tolist()
            if len(ids) > max_simultaneous: max_simultaneous = len(ids)
            for box, tid in zip(boxes, ids):
                if tid not in seen_ids:
                    seen_ids.add(tid)
                    total_unique += 1
                cx, cy = (box[0] + box[2]) / 2.0, box[3]
                t_sec = frame_idx / fps
                X, Y = pixel_to_world(H, cx, cy)
                if tid not in tracks: tracks[tid] = {"points": [(t_sec, X, Y)], "frames_seen": 1}
                else:
                    tracks[tid]["points"].append((t_sec, X, Y))
                    tracks[tid]["frames_seen"] += 1
        if on_progress and total_frames > 0 and frame_idx % (frame_step * 10) == 0:
            on_progress(min(0.99, frame_idx / total_frames))
        frame_idx += 1
    cap.release()

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    
    # Filtrer les tracks
    valid_tracks = []
    for tid, t in tracks.items():
        if t["frames_seen"] >= min_frames_per_track and len(t["points"]) >= 2:
            valid_tracks.append((tid, t))
    
    valid_tracks = sorted(valid_tracks, key=lambda x: x[1]["frames_seen"], reverse=True)[:max_people]

    # Charger la calibration
    with CALIB_PATH.open("r", encoding="utf-8") as f: calib = json.load(f)
    wpts = np.array(calib["world_points"])
    length_m, width_m = float(wpts[:, 0].max()), float(wpts[:, 1].max())

    metrics, csv_rows = [], []
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100)
    cmap = plt.colormaps["tab10"]
    
    # Cadrage 16:9
    target_ratio = 1280 / 720
    room_ratio = length_m / width_m if width_m > 0 else 1.0
    if room_ratio > target_ratio:
        view_w = length_m * 1.1
        view_h = view_w / target_ratio
    else:
        view_h = width_m * 1.1
        view_w = view_h * target_ratio
    cx, cy = length_m / 2, width_m / 2
    ax.set_xlim(cx - view_w/2, cx + view_w/2)
    ax.set_ylim(cy + view_h/2, cy - view_h/2)

    ax.plot([0, length_m, length_m, 0, 0], [0, 0, width_m, width_m, 0], "--", color="gray", alpha=0.5, label="Zone calibrée")

    total_distance_cumulative = 0.0
    for i, (tid, track) in enumerate(valid_tracks, start=1):
        raw = track["points"]
        dist_total = sum(euclidean((raw[j][1], raw[j][2]), (raw[j+1][1], raw[j+1][2])) for j in range(len(raw)-1))
        total_distance_cumulative += dist_total
        
        traj_std = [raw[0]]
        for p in raw[1:]:
            if euclidean((traj_std[-1][1], traj_std[-1][2]), (p[1], p[2])) >= min_group_dist_m: traj_std.append(p)
        if traj_std[-1] != raw[-1]: traj_std.append(raw[-1])
        
        all_x, all_y = np.array([p[1] for p in traj_std]), np.array([p[2] for p in traj_std])
        color = cmap((i-1)%10)
        ax.plot(all_x, all_y, color=color, label=f"personnage_{i}")
        if len(all_x) > 1:
            ax.quiver(all_x[:-1], all_y[:-1], np.diff(all_x), np.diff(all_y), angles='xy', scale_units='xy', scale=1, color=color, alpha=0.5)

        t_start, t_end = raw[0][0], raw[-1][0]
        duration = max(0.1, t_end - t_start)
        net_dx, net_dy = raw[-1][1]-raw[0][1], raw[-1][2]-raw[0][2]
        net_dist = float(np.hypot(net_dx, net_dy))
        
        dist_over_thresh = 0.0
        for j in range(len(traj_std)-1):
            d = euclidean((traj_std[j][1], traj_std[j][2]), (traj_std[j+1][1], traj_std[j+1][2]))
            if d >= 1.0: dist_over_thresh += d

        # Nouveau : segments détaillés pour le UI
        segments = []
        prev_p = None
        for t, x, y in raw:
            dist = 0.0
            speed = 0.0
            if prev_p:
                dt = t - prev_p[0]
                dist = euclidean((prev_p[1], prev_p[2]), (x, y))
                if dt > 0:
                    speed = dist / dt
            segments.append({
                "t": round(t, 3), "x": round(x, 3), "y": round(y, 3),
                "dist": round(dist, 3), "speed": round(speed, 3)
            })
            prev_p = (t, x, y)

        m = {
            "character_name": f"personnage_{i}", "character_id": i, "track_id": tid,
            "distance_m_total": round(dist_total, 3), 
            "distance_m_net": round(net_dist, 3),
            "distance_m_over_1m_only": round(dist_over_thresh, 3),
            "duration_s": round(duration, 3),
            "avg_speed_mps": round(dist_total / duration, 3),
            "main_direction_over_1m": compute_direction(net_dx, net_dy),
            "vector_2d": {"net_dx_m": round(net_dx, 3), "net_dy_m": round(net_dy, 3), "net_distance_m": round(net_dist, 3), "net_angle_deg": round(float(np.degrees(np.arctan2(net_dy, net_dx))), 2)},
            "segments": segments
        }
        metrics.append(m)
        csv_rows.append({**m, "net_dx_m": m["vector_2d"]["net_dx_m"], "net_dy_m": m["vector_2d"]["net_dy_m"]})

    ax.set_aspect("equal")
    ax.set_title(f"Cartographie 2D HD (1280x720) - Standard")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    map_path = results_path / "traj_map.png"
    fig.savefig(map_path, dpi=100)
    plt.close(fig)

    traj_json = results_path / "trajectories.json"
    with traj_json.open("w", encoding="utf-8") as f:
        json.dump({str(tid): {"name": f"personnage_{i+1}", "points": t["points"]} for i, (tid, t) in enumerate(valid_tracks)}, f)

    csv_path = results_path / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        if metrics:
            fieldnames = ["character_name", "character_id", "track_id", "distance_m_total", "distance_m_net", "distance_m_over_1m_only", "duration_s", "avg_speed_mps", "main_direction_over_1m", "net_dx_m", "net_dy_m"]
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(csv_rows)

    # Nouveau : CSV détaillé (données par segment pour chaque personnage)
    detailed_csv_path = results_path / "detailed_results.csv"
    with detailed_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["character_name", "character_id", "timestamp_s", "x_m", "y_m", "segment_dist_m", "segment_speed_mps"])
        for i, (tid, track) in enumerate(valid_tracks, start=1):
            char_name = f"personnage_{i}"
            points = track["points"] # (t, x, y)
            prev = None
            for t, x, y in points:
                dist = 0.0
                speed = 0.0
                if prev:
                    dt = t - prev[0]
                    dist = euclidean((prev[1], prev[2]), (x, y))
                    if dt > 0:
                        speed = dist / dt
                writer.writerow([char_name, i, round(t, 3), round(x, 3), round(y, 3), round(dist, 3), round(speed, 3)])
                prev = (t, x, y)

    return {
        "metrics": metrics, "map_image": map_path.name, "csv_file": csv_path.name,
        "detailed_csv_file": detailed_csv_path.name,
        "trajectories_json": traj_json.name, "total_unique_detected": total_unique,
        "max_simultaneous_detected": max_simultaneous,
        "total_distance_cumulative": round(total_distance_cumulative, 3),
        "fps": fps, "time_step_s": time_step_s,
        "min_group_dist_m": min_group_dist_m, "tracks_count": len(metrics)
    }
