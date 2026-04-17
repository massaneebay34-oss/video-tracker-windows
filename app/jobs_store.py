from typing import Dict, Any
from threading import Lock

_jobs: Dict[str, Dict[str, Any]] = {}
_lock = Lock()

def create_job(video_path: str) -> str:
    import uuid
    job_id = str(uuid.uuid4())
    with _lock:
        _jobs[job_id] = {
            "status": "PENDING",
            "video_path": video_path,
            "result": None,
            "error": None,
            "progress": 0.0,
        }
    return job_id

def update_job(job_id: str, **kwargs):
    with _lock:
        if job_id in _jobs:
            _jobs[job_id].update(kwargs)

def get_job(job_id: str) -> Dict[str, Any] | None:
    with _lock:
        return _jobs.get(job_id)
