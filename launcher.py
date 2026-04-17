import sys
import os
import threading
import time
from pathlib import Path

# Adjust paths for PyInstaller
if getattr(sys, 'frozen', False):
    bundle_dir = Path(sys._MEIPASS)
    os.chdir(bundle_dir)
else:
    bundle_dir = Path(__file__).parent
    os.chdir(bundle_dir)

import uvicorn
import webview
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from app.main import app

class API:
    def select_file(self):
        """Ouvre une boîte de dialogue native pour choisir une vidéo."""
        file_types = ('Vidéos (*.mp4;*.avi;*.mov;*.mkv)', 'Tous les fichiers (*.*)')
        result = window.create_file_dialog(webview.OPEN_DIALOG, allow_multiple=False, file_types=file_types)
        return result[0] if result else None

    def save_file_as(self, default_filename="export.csv"):
        """Ouvre une boîte de dialogue native pour choisir l'emplacement d'enregistrement."""
        file_types = ('Fichier CSV (*.csv)', 'Tous les fichiers (*.*)')
        result = window.create_file_dialog(webview.SAVE_DIALOG, save_filename=default_filename, file_types=file_types)
        return result if result else None

def start_server():
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")

if __name__ == "__main__":
    api = API()
    
    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()

    time.sleep(2)

    window = webview.create_window(
        "Video Tracker", 
        "http://127.0.0.1:8000",
        width=1200,
        height=800,
        min_size=(800, 600),
        js_api=api
    )
    
    webview.start()
