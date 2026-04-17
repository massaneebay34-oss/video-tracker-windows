from pathlib import Path
import sys

# Ajouter le chemin du projet au sys.path pour permettre les imports relatifs
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))