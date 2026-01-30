# cleanup.py
import shutil
from pathlib import Path

data_raw = Path(r"C:\Users\HP\brain_tumor_detection\data\raw")

# Supprimer les dossiers Training et Testing
if (data_raw / "Training").exists():
    shutil.rmtree(data_raw / "Training")
    print("✓ Dossier Training supprimé")

if (data_raw / "Testing").exists():
    shutil.rmtree(data_raw / "Testing")
    print("✓ Dossier Testing supprimé")

print("✅ Nettoyage terminé!")