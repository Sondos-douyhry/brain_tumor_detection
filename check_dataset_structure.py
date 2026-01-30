import os
from pathlib import Path

data_raw = Path(r"C:\Users\HP\brain_tumor_detection\data\raw")

print("📂 Structure du dataset:\n")

def explore_directory(path, level=0):
    indent = "  " * level
    try:
        items = sorted(os.listdir(path))
        for item in items[:10]:  # Limiter à 10 items par niveau
            item_path = path / item
            if item_path.is_dir():
                # Compter les fichiers dans ce dossier
                try:
                    files = [f for f in os.listdir(item_path) if os.path.isfile(item_path / f)]
                    subdirs = [d for d in os.listdir(item_path) if os.path.isdir(item_path / d)]
                    print(f"{indent}📁 {item}/ ({len(files)} fichiers, {len(subdirs)} sous-dossiers)")
                    if level < 2:  # Explorer 2 niveaux
                        explore_directory(item_path, level + 1)
                except:
                    print(f"{indent}📁 {item}/ (inaccessible)")
            else:
                print(f"{indent}📄 {item}")
    except Exception as e:
        print(f"{indent}❌ Erreur: {e}")

explore_directory(data_raw)