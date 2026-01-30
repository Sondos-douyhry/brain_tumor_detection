import os

# Structure du projet
folders = [
    'data/raw',
    'data/processed',
    'data/train',
    'data/val',
    'data/test',
    'notebooks',
    'scripts',
    'models',
    'results/plots',
    'results/metrics'
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)
    print(f"✓ Créé: {folder}")

print("\n✅ Structure du projet créée avec succès!")