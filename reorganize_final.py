import os
import shutil
from pathlib import Path
from tqdm import tqdm

base_dir = Path(r"C:\Users\HP\brain_tumor_detection")
data_raw = base_dir / "data" / "raw"
training_dir = data_raw / "Training"
testing_dir = data_raw / "Testing"

classes = ['glioma', 'meningioma', 'notumor', 'pituitary']

print("🔄 Réorganisation du dataset en cours...\n")

for cls in classes:
    # Créer le dossier de destination
    dest_dir = data_raw / cls
    dest_dir.mkdir(exist_ok=True)
    
    total = 0
    
    # Copier Training
    train_src = training_dir / cls
    if train_src.exists():
        images = [f for f in os.listdir(train_src) 
                 if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        print(f"📁 {cls} - Training: {len(images)} images")
        for img in images:
            shutil.copy2(train_src / img, dest_dir / img)
            total += 1
    
    # Copier Testing
    test_src = testing_dir / cls
    if test_src.exists():
        images = [f for f in os.listdir(test_src) 
                 if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        print(f"📁 {cls} - Testing: {len(images)} images")
        for img in images:
            shutil.copy2(test_src / img, dest_dir / img)
            total += 1
    
    print(f"✅ {cls}: {total} images copiées\n")

print("="*60)
print("✅ Réorganisation terminée!")
print("="*60)
print("\n📂 Structure finale:")
for cls in classes:
    cls_dir = data_raw / cls
    if cls_dir.exists():
        count = len([f for f in os.listdir(cls_dir) 
                    if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        print(f"   data/raw/{cls}/: {count} images")

print(f"\n📊 Total: {sum([len([f for f in os.listdir(data_raw / cls) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]) for cls in classes if (data_raw / cls).exists()])} images")