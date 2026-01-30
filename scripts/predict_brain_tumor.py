"""
Application de Prédiction de Tumeurs Cérébrales
================================================

Script simple pour prédire le type de tumeur sur une image IRM.

Usage:
    python predict_brain_tumor.py --image chemin/vers/image.jpg
    python predict_brain_tumor.py --folder chemin/vers/dossier/
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

# TensorFlow
import tensorflow as tf
from tensorflow import keras
from keras.preprocessing.image import load_img, img_to_array
# Configuration
IMG_SIZE = (128, 128)
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']

# Descriptions des classes
CLASS_DESCRIPTIONS = {
    'glioma': 'Glioma - Tumeur maligne (nécessite traitement urgent)',
    'meningioma': 'Méningiome - Tumeur bénigne (surveillance recommandée)',
    'notumor': 'Pas de tumeur - Cerveau sain',
    'pituitary': 'Tumeur pituitaire - Glande hypophyse (consultation endocrinologue)'
}

# Couleurs pour l'affichage
CLASS_COLORS = {
    'glioma': '#FF6B6B',      # Rouge
    'meningioma': '#4ECDC4',  # Cyan
    'notumor': '#45B7D1',     # Bleu
    'pituitary': '#FFA07A'    # Orange
}


def load_model(model_path):
    """
    Charge le modèle entraîné
    """
    try:
        model = keras.models.load_model(model_path)
        print(f"✅ Modèle chargé: {model_path}")
        return model
    except Exception as e:
        print(f"❌ Erreur lors du chargement du modèle: {e}")
        sys.exit(1)


def preprocess_image(image_path, target_size=IMG_SIZE):
    """
    Prétraite une image pour la prédiction
    """
    try:
        # Charger l'image
        img = load_img(image_path, target_size=target_size)
        
        # Convertir en array
        img_array = img_to_array(img)
        
        # Normaliser (comme pendant l'entraînement)
        img_array = img_array / 255.0
        
        # Ajouter dimension batch
        img_array = np.expand_dims(img_array, axis=0)
        
        return img, img_array
    
    except Exception as e:
        print(f"❌ Erreur lors du chargement de l'image {image_path}: {e}")
        return None, None


def predict_single_image(model, image_path, show_plot=True):
    """
    Prédit la classe d'une seule image
    """
    print(f"\n🔍 Analyse de l'image: {Path(image_path).name}")
    print("="*70)
    
    # Prétraiter l'image
    img, img_array = preprocess_image(image_path)
    
    if img_array is None:
        return None
    
    # Prédiction
    predictions = model.predict(img_array, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    predicted_class = CLASSES[predicted_class_idx]
    confidence = predictions[0][predicted_class_idx] * 100
    
    # Afficher les résultats
    print(f"\n🎯 RÉSULTAT DE LA PRÉDICTION:")
    print(f"  • Classe prédite: {predicted_class.upper()}")
    print(f"  • Confiance: {confidence:.2f}%")
    print(f"  • Description: {CLASS_DESCRIPTIONS[predicted_class]}")
    
    print(f"\n📊 Probabilités pour chaque classe:")
    for i, class_name in enumerate(CLASSES):
        prob = predictions[0][i] * 100
        bar = "█" * int(prob / 2)
        print(f"  {class_name:15} : {prob:6.2f}% {bar}")
    
    # Interprétation
    print(f"\n💡 INTERPRÉTATION:")
    if confidence >= 90:
        print(f"  ✅ Haute confiance - Prédiction très fiable")
    elif confidence >= 75:
        print(f"  👍 Bonne confiance - Prédiction fiable")
    elif confidence >= 60:
        print(f"  ⚠️  Confiance moyenne - Vérification recommandée")
    else:
        print(f"  ⚠️  Faible confiance - Cas ambigu, analyse manuelle recommandée")
    
    print("="*70)
    
    # Visualiser
    if show_plot:
        visualize_prediction(img, predictions[0], predicted_class, confidence)
    
    return {
        'image': str(image_path),
        'predicted_class': predicted_class,
        'confidence': float(confidence),
        'probabilities': {CLASSES[i]: float(predictions[0][i] * 100) 
                         for i in range(len(CLASSES))}
    }


def visualize_prediction(img, predictions, predicted_class, confidence):
    """
    Visualise l'image avec les prédictions
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Image
    axes[0].imshow(img)
    axes[0].axis('off')
    axes[0].set_title(f'Image IRM', fontsize=14, fontweight='bold')
    
    # Texte de prédiction
    color = CLASS_COLORS[predicted_class]
    axes[0].text(0.5, -0.1, f'Prédiction: {predicted_class.upper()}',
                ha='center', transform=axes[0].transAxes,
                fontsize=16, fontweight='bold', color=color)
    axes[0].text(0.5, -0.15, f'Confiance: {confidence:.1f}%',
                ha='center', transform=axes[0].transAxes,
                fontsize=14, color=color)
    
    # Barres de probabilités
    colors = [CLASS_COLORS[cls] for cls in CLASSES]
    bars = axes[1].barh(CLASSES, predictions * 100, color=colors, alpha=0.8, edgecolor='black')
    axes[1].set_xlabel('Probabilité (%)', fontsize=12, fontweight='bold')
    axes[1].set_title('Probabilités par classe', fontsize=14, fontweight='bold')
    axes[1].set_xlim([0, 100])
    axes[1].grid(axis='x', alpha=0.3)
    
    # Ajouter les valeurs
    for bar, prob in zip(bars, predictions * 100):
        width = bar.get_width()
        axes[1].text(width + 2, bar.get_y() + bar.get_height()/2,
                    f'{prob:.1f}%',
                    ha='left', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.show()


def predict_folder(model, folder_path, output_json=None):
    """
    Prédit toutes les images dans un dossier
    """
    folder = Path(folder_path)
    
    if not folder.exists():
        print(f"❌ Le dossier {folder_path} n'existe pas")
        return
    
    # Trouver toutes les images
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    images = [f for f in folder.iterdir() 
             if f.suffix.lower() in image_extensions]
    
    if len(images) == 0:
        print(f"❌ Aucune image trouvée dans {folder_path}")
        return
    
    print(f"\n📂 Traitement de {len(images)} images du dossier: {folder_path}")
    print("="*70)
    
    results = []
    
    for i, image_path in enumerate(images, 1):
        print(f"\n[{i}/{len(images)}] Traitement de: {image_path.name}")
        result = predict_single_image(model, image_path, show_plot=False)
        if result:
            results.append(result)
    
    # Résumé
    print("\n" + "="*70)
    print("📊 RÉSUMÉ DES PRÉDICTIONS")
    print("="*70)
    
    class_counts = {}
    for result in results:
        pred_class = result['predicted_class']
        class_counts[pred_class] = class_counts.get(pred_class, 0) + 1
    
    for class_name in CLASSES:
        count = class_counts.get(class_name, 0)
        percentage = (count / len(results)) * 100 if results else 0
        print(f"  {class_name:15} : {count:3} images ({percentage:.1f}%)")
    
    print(f"\n  Total           : {len(results)} images analysées")
    print("="*70)
    
    # Sauvegarder les résultats
    if output_json:
        with open(output_json, 'w') as f:
            json.dump(results, f, indent=4)
        print(f"\n✅ Résultats sauvegardés dans: {output_json}")
    
    return results


def main():
    """
    Fonction principale
    """
    # Parser les arguments
    parser = argparse.ArgumentParser(
        description='Prédiction de tumeurs cérébrales sur images IRM'
    )
    
    parser.add_argument('--image', type=str, 
                       help='Chemin vers une image IRM')
    parser.add_argument('--folder', type=str,
                       help='Chemin vers un dossier d\'images IRM')
    parser.add_argument('--model', type=str, 
                       default='models/best_model_mobilenet.keras',
                       help='Chemin vers le modèle (par défaut: models/best_model_mobilenet.keras)')
    parser.add_argument('--output', type=str,
                       help='Fichier JSON pour sauvegarder les résultats (optionnel)')
    
    args = parser.parse_args()
    
    # Vérifications
    if not args.image and not args.folder:
        print("❌ Erreur: Vous devez spécifier --image ou --folder")
        parser.print_help()
        sys.exit(1)
    
    # Banner
    print("\n" + "="*70)
    print("🧠 APPLICATION DE DÉTECTION DE TUMEURS CÉRÉBRALES")
    print("="*70)
    print("Modèle: MobileNetV2 optimisé pour CPU")
    print("Classes: Glioma, Meningioma, No Tumor, Pituitary")
    print("="*70)
    
    # Charger le modèle
    model = load_model(args.model)
    
    # Prédiction
    if args.image:
        # Une seule image
        predict_single_image(model, args.image, show_plot=True)
    
    elif args.folder:
        # Dossier d'images
        predict_folder(model, args.folder, output_json=args.output)
    
    print("\n✅ Analyse terminée!")


if __name__ == "__main__":
    main()