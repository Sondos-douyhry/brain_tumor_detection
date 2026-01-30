"""
Application Web de Détection de Tumeurs Cérébrales
===================================================

Interface web Flask pour upload et prédiction d'images IRM

Pour lancer l'application:
    python app.py

Puis ouvrez: http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.utils import load_img, img_to_array
import matplotlib
matplotlib.use('Agg')  # Backend non-interactif pour serveur
import matplotlib.pyplot as plt
import base64
from io import BytesIO
from pathlib import Path
import json
from datetime import datetime

# Configuration
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Créer le dossier uploads
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Configuration du modèle
IMG_SIZE = (128, 128)
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']

CLASS_DESCRIPTIONS = {
    'glioma': 'Glioma - Tumeur maligne (nécessite traitement urgent)',
    'meningioma': 'Méningiome - Tumeur bénigne (surveillance recommandée)',
    'notumor': 'Pas de tumeur - Cerveau sain',
    'pituitary': 'Tumeur pituitaire - Glande hypophyse (consultation endocrinologue)'
}

CLASS_COLORS = {
    'glioma': '#FF6B6B',
    'meningioma': '#4ECDC4',
    'notumor': '#45B7D1',
    'pituitary': '#FFA07A'
}

# Charger le modèle au démarrage
MODEL_PATH = 'models/best_model_mobilenet.keras'
model = None

def load_model_once():
    """Charge le modèle une seule fois au démarrage"""
    global model
    if model is None:
        try:
            model = keras.models.load_model(MODEL_PATH)
            print(f"✅ Modèle chargé: {MODEL_PATH}")
        except Exception as e:
            print(f"❌ Erreur chargement modèle: {e}")
            model = None
    return model

# Charger le modèle au démarrage
load_model_once()


def allowed_file(filename):
    """Vérifie si le fichier est une image autorisée"""
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_path):
    """Prétraite une image pour la prédiction"""
    img = load_img(image_path, target_size=IMG_SIZE)
    img_array = img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img, img_array


def create_prediction_plot(img, predictions, predicted_class, confidence):
    """Crée le graphique de prédiction et le retourne en base64"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Image
    axes[0].imshow(img)
    axes[0].axis('off')
    axes[0].set_title('Image IRM', fontsize=16, fontweight='bold')
    
    # Texte de prédiction
    color = CLASS_COLORS[predicted_class]
    axes[0].text(0.5, -0.1, f'Prédiction: {predicted_class.upper()}',
                ha='center', transform=axes[0].transAxes,
                fontsize=18, fontweight='bold', color=color)
    axes[0].text(0.5, -0.15, f'Confiance: {confidence:.1f}%',
                ha='center', transform=axes[0].transAxes,
                fontsize=16, color=color)
    
    # Barres de probabilités
    colors = [CLASS_COLORS[cls] for cls in CLASSES]
    bars = axes[1].barh(CLASSES, predictions * 100, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    axes[1].set_xlabel('Probabilité (%)', fontsize=14, fontweight='bold')
    axes[1].set_title('Probabilités par classe', fontsize=16, fontweight='bold')
    axes[1].set_xlim([0, 100])
    axes[1].grid(axis='x', alpha=0.3, linestyle='--')
    
    # Ajouter les valeurs sur les barres
    for bar, prob in zip(bars, predictions * 100):
        width = bar.get_width()
        axes[1].text(width + 2, bar.get_y() + bar.get_height()/2,
                    f'{prob:.1f}%',
                    ha='left', va='center', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    
    # Convertir en base64
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return image_base64


def create_probability_pie_chart(predictions):
    """Crée un graphique camembert des probabilités"""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    colors = [CLASS_COLORS[cls] for cls in CLASSES]
    explode = [0.1 if i == np.argmax(predictions) else 0 for i in range(len(CLASSES))]
    
    wedges, texts, autotexts = ax.pie(predictions * 100, 
                                        labels=CLASSES,
                                        autopct='%1.1f%%',
                                        colors=colors,
                                        explode=explode,
                                        startangle=90,
                                        textprops={'fontsize': 14, 'fontweight': 'bold'})
    
    ax.set_title('Distribution des Probabilités', fontsize=16, fontweight='bold', pad=20)
    
    # Convertir en base64
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    
    return image_base64


@app.route('/')
def index():
    """Page d'accueil"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint pour faire une prédiction"""
    
    # Vérifier si un fichier a été uploadé
    if 'file' not in request.files:
        return jsonify({'error': 'Aucun fichier uploadé'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'Aucun fichier sélectionné'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Format de fichier non autorisé. Utilisez: JPG, PNG, BMP'}), 400
    
    # Vérifier si le modèle est chargé
    if model is None:
        return jsonify({'error': 'Modèle non disponible'}), 500
    
    try:
        # Sauvegarder le fichier
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{file.filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Prétraiter et prédire
        img, img_array = preprocess_image(filepath)
        predictions = model.predict(img_array, verbose=0)[0]
        
        predicted_class_idx = np.argmax(predictions)
        predicted_class = CLASSES[predicted_class_idx]
        confidence = predictions[predicted_class_idx] * 100
        
        # Créer les graphiques
        main_plot = create_prediction_plot(img, predictions, predicted_class, confidence)
        pie_chart = create_probability_pie_chart(predictions)
        
        # Préparer les résultats
        result = {
            'success': True,
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'description': CLASS_DESCRIPTIONS[predicted_class],
            'color': CLASS_COLORS[predicted_class],
            'probabilities': {
                CLASSES[i]: float(predictions[i] * 100) for i in range(len(CLASSES))
            },
            'main_plot': main_plot,
            'pie_chart': pie_chart,
            'interpretation': get_interpretation(confidence)
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': f'Erreur lors de la prédiction: {str(e)}'}), 500


def get_interpretation(confidence):
    """Retourne l'interprétation de la confiance"""
    if confidence >= 90:
        return {
            'level': 'high',
            'icon': '✅',
            'text': 'Haute confiance - Prédiction très fiable'
        }
    elif confidence >= 75:
        return {
            'level': 'good',
            'icon': '👍',
            'text': 'Bonne confiance - Prédiction fiable'
        }
    elif confidence >= 60:
        return {
            'level': 'medium',
            'icon': '⚠️',
            'text': 'Confiance moyenne - Vérification recommandée'
        }
    else:
        return {
            'level': 'low',
            'icon': '⚠️',
            'text': 'Faible confiance - Cas ambigu, analyse manuelle recommandée'
        }


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Sert les fichiers uploadés"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


if __name__ == '__main__':
    print("\n" + "="*70)
    print("🧠 APPLICATION WEB DE DÉTECTION DE TUMEURS CÉRÉBRALES")
    print("="*70)
    print("Modèle: MobileNetV2 optimisé pour CPU")
    print("Classes: Glioma, Meningioma, No Tumor, Pituitary")
    print("="*70)
    print("\n🌐 Ouvrez votre navigateur sur: http://localhost:5000")
    print("📱 Ou depuis un autre appareil: http://votre-ip:5000")
    print("\n⌨️  Appuyez sur CTRL+C pour arrêter le serveur")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5001)