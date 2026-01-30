import sys
print("Python:", sys.version)

try:
    import flask
    print("✅ Flask:", flask.__version__)
except:
    print("❌ Flask non installé")

try:
    import tensorflow as tf
    print("✅ TensorFlow:", tf.__version__)
except:
    print("❌ TensorFlow non installé")

try:
    import numpy as np
    print("✅ NumPy:", np.__version__)
except:
    print("❌ NumPy non installé")

try:
    import matplotlib
    print("✅ Matplotlib:", matplotlib.__version__)
except:
    print("❌ Matplotlib non installé")

print("\n✅ Tous les modules sont OK !" if all([
    'flask' in sys.modules,
    'tensorflow' in sys.modules,
    'numpy' in sys.modules,
    'matplotlib' in sys.modules
]) else "⚠️ Certains modules manquent")