"""Test script to verify Streamlit app dependencies and imports."""

import sys
from pathlib import Path

print("=" * 70)
print("TESTING STREAMLIT APP DEPENDENCIES")
print("=" * 70)

# Test 1: Import Streamlit
print("\n[TEST 1] Importing Streamlit...")
try:
    import streamlit as st
    print(f"✅ Streamlit {st.__version__} imported successfully")
except ImportError as e:
    print(f"❌ Failed to import Streamlit: {e}")
    sys.exit(1)

# Test 2: Import PIL
print("\n[TEST 2] Importing PIL (Pillow)...")
try:
    from PIL import Image
    print("✅ PIL imported successfully")
except ImportError as e:
    print(f"❌ Failed to import PIL: {e}")
    sys.exit(1)

# Test 3: Import project modules
print("\n[TEST 3] Importing project modules...")
try:
    from src.preprocessing import clean_text
    from src.train import load_model
    from src.feature_engineering import load_vectorizer
    print("✅ All project modules imported successfully")
except ImportError as e:
    print(f"❌ Failed to import project modules: {e}")
    sys.exit(1)

# Test 4: Check required files
print("\n[TEST 4] Checking required files...")
required_files = [
    "models/tfidf_vectorizer.pkl",
    "results/metrics.json",
    "results/confusion_matrix.png",
    "src/ui/streamlit_app.py"
]

all_exist = True
for file in required_files:
    exists = Path(file).exists()
    status = "✅" if exists else "⚠️"
    print(f"  {status} {file}")
    if not exists and "streamlit_app" in file:
        all_exist = False

if not all_exist:
    print("\n❌ Critical files missing")
    sys.exit(1)

# Test 5: Load artifacts
print("\n[TEST 5] Testing artifact loading...")
try:
    # Find model files
    model_files = list(Path("models").glob("*.pkl"))
    model_files = [f for f in model_files if 'vectorizer' not in f.name.lower()]
    
    if model_files:
        model_path = sorted(model_files, key=lambda x: x.stat().st_mtime)[-1]
        model = load_model(str(model_path))
        print(f"✅ Model loaded: {type(model).__name__}")
    else:
        print("⚠️ No model files found")
    
    vectorizer = load_vectorizer("models/tfidf_vectorizer.pkl")
    print(f"✅ Vectorizer loaded (vocab size: {len(vectorizer.vocabulary_)})")
    
except Exception as e:
    print(f"❌ Error loading artifacts: {e}")
    sys.exit(1)

# Test 6: Test prediction pipeline
print("\n[TEST 6] Testing prediction pipeline...")
try:
    test_message = "Congratulations! You've won a free prize!"
    cleaned = clean_text(test_message)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(features)[0]
        print(f"✅ Prediction successful: {'SPAM' if prediction == 1 else 'HAM'}")
        print(f"   Confidence: {proba[prediction]:.2%}")
    else:
        print(f"✅ Prediction successful: {'SPAM' if prediction == 1 else 'HAM'}")
    
except Exception as e:
    print(f"❌ Prediction failed: {e}")
    sys.exit(1)

# Summary
print("\n" + "=" * 70)
print("ALL TESTS PASSED! ✅")
print("=" * 70)
print("\nThe Streamlit app is ready to run!")
print("\nTo launch the app, run:")
print("  streamlit run src/ui/streamlit_app.py")
print("  or")
print("  python run_streamlit.py")
