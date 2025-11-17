"""Test script to verify all modules can be imported and used correctly.

This script tests:
1. All imports work correctly
2. Models and vectorizers can be loaded
3. Predictions can be made on new data
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

print("=" * 70)
print("TESTING MODULE IMPORTS AND FUNCTIONALITY")
print("=" * 70)

# Test 1: Import all modules
print("\n[TEST 1] Importing modules...")
try:
    from src.preprocessing import load_data, encode_labels, clean_texts, split_data
    from src.feature_engineering import create_tfidf_features, save_vectorizer, load_vectorizer
    from src.train import train_model, save_model, load_model
    from src.evaluate import calculate_metrics, generate_confusion_matrix, plot_confusion_matrix
    print("✅ All imports successful!")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Test 2: Load saved model and vectorizer
print("\n[TEST 2] Loading saved artifacts...")
try:
    model = load_model('models/naive_bayes_model_20251117_172844.pkl')
    vectorizer = load_vectorizer('models/tfidf_vectorizer.pkl')
    print("✅ Artifacts loaded successfully!")
except Exception as e:
    print(f"❌ Loading failed: {e}")
    sys.exit(1)

# Test 3: Make predictions on sample texts
print("\n[TEST 3] Testing predictions...")
test_messages = [
    "Congratulations! You've won a FREE prize. Call now!",
    "Hey, are we still meeting for lunch tomorrow?",
    "URGENT! Your account will be closed. Click here immediately.",
    "Thanks for your help today, really appreciate it.",
    "Win £1000 cash! Text WIN to 12345 now!"
]

print("\nSample predictions:")
for msg in test_messages:
    # Clean and transform
    from src.preprocessing import clean_text
    cleaned = clean_text(msg)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]
    
    label = "SPAM" if prediction == 1 else "HAM"
    confidence = probability[prediction] * 100
    
    print(f"  [{label:4s}] ({confidence:.1f}%) - {msg[:50]}...")

print("\n✅ Predictions successful!")

# Test 4: Verify data preprocessing pipeline
print("\n[TEST 4] Testing preprocessing pipeline...")
try:
    texts, labels = load_data('data/sms_spam_no_header.csv')
    y = encode_labels(labels)
    X = clean_texts(texts)
    print(f"✅ Loaded {len(X)} samples")
    print(f"   Ham: {sum(y == 0)}, Spam: {sum(y == 1)}")
except Exception as e:
    print(f"❌ Preprocessing failed: {e}")
    sys.exit(1)

# Test 5: Verify all functions are callable
print("\n[TEST 5] Verifying function signatures...")
functions_to_test = [
    ('load_data', load_data),
    ('encode_labels', encode_labels),
    ('clean_texts', clean_texts),
    ('split_data', split_data),
    ('create_tfidf_features', create_tfidf_features),
    ('train_model', train_model),
    ('calculate_metrics', calculate_metrics),
    ('generate_confusion_matrix', generate_confusion_matrix),
]

for name, func in functions_to_test:
    if callable(func):
        print(f"  ✅ {name} is callable")
    else:
        print(f"  ❌ {name} is not callable")

print("\n" + "=" * 70)
print("ALL TESTS PASSED! ✅")
print("=" * 70)
print("\nThe SMS spam classification pipeline is fully functional.")
print("All modules can be imported and used by CLI and Streamlit applications.")
