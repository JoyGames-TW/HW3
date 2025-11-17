# Pipeline Architecture Diagram

## Data Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                         SMS SPAM PIPELINE                            │
└─────────────────────────────────────────────────────────────────────┘

┌──────────────────────┐
│ data/                │
│ sms_spam_no_header   │
│      .csv            │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 1. PREPROCESSING (src/preprocessing.py)                              │
├──────────────────────────────────────────────────────────────────────┤
│  • load_data()           → Read CSV (2 columns: label, text)         │
│  • encode_labels()       → ham→0, spam→1                             │
│  • clean_text()          → Lowercase, normalize whitespace           │
│  • split_data()          → 80/20 train/test split (stratified)       │
└──────────────────┬───────────────────────────────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 2. FEATURE ENGINEERING (src/feature_engineering.py)                  │
├──────────────────────────────────────────────────────────────────────┤
│  • create_tfidf_features()                                           │
│    - TfidfVectorizer(max_features=5000, ngram_range=(1,2))           │
│    - fit_transform(X_train) → X_train_tfidf                          │
│    - transform(X_test)      → X_test_tfidf                           │
└──────────────────┬───────────────────────────────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 3. MODEL TRAINING (src/train.py)                                     │
├──────────────────────────────────────────────────────────────────────┤
│  • train_model(model_type='naive_bayes')                             │
│    ├─ MultinomialNB(alpha=1.0)                                       │
│    └─ LogisticRegression(C=1.0, penalty='l2')                        │
│  • fit(X_train_tfidf, y_train)                                       │
└──────────────────┬───────────────────────────────────────────────────┘
                   │
                   ├─────────────────┐
                   │                 │
                   ▼                 ▼
          ┌───────────────┐   ┌──────────────┐
          │ SAVE ARTIFACTS│   │  EVALUATION  │
          └───────────────┘   └──────────────┘
                   │                 │
                   │                 │
          ┌────────▼────────┐        │
          │ models/         │        │
          │ • model.pkl     │        │
          │ • vectorizer.pkl│        │
          └─────────────────┘        │
                                     ▼
          ┌──────────────────────────────────────────────────────────┐
          │ 4. EVALUATION (src/evaluate.py)                           │
          ├──────────────────────────────────────────────────────────┤
          │  • predict(X_test_tfidf) → y_pred                         │
          │  • calculate_metrics(y_test, y_pred)                      │
          │    - accuracy, precision, recall, f1_score                │
          │  • generate_confusion_matrix(y_test, y_pred)              │
          │  • plot_confusion_matrix() → PNG                          │
          │  • save_metrics() → JSON                                  │
          └─────────────────┬────────────────────────────────────────┘
                            │
                            ▼
                   ┌────────────────┐
                   │ results/       │
                   │ • metrics.json │
                   │ • confusion_   │
                   │   matrix.png   │
                   │ • report.txt   │
                   └────────────────┘
```

## Module Dependencies

```
┌────────────────────────────────────────────────────────────┐
│                    External Dependencies                    │
├────────────────────────────────────────────────────────────┤
│  pandas • numpy • scikit-learn • matplotlib • seaborn      │
│  joblib                                                     │
└───────────────────────┬────────────────────────────────────┘
                        │
                        ▼
┌────────────────────────────────────────────────────────────┐
│                    Core Modules (src/)                      │
├────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────────┐      ┌─────────────────────┐         │
│  │ preprocessing.py │      │ feature_engineering │         │
│  │                  │      │        .py          │         │
│  │ • load_data      │──────▶ create_tfidf_      │         │
│  │ • clean_text     │      │   features          │         │
│  │ • split_data     │      │ • save_vectorizer   │         │
│  └──────────────────┘      │ • load_vectorizer   │         │
│                            └──────────┬──────────┘         │
│                                       │                     │
│                                       ▼                     │
│                            ┌─────────────────┐             │
│                            │    train.py     │             │
│                            │                 │             │
│                            │ • train_model   │             │
│                            │ • save_model    │             │
│                            │ • load_model    │             │
│                            └────────┬────────┘             │
│                                     │                       │
│                                     ▼                       │
│                            ┌─────────────────┐             │
│                            │   evaluate.py   │             │
│                            │                 │             │
│                            │ • calculate_    │             │
│                            │   metrics       │             │
│                            │ • plot_cm       │             │
│                            │ • save_metrics  │             │
│                            └─────────────────┘             │
└────────────────────────────────────────────────────────────┘
                        │
                        ▼
┌────────────────────────────────────────────────────────────┐
│                 Consumer Applications                       │
├────────────────────────────────────────────────────────────┤
│  CLI Tool          │  Streamlit App    │  Jupyter Notebook │
│  (predict.py)      │  (app.py)         │  (*.ipynb)        │
└────────────────────────────────────────────────────────────┘
```

## Function Call Graph

```
main_training_script()
│
├─── load_data('data/sms_spam_no_header.csv')
│    └─── Returns: X (texts), y (labels)
│
├─── split_data(X, y, test_size=0.2, random_state=42)
│    └─── Returns: X_train, X_test, y_train, y_test
│
├─── create_tfidf_features(X_train, X_test)
│    │
│    ├─── TfidfVectorizer.fit_transform(X_train)
│    ├─── TfidfVectorizer.transform(X_test)
│    └─── Returns: X_train_tfidf, X_test_tfidf, vectorizer
│
├─── train_model(X_train_tfidf, y_train, model_type='naive_bayes')
│    │
│    ├─── MultinomialNB.fit(X_train_tfidf, y_train)
│    └─── Returns: trained_model
│
├─── save_model(trained_model, 'models/nb_model.pkl')
│    └─── joblib.dump()
│
├─── save_model(vectorizer, 'models/tfidf_vectorizer.pkl')
│    └─── joblib.dump()
│
├─── model.predict(X_test_tfidf)
│    └─── Returns: y_pred
│
├─── calculate_metrics(y_test, y_pred)
│    │
│    ├─── accuracy_score()
│    ├─── precision_score()
│    ├─── recall_score()
│    ├─── f1_score()
│    └─── Returns: metrics_dict
│
├─── generate_confusion_matrix(y_test, y_pred)
│    └─── Returns: confusion_matrix (2x2 array)
│
├─── plot_confusion_matrix(cm, 'results/confusion_matrix.png')
│    └─── seaborn.heatmap() + plt.savefig()
│
└─── save_metrics(metrics_dict, 'results/metrics.json')
     └─── json.dump()
```

## Reusability Pattern

### CLI Tool Usage
```python
# cli/predict.py
from src.train import load_model
from src.feature_engineering import load_vectorizer

vectorizer = load_vectorizer('models/tfidf_vectorizer.pkl')
model = load_model('models/nb_model.pkl')

text = input("Enter message: ")
features = vectorizer.transform([text])
prediction = model.predict(features)[0]
print(f"Prediction: {'SPAM' if prediction == 1 else 'HAM'}")
```

### Streamlit App Usage
```python
# streamlit_app/app.py
import streamlit as st
from src.train import load_model
from src.feature_engineering import load_vectorizer
from src.evaluate import calculate_metrics, plot_confusion_matrix

@st.cache_resource
def load_artifacts():
    model = load_model('models/nb_model.pkl')
    vectorizer = load_vectorizer('models/tfidf_vectorizer.pkl')
    return model, vectorizer

model, vectorizer = load_artifacts()

text = st.text_input("Enter SMS message:")
if st.button("Classify"):
    features = vectorizer.transform([text])
    pred = model.predict(features)[0]
    st.write(f"Prediction: {'🚨 SPAM' if pred == 1 else '✅ HAM'}")
```

## Configuration Flow

```
┌────────────────────────────────────────────────┐
│           Configuration Constants               │
├────────────────────────────────────────────────┤
│  RANDOM_STATE = 42                             │
│  TEST_SIZE = 0.2                               │
│  MAX_FEATURES = 5000                           │
│  NGRAM_RANGE = (1, 2)                          │
│  MIN_DF = 2                                    │
│  MODEL_DIR = "models/"                         │
│  RESULTS_DIR = "results/"                      │
└────────────────┬───────────────────────────────┘
                 │
                 ├─────────────┬─────────────┬───────────────┐
                 ▼             ▼             ▼               ▼
         [preprocessing]  [features]    [training]    [evaluation]
         
         Uses:            Uses:         Uses:         Uses:
         • TEST_SIZE      • MAX_FEAT    • RANDOM_     • RESULTS_DIR
         • RANDOM_STATE   • NGRAM       • MODEL_DIR   
                         • MIN_DF
```

## Error Handling Flow

```
Try: Load Data
├─ FileNotFoundError → "Dataset not found at {path}"
├─ ValueError → "Invalid CSV format (expected 2 columns)"
└─ Success → Continue to preprocessing

Try: Preprocessing
├─ ValueError → "Null values detected in rows: {rows}"
├─ ValueError → "Insufficient data (<100 samples)"
└─ Success → Continue to feature engineering

Try: Feature Engineering
├─ ValueError → "Empty text after cleaning"
└─ Success → Continue to training

Try: Model Training
├─ ValueError → "Feature/label shape mismatch"
├─ ConvergenceWarning → "Model may not have converged, increase max_iter"
└─ Success → Save model and evaluate

Try: Evaluation
├─ AssertionError → "Accuracy < 80%, model unacceptable"
├─ Warning → "Accuracy < 90%, model below target"
└─ Success → Save metrics and visualizations
```

## Performance Expectations

| Operation | Time | Memory |
|-----------|------|--------|
| Load CSV (~5500 rows) | <100ms | ~5MB |
| Text cleaning | ~200ms | ~10MB |
| TF-IDF fit_transform | ~500ms | ~50MB |
| Naive Bayes training | ~50ms | ~10MB |
| Logistic Regression training | ~300ms | ~20MB |
| Prediction (single) | <1ms | minimal |
| Prediction (1000 samples) | ~50ms | ~5MB |
| Save model (joblib) | ~50ms | 2-5MB disk |
| Load model (joblib) | ~30ms | ~5MB |
| **Total pipeline (end-to-end)** | **~2-3 seconds** | **~100MB peak** |

## Directory Structure (After Implementation)

```
HW3/
├── data/
│   └── sms_spam_no_header.csv         # Input dataset
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py               # Data loading & cleaning
│   ├── feature_engineering.py         # TF-IDF vectorization
│   ├── train.py                       # Model training
│   └── evaluate.py                    # Metrics & visualization
│
├── models/
│   ├── naive_bayes_model_20251117.pkl       # Trained model
│   └── tfidf_vectorizer_20251117.pkl        # Fitted vectorizer
│
├── results/
│   ├── metrics.json                   # Performance metrics
│   ├── confusion_matrix.png           # Visualization
│   └── classification_report.txt      # Detailed report
│
├── openspec/
│   └── changes/spam-pipeline-core/    # This change proposal
│
└── requirements.txt                   # Dependencies
```
