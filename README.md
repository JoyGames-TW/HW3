# SMS Spam Classification

> Machine learning pipeline for binary spam classification using TF-IDF and scikit-learn

## 📋 Project Overview

This project implements a complete machine learning pipeline for classifying SMS messages as spam or ham (legitimate). The implementation follows the specifications in Homework 3, using the `sms_spam_no_header.csv` dataset.

### Features

- ✅ **Complete ML Pipeline**: Data loading → Preprocessing → Feature engineering → Training → Evaluation
- ✅ **Multiple Models**: Multinomial Naive Bayes and Logistic Regression
- ✅ **TF-IDF Features**: Advanced text vectorization with unigrams and bigrams
- ✅ **Comprehensive Metrics**: Accuracy, precision, recall, F1-score, confusion matrix
- ✅ **Model Persistence**: Save and load trained models and vectorizers
- ✅ **Interactive Web UI**: Streamlit application for real-time spam detection
- ✅ **Reproducible**: Fixed random seeds for consistent results
- ✅ **Well-Documented**: Google-style docstrings and type hints

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or navigate to the project directory**:
   ```bash
   cd HW3
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Place the dataset**:
   - Ensure `sms_spam_no_header.csv` is in the `data/` directory
   - Expected format: 2 columns (label, text) without header row

### Training a Model

**Basic usage (Naive Bayes)**:
```bash
python train_pipeline.py --data data/sms_spam_no_header.csv
```

**Logistic Regression**:
```bash
python train_pipeline.py --model logistic_regression
```

**Custom parameters**:
```bash
python train_pipeline.py --model naive_bayes --test-size 0.3 --max-features 3000 --alpha 0.5
```

### Running the Streamlit Web App

**Launch the interactive web interface**:
```bash
streamlit run src/ui/streamlit_app.py
```

Or use the launcher script:
```bash
python run_streamlit.py
```

The app will open in your browser at `http://localhost:8501`

**Features**:
- 📧 Real-time SMS spam detection
- 📊 Model performance metrics display
- 🎯 Confidence score visualization
- 💡 Pre-loaded example messages
- 📈 Confusion matrix display

See [STREAMLIT_GUIDE.md](STREAMLIT_GUIDE.md) for detailed usage instructions.

### Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--data` | str | `data/sms_spam_no_header.csv` | Path to dataset |
| `--model` | str | `naive_bayes` | Model type (`naive_bayes` or `logistic_regression`) |
| `--test-size` | float | `0.2` | Test set proportion (0.0-1.0) |
| `--random-state` | int | `42` | Random seed for reproducibility |
| `--max-features` | int | `5000` | Maximum TF-IDF features |
| `--alpha` | float | `1.0` | Smoothing parameter (Naive Bayes only) |
| `--C` | float | `1.0` | Inverse regularization (Logistic Regression only) |

## 📁 Project Structure

```
HW3/
├── data/
│   └── sms_spam_no_header.csv         # Input dataset (not included)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py               # Data loading & cleaning
│   ├── feature_engineering.py         # TF-IDF vectorization
│   ├── train.py                       # Model training
│   ├── evaluate.py                    # Metrics & visualization
│   └── ui/
│       ├── __init__.py
│       └── streamlit_app.py           # Streamlit web application
├── models/
│   ├── naive_bayes_model_*.pkl        # Saved models
│   └── tfidf_vectorizer.pkl           # Saved vectorizer
├── results/
│   ├── metrics.json                   # Performance metrics
│   ├── confusion_matrix.png           # Visualization
│   └── classification_report.txt      # Detailed report
├── openspec/                          # OpenSpec documentation
├── train_pipeline.py                  # Main training script
├── run_streamlit.py                   # Streamlit launcher
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
└── STREAMLIT_GUIDE.md                 # Streamlit usage guide
```

## 🔧 Module API

### Preprocessing (`src/preprocessing.py`)

```python
from src.preprocessing import load_data, encode_labels, clean_texts, split_data

# Load data
texts, labels = load_data('data/sms_spam_no_header.csv')

# Encode labels (ham→0, spam→1)
y = encode_labels(labels)

# Clean texts
X = clean_texts(texts)

# Split data
X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
```

### Feature Engineering (`src/feature_engineering.py`)

```python
from src.feature_engineering import create_tfidf_features, save_vectorizer, load_vectorizer

# Create TF-IDF features
X_train_tfidf, X_test_tfidf, vectorizer = create_tfidf_features(
    X_train.tolist(),
    X_test.tolist(),
    max_features=5000
)

# Save/load vectorizer
save_vectorizer(vectorizer, 'models/tfidf_vectorizer.pkl')
vectorizer = load_vectorizer('models/tfidf_vectorizer.pkl')
```

### Model Training (`src/train.py`)

```python
from src.train import train_model, save_model, load_model

# Train model
model = train_model(
    X_train_tfidf,
    y_train,
    model_type='naive_bayes',  # or 'logistic_regression'
    random_state=42
)

# Save/load model
save_model(model, model_type='naive_bayes')
model = load_model('models/naive_bayes_model_*.pkl')
```

### Evaluation (`src/evaluate.py`)

```python
from src.evaluate import (
    calculate_metrics,
    generate_confusion_matrix,
    plot_confusion_matrix,
    print_evaluation_summary
)

# Make predictions
y_pred = model.predict(X_test_tfidf)

# Calculate metrics
metrics = calculate_metrics(y_test, y_pred)
# Returns: {'accuracy': 0.98, 'precision': 0.95, 'recall': 0.92, 'f1_score': 0.93}

# Confusion matrix
cm = generate_confusion_matrix(y_test, y_pred)
plot_confusion_matrix(cm, 'results/confusion_matrix.png')

# Print summary
print_evaluation_summary(metrics, cm, model_type='Naive Bayes', dataset_size=len(y_test))
```

## 📊 Expected Performance

### Performance Targets

| Metric | Target | Typical Result |
|--------|--------|----------------|
| **Accuracy** | ≥95% | 97-98% |
| **Precision** | ≥90% | 95-97% |
| **Recall** | ≥90% | 92-95% |
| **F1-Score** | ≥92% | 94-96% |

### Model Comparison

| Model | Training Time | Accuracy | Pros | Cons |
|-------|---------------|----------|------|------|
| **Naive Bayes** | ~50ms | 97-98% | Fast, simple, interpretable | Assumes feature independence |
| **Logistic Regression** | ~300ms | 97-98% | More robust, handles imbalance well | Slower training |

## 🧪 Testing the Pipeline

### Manual Testing

1. **Load modules**:
   ```python
   from src.preprocessing import load_data
   from src.train import load_model
   from src.feature_engineering import load_vectorizer
   
   # Load artifacts
   model = load_model('models/naive_bayes_model_*.pkl')
   vectorizer = load_vectorizer('models/tfidf_vectorizer.pkl')
   ```

2. **Test prediction**:
   ```python
   # Single prediction
   text = "Congratulations! You've won a free prize. Call now!"
   features = vectorizer.transform([text])
   prediction = model.predict(features)[0]
   print("SPAM" if prediction == 1 else "HAM")
   ```

### Verify Import Functionality

```python
# Test that all functions can be imported
from src.preprocessing import load_data, encode_labels, clean_texts, split_data
from src.feature_engineering import create_tfidf_features, save_vectorizer
from src.train import train_model, save_model
from src.evaluate import calculate_metrics, plot_confusion_matrix

print("✅ All imports successful!")
```

## 📈 Output Files

After running `train_pipeline.py`, the following files are created:

### Models Directory
- `naive_bayes_model_YYYYMMDD_HHMMSS.pkl` - Trained classifier
- `tfidf_vectorizer.pkl` - Fitted TF-IDF vectorizer

### Results Directory
- `metrics.json` - Performance metrics with metadata
- `confusion_matrix.png` - Heatmap visualization
- `classification_report.txt` - Detailed per-class metrics

### Example `metrics.json`

```json
[
  {
    "timestamp": "2025-11-17T15:30:00",
    "model_type": "naive_bayes",
    "dataset_size": 1115,
    "train_test_ratio": 0.2,
    "metrics": {
      "accuracy": 0.9776,
      "precision": 0.9545,
      "recall": 0.9211,
      "f1_score": 0.9375
    }
  }
]
```

## 🛠️ Development

### Code Style
- **PEP 8** compliant
- **Type hints** on function signatures
- **Google-style docstrings**
- Line length: 88 characters (Black compatible)

### Adding New Models

To add a new classifier:

1. **Implement in `src/train.py`**:
   ```python
   def train_svm(X_train, y_train, C=1.0):
       from sklearn.svm import LinearSVC
       model = LinearSVC(C=C, random_state=42)
       model.fit(X_train, y_train)
       return model
   ```

2. **Update `train_model()` function**:
   ```python
   elif model_type == 'svm':
       model = train_svm(X_train, y_train, C=kwargs.get('C', 1.0))
   ```

3. **Add CLI argument** in `train_pipeline.py`

## 🐛 Troubleshooting

### Common Issues

**Issue**: `FileNotFoundError: Dataset not found`
- **Solution**: Ensure `sms_spam_no_header.csv` is in `data/` directory

**Issue**: `ValueError: Insufficient data`
- **Solution**: Dataset must have at least 100 samples

**Issue**: `ImportError: No module named 'sklearn'`
- **Solution**: Run `pip install -r requirements.txt`

**Issue**: Low accuracy (<90%)
- **Solution**: Check data quality, try different model or hyperparameters

**Issue**: Convergence warning (Logistic Regression)
- **Solution**: Increase `--max-iter` or adjust `--C` parameter

## 📚 References

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [TF-IDF Explanation](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting)
- [Naive Bayes for Text](https://scikit-learn.org/stable/modules/naive_bayes.html#multinomial-naive-bayes)

## 📝 License

Educational use for Homework 3.

## 👤 Author

AI-generated implementation following OpenSpec change proposal `spam-pipeline-core`.

---

**Last Updated**: 2025-11-17  
**Version**: 1.0.0
