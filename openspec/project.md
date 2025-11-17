# Project Context

## Purpose
**Homework 3 – Email/SMS Spam Classification**

This project implements a machine learning pipeline for binary spam classification using the SMS Spam Collection dataset (`sms_spam_no_header.csv` from Chapter 3). The system classifies text messages as either spam or ham (legitimate messages).

### Goals
- Build a robust text classification pipeline using scikit-learn
- Implement preprocessing for SMS/email text data
- Train and evaluate multiple ML models (Naive Bayes, SVM, Logistic Regression)
- Provide both CLI and web-based interfaces for predictions
- Achieve high accuracy and interpretability for spam detection

### Scope
- Single dataset focus: `sms_spam_no_header.csv` (Chapter 3 dataset)
- Binary classification: spam (1) vs ham (0)
- Feature engineering: TF-IDF vectorization with n-grams
- Model persistence for deployment
- Interactive Streamlit dashboard for model evaluation and prediction

## Dataset Details

### Source
- **File**: `sms_spam_no_header.csv` (Chapter 3 dataset)
- **Format**: CSV with two columns (no header)
  - Column 1: Label (`ham` or `spam`)
  - Column 2: Text message content

### Label Encoding
- `ham`: Legitimate message (label = 0)
- `spam`: Spam message (label = 1)

### Characteristics
- Imbalanced dataset (more ham than spam)
- Variable message lengths
- Contains informal language, abbreviations, and special characters
- Real-world SMS messages in English

## ML Pipeline

### 1. Data Preprocessing
```
Raw CSV → Load Data → Label Encoding → Text Cleaning → Train/Test Split
```

**Steps**:
- Load CSV without header (columns: label, text)
- Encode labels: `ham` → 0, `spam` → 1
- Text cleaning:
  - Lowercase conversion
  - Remove special characters (optional, preserving punctuation context)
  - Remove extra whitespace
- Train/test split (80/20 or 70/30)

### 2. Feature Engineering
```
Cleaned Text → TF-IDF Vectorization → Feature Matrix
```

**TF-IDF Configuration**:
- `max_features`: 3000-5000 (most informative terms)
- `ngram_range`: (1, 2) for unigrams and bigrams
- `min_df`: 2-5 (ignore rare terms)
- `max_df`: 0.8-0.9 (ignore too common terms)
- `stop_words`: 'english' (optional, test with/without)

### 3. Model Training
**Candidate Models**:
- **Multinomial Naive Bayes**: Baseline for text classification
- **Support Vector Machine (LinearSVC)**: Linear decision boundary
- **Logistic Regression**: Probabilistic classification with regularization

**Training Process**:
- Fit each model on training data
- Hyperparameter tuning via GridSearchCV or manual experimentation
- Cross-validation for model selection

### 4. Model Evaluation
**Metrics**:
- Accuracy: Overall correctness
- Precision: Spam detection accuracy (minimize false positives)
- Recall: Spam capture rate (minimize false negatives)
- F1-Score: Harmonic mean of precision and recall
- Confusion Matrix: Visual breakdown of predictions

**Evaluation Priority**:
- High precision preferred (avoid marking legitimate messages as spam)
- Balance between precision and recall

### 5. Model Persistence
- Save trained models using `joblib` or `pickle`
- Save TF-IDF vectorizer for consistent preprocessing
- Store in `models/` directory with timestamps or version info

### 6. Prediction Interface

#### CLI Tool
```
python predict.py --text "Your message here"
python predict.py --file input.txt
```

**Features**:
- Single message prediction
- Batch prediction from file
- Display prediction label and confidence score

#### Streamlit Dashboard
```
streamlit run app.py
```

**Features**:
- Model performance metrics display
- Interactive text input for real-time prediction
- Batch file upload for multiple predictions
- Visualization of model comparison (accuracy, precision, recall)
- Confusion matrix heatmap
- Feature importance/word cloud (optional)

## Tech Stack

### Core Technologies
- **Python**: 3.8+ (primary language)
- **scikit-learn**: ML models, preprocessing, evaluation
- **pandas**: Data manipulation and CSV handling
- **numpy**: Numerical operations
- **matplotlib/seaborn**: Visualization for evaluation
- **Streamlit**: Web-based interactive dashboard
- **joblib/pickle**: Model serialization

### Development Tools
- **Jupyter Notebook** (optional): Exploratory data analysis
- **Git**: Version control
- **VS Code**: Primary IDE

### Key Libraries
```python
scikit-learn>=1.0.0  # ML pipeline
pandas>=1.3.0        # Data handling
numpy>=1.21.0        # Numerical ops
streamlit>=1.20.0    # Web UI
matplotlib>=3.4.0    # Plotting
seaborn>=0.11.0      # Statistical viz
joblib>=1.1.0        # Model persistence
```

## Target Directory Structure

```
HW3/
├── data/
│   ├── sms_spam_no_header.csv          # Original dataset
│   └── processed/                       # Processed data (optional)
│       ├── train.csv
│       └── test.csv
├── models/
│   ├── naive_bayes_model.pkl           # Trained NB model
│   ├── svm_model.pkl                   # Trained SVM model
│   ├── logistic_model.pkl              # Trained LR model
│   └── tfidf_vectorizer.pkl            # TF-IDF vectorizer
├── notebooks/
│   ├── 01_eda.ipynb                    # Exploratory data analysis
│   ├── 02_preprocessing.ipynb          # Data preprocessing experiments
│   └── 03_model_training.ipynb         # Model training and tuning
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                # Data loading and cleaning
│   ├── feature_engineering.py          # TF-IDF vectorization
│   ├── train.py                        # Model training script
│   ├── evaluate.py                     # Model evaluation utilities
│   └── predict.py                      # Prediction functions
├── cli/
│   └── predict.py                      # CLI prediction tool
├── streamlit_app/
│   ├── app.py                          # Main Streamlit application
│   ├── components/                     # UI components
│   │   ├── model_metrics.py
│   │   ├── prediction_input.py
│   │   └── visualizations.py
│   └── utils/
│       └── model_loader.py             # Model loading utilities
├── tests/                              # Unit tests (optional)
│   ├── test_preprocessing.py
│   ├── test_features.py
│   └── test_models.py
├── results/                            # Evaluation results
│   ├── metrics.json                    # Model performance metrics
│   ├── confusion_matrices/             # Confusion matrix images
│   └── model_comparison.png            # Comparison charts
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git ignore patterns
└── openspec/                           # OpenSpec documentation
    ├── AGENTS.md
    ├── project.md
    └── specs/
```

## Coding Conventions

### Code Style
- **PEP 8**: Follow Python standard style guide
- **Line length**: Maximum 88 characters (Black formatter compatible)
- **Imports**: Organized in three blocks (standard lib, third-party, local)
- **Docstrings**: Google-style docstrings for all functions and classes
- **Type hints**: Use for function signatures where appropriate

**Example**:
```python
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(filepath: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Load and prepare spam classification dataset.
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        Tuple of (features, labels)
    """
    df = pd.read_csv(filepath, names=['label', 'text'])
    return df['text'], df['label'].map({'ham': 0, 'spam': 1})
```

### Naming Conventions
- **Variables/Functions**: `snake_case` (e.g., `tfidf_vectorizer`, `train_model()`)
- **Classes**: `PascalCase` (e.g., `SpamClassifier`, `TextPreprocessor`)
- **Constants**: `UPPER_SNAKE_CASE` (e.g., `MAX_FEATURES`, `TRAIN_SIZE`)
- **Private methods**: Prefix with `_` (e.g., `_clean_text()`)

### Function Design
- **Single responsibility**: Each function does one thing well
- **Pure functions**: Prefer functions without side effects
- **Error handling**: Use try-except with specific exceptions
- **Return values**: Clear, consistent return types

### File Organization
- **Imports at top**: Standard library → third-party → local
- **Constants after imports**: Global configuration values
- **Classes and functions**: Logically grouped
- **Main execution**: Use `if __name__ == "__main__":` guard

### Model Training Conventions
```python
# Random state for reproducibility
RANDOM_STATE = 42

# Train/test split ratio
TEST_SIZE = 0.2

# TF-IDF parameters
MAX_FEATURES = 5000
NGRAM_RANGE = (1, 2)

# Model save path
MODEL_DIR = "models/"
```

### Streamlit Conventions
- **Page config**: Set at the top of app.py
- **Caching**: Use `@st.cache_data` for data loading, `@st.cache_resource` for models
- **Layout**: Use columns for side-by-side display
- **Session state**: For maintaining state across reruns
- **Error handling**: User-friendly error messages with `st.error()`

**Example**:
```python
import streamlit as st

st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="📧",
    layout="wide"
)

@st.cache_resource
def load_model(model_path: str):
    """Load trained model with caching."""
    return joblib.load(model_path)
```

### Testing Conventions
- **Test files**: Mirror source structure with `test_` prefix
- **Test functions**: Descriptive names starting with `test_`
- **Assertions**: Clear assertion messages
- **Fixtures**: Use for common test data setup

### Git Workflow
- **Branch naming**: `feature/description`, `fix/description`, `docs/description`
- **Commits**: Imperative mood, concise (e.g., "Add TF-IDF vectorization")
- **Commit frequency**: Logical units of work
- **.gitignore**: Exclude `models/*.pkl`, `data/processed/`, `__pycache__/`, `.ipynb_checkpoints/`

## Domain Context

### Text Classification Fundamentals
- **Bag of Words**: Text representation ignoring word order
- **TF-IDF**: Term Frequency-Inverse Document Frequency weighting
  - TF: How often a term appears in a document
  - IDF: How unique a term is across all documents
  - Higher weight for terms that are frequent locally but rare globally
- **N-grams**: Contiguous sequences of n words (captures some context)

### Spam Detection Domain
- **Spam characteristics**: Often contains urgency, money, links, promotional language
- **Ham characteristics**: Personal, conversational, context-specific
- **Common spam words**: "free", "win", "call", "claim", "urgent", "prize"
- **Evaluation priority**: Precision > Recall (false positives more costly)

### Performance Expectations
- **Baseline accuracy**: ~95%+ achievable with Naive Bayes
- **Production target**: 97%+ accuracy with balanced precision/recall
- **Model size**: Small enough for local deployment (<10MB)

## Important Constraints

### Technical Constraints
- **Python version**: 3.8 or higher required
- **Memory**: Dataset fits in memory (small dataset, ~5000 messages)
- **Model size**: Keep models lightweight for easy deployment
- **Processing time**: Predictions should be near-instantaneous (<100ms)

### Data Constraints
- **No external data**: Use only the provided `sms_spam_no_header.csv`
- **No header row**: CSV has no column names
- **Fixed format**: Two columns (label, text)
- **Encoding**: Assume UTF-8 encoding

### Deployment Constraints
- **Local execution**: Streamlit runs locally (not cloud deployment required)
- **Standalone**: Should work without internet after dependencies installed
- **Cross-platform**: Windows, macOS, Linux compatible

## External Dependencies

### Dataset
- **Source**: Chapter 3 course materials
- **File**: `sms_spam_no_header.csv`
- **License**: Educational use
- **Updates**: Static dataset, no external API calls

### Libraries
- All dependencies installed via `pip` from PyPI
- No proprietary or licensed ML libraries required
- Open-source stack only (scikit-learn, pandas, Streamlit)

### Resources
- **Scikit-learn documentation**: https://scikit-learn.org/
- **Streamlit documentation**: https://docs.streamlit.io/
- **TF-IDF tutorial**: Scikit-learn text feature extraction guide
- **Spam detection best practices**: Academic papers on text classification
