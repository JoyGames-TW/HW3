# Change: Core SMS Spam Classification Pipeline

## Why

This change implements the foundational machine learning pipeline for Homework 3's SMS spam classification task. Currently, no implementation exists. We need a complete, reusable pipeline that handles data preprocessing, feature extraction, model training, evaluation, and artifact persistence to enable both CLI and Streamlit interfaces.

## What Changes

This change introduces three new capabilities to the system:

- **Data Preprocessing**: Load `sms_spam_no_header.csv`, clean text data, encode labels (ham→0, spam→1), split into train/test sets, and apply TF-IDF vectorization for feature extraction
- **Model Training**: Train at least one classification model (Multinomial Naive Bayes or Logistic Regression) on the preprocessed data with configurable hyperparameters
- **Model Evaluation**: Compute classification metrics (accuracy, precision, recall, F1-score) and generate confusion matrix for performance analysis
- **Artifact Persistence**: Save trained models and TF-IDF vectorizer to disk using joblib for reuse in prediction workflows
- **Reusable Functions**: Provide clean API functions that can be imported by CLI tools and Streamlit applications

## Impact

### Affected Specs
- **NEW**: `specs/preprocessing/spec.md` - Data loading, cleaning, and feature engineering
- **NEW**: `specs/model-training/spec.md` - Model training and hyperparameter configuration
- **NEW**: `specs/evaluation/spec.md` - Metrics computation and visualization

### Affected Code
- **NEW**: `src/preprocessing.py` - Data loading, text cleaning, label encoding
- **NEW**: `src/feature_engineering.py` - TF-IDF vectorization and feature extraction
- **NEW**: `src/train.py` - Model training script with configuration
- **NEW**: `src/evaluate.py` - Evaluation metrics and confusion matrix generation
- **NEW**: `data/sms_spam_no_header.csv` - Input dataset (to be placed)
- **NEW**: `models/` - Directory for saved model artifacts
- **NEW**: `requirements.txt` - Python dependencies

### Dependencies
- scikit-learn >= 1.0.0
- pandas >= 1.3.0
- numpy >= 1.21.0
- matplotlib >= 3.4.0
- seaborn >= 0.11.0
- joblib >= 1.1.0

### Success Criteria
- Pipeline successfully loads and preprocesses `sms_spam_no_header.csv`
- Model achieves ≥95% accuracy on test set
- All artifacts (model, vectorizer) saved to `models/` directory
- Evaluation produces standard classification metrics
- Functions can be imported and used by external scripts
