# Implementation Tasks

## 1. Project Setup
- [ ] 1.1 Create project directory structure (`src/`, `data/`, `models/`, `results/`)
- [ ] 1.2 Create `requirements.txt` with all necessary dependencies
- [ ] 1.3 Create `.gitignore` to exclude model artifacts and data cache
- [ ] 1.4 Ensure `data/sms_spam_no_header.csv` is in place

## 2. Data Preprocessing Module
- [ ] 2.1 Implement `load_data()` in `src/preprocessing.py` to read CSV without header
- [ ] 2.2 Implement label encoding function (`ham` → 0, `spam` → 1)
- [ ] 2.3 Implement text cleaning function (lowercase, whitespace normalization)
- [ ] 2.4 Implement train/test split function with configurable ratio and random state
- [ ] 2.5 Add unit tests for preprocessing functions (optional but recommended)

## 3. Feature Engineering Module
- [ ] 3.1 Implement TF-IDF vectorization in `src/feature_engineering.py`
- [ ] 3.2 Configure TF-IDF parameters (max_features=5000, ngram_range=(1,2), min_df=2)
- [ ] 3.3 Implement fit-transform for training data
- [ ] 3.4 Implement transform for test data (using fitted vectorizer)
- [ ] 3.5 Add function to save/load TF-IDF vectorizer

## 4. Model Training Module
- [ ] 4.1 Create `src/train.py` with model training pipeline
- [ ] 4.2 Implement Multinomial Naive Bayes model training
- [ ] 4.3 Add model persistence using joblib (save to `models/`)
- [ ] 4.4 Add configuration for hyperparameters (alpha for NB, or C/penalty for LR)
- [ ] 4.5 Implement optional Logistic Regression as alternative model
- [ ] 4.6 Add timestamp or version to saved model filenames

## 5. Evaluation Module
- [ ] 5.1 Create `src/evaluate.py` with evaluation functions
- [ ] 5.2 Implement accuracy, precision, recall, F1-score calculation
- [ ] 5.3 Implement confusion matrix generation
- [ ] 5.4 Add visualization function for confusion matrix (save to `results/`)
- [ ] 5.5 Implement function to save metrics to JSON file
- [ ] 5.6 Add classification report generation (scikit-learn)

## 6. Main Training Script
- [ ] 6.1 Create end-to-end training script that orchestrates all steps
- [ ] 6.2 Add command-line arguments for configuration (test_size, random_state, model_type)
- [ ] 6.3 Implement logging to track training progress
- [ ] 6.4 Save all artifacts (model, vectorizer, metrics) with consistent naming
- [ ] 6.5 Print summary statistics after training completes

## 7. Testing & Validation
- [ ] 7.1 Run full pipeline on `sms_spam_no_header.csv`
- [ ] 7.2 Verify model achieves ≥95% accuracy on test set
- [ ] 7.3 Verify all artifacts saved correctly in `models/` directory
- [ ] 7.4 Verify metrics saved in `results/` directory
- [ ] 7.5 Test loading saved model and vectorizer for inference
- [ ] 7.6 Verify functions can be imported from other Python scripts

## 8. Documentation
- [ ] 8.1 Add docstrings to all functions (Google-style)
- [ ] 8.2 Create README.md with usage instructions
- [ ] 8.3 Document expected data format and file paths
- [ ] 8.4 Add example usage code snippets
- [ ] 8.5 Document model performance metrics

## 9. Code Quality
- [ ] 9.1 Ensure PEP 8 compliance (run linter)
- [ ] 9.2 Add type hints to function signatures
- [ ] 9.3 Handle file I/O errors gracefully
- [ ] 9.4 Add input validation for critical functions
- [ ] 9.5 Remove debug print statements, use proper logging
