# spam-pipeline-core Change Proposal

**Status**: Pending Approval  
**Created**: 2025-11-17  
**Change ID**: `spam-pipeline-core`

## Quick Overview

This change proposal introduces the complete machine learning pipeline for SMS spam classification (Homework 3). It establishes three new capabilities: data preprocessing, model training, and model evaluation.

## What's Included

### 📄 Files in This Change
- **proposal.md** - High-level summary of the change, why it's needed, and impact
- **tasks.md** - Step-by-step implementation checklist (45 tasks organized in 9 sections)
- **specs/** - Detailed requirements for each capability:
  - `preprocessing/spec.md` - Data loading, cleaning, TF-IDF vectorization (7 requirements, 24 scenarios)
  - `model-training/spec.md` - Model training, persistence, configuration (7 requirements, 22 scenarios)
  - `evaluation/spec.md` - Metrics calculation, confusion matrix, reporting (8 requirements, 26 scenarios)

### 🎯 Capabilities Introduced
1. **Data Preprocessing** - Load CSV, clean text, encode labels, train/test split, TF-IDF
2. **Model Training** - Train Naive Bayes and/or Logistic Regression, save models
3. **Model Evaluation** - Accuracy, precision, recall, F1, confusion matrix, error analysis

### 📦 Deliverables
- `src/preprocessing.py` - Data loading and cleaning functions
- `src/feature_engineering.py` - TF-IDF vectorization
- `src/train.py` - Model training orchestration
- `src/evaluate.py` - Evaluation metrics and visualization
- `models/` - Saved model artifacts (.pkl files)
- `results/` - Metrics JSON, confusion matrices, reports
- `requirements.txt` - Python dependencies

## Implementation Approach

### Phase 1: Foundation (Tasks 1-2)
Set up project structure and install dependencies

### Phase 2: Data Pipeline (Tasks 2-3)
Build preprocessing and feature engineering modules

### Phase 3: Model Training (Task 4)
Implement model training with Naive Bayes baseline

### Phase 4: Evaluation (Task 5)
Create comprehensive evaluation framework

### Phase 5: Integration (Task 6)
Build end-to-end training script

### Phase 6: Validation (Tasks 7-9)
Test, document, and ensure code quality

## Key Design Decisions

### Model Selection
- **Baseline**: Multinomial Naive Bayes (fast, interpretable, excellent for text)
- **Alternative**: Logistic Regression (more robust, handles imbalanced data well)
- Both models support the same evaluation interface

### Feature Engineering
- **TF-IDF with bigrams** (ngram_range=(1,2)) to capture some context
- **max_features=5000** to balance performance and dimensionality
- **min_df=2** to filter noise from rare words

### Performance Target
- **Minimum**: 95% accuracy on test set
- **Warning threshold**: 90% accuracy
- **Error threshold**: 80% accuracy (blocks deployment)

### Reusability
All functions are designed as importable modules:
```python
from src.preprocessing import load_data, split_data
from src.feature_engineering import create_tfidf_features
from src.train import train_model, save_model
from src.evaluate import calculate_metrics, plot_confusion_matrix
```

## Success Criteria

✅ Pipeline loads `sms_spam_no_header.csv` successfully  
✅ Model achieves ≥95% test accuracy  
✅ Confusion matrix shows balanced performance (no severe class bias)  
✅ All artifacts saved to `models/` directory  
✅ Metrics persisted to `results/metrics.json`  
✅ Functions can be imported by CLI and Streamlit apps  
✅ Code passes PEP 8 linting  
✅ All 45 tasks completed and checked off  

## How to Review This Proposal

1. **Read** `proposal.md` for high-level context
2. **Scan** `tasks.md` to understand implementation scope
3. **Deep-dive** into relevant specs:
   - `specs/preprocessing/spec.md` if focused on data pipeline
   - `specs/model-training/spec.md` if focused on ML models
   - `specs/evaluation/spec.md` if focused on metrics/reporting
4. **Check scenarios** - Each requirement has concrete scenarios defining acceptance criteria
5. **Validate** - Run `openspec validate spam-pipeline-core --strict` (if openspec CLI available)

## Dependencies

### Python Packages (requirements.txt)
```
scikit-learn>=1.0.0
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
seaborn>=0.11.0
joblib>=1.1.0
```

### External Data
- `data/sms_spam_no_header.csv` (Chapter 3 dataset) must be present

### Python Version
- Python 3.8 or higher required

## Next Steps

1. **Review and approve** this change proposal
2. **Assign implementation** to developer
3. **Track progress** via tasks.md checklist
4. **Validate completion** - All 45 tasks marked `[x]`
5. **Archive** - After deployment, move to `openspec/changes/archive/2025-11-17-spam-pipeline-core/`

## Questions or Concerns?

- **Scope too large?** Can split into smaller incremental changes
- **Different model needed?** Spec supports both NB and LR, can add SVM later
- **Feature engineering concerns?** TF-IDF params are configurable
- **Performance targets unclear?** See evaluation/spec.md Requirement: Performance Validation

---

**Ready for approval** ✓  
All requirements have scenarios. All scenarios follow OpenSpec format. Tasks are concrete and testable.
