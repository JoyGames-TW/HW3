# Evaluation Capability

## ADDED Requirements

### Requirement: Classification Metrics
The system SHALL compute standard classification metrics for model evaluation.

#### Scenario: Calculate accuracy
- **WHEN** `calculate_metrics()` is called with predictions and true labels
- **THEN** compute accuracy as (correct predictions / total predictions)
- **AND** return accuracy as float between 0.0 and 1.0

#### Scenario: Calculate precision
- **WHEN** precision is computed for spam class
- **THEN** calculate as (true positives / (true positives + false positives))
- **AND** handle division by zero (return 0.0 if no positive predictions)

#### Scenario: Calculate recall
- **WHEN** recall is computed for spam class
- **THEN** calculate as (true positives / (true positives + false negatives))
- **AND** handle division by zero (return 0.0 if no positive labels)

#### Scenario: Calculate F1-score
- **WHEN** F1-score is computed
- **THEN** calculate as harmonic mean of precision and recall
- **AND** formula: 2 * (precision * recall) / (precision + recall)
- **AND** handle case where precision + recall = 0

#### Scenario: Return metrics dictionary
- **WHEN** `calculate_metrics()` completes
- **THEN** return dictionary with keys: 'accuracy', 'precision', 'recall', 'f1_score'
- **AND** all values SHALL be numeric (float)

### Requirement: Confusion Matrix
The system SHALL generate confusion matrix for detailed error analysis.

#### Scenario: Compute confusion matrix
- **WHEN** `generate_confusion_matrix()` is called with predictions and true labels
- **THEN** return 2x2 numpy array with format:
  ```
  [[TN, FP],
   [FN, TP]]
  ```
- **AND** where TN=True Negatives, FP=False Positives, FN=False Negatives, TP=True Positives

#### Scenario: Visualize confusion matrix
- **WHEN** `plot_confusion_matrix()` is called with confusion matrix
- **THEN** create heatmap using seaborn
- **AND** annotate cells with counts
- **AND** label axes as "Predicted" and "Actual"
- **AND** label classes as "Ham (0)" and "Spam (1)"
- **AND** save figure to `results/confusion_matrix.png`

#### Scenario: Handle binary classification only
- **WHEN** labels contain more than 2 unique values
- **THEN** raise ValueError indicating binary classification requirement

### Requirement: Classification Report
The system SHALL generate comprehensive classification report using scikit-learn.

#### Scenario: Generate detailed report
- **WHEN** `generate_classification_report()` is called
- **THEN** use sklearn.metrics.classification_report
- **AND** include metrics for both classes (ham and spam)
- **AND** include support (number of samples per class)
- **AND** return as formatted string

#### Scenario: Save report to file
- **WHEN** `save_classification_report()` is called with report string
- **THEN** save to `results/classification_report.txt`
- **AND** include timestamp in file
- **AND** append model type information

### Requirement: Metrics Persistence
The system SHALL save evaluation metrics for record-keeping and comparison.

#### Scenario: Save metrics to JSON
- **WHEN** `save_metrics()` is called with metrics dictionary
- **THEN** save to `results/metrics.json`
- **AND** include timestamp field
- **AND** include model type field
- **AND** format with indentation for readability

#### Scenario: Append to metrics history
- **WHEN** `results/metrics.json` already exists
- **THEN** load existing metrics
- **AND** append new metrics to list
- **AND** save updated list (enables model comparison over time)

#### Scenario: Include metadata
- **WHEN** saving metrics
- **THEN** include additional fields:
  - `timestamp`: ISO format datetime
  - `model_type`: string (e.g., "naive_bayes")
  - `dataset_size`: number of test samples
  - `train_test_ratio`: split ratio used

### Requirement: Performance Validation
The system SHALL validate that model meets minimum performance thresholds.

#### Scenario: Check minimum accuracy
- **WHEN** model accuracy is computed
- **THEN** warn if accuracy < 0.90 (90%)
- **AND** raise error if accuracy < 0.80 (80%)

#### Scenario: Check for overfitting
- **WHEN** both training and test metrics are available
- **THEN** compute gap: (train_accuracy - test_accuracy)
- **AND** warn if gap > 0.05 (5% difference indicates potential overfitting)

#### Scenario: Validate balanced performance
- **WHEN** precision and recall are computed
- **THEN** warn if |precision - recall| > 0.20
- **AND** suggest this indicates imbalanced performance

### Requirement: Evaluation Summary
The system SHALL provide human-readable summary of model performance.

#### Scenario: Print evaluation summary
- **WHEN** `print_evaluation_summary()` is called with metrics
- **THEN** display formatted output including:
  - Model type
  - Dataset size (test samples)
  - Accuracy (as percentage)
  - Precision, Recall, F1-Score (as percentages)
  - Confusion matrix breakdown
- **AND** use clear formatting with section headers

#### Scenario: Highlight best metric
- **WHEN** multiple models are evaluated
- **THEN** indicate which model achieved highest accuracy
- **AND** indicate which achieved best F1-score

### Requirement: Cross-Validation Support (Optional)
The system MAY support k-fold cross-validation for robust evaluation.

#### Scenario: Perform 5-fold CV
- **WHEN** `cross_validate_model()` is called with k=5
- **THEN** perform 5-fold cross-validation
- **AND** return array of scores for each fold
- **AND** compute mean and std deviation
- **AND** log results for each fold

### Requirement: Error Analysis
The system SHALL provide tools for analyzing misclassified samples.

#### Scenario: Extract false positives
- **WHEN** `get_misclassified_samples()` is called with error_type='false_positive'
- **THEN** return DataFrame of samples predicted as spam but actually ham
- **AND** include columns: text, true_label, predicted_label, prediction_probability

#### Scenario: Extract false negatives
- **WHEN** `get_misclassified_samples()` is called with error_type='false_negative'
- **THEN** return DataFrame of samples predicted as ham but actually spam

#### Scenario: Sample inspection
- **WHEN** misclassified samples are extracted
- **THEN** provide option to save first N samples to text file for manual review
- **AND** include prediction confidence scores
