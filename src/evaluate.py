"""Model evaluation module for SMS spam classification.

This module handles model evaluation, metrics calculation, and visualization.
"""

from typing import Dict, Optional
import json
import os
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def calculate_metrics(y_true, y_pred) -> Dict[str, float]:
    """Calculate classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary with accuracy, precision, recall, f1_score
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0.0),
        'recall': recall_score(y_true, y_pred, zero_division=0.0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0.0)
    }
    
    return metrics


def generate_confusion_matrix(y_true, y_pred) -> np.ndarray:
    """Generate confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        2x2 confusion matrix as numpy array [[TN, FP], [FN, TP]]
        
    Raises:
        ValueError: If not binary classification
    """
    # Validate binary classification
    unique_labels = np.unique(np.concatenate([y_true, y_pred]))
    if len(unique_labels) > 2:
        raise ValueError(
            f"Binary classification required, got {len(unique_labels)} classes"
        )
    
    cm = confusion_matrix(y_true, y_pred)
    return cm


def plot_confusion_matrix(
    cm: np.ndarray,
    save_path: str = 'results/confusion_matrix.png',
    class_names: list = None
) -> None:
    """Visualize confusion matrix as heatmap.
    
    Args:
        cm: Confusion matrix (2x2 numpy array)
        save_path: Path to save the figure
        class_names: List of class names (default: ['Ham (0)', 'Spam (1)'])
    """
    if class_names is None:
        class_names = ['Ham (0)', 'Spam (1)']
    
    # Create directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Create figure
    plt.figure(figsize=(8, 6))
    
    # Create heatmap
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Count'}
    )
    
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('Actual', fontsize=12)
    plt.xlabel('Predicted', fontsize=12)
    plt.tight_layout()
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nConfusion matrix saved to: {save_path}")


def generate_classification_report(
    y_true,
    y_pred,
    target_names: list = None
) -> str:
    """Generate comprehensive classification report.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        target_names: List of class names
        
    Returns:
        Classification report as formatted string
    """
    if target_names is None:
        target_names = ['Ham', 'Spam']
    
    report = classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        digits=4
    )
    
    return report


def save_classification_report(
    report: str,
    filepath: str = 'results/classification_report.txt',
    model_type: Optional[str] = None
) -> None:
    """Save classification report to file.
    
    Args:
        report: Classification report string
        filepath: Path to save the report
        model_type: Model type to include in report
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("SMS Spam Classification - Evaluation Report\n")
        f.write("=" * 60 + "\n\n")
        
        if model_type:
            f.write(f"Model Type: {model_type}\n")
        
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("\n" + "=" * 60 + "\n\n")
        f.write(report)
    
    print(f"Classification report saved to: {filepath}")


def save_metrics(
    metrics: Dict[str, float],
    filepath: str = 'results/metrics.json',
    model_type: Optional[str] = None,
    dataset_size: Optional[int] = None,
    train_test_ratio: Optional[float] = None,
    append: bool = True
) -> None:
    """Save evaluation metrics to JSON file.
    
    Args:
        metrics: Dictionary of metrics
        filepath: Path to save metrics
        model_type: Model type
        dataset_size: Number of test samples
        train_test_ratio: Train/test split ratio
        append: If True, append to existing file; if False, overwrite
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Create metrics entry with metadata
    metrics_entry = {
        'timestamp': datetime.now().isoformat(),
        'model_type': model_type,
        'dataset_size': dataset_size,
        'train_test_ratio': train_test_ratio,
        'metrics': metrics
    }
    
    # Load existing metrics if appending
    if append and os.path.exists(filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
            
            # Handle both list and dict formats
            if isinstance(existing_data, list):
                metrics_list = existing_data
            else:
                metrics_list = [existing_data]
            
            metrics_list.append(metrics_entry)
        except (json.JSONDecodeError, FileNotFoundError):
            metrics_list = [metrics_entry]
    else:
        metrics_list = [metrics_entry]
    
    # Save to file
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(metrics_list, f, indent=2)
    
    print(f"\nMetrics saved to: {filepath}")


def print_evaluation_summary(
    metrics: Dict[str, float],
    cm: np.ndarray,
    model_type: str = 'Model',
    dataset_size: Optional[int] = None
) -> None:
    """Print human-readable evaluation summary.
    
    Args:
        metrics: Dictionary of metrics
        cm: Confusion matrix
        model_type: Model type name
        dataset_size: Number of test samples
    """
    print("\n" + "=" * 60)
    print(f"EVALUATION SUMMARY - {model_type}")
    print("=" * 60)
    
    if dataset_size:
        print(f"\nDataset Size: {dataset_size} test samples")
    
    print("\nPerformance Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.2%}")
    print(f"  Precision: {metrics['precision']:.2%}")
    print(f"  Recall:    {metrics['recall']:.2%}")
    print(f"  F1-Score:  {metrics['f1_score']:.2%}")
    
    print("\nConfusion Matrix Breakdown:")
    tn, fp, fn, tp = cm.ravel()
    print(f"  True Negatives (TN):  {tn:4d}  (Correctly identified as Ham)")
    print(f"  False Positives (FP): {fp:4d}  (Ham incorrectly marked as Spam)")
    print(f"  False Negatives (FN): {fn:4d}  (Spam incorrectly marked as Ham)")
    print(f"  True Positives (TP):  {tp:4d}  (Correctly identified as Spam)")
    
    print("\n" + "=" * 60)


def validate_performance(
    metrics: Dict[str, float],
    train_metrics: Optional[Dict[str, float]] = None,
    min_accuracy: float = 0.80,
    warn_accuracy: float = 0.90
) -> None:
    """Validate model performance against thresholds.
    
    Args:
        metrics: Test metrics
        train_metrics: Training metrics (optional, for overfitting check)
        min_accuracy: Minimum acceptable accuracy
        warn_accuracy: Warning threshold for accuracy
        
    Raises:
        ValueError: If accuracy below minimum threshold
    """
    accuracy = metrics['accuracy']
    
    print("\nPerformance Validation:")
    
    # Check minimum accuracy
    if accuracy < min_accuracy:
        raise ValueError(
            f"❌ Model accuracy ({accuracy:.2%}) below minimum "
            f"threshold ({min_accuracy:.2%})"
        )
    elif accuracy < warn_accuracy:
        print(f"  ⚠️  Warning: Accuracy ({accuracy:.2%}) below target "
              f"({warn_accuracy:.2%})")
    else:
        print(f"  ✅ Accuracy ({accuracy:.2%}) meets target")
    
    # Check for overfitting
    if train_metrics:
        train_acc = train_metrics['accuracy']
        gap = train_acc - accuracy
        
        if gap > 0.05:
            print(f"  ⚠️  Warning: Potential overfitting detected")
            print(f"      Train accuracy: {train_acc:.2%}")
            print(f"      Test accuracy:  {accuracy:.2%}")
            print(f"      Gap: {gap:.2%}")
    
    # Check balanced performance
    precision = metrics['precision']
    recall = metrics['recall']
    balance_gap = abs(precision - recall)
    
    if balance_gap > 0.20:
        print(f"  ⚠️  Warning: Imbalanced performance detected")
        print(f"      Precision: {precision:.2%}")
        print(f"      Recall:    {recall:.2%}")
        print(f"      Gap: {balance_gap:.2%}")


def get_misclassified_samples(
    X: pd.Series,
    y_true,
    y_pred,
    error_type: str = 'all',
    probabilities: Optional[np.ndarray] = None
) -> pd.DataFrame:
    """Extract misclassified samples for error analysis.
    
    Args:
        X: Text messages
        y_true: True labels
        y_pred: Predicted labels
        error_type: Type of errors ('false_positive', 'false_negative', 'all')
        probabilities: Prediction probabilities (optional)
        
    Returns:
        DataFrame with misclassified samples
    """
    # Create results dataframe
    results = pd.DataFrame({
        'text': X.values if hasattr(X, 'values') else X,
        'true_label': y_true,
        'predicted_label': y_pred
    })
    
    if probabilities is not None:
        # Add probability for positive class (spam)
        if probabilities.ndim > 1:
            results['prediction_probability'] = probabilities[:, 1]
        else:
            results['prediction_probability'] = probabilities
    
    # Filter based on error type
    if error_type == 'false_positive':
        # Ham predicted as Spam
        misclassified = results[(results['true_label'] == 0) & 
                               (results['predicted_label'] == 1)]
    elif error_type == 'false_negative':
        # Spam predicted as Ham
        misclassified = results[(results['true_label'] == 1) & 
                               (results['predicted_label'] == 0)]
    else:  # 'all'
        misclassified = results[results['true_label'] != results['predicted_label']]
    
    return misclassified
