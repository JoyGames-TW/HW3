"""Advanced visualizations for SMS spam classification.

This module creates additional charts and graphs for the Streamlit app.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import roc_curve, auc


def plot_metrics_comparison(
    metrics_file: str = 'results/metrics.json',
    save_path: str = 'results/metrics_comparison.png'
) -> None:
    """Create a bar chart comparing different models' performance.
    
    Args:
        metrics_file: Path to metrics JSON file
        save_path: Path to save the comparison chart
    """
    # Load metrics
    if not Path(metrics_file).exists():
        print(f"Metrics file not found: {metrics_file}")
        return
    
    with open(metrics_file, 'r', encoding='utf-8') as f:
        metrics_data = json.load(f)
    
    if not metrics_data:
        print("No metrics data available")
        return
    
    # Extract data for plotting
    models = []
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    
    for entry in metrics_data:
        model_name = entry.get('model_type', 'Unknown').replace('_', ' ').title()
        models.append(model_name)
        
        metrics = entry.get('metrics', {})
        accuracies.append(metrics.get('accuracy', 0))
        precisions.append(metrics.get('precision', 0))
        recalls.append(metrics.get('recall', 0))
        f1_scores.append(metrics.get('f1_score', 0))
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Set bar positions
    x = np.arange(len(models))
    width = 0.2
    
    # Create bars
    ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', color='#3498db')
    ax.bar(x - 0.5*width, precisions, width, label='Precision', color='#2ecc71')
    ax.bar(x + 0.5*width, recalls, width, label='Recall', color='#e74c3c')
    ax.bar(x + 1.5*width, f1_scores, width, label='F1-Score', color='#f39c12')
    
    # Customize plot
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha='right')
    ax.legend(loc='lower right', framealpha=0.9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim([0, 1.05])
    
    # Add value labels on bars
    for i, (acc, prec, rec, f1) in enumerate(zip(accuracies, precisions, recalls, f1_scores)):
        ax.text(i - 1.5*width, acc + 0.02, f'{acc:.3f}', ha='center', va='bottom', fontsize=8)
        ax.text(i - 0.5*width, prec + 0.02, f'{prec:.3f}', ha='center', va='bottom', fontsize=8)
        ax.text(i + 0.5*width, rec + 0.02, f'{rec:.3f}', ha='center', va='bottom', fontsize=8)
        ax.text(i + 1.5*width, f1 + 0.02, f'{f1:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    # Create directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Metrics comparison chart saved to: {save_path}")


def plot_class_distribution(
    y_data,
    save_path: str = 'results/class_distribution.png',
    class_names: list = None
) -> None:
    """Create a pie chart showing class distribution.
    
    Args:
        y_data: Label data (0=ham, 1=spam)
        save_path: Path to save the chart
        class_names: List of class names
    """
    if class_names is None:
        class_names = ['Ham (Legitimate)', 'Spam']
    
    # Count classes
    unique, counts = np.unique(y_data, return_counts=True)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Pie chart
    colors = ['#2ecc71', '#e74c3c']
    explode = (0.05, 0.05)
    
    ax1.pie(counts, labels=class_names, autopct='%1.1f%%', startangle=90,
            colors=colors, explode=explode, shadow=True)
    ax1.set_title('Class Distribution (Pie Chart)', fontsize=14, fontweight='bold')
    
    # Bar chart
    ax2.bar(class_names, counts, color=colors, alpha=0.7, edgecolor='black')
    ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax2.set_title('Class Distribution (Bar Chart)', fontsize=14, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add count labels on bars
    for i, (name, count) in enumerate(zip(class_names, counts)):
        ax2.text(i, count + max(counts)*0.02, f'{count:,}', 
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    # Create directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Class distribution chart saved to: {save_path}")


def plot_prediction_confidence_distribution(
    y_true,
    y_pred_proba,
    save_path: str = 'results/confidence_distribution.png'
) -> None:
    """Create histogram of prediction confidence scores.
    
    Args:
        y_true: True labels
        y_pred_proba: Prediction probabilities
        save_path: Path to save the chart
    """
    # Handle both 1D and 2D probability arrays
    if y_pred_proba.ndim > 1:
        # Extract probability for positive class (spam)
        spam_proba = y_pred_proba[:, 1]
    else:
        spam_proba = y_pred_proba
    
    # Separate by true class
    ham_confidences = spam_proba[y_true == 0]
    spam_confidences = spam_proba[y_true == 1]
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Histogram for Ham messages
    ax1.hist(ham_confidences, bins=30, color='#2ecc71', alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Spam Probability', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax1.set_title('Confidence Distribution for Ham Messages', fontsize=12, fontweight='bold')
    ax1.axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Decision Boundary')
    ax1.grid(alpha=0.3, linestyle='--')
    ax1.legend()
    
    # Histogram for Spam messages
    ax2.hist(spam_confidences, bins=30, color='#e74c3c', alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Spam Probability', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax2.set_title('Confidence Distribution for Spam Messages', fontsize=12, fontweight='bold')
    ax2.axvline(x=0.5, color='green', linestyle='--', linewidth=2, label='Decision Boundary')
    ax2.grid(alpha=0.3, linestyle='--')
    ax2.legend()
    
    plt.tight_layout()
    
    # Create directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Confidence distribution chart saved to: {save_path}")


def plot_roc_curve(
    y_true,
    y_pred_proba,
    save_path: str = 'results/roc_curve.png',
    model_name: str = 'Model'
) -> None:
    """Create ROC curve visualization.
    
    Args:
        y_true: True labels
        y_pred_proba: Prediction probabilities
        save_path: Path to save the chart
        model_name: Name of the model
    """
    # Handle both 1D and 2D probability arrays
    if y_pred_proba.ndim > 1:
        # Extract probability for positive class (spam)
        y_scores = y_pred_proba[:, 1]
    else:
        y_scores = y_pred_proba
    
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot ROC curve
    ax.plot(fpr, tpr, color='#3498db', linewidth=2, 
            label=f'{model_name} (AUC = {roc_auc:.4f})')
    
    # Plot diagonal reference line
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=2, 
            label='Random Classifier (AUC = 0.5000)')
    
    # Customize plot
    ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    
    # Add optimal threshold point
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    ax.plot(fpr[optimal_idx], tpr[optimal_idx], 'ro', markersize=10, 
            label=f'Optimal Threshold = {optimal_threshold:.3f}')
    ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
    
    plt.tight_layout()
    
    # Create directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"ROC curve saved to: {save_path}")


def plot_performance_metrics_radar(
    metrics: dict,
    save_path: str = 'results/metrics_radar.png',
    model_name: str = 'Model'
) -> None:
    """Create radar chart for performance metrics.
    
    Args:
        metrics: Dictionary with accuracy, precision, recall, f1_score
        save_path: Path to save the chart
        model_name: Name of the model
    """
    # Extract metrics
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    values = [
        metrics.get('accuracy', 0),
        metrics.get('precision', 0),
        metrics.get('recall', 0),
        metrics.get('f1_score', 0)
    ]
    
    # Number of variables
    N = len(categories)
    
    # Compute angle for each axis
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    values += values[:1]  # Complete the circle
    angles += angles[:1]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
    
    # Plot data
    ax.plot(angles, values, 'o-', linewidth=2, color='#3498db', label=model_name)
    ax.fill(angles, values, alpha=0.25, color='#3498db')
    
    # Fix axis to go in the right order
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11, fontweight='bold')
    
    # Set y-axis limits
    ax.set_ylim(0, 1)
    
    # Add grid
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # Add title
    ax.set_title(f'{model_name} Performance Metrics', 
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add legend
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    plt.tight_layout()
    
    # Create directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Metrics radar chart saved to: {save_path}")


def generate_all_visualizations(
    y_true,
    y_pred,
    y_pred_proba,
    model_name: str = 'Model',
    output_dir: str = 'results'
) -> None:
    """Generate all visualization charts.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Prediction probabilities
        model_name: Name of the model
        output_dir: Directory to save charts
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0.0),
        'recall': recall_score(y_true, y_pred, zero_division=0.0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0.0)
    }
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate class distribution
    try:
        plot_class_distribution(
            y_true,
            save_path=f'{output_dir}/class_distribution.png'
        )
    except Exception as e:
        print(f"Warning: Could not generate class distribution: {e}")
    
    # Generate confidence distribution
    try:
        plot_prediction_confidence_distribution(
            y_true,
            y_pred_proba,
            save_path=f'{output_dir}/confidence_distribution.png'
        )
    except Exception as e:
        print(f"Warning: Could not generate confidence distribution: {e}")
    
    # Generate ROC curve
    try:
        plot_roc_curve(
            y_true,
            y_pred_proba,
            save_path=f'{output_dir}/roc_curve.png',
            model_name=model_name
        )
    except Exception as e:
        print(f"Warning: Could not generate ROC curve: {e}")
    
    # Generate metrics radar
    try:
        plot_performance_metrics_radar(
            metrics,
            save_path=f'{output_dir}/metrics_radar.png',
            model_name=model_name
        )
    except Exception as e:
        print(f"Warning: Could not generate metrics radar: {e}")
    
    # Generate metrics comparison (from JSON file)
    try:
        plot_metrics_comparison(
            metrics_file=f'{output_dir}/metrics.json',
            save_path=f'{output_dir}/metrics_comparison.png'
        )
    except Exception as e:
        print(f"Warning: Could not generate metrics comparison: {e}")
    
    print("\n" + "="*60)
    print("VISUALIZATION GENERATION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    print("This module provides visualization functions for the SMS spam classifier.")
    print("Import and use the functions in your evaluation pipeline.")
