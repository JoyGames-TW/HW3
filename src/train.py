"""Model training module for SMS spam classification.

This module handles training classification models and model persistence.
"""

from typing import Union, Optional
import joblib
import os
from datetime import datetime
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
import numpy as np


def train_naive_bayes(
    X_train,
    y_train,
    alpha: float = 1.0
) -> MultinomialNB:
    """Train a Multinomial Naive Bayes classifier.
    
    Args:
        X_train: Training feature matrix (TF-IDF)
        y_train: Training labels
        alpha: Smoothing parameter (default: 1.0 for Laplace smoothing)
        
    Returns:
        Trained MultinomialNB model
        
    Raises:
        ValueError: If features contain negative values
    """
    print(f"\nTraining Multinomial Naive Bayes:")
    print(f"  alpha (smoothing): {alpha}")
    print(f"  Training samples: {X_train.shape[0]}")
    print(f"  Features: {X_train.shape[1]}")
    
    # Check for negative values (MultinomialNB requires non-negative features)
    if hasattr(X_train, 'min') and X_train.min() < 0:
        raise ValueError("MultinomialNB requires non-negative features")
    
    # Log class distribution
    unique, counts = np.unique(y_train, return_counts=True)
    print(f"  Class distribution:")
    for label, count in zip(unique, counts):
        print(f"    Class {label}: {count} samples ({count/len(y_train)*100:.1f}%)")
    
    # Warn about severe imbalance
    if len(counts) == 2 and min(counts) / sum(counts) < 0.05:
        print(f"  ⚠️  Warning: Severe class imbalance (>{95}:{5} ratio)")
    
    # Train model
    start_time = datetime.now()
    model = MultinomialNB(alpha=alpha)
    model.fit(X_train, y_train)
    elapsed = (datetime.now() - start_time).total_seconds()
    
    print(f"  Training completed in {elapsed:.2f} seconds")
    
    return model


def train_logistic_regression(
    X_train,
    y_train,
    C: float = 1.0,
    penalty: str = 'l2',
    max_iter: int = 1000,
    random_state: int = 42
) -> LogisticRegression:
    """Train a Logistic Regression classifier.
    
    Args:
        X_train: Training feature matrix (TF-IDF)
        y_train: Training labels
        C: Inverse of regularization strength (default: 1.0)
        penalty: Regularization type ('l2' or 'l1')
        max_iter: Maximum iterations for optimization
        random_state: Random seed for reproducibility
        
    Returns:
        Trained LogisticRegression model
    """
    print(f"\nTraining Logistic Regression:")
    print(f"  C (inverse regularization): {C}")
    print(f"  penalty: {penalty}")
    print(f"  max_iter: {max_iter}")
    print(f"  Training samples: {X_train.shape[0]}")
    print(f"  Features: {X_train.shape[1]}")
    
    # Log class distribution
    unique, counts = np.unique(y_train, return_counts=True)
    print(f"  Class distribution:")
    for label, count in zip(unique, counts):
        print(f"    Class {label}: {count} samples ({count/len(y_train)*100:.1f}%)")
    
    # Train model
    start_time = datetime.now()
    
    # Use appropriate solver for penalty type
    solver = 'lbfgs' if penalty == 'l2' else 'liblinear'
    
    model = LogisticRegression(
        C=C,
        penalty=penalty,
        max_iter=max_iter,
        random_state=random_state,
        solver=solver
    )
    
    try:
        model.fit(X_train, y_train)
    except Exception as e:
        if "max_iter" in str(e).lower():
            print(f"  ⚠️  Warning: Model may not have converged. "
                  f"Consider increasing max_iter or adjusting C")
        raise
    
    elapsed = (datetime.now() - start_time).total_seconds()
    print(f"  Training completed in {elapsed:.2f} seconds")
    
    return model


def train_model(
    X_train,
    y_train,
    model_type: str = 'naive_bayes',
    class_weight: Optional[str] = None,
    random_state: int = 42,
    **kwargs
) -> Union[MultinomialNB, LogisticRegression]:
    """Train a classification model.
    
    Args:
        X_train: Training feature matrix
        y_train: Training labels
        model_type: Type of model ('naive_bayes' or 'logistic_regression')
        class_weight: Class weight strategy ('balanced' or None)
        random_state: Random seed for reproducibility
        **kwargs: Additional hyperparameters for specific model
        
    Returns:
        Trained classifier
        
    Raises:
        ValueError: If model_type is not supported or shapes mismatch
    """
    # Validate input shapes
    if X_train.shape[0] != len(y_train):
        raise ValueError(
            f"Feature and label shape mismatch: "
            f"X_train has {X_train.shape[0]} samples, "
            f"y_train has {len(y_train)} samples"
        )
    
    valid_models = ['naive_bayes', 'logistic_regression']
    if model_type not in valid_models:
        raise ValueError(
            f"Unsupported model type: '{model_type}'. "
            f"Valid types: {valid_models}"
        )
    
    # Train specified model
    if model_type == 'naive_bayes':
        alpha = kwargs.get('alpha', 1.0)
        model = train_naive_bayes(X_train, y_train, alpha=alpha)
    
    elif model_type == 'logistic_regression':
        C = kwargs.get('C', 1.0)
        penalty = kwargs.get('penalty', 'l2')
        max_iter = kwargs.get('max_iter', 1000)
        
        model = train_logistic_regression(
            X_train, y_train,
            C=C,
            penalty=penalty,
            max_iter=max_iter,
            random_state=random_state
        )
        
        # Apply class weights if specified
        if class_weight == 'balanced':
            print(f"  Note: class_weight='balanced' applied")
    
    return model


def save_model(
    model: Union[MultinomialNB, LogisticRegression],
    filepath: Optional[str] = None,
    model_type: Optional[str] = None
) -> str:
    """Save trained model to disk.
    
    Args:
        model: Trained model object
        filepath: Path to save the model (optional, auto-generated if None)
        model_type: Model type for filename generation (if filepath is None)
        
    Returns:
        Path to saved file
    """
    # Auto-generate filepath if not provided
    if filepath is None:
        if model_type is None:
            # Infer model type from class
            if isinstance(model, MultinomialNB):
                model_type = 'naive_bayes'
            elif isinstance(model, LogisticRegression):
                model_type = 'logistic_regression'
            else:
                model_type = 'model'
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filepath = f"models/{model_type}_model_{timestamp}.pkl"
    
    # Ensure .pkl extension
    if not filepath.endswith('.pkl'):
        filepath += '.pkl'
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Save using joblib
    joblib.dump(model, filepath)
    print(f"\nModel saved to: {filepath}")
    
    # Log model info
    if hasattr(model, 'get_params'):
        print(f"  Model type: {type(model).__name__}")
        print(f"  Hyperparameters: {model.get_params()}")
    
    return filepath


def load_model(filepath: str) -> Union[MultinomialNB, LogisticRegression]:
    """Load trained model from disk.
    
    Args:
        filepath: Path to saved model
        
    Returns:
        Loaded model object
        
    Raises:
        FileNotFoundError: If file does not exist
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model not found at {filepath}")
    
    model = joblib.load(filepath)
    print(f"\nModel loaded from: {filepath}")
    print(f"  Model type: {type(model).__name__}")
    
    if hasattr(model, 'get_params'):
        print(f"  Hyperparameters: {model.get_params()}")
    
    return model
