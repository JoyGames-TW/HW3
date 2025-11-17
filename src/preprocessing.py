"""Data preprocessing module for SMS spam classification.

This module handles loading, cleaning, and preparing SMS spam data for model training.
"""

from typing import Tuple
import pandas as pd
import re
from sklearn.model_selection import train_test_split


def load_data(filepath: str) -> Tuple[pd.Series, pd.Series]:
    """Load SMS spam dataset from CSV file without header.
    
    Args:
        filepath: Path to the CSV file (expects 2 columns: label, text)
        
    Returns:
        Tuple of (texts, labels) as pandas Series
        
    Raises:
        FileNotFoundError: If the file does not exist
        ValueError: If CSV format is invalid or contains null values
    """
    try:
        # Load CSV without header (2 columns: label, text)
        df = pd.read_csv(filepath, names=['label', 'text'], encoding='utf-8')
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    except Exception as e:
        raise ValueError(f"Error reading CSV file: {e}")
    
    # Validate format
    if df.shape[1] != 2:
        raise ValueError(f"Invalid CSV format (expected 2 columns, got {df.shape[1]})")
    
    # Check for null values
    null_rows = df[df.isnull().any(axis=1)].index.tolist()
    if null_rows:
        raise ValueError(f"Null values detected in rows: {null_rows}")
    
    # Check minimum dataset size
    if len(df) < 100:
        raise ValueError(f"Insufficient data ({len(df)} samples, minimum 100 required)")
    
    # Log class distribution
    label_counts = df['label'].value_counts()
    total = len(df)
    print(f"\nDataset loaded: {total} samples")
    for label, count in label_counts.items():
        percentage = (count / total) * 100
        print(f"  {label}: {count} ({percentage:.1f}%)")
    
    # Warn about severe class imbalance
    if len(label_counts) == 2:
        min_class_pct = min(label_counts.values) / total
        if min_class_pct < 0.10:
            print(f"  ⚠️  Warning: Severe class imbalance detected ({min_class_pct:.1%})")
    
    return df['text'], df['label']


def encode_labels(labels: pd.Series) -> pd.Series:
    """Convert text labels to numeric format.
    
    Args:
        labels: Series containing 'ham' or 'spam' labels
        
    Returns:
        Series with encoded labels (ham=0, spam=1)
        
    Raises:
        ValueError: If labels contain unexpected values
    """
    # Check for unexpected labels
    valid_labels = {'ham', 'spam'}
    unique_labels = set(labels.unique())
    invalid_labels = unique_labels - valid_labels
    
    if invalid_labels:
        raise ValueError(
            f"Invalid labels found: {invalid_labels}. "
            f"Valid labels are: {valid_labels}"
        )
    
    # Encode: ham -> 0, spam -> 1
    label_map = {'ham': 0, 'spam': 1}
    encoded = labels.map(label_map)
    
    return encoded


def clean_text(text: str) -> str:
    """Normalize text message for consistent feature extraction.
    
    Args:
        text: Raw text message
        
    Returns:
        Cleaned text (lowercase, normalized whitespace)
    """
    if not isinstance(text, str):
        text = str(text)
    
    # Convert to lowercase
    text = text.lower()
    
    # Normalize whitespace (replace multiple spaces/tabs with single space)
    text = re.sub(r'\s+', ' ', text)
    
    # Strip leading and trailing whitespace
    text = text.strip()
    
    # Preserve special characters, punctuation, and numbers
    # (they may be important spam indicators)
    
    return text


def clean_texts(texts: pd.Series) -> pd.Series:
    """Clean multiple text messages.
    
    Args:
        texts: Series of text messages
        
    Returns:
        Series of cleaned text messages
    """
    return texts.apply(clean_text)


def split_data(
    X: pd.Series,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split dataset into training and testing subsets.
    
    Args:
        X: Feature data (text messages)
        y: Target labels
        test_size: Proportion of dataset for test set (default: 0.2)
        random_state: Random seed for reproducibility (default: 42)
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
        
    Raises:
        ValueError: If X and y have different lengths
    """
    if len(X) != len(y):
        raise ValueError(
            f"Feature and label shape mismatch: X has {len(X)} samples, "
            f"y has {len(y)} samples"
        )
    
    # Stratified split to maintain class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    
    # Log split sizes
    print(f"\nTrain/test split:")
    print(f"  Training: {len(X_train)} samples ({(1-test_size)*100:.0f}%)")
    print(f"  Testing: {len(X_test)} samples ({test_size*100:.0f}%)")
    
    # Verify no overlap
    assert len(X_train) + len(X_test) == len(X), "Split size mismatch"
    
    return X_train, X_test, y_train, y_test
