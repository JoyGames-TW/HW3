"""Feature engineering module for SMS spam classification.

This module handles TF-IDF vectorization and feature transformation.
"""

from typing import Tuple, Optional
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
import scipy.sparse as sp


def create_tfidf_features(
    texts_train: list,
    texts_test: Optional[list] = None,
    max_features: int = 5000,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.9
) -> Tuple[sp.csr_matrix, Optional[sp.csr_matrix], TfidfVectorizer]:
    """Transform text messages into TF-IDF feature vectors.
    
    Args:
        texts_train: Training text messages
        texts_test: Test text messages (optional)
        max_features: Maximum number of features to extract
        ngram_range: Range of n-grams (default: unigrams and bigrams)
        min_df: Minimum document frequency (ignore rare terms)
        max_df: Maximum document frequency (ignore too common terms)
        
    Returns:
        Tuple of (train_features, test_features, vectorizer)
        test_features is None if texts_test not provided
        
    Raises:
        ValueError: If input contains empty texts
    """
    # Initialize TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        stop_words='english'
    )
    
    # Fit and transform training data
    print(f"\nCreating TF-IDF features:")
    print(f"  max_features: {max_features}")
    print(f"  ngram_range: {ngram_range}")
    print(f"  min_df: {min_df}")
    
    try:
        X_train_tfidf = vectorizer.fit_transform(texts_train)
    except ValueError as e:
        if "empty vocabulary" in str(e).lower():
            raise ValueError("Empty text after cleaning - cannot create features")
        raise
    
    print(f"  Training features shape: {X_train_tfidf.shape}")
    print(f"  Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    # Transform test data if provided
    X_test_tfidf = None
    if texts_test is not None:
        X_test_tfidf = vectorizer.transform(texts_test)
        print(f"  Test features shape: {X_test_tfidf.shape}")
    
    return X_train_tfidf, X_test_tfidf, vectorizer


def save_vectorizer(vectorizer: TfidfVectorizer, filepath: str) -> str:
    """Save TF-IDF vectorizer to disk.
    
    Args:
        vectorizer: Fitted TfidfVectorizer object
        filepath: Path to save the vectorizer
        
    Returns:
        Path to saved file
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Save using joblib
    joblib.dump(vectorizer, filepath)
    print(f"\nVectorizer saved to: {filepath}")
    
    return filepath


def load_vectorizer(filepath: str) -> TfidfVectorizer:
    """Load TF-IDF vectorizer from disk.
    
    Args:
        filepath: Path to saved vectorizer
        
    Returns:
        Loaded TfidfVectorizer object
        
    Raises:
        FileNotFoundError: If file does not exist
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Vectorizer not found at {filepath}")
    
    vectorizer = joblib.load(filepath)
    print(f"\nVectorizer loaded from: {filepath}")
    print(f"  Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    return vectorizer


def transform_text(text: str, vectorizer: TfidfVectorizer) -> sp.csr_matrix:
    """Transform a single text message using fitted vectorizer.
    
    Args:
        text: Text message to transform
        vectorizer: Fitted TfidfVectorizer
        
    Returns:
        TF-IDF feature vector
    """
    if not text or not text.strip():
        # Handle empty text - return zero vector
        return sp.csr_matrix((1, len(vectorizer.vocabulary_)))
    
    return vectorizer.transform([text])
