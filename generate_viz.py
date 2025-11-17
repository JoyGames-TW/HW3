"""Generate all visualizations for the trained model."""

import sys
import numpy as np
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from src.preprocessing import load_data, encode_labels, split_data
from src.train import load_model
from src.feature_engineering import load_vectorizer
from src.visualizations import generate_all_visualizations

def main():
    print("Generating visualizations...")
    
    # Load data
    texts, labels = load_data('data/sms_spam_no_header.csv')
    y = encode_labels(labels)
    
    # Split data (same as training)
    _, X_test, _, y_test = split_data(
        texts, y,
        test_size=0.2,
        random_state=42
    )
    
    # Load model and vectorizer
    model = load_model('models/logistic_regression_model.pkl')
    vectorizer = load_vectorizer('models/tfidf_vectorizer.pkl')
    
    # Transform test data
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Make predictions
    y_pred = model.predict(X_test_tfidf)
    y_pred_proba = model.predict_proba(X_test_tfidf)
    
    # Generate all visualizations
    generate_all_visualizations(
        y_test,
        y_pred,
        y_pred_proba,
        model_name='Logistic Regression',
        output_dir='results'
    )
    
    print("\nDone! Check the results/ folder for all visualizations.")

if __name__ == '__main__':
    main()
