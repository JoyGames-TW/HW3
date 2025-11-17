"""Main training script for SMS spam classification pipeline.

This script orchestrates the complete ML pipeline:
1. Load and preprocess data
2. Create TF-IDF features
3. Train classification model
4. Evaluate performance
5. Save all artifacts

Usage:
    python train_pipeline.py --data data/sms_spam_no_header.csv --model naive_bayes
    python train_pipeline.py --data data/sms_spam_no_header.csv --model logistic_regression --test-size 0.3
"""

import argparse
import sys
import logging
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.preprocessing import load_data, encode_labels, clean_texts, split_data
from src.feature_engineering import create_tfidf_features, save_vectorizer
from src.train import train_model, save_model
from src.evaluate import (
    calculate_metrics,
    generate_confusion_matrix,
    plot_confusion_matrix,
    generate_classification_report,
    save_classification_report,
    save_metrics,
    print_evaluation_summary,
    validate_performance
)
from src.visualizations import generate_all_visualizations


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Train SMS spam classification model'
    )
    
    parser.add_argument(
        '--data',
        type=str,
        default='data/sms_spam_no_header.csv',
        help='Path to SMS spam dataset (default: data/sms_spam_no_header.csv)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='naive_bayes',
        choices=['naive_bayes', 'logistic_regression'],
        help='Model type to train (default: naive_bayes)'
    )
    
    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help='Proportion of test set (default: 0.2)'
    )
    
    parser.add_argument(
        '--random-state',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    parser.add_argument(
        '--max-features',
        type=int,
        default=5000,
        help='Maximum TF-IDF features (default: 5000)'
    )
    
    parser.add_argument(
        '--alpha',
        type=float,
        default=1.0,
        help='Smoothing parameter for Naive Bayes (default: 1.0)'
    )
    
    parser.add_argument(
        '--C',
        type=float,
        default=1.0,
        help='Inverse regularization strength for Logistic Regression (default: 1.0)'
    )
    
    return parser.parse_args()


def main():
    """Main training pipeline."""
    args = parse_arguments()
    
    logger.info("=" * 70)
    logger.info("SMS SPAM CLASSIFICATION - TRAINING PIPELINE")
    logger.info("=" * 70)
    
    try:
        # ============================================================
        # STEP 1: Load and Preprocess Data
        # ============================================================
        logger.info("\n[STEP 1/6] Loading and preprocessing data...")
        
        texts, labels = load_data(args.data)
        
        # Encode labels (ham -> 0, spam -> 1)
        y = encode_labels(labels)
        
        # Clean texts
        X = clean_texts(texts)
        
        # Split into train/test
        X_train, X_test, y_train, y_test = split_data(
            X, y,
            test_size=args.test_size,
            random_state=args.random_state
        )
        
        logger.info("✅ Data preprocessing completed")
        
        # ============================================================
        # STEP 2: Feature Engineering
        # ============================================================
        logger.info("\n[STEP 2/6] Creating TF-IDF features...")
        
        X_train_tfidf, X_test_tfidf, vectorizer = create_tfidf_features(
            X_train.tolist(),
            X_test.tolist(),
            max_features=args.max_features
        )
        
        # Save vectorizer
        vectorizer_path = save_vectorizer(
            vectorizer,
            'models/tfidf_vectorizer.pkl'
        )
        
        logger.info("✅ Feature engineering completed")
        
        # ============================================================
        # STEP 3: Train Model
        # ============================================================
        logger.info(f"\n[STEP 3/6] Training {args.model} model...")
        
        # Prepare model-specific parameters
        model_params = {}
        if args.model == 'naive_bayes':
            model_params['alpha'] = args.alpha
        elif args.model == 'logistic_regression':
            model_params['C'] = args.C
        
        model = train_model(
            X_train_tfidf,
            y_train,
            model_type=args.model,
            random_state=args.random_state,
            **model_params
        )
        
        # Save model
        model_path = save_model(model, model_type=args.model)
        
        logger.info("✅ Model training completed")
        
        # ============================================================
        # STEP 4: Evaluate on Test Set
        # ============================================================
        logger.info("\n[STEP 4/6] Evaluating model performance...")
        
        # Make predictions
        y_pred = model.predict(X_test_tfidf)
        
        # Calculate metrics
        metrics = calculate_metrics(y_test, y_pred)
        
        # Generate confusion matrix
        cm = generate_confusion_matrix(y_test, y_pred)
        
        # Print summary
        print_evaluation_summary(
            metrics,
            cm,
            model_type=args.model.replace('_', ' ').title(),
            dataset_size=len(y_test)
        )
        
        logger.info("✅ Model evaluation completed")
        
        # ============================================================
        # STEP 5: Validate Performance
        # ============================================================
        logger.info("\n[STEP 5/6] Validating performance thresholds...")
        
        validate_performance(metrics)
        
        logger.info("✅ Performance validation passed")
        
        # ============================================================
        # STEP 6: Save Results
        # ============================================================
        logger.info("\n[STEP 6/6] Saving evaluation results...")
        
        # Plot and save confusion matrix
        plot_confusion_matrix(cm, 'results/confusion_matrix.png')
        
        # Generate and save classification report
        report = generate_classification_report(y_test, y_pred)
        save_classification_report(
            report,
            'results/classification_report.txt',
            model_type=args.model
        )
        
        # Save metrics
        save_metrics(
            metrics,
            'results/metrics.json',
            model_type=args.model,
            dataset_size=len(y_test),
            train_test_ratio=args.test_size
        )
        
        # Generate prediction probabilities for visualizations
        y_pred_proba = model.predict_proba(X_test_tfidf)
        
        # Generate all visualizations
        generate_all_visualizations(
            y_test,
            y_pred,
            y_pred_proba,
            model_name=args.model.replace('_', ' ').title(),
            output_dir='results'
        )
        
        logger.info("✅ Results saved successfully")
        
        # ============================================================
        # Summary
        # ============================================================
        print("\n" + "=" * 70)
        print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 70)
        print(f"\n📊 Model Performance:")
        print(f"   Accuracy:  {metrics['accuracy']:.2%}")
        print(f"   Precision: {metrics['precision']:.2%}")
        print(f"   Recall:    {metrics['recall']:.2%}")
        print(f"   F1-Score:  {metrics['f1_score']:.2%}")
        print(f"\n💾 Saved Artifacts:")
        print(f"   Model:       {model_path}")
        print(f"   Vectorizer:  {vectorizer_path}")
        print(f"   Metrics:     results/metrics.json")
        print(f"   Report:      results/classification_report.txt")
        print(f"   Confusion:   results/confusion_matrix.png")
        print("\n" + "=" * 70)
        
        return 0
    
    except Exception as e:
        logger.error(f"\n❌ Error during training pipeline: {e}")
        raise


if __name__ == '__main__':
    sys.exit(main())
