"""Streamlit web application for SMS spam classification.

This application provides an interactive interface for:
1. Real-time SMS spam prediction
2. Model performance metrics visualization
3. Confusion matrix display

The app loads pre-trained models and displays evaluation results.
"""

import streamlit as st
import sys
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import roc_curve, auc

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.preprocessing import clean_text
from src.train import load_model
from src.feature_engineering import load_vectorizer


# =============================================================================
# Page Configuration
# =============================================================================

st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =============================================================================
# Helper Functions
# =============================================================================

@st.cache_resource
def load_artifacts():
    """Load trained model and vectorizer from disk.
    
    Returns:
        Tuple of (model, vectorizer) or (None, None) if loading fails
    """
    try:
        # Get the project root directory (3 levels up from this file)
        project_root = Path(__file__).parent.parent.parent
        
        # Try to load the most recent model (or fallback to specific one)
        model_files = list((project_root / "models").glob("*.pkl"))
        
        # Filter for model files (not vectorizer)
        model_files = [f for f in model_files if 'vectorizer' not in f.name.lower()]
        
        if not model_files:
            st.error("No model file found in models/ directory")
            return None, None
        
        # Use the most recent model
        model_path = sorted(model_files, key=lambda x: x.stat().st_mtime)[-1]
        
        # Load model
        model = load_model(str(model_path))
        
        # Load vectorizer
        vectorizer_path = project_root / "models" / "tfidf_vectorizer.pkl"
        if not vectorizer_path.exists():
            st.error(f"Vectorizer not found at {vectorizer_path}")
            return None, None
        
        vectorizer = load_vectorizer(vectorizer_path)
        
        return model, vectorizer
    
    except Exception as e:
        st.error(f"Error loading artifacts: {e}")
        return None, None


@st.cache_data
def load_metrics():
    """Load evaluation metrics from JSON file.
    
    Returns:
        Dictionary of metrics or None if loading fails
    """
    # Get the project root directory (3 levels up from this file)
    project_root = Path(__file__).parent.parent.parent
    metrics_path = project_root / "results" / "metrics.json"
    
    if not metrics_path.exists():
        return None
    
    try:
        with open(metrics_path, 'r', encoding='utf-8') as f:
            metrics_data = json.load(f)
        
        # Get the most recent metrics entry
        if isinstance(metrics_data, list) and len(metrics_data) > 0:
            return metrics_data[-1]  # Most recent entry
        elif isinstance(metrics_data, dict):
            return metrics_data
        
        return None
    
    except Exception as e:
        st.sidebar.error(f"Error loading metrics: {e}")
        return None


def load_confusion_matrix_image():
    """Load confusion matrix image.
    
    Returns:
        PIL Image or None if loading fails
    """
    # Get the project root directory (3 levels up from this file)
    project_root = Path(__file__).parent.parent.parent
    cm_path = project_root / "results" / "confusion_matrix.png"
    
    if not cm_path.exists():
        return None
    
    try:
        return Image.open(cm_path)
    except Exception as e:
        st.sidebar.error(f"Error loading confusion matrix: {e}")
        return None


def predict_message(text: str, model, vectorizer):
    """Predict if a message is spam or ham.
    
    Args:
        text: SMS message text
        model: Trained classifier
        vectorizer: Fitted TF-IDF vectorizer
        
    Returns:
        Tuple of (prediction, probability) or (None, None) if prediction fails
    """
    try:
        # Clean the text
        cleaned_text = clean_text(text)
        
        # Transform to features
        features = vectorizer.transform([cleaned_text])
        
        # Predict
        prediction = model.predict(features)[0]
        
        # Get probability if available
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(features)[0]
            probability = probabilities[prediction]
        else:
            probability = None
        
        return prediction, probability
    
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None, None


# =============================================================================
# Sidebar - Model Performance Metrics
# =============================================================================

def display_sidebar():
    """Display model performance metrics and confusion matrix in sidebar."""
    
    st.sidebar.title("📊 Model Performance")
    
    # Load and display metrics
    metrics_data = load_metrics()
    
    if metrics_data:
        st.sidebar.subheader("Evaluation Metrics")
        
        # Extract metrics
        if 'metrics' in metrics_data:
            metrics = metrics_data['metrics']
        else:
            metrics = metrics_data
        
        # Display metrics with color coding
        accuracy = metrics.get('accuracy', 0)
        precision = metrics.get('precision', 0)
        recall = metrics.get('recall', 0)
        f1_score = metrics.get('f1_score', 0)
        
        # Create metrics display
        col1, col2 = st.sidebar.columns(2)
        
        with col1:
            st.metric("Accuracy", f"{accuracy:.2%}")
            st.metric("Recall", f"{recall:.2%}")
        
        with col2:
            st.metric("Precision", f"{precision:.2%}")
            st.metric("F1-Score", f"{f1_score:.2%}")
        
        # Display model info if available
        if 'model_type' in metrics_data:
            model_type = metrics_data['model_type'].replace('_', ' ').title()
            st.sidebar.info(f"**Model**: {model_type}")
        
        if 'dataset_size' in metrics_data:
            st.sidebar.info(f"**Test Samples**: {metrics_data['dataset_size']}")
        
    else:
        st.sidebar.warning("No metrics available")
    
    # Display confusion matrix
    st.sidebar.subheader("Confusion Matrix")
    
    cm_image = load_confusion_matrix_image()
    
    if cm_image:
        st.sidebar.image(cm_image, use_container_width=True)
    else:
        st.sidebar.warning("Confusion matrix not available")
    
    # Add information section
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### ℹ️ About
    
    This app classifies SMS messages as:
    - **Ham** 🟢: Legitimate message
    - **Spam** 🔴: Unwanted/promotional message
    
    The model uses TF-IDF features and machine learning
    to detect spam patterns.
    """)


# =============================================================================
# Visualization Functions
# =============================================================================

@st.cache_data
def create_metrics_comparison_chart():
    """Create metrics comparison bar chart."""
    # Get the project root directory (3 levels up from this file)
    project_root = Path(__file__).parent.parent.parent
    metrics_path = project_root / "results" / "metrics.json"
    
    if not metrics_path.exists():
        return None
    
    with open(metrics_path, 'r', encoding='utf-8') as f:
        metrics_data = json.load(f)
    
    if not metrics_data:
        return None
    
    # Extract data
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
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(models))
    width = 0.2
    
    ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', color='#3498db')
    ax.bar(x - 0.5*width, precisions, width, label='Precision', color='#2ecc71')
    ax.bar(x + 0.5*width, recalls, width, label='Recall', color='#e74c3c')
    ax.bar(x + 1.5*width, f1_scores, width, label='F1-Score', color='#f39c12')
    
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha='right')
    ax.legend(loc='lower right')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    return fig


@st.cache_data
def create_performance_radar_chart():
    """Create radar chart for model performance."""
    metrics_data = load_metrics()
    
    if not metrics_data or 'metrics' not in metrics_data:
        return None
    
    metrics = metrics_data['metrics']
    
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    values = [
        metrics.get('accuracy', 0),
        metrics.get('precision', 0),
        metrics.get('recall', 0),
        metrics.get('f1_score', 0)
    ]
    
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    values += values[:1]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(projection='polar'))
    
    ax.plot(angles, values, 'o-', linewidth=2, color='#3498db')
    ax.fill(angles, values, alpha=0.25, color='#3498db')
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 1)
    ax.grid(True)
    
    model_name = metrics_data.get('model_type', 'Model').replace('_', ' ').title()
    ax.set_title(f'{model_name} Performance', fontsize=12, fontweight='bold', pad=20)
    
    plt.tight_layout()
    return fig


# =============================================================================
# Main Application
# =============================================================================

def main():
    """Main application logic."""
    
    # Display sidebar
    display_sidebar()
    
    # Create tabs for different sections
    tab1, tab2 = st.tabs(["🔮 Prediction", "📊 Visualizations"])
    
    with tab1:
        show_prediction_interface()
    
    with tab2:
        show_visualizations()


def show_prediction_interface():
    """Show the main prediction interface."""
    
    # Main title
    st.title("📧 SMS Spam Classifier")
    st.markdown("""
    Enter an SMS message below to check if it's **spam** or **ham** (legitimate).
    The model analyzes the text content and provides a prediction with confidence score.
    """)
    
    # Load model and vectorizer
    model, vectorizer = load_artifacts()
    
    if model is None or vectorizer is None:
        st.error("⚠️ Failed to load model artifacts. Please ensure models are trained and saved.")
        st.info("Run `python train_pipeline.py` to train and save models.")
        return
    
    # Display model info
    model_name = type(model).__name__
    st.success(f"✅ Model loaded: **{model_name}**")
    
    # Create input section
    st.markdown("---")
    st.subheader("🔍 Spam Detection")
    
    # Text input
    user_input = st.text_area(
        "Enter SMS message:",
        height=150,
        placeholder="Example: Congratulations! You've won a free prize. Click here to claim now!",
        help="Type or paste an SMS message to classify"
    )
    
    # Create two columns for button and results
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        predict_button = st.button("🔮 Predict", type="primary", use_container_width=True)
    
    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    # Handle clear button
    if clear_button:
        st.rerun()
    
    # Handle prediction
    if predict_button:
        if not user_input or not user_input.strip():
            st.warning("⚠️ Please enter a message to classify.")
        else:
            # Show spinner while predicting
            with st.spinner("Analyzing message..."):
                prediction, probability = predict_message(user_input, model, vectorizer)
            
            if prediction is not None:
                st.markdown("---")
                st.subheader("📋 Prediction Result")
                
                # Display result with color coding
                if prediction == 1:  # Spam
                    st.error("### 🔴 SPAM")
                    st.markdown("""
                    This message appears to be **spam** or unwanted promotional content.
                    """)
                else:  # Ham
                    st.success("### 🟢 HAM (Legitimate)")
                    st.markdown("""
                    This message appears to be **legitimate** and safe.
                    """)
                
                # Display confidence score if available
                if probability is not None:
                    st.markdown("---")
                    st.subheader("📊 Confidence Score")
                    
                    # Create confidence meter
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        st.progress(float(probability))
                    
                    with col2:
                        st.metric("Confidence", f"{probability:.1%}")
                    
                    # Interpretation
                    if probability > 0.9:
                        confidence_level = "Very High"
                        emoji = "💯"
                    elif probability > 0.75:
                        confidence_level = "High"
                        emoji = "👍"
                    elif probability > 0.6:
                        confidence_level = "Moderate"
                        emoji = "🤔"
                    else:
                        confidence_level = "Low"
                        emoji = "⚠️"
                    
                    st.info(f"{emoji} Confidence Level: **{confidence_level}**")
    
    # Example messages section
    st.markdown("---")
    st.subheader("💡 Example Messages")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**🔴 Spam Examples:**")
        spam_examples = [
            "Congratulations! You've won a free iPhone. Click here to claim.",
            "URGENT! Your account will be closed. Verify now at bit.ly/verify",
            "Win £1000 cash prize! Text WIN to 12345 now!",
            "Free entry to win FA Cup tickets. Text FA to 87121."
        ]
        
        for i, example in enumerate(spam_examples, 1):
            if st.button(f"Try Example {i}", key=f"spam_{i}"):
                st.session_state['example_text'] = example
                st.rerun()
    
    with col2:
        st.markdown("**🟢 Ham Examples:**")
        ham_examples = [
            "Hey, are we still meeting for lunch tomorrow at 1pm?",
            "Thanks for your help today, really appreciate it!",
            "Can you pick up some milk on your way home?",
            "Meeting rescheduled to 3pm. See you in conference room."
        ]
        
        for i, example in enumerate(ham_examples, 1):
            if st.button(f"Try Example {i}", key=f"ham_{i}"):
                st.session_state['example_text'] = example
                st.rerun()
    
    # Check if example was selected
    if 'example_text' in st.session_state:
        st.info(f"Selected example: {st.session_state['example_text']}")
        del st.session_state['example_text']
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; font-size: 0.9em;'>
        <p>SMS Spam Classifier | Built with Streamlit & scikit-learn</p>
        <p>Homework 3 - Machine Learning Project</p>
    </div>
    """, unsafe_allow_html=True)


def show_visualizations():
    """Show advanced visualizations."""
    
    st.title("📊 Performance Visualizations")
    st.markdown("""
    Explore detailed performance metrics and visualizations of the SMS spam classifier.
    """)
    
    # Load metrics
    metrics_data = load_metrics()
    
    if not metrics_data:
        st.warning("No metrics data available. Please train a model first.")
        return
    
    # Display key metrics in cards
    st.subheader("📈 Performance Summary")
    
    metrics = metrics_data.get('metrics', {})
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Accuracy",
            f"{metrics.get('accuracy', 0):.2%}",
            help="Overall correctness of predictions"
        )
    
    with col2:
        st.metric(
            "Precision",
            f"{metrics.get('precision', 0):.2%}",
            help="Accuracy of spam predictions"
        )
    
    with col3:
        st.metric(
            "Recall",
            f"{metrics.get('recall', 0):.2%}",
            help="Percentage of spam correctly identified"
        )
    
    with col4:
        st.metric(
            "F1-Score",
            f"{metrics.get('f1_score', 0):.2%}",
            help="Harmonic mean of precision and recall"
        )
    
    st.markdown("---")
    
    # Create two columns for charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Performance Radar")
        radar_fig = create_performance_radar_chart()
        if radar_fig:
            st.pyplot(radar_fig)
        else:
            st.info("Radar chart not available")
    
    with col2:
        st.subheader("🔄 Confusion Matrix")
        cm_image = load_confusion_matrix_image()
        if cm_image:
            st.image(cm_image, use_column_width=True)
        else:
            st.info("Confusion matrix not available")
    
    st.markdown("---")
    
    # Model comparison (if multiple models trained)
    st.subheader("📊 Model Comparison")
    comparison_fig = create_metrics_comparison_chart()
    if comparison_fig:
        st.pyplot(comparison_fig)
    else:
        st.info("Train multiple models to see comparison")
    
    st.markdown("---")
    
    # Dataset information
    st.subheader("ℹ️ Dataset Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if 'dataset_size' in metrics_data:
            st.info(f"**Test Samples:** {metrics_data['dataset_size']}")
    
    with col2:
        if 'train_test_ratio' in metrics_data:
            test_pct = metrics_data['train_test_ratio'] * 100
            st.info(f"**Test Split:** {test_pct:.0f}%")
    
    with col3:
        if 'model_type' in metrics_data:
            model_name = metrics_data['model_type'].replace('_', ' ').title()
            st.info(f"**Model:** {model_name}")


# =============================================================================
# Application Entry Point
# =============================================================================

if __name__ == "__main__":
    main()
