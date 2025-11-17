# Streamlit Web Application

## 🚀 Quick Start

### Launch the Streamlit App

**Method 1: Using the launcher script**
```bash
python run_streamlit.py
```

**Method 2: Direct Streamlit command**
```bash
streamlit run src/ui/streamlit_app.py
```

The app will open automatically in your default web browser at `http://localhost:8501`

## 📱 Application Features

### Main Interface
1. **Text Input**: Enter or paste an SMS message
2. **Predict Button**: Classify the message as Spam or Ham
3. **Results Display**: 
   - Prediction label (Spam 🔴 or Ham 🟢)
   - Confidence score with visual progress bar
   - Interpretation of confidence level

### Sidebar Metrics
- **Model Performance**: Accuracy, Precision, Recall, F1-Score
- **Confusion Matrix**: Visual heatmap of model performance
- **Model Information**: Model type and dataset statistics

### Example Messages
- Pre-loaded spam and ham examples
- Click any example to test the classifier instantly

## 🎨 Features

✅ **Real-time Prediction**: Instant spam detection  
✅ **Confidence Scores**: Probability-based predictions  
✅ **Performance Metrics**: Complete evaluation statistics  
✅ **Confusion Matrix**: Visual performance breakdown  
✅ **Example Messages**: Quick testing with pre-loaded samples  
✅ **Responsive Design**: Clean, modern UI with emojis  
✅ **Cached Loading**: Fast model loading with Streamlit caching  

## 🔧 Technical Details

### Model Loading
- Uses `@st.cache_resource` for efficient model loading
- Automatically loads the most recent trained model
- Loads TF-IDF vectorizer for feature extraction

### Prediction Pipeline
1. User enters SMS message
2. Text is cleaned using `clean_text()` from preprocessing module
3. Features extracted via TF-IDF vectorizer
4. Model predicts spam/ham with confidence score
5. Results displayed with visual indicators

### File Structure
```
src/ui/
├── streamlit_app.py    # Main Streamlit application
└── __init__.py         # Module initialization

models/
├── *.pkl               # Trained models
└── tfidf_vectorizer.pkl  # TF-IDF vectorizer

results/
├── metrics.json        # Evaluation metrics
└── confusion_matrix.png  # Confusion matrix image
```

## 📊 Using the App

### Step 1: Enter a Message
Type or paste an SMS message in the text area:
```
Example: "Congratulations! You've won a free prize. Click here now!"
```

### Step 2: Click Predict
The model will analyze the message and return:
- **Classification**: Spam or Ham
- **Confidence**: Probability score (0-100%)

### Step 3: Review Results
- 🔴 **SPAM**: Likely unwanted/promotional content
- 🟢 **HAM**: Likely legitimate message

### Confidence Levels
- 💯 **Very High** (90-100%): Strong confidence
- 👍 **High** (75-90%): Good confidence
- 🤔 **Moderate** (60-75%): Uncertain
- ⚠️ **Low** (<60%): Weak prediction

## 🧪 Testing Examples

### Spam Messages (Should predict 🔴 SPAM)
```
"Congratulations! You've won a free iPhone. Click here to claim."
"URGENT! Your account will be closed. Verify now."
"Win £1000 cash! Text WIN to 12345 now!"
```

### Ham Messages (Should predict 🟢 HAM)
```
"Hey, are we still meeting for lunch tomorrow?"
"Thanks for your help today, really appreciate it!"
"Can you pick up milk on your way home?"
```

## 🛠️ Troubleshooting

### Issue: Models not found
**Solution**: Train models first
```bash
python train_pipeline.py
```

### Issue: Import errors
**Solution**: Ensure all dependencies are installed
```bash
pip install -r requirements.txt
```

### Issue: Port already in use
**Solution**: Specify a different port
```bash
streamlit run src/ui/streamlit_app.py --server.port 8502
```

### Issue: Metrics/confusion matrix not showing
**Solution**: Ensure results files exist
```bash
# Check if files exist
ls results/metrics.json
ls results/confusion_matrix.png
```

## 🌐 Deployment (Streamlit Cloud)

### Prerequisites
1. GitHub repository with this code
2. Streamlit Cloud account (free at share.streamlit.io)

### Steps
1. Push code to GitHub
2. Go to share.streamlit.io
3. Click "New app"
4. Select your repository
5. Set main file path: `src/ui/streamlit_app.py`
6. Click "Deploy"

### Important Notes for Deployment
- ✅ Uses relative paths (compatible with Streamlit Cloud)
- ✅ No training in the app (models pre-trained)
- ✅ All dependencies in requirements.txt
- ⚠️ Ensure model files are committed to repository
- ⚠️ Check file sizes (GitHub has 100MB limit)

## 📝 Configuration

### Streamlit Config (Optional)
Create `.streamlit/config.toml` for custom settings:

```toml
[theme]
primaryColor = "#FF4B4B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"

[server]
headless = true
port = 8501
```

## 🎓 Usage in Different Scenarios

### Demo/Presentation
```bash
# Launch with automatic browser opening
streamlit run src/ui/streamlit_app.py
```

### Development/Testing
```bash
# Launch with live reload
streamlit run src/ui/streamlit_app.py --server.runOnSave true
```

### Production (Local)
```bash
# Launch headless (no browser auto-open)
streamlit run src/ui/streamlit_app.py --server.headless true
```

## 📚 Additional Resources

- [Streamlit Documentation](https://docs.streamlit.io/)
- [Streamlit Gallery](https://streamlit.io/gallery)
- [Deployment Guide](https://docs.streamlit.io/streamlit-community-cloud)

---

**Built with**: Streamlit, scikit-learn, Python  
**Version**: 1.0.0  
**Last Updated**: 2025-11-17
