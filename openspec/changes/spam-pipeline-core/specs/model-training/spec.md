# Model Training Capability

## ADDED Requirements

### Requirement: Naive Bayes Training
The system SHALL train a Multinomial Naive Bayes classifier for spam detection.

#### Scenario: Train with default parameters
- **WHEN** `train_naive_bayes()` is called with training data and labels
- **THEN** initialize MultinomialNB with alpha=1.0 (Laplace smoothing)
- **AND** fit model on TF-IDF feature matrix
- **AND** return trained model object

#### Scenario: Train with custom alpha
- **WHEN** `train_naive_bayes()` is called with alpha=0.5
- **THEN** use specified alpha for smoothing parameter
- **AND** fit model successfully

#### Scenario: Handle invalid features
- **WHEN** training features contain negative values
- **THEN** raise ValueError (MultinomialNB requires non-negative features)

#### Scenario: Verify model training
- **WHEN** model training completes
- **THEN** model SHALL have learned class priors from training data
- **AND** model SHALL be able to predict on new samples

### Requirement: Logistic Regression Training (Alternative)
The system SHALL support Logistic Regression as an alternative classification model.

#### Scenario: Train with default parameters
- **WHEN** `train_logistic_regression()` is called with training data
- **THEN** initialize LogisticRegression with C=1.0, max_iter=1000
- **AND** use 'lbfgs' solver for optimization
- **AND** return trained model object

#### Scenario: Train with L2 regularization
- **WHEN** LogisticRegression is initialized with penalty='l2'
- **THEN** apply L2 regularization to prevent overfitting

#### Scenario: Handle convergence warnings
- **WHEN** model does not converge within max_iter iterations
- **THEN** log warning message with suggestion to increase max_iter or adjust C
- **AND** still return the model (may be usable)

### Requirement: Model Selection
The system SHALL allow choosing between different classifier types.

#### Scenario: Select model by name
- **WHEN** `train_model()` is called with model_type='naive_bayes'
- **THEN** train and return Multinomial Naive Bayes classifier

#### Scenario: Select Logistic Regression
- **WHEN** `train_model()` is called with model_type='logistic_regression'
- **THEN** train and return Logistic Regression classifier

#### Scenario: Invalid model type
- **WHEN** `train_model()` is called with unsupported model_type
- **THEN** raise ValueError listing valid model types

### Requirement: Model Persistence
The system SHALL save trained models to disk for later use.

#### Scenario: Save model with timestamp
- **WHEN** `save_model()` is called with trained model
- **THEN** save model to `models/` directory using joblib
- **AND** include model type and timestamp in filename
- **AND** format: `{model_type}_model_{timestamp}.pkl`
- **AND** return path to saved file

#### Scenario: Save with custom filename
- **WHEN** `save_model()` is called with custom filename parameter
- **THEN** use specified filename instead of auto-generated name
- **AND** ensure .pkl extension is added if missing

#### Scenario: Load saved model
- **WHEN** `load_model()` is called with path to saved model file
- **THEN** load and return model object using joblib
- **AND** loaded model SHALL produce identical predictions to original

#### Scenario: Handle save directory creation
- **WHEN** `models/` directory does not exist
- **THEN** create directory automatically before saving
- **AND** do not raise error

### Requirement: Training Configuration
The system SHALL support configurable training parameters.

#### Scenario: Set random state
- **WHEN** training involves randomization (e.g., LogisticRegression)
- **THEN** accept random_state parameter for reproducibility
- **AND** use default random_state=42 if not specified

#### Scenario: Configure class weights
- **WHEN** `train_model()` is called with class_weight='balanced'
- **THEN** automatically adjust weights inversely proportional to class frequencies
- **AND** handle imbalanced datasets appropriately

#### Scenario: Validate input shapes
- **WHEN** training features and labels have mismatched lengths
- **THEN** raise ValueError with shapes of both inputs

### Requirement: Training Metrics Logging
The system SHALL log training progress and model information.

#### Scenario: Log training start
- **WHEN** model training begins
- **THEN** log model type, number of training samples, and number of features

#### Scenario: Log training completion
- **WHEN** model training completes
- **THEN** log elapsed training time
- **AND** log model hyperparameters used
- **AND** log path where model was saved

#### Scenario: Log class distribution
- **WHEN** training data is provided
- **THEN** log count of samples per class (ham vs spam)
- **AND** warn if severe imbalance detected (>95:5 ratio)
