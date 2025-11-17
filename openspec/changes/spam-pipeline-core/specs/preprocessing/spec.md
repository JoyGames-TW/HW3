# Preprocessing Capability

## ADDED Requirements

### Requirement: Data Loading
The system SHALL load SMS spam dataset from CSV file without header row.

#### Scenario: Load valid CSV file
- **WHEN** `load_data()` is called with path to `sms_spam_no_header.csv`
- **THEN** return a pandas DataFrame with two columns: `label` and `text`
- **AND** preserve all rows from the original file
- **AND** handle UTF-8 encoding correctly

#### Scenario: Handle missing file
- **WHEN** `load_data()` is called with non-existent file path
- **THEN** raise FileNotFoundError with descriptive message

#### Scenario: Handle invalid CSV format
- **WHEN** CSV file does not have exactly two columns
- **THEN** raise ValueError indicating expected format

### Requirement: Label Encoding
The system SHALL convert text labels to numeric format for classification.

#### Scenario: Encode ham label
- **WHEN** label column contains "ham"
- **THEN** encode as integer 0

#### Scenario: Encode spam label
- **WHEN** label column contains "spam"
- **THEN** encode as integer 1

#### Scenario: Handle unexpected label
- **WHEN** label column contains value other than "ham" or "spam"
- **THEN** raise ValueError with list of valid labels

### Requirement: Text Cleaning
The system SHALL normalize text messages for consistent feature extraction.

#### Scenario: Convert to lowercase
- **WHEN** text contains uppercase characters
- **THEN** convert entire text to lowercase

#### Scenario: Normalize whitespace
- **WHEN** text contains multiple consecutive spaces or tabs
- **THEN** replace with single space
- **AND** strip leading and trailing whitespace

#### Scenario: Preserve special characters
- **WHEN** text contains punctuation or numbers
- **THEN** preserve them for TF-IDF analysis
- **AND** do not remove URLs or special tokens (they may be spam indicators)

### Requirement: Train-Test Split
The system SHALL divide dataset into training and testing subsets with reproducibility.

#### Scenario: Default split ratio
- **WHEN** `split_data()` is called without test_size parameter
- **THEN** use 20% for test set and 80% for training set

#### Scenario: Custom split ratio
- **WHEN** `split_data()` is called with test_size=0.3
- **THEN** use 30% for test set and 70% for training set

#### Scenario: Reproducible splitting
- **WHEN** `split_data()` is called with random_state=42
- **THEN** produce identical split across multiple runs
- **AND** maintain stratification by label distribution

#### Scenario: Validate split sizes
- **WHEN** split is complete
- **THEN** train + test rows SHALL equal total dataset rows
- **AND** no row appears in both sets

### Requirement: TF-IDF Vectorization
The system SHALL transform text messages into numerical feature vectors using TF-IDF.

#### Scenario: Fit vectorizer on training data
- **WHEN** `create_tfidf_features()` is called with training texts
- **THEN** fit TfidfVectorizer with max_features=5000
- **AND** use ngram_range=(1, 2) for unigrams and bigrams
- **AND** use min_df=2 to ignore very rare terms
- **AND** return feature matrix with shape (n_samples, n_features)

#### Scenario: Transform test data
- **WHEN** test data is transformed using fitted vectorizer
- **THEN** use same vocabulary as training (no new features)
- **AND** return feature matrix with same number of columns as training

#### Scenario: Handle empty text
- **WHEN** input text is empty string
- **THEN** return zero vector without errors

#### Scenario: Vectorizer persistence
- **WHEN** vectorizer is fitted
- **THEN** provide function to save vectorizer to disk using joblib
- **AND** provide function to load vectorizer from disk
- **AND** loaded vectorizer produces identical output to original

### Requirement: Data Validation
The system SHALL validate input data quality and format.

#### Scenario: Check for null values
- **WHEN** dataset contains null or NaN values
- **THEN** raise ValueError indicating row numbers with missing data

#### Scenario: Check minimum dataset size
- **WHEN** dataset contains fewer than 100 rows
- **THEN** raise ValueError indicating insufficient data for training

#### Scenario: Verify label distribution
- **WHEN** dataset is loaded successfully
- **THEN** log the count and percentage of ham vs spam messages
- **AND** warn if class imbalance exceeds 90:10 ratio
