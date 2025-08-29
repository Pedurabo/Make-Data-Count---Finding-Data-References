# Make Data Count - Project Guide

## Overview

This project provides a comprehensive framework for the **Make Data Count - Finding Data References** Kaggle competition. The goal is to identify and classify data citations in scientific papers as either Primary or Secondary.

## Project Structure

```
├── README.md                 # Project overview
├── requirements.txt          # Python dependencies
├── PROJECT_GUIDE.md         # This guide
├── data/                    # Data files
│   ├── train/              # Training data
│   ├── test/               # Test data
│   └── external/           # External datasets
├── notebooks/              # Jupyter notebooks
│   └── 01_exploratory_analysis.py
├── src/                    # Source code
│   ├── preprocessing/      # Data preprocessing
│   │   └── text_processor.py
│   ├── features/          # Feature engineering
│   │   └── feature_extractor.py
│   ├── models/            # Model implementations
│   │   └── transformer_model.py
│   ├── utils/             # Utilities
│   │   ├── config.py
│   │   └── data_loader.py
│   ├── train.py           # Training script
│   └── generate_submission.py
├── models/                # Trained models
└── submissions/           # Competition submissions
```

## Quick Start

### 1. Setup Environment

```bash
# Install dependencies
pip install -r requirements.txt

# Download required NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"

# Download spaCy model (optional)
python -m spacy download en_core_web_sm
```

### 2. Data Preparation

Download the competition data and place files in the appropriate directories:
- Training documents: `data/train/train/` (PDF and XML files)
- Test documents: `data/test/test/` (PDF and XML files)
- Training labels: `data/train/train_labels.csv`
- Sample submission: `data/test/sample_submission.csv`

**Note**: The dataset contains PDF and XML files of scientific papers, not CSV text files.

### 3. Data Processing

```bash
# Process the raw PDF/XML files to extract text
cd src
python process_data.py --mode both --max-documents 100

# Process only training data
python process_data.py --mode train --max-documents 50

# Process only test data
python process_data.py --mode test --max-documents 50
```

### 4. Exploratory Analysis

```bash
# Run exploratory analysis
cd notebooks
python 01_exploratory_analysis.py
```

### 5. Model Training

```bash
# Train the model
cd src
python train.py

# Train with custom options
python train.py --skip-features --model-path /path/to/pretrained/model
```

### 6. Generate Submission

```bash
# Generate submission
python generate_submission.py --model-path models/transformer_model_YYYYMMDD_HHMMSS

# Generate with custom test data
python generate_submission.py --model-path models/model --test-data /path/to/test.csv --output my_submission.csv
```

## Key Components

### 1. Document Processing (`src/preprocessing/document_processor.py`)

The `DocumentProcessor` class handles:
- PDF text extraction using PyPDF2 and pdfplumber
- XML text extraction using lxml
- Batch processing of document files
- Article ID extraction from filenames

**Key Methods:**
- `extract_text_from_pdf(pdf_path)`: Extract text from PDF files
- `extract_text_from_xml(xml_path)`: Extract text from XML files
- `process_documents_batch(directory)`: Process all documents in a directory

### 2. Text Processing (`src/preprocessing/text_processor.py`)

The `TextProcessor` class handles:
- Text cleaning and normalization
- DOI and dataset identifier extraction
- Data reference pattern detection
- Context extraction

**Key Methods:**
- `extract_dois(text)`: Extract DOIs from text
- `extract_dataset_identifiers(text)`: Extract all dataset identifiers
- `find_data_references(text)`: Find data reference patterns
- `normalize_doi(doi)`: Normalize DOI format

### 3. Feature Engineering (`src/features/feature_extractor.py`)

The `FeatureExtractor` class provides:
- Basic text features (length, word count, etc.)
- Data reference features (DOI count, keyword counts)
- Section features (method, results, etc.)
- Citation features
- TF-IDF and topic modeling features

**Key Methods:**
- `extract_all_features(text)`: Extract all features
- `fit_vectorizers(texts)`: Fit text vectorizers
- `extract_features_batch(texts)`: Extract features for multiple texts

### 4. Transformer Model (`src/models/transformer_model.py`)

The `TransformerModel` class implements:
- BERT-based classification model
- Training and evaluation pipeline
- Prediction and probability estimation
- Model saving and loading

**Key Methods:**
- `train(train_loader, val_loader)`: Train the model
- `predict(texts)`: Make predictions
- `predict_proba(texts)`: Get prediction probabilities
- `save_model(path)`: Save trained model

### 5. Data Loading (`src/utils/data_loader.py`)

The `DataLoader` class handles:
- Loading training and test data
- Data validation
- Submission template creation
- Submission validation and saving

### 6. Configuration (`src/utils/config.py`)

Centralized configuration including:
- Model parameters
- File paths
- Keywords and patterns
- Training settings

## Competition Approach

### 1. Data Understanding

The competition requires identifying:
- **Primary citations**: Data generated as part of the study
- **Secondary citations**: Data reused from existing sources

Key challenges:
- ~86% of research data remain "uncited"
- Variable citation formats
- DOI format variations
- Context-dependent classification

### 2. Feature Engineering Strategy

**Text-based features:**
- Basic statistics (length, word count, sentence count)
- DOI patterns and counts
- Data reference keywords
- Section indicators
- Citation patterns

**Advanced features:**
- TF-IDF vectors
- Topic modeling (LDA, NMF)
- Context windows around references

### 3. Model Architecture

**Transformer-based approach:**
- Pre-trained BERT model (PubMedBERT for scientific text)
- Fine-tuning for binary classification
- Context-aware predictions

**Alternative approaches:**
- Rule-based classification
- Traditional ML (Random Forest, SVM)
- Ensemble methods

### 4. Evaluation Strategy

**F1-Score optimization:**
- Cross-validation with stratification
- Hyperparameter tuning
- Ensemble methods
- Threshold optimization

## Usage Examples

### Basic Training Pipeline

```python
from src.utils.data_loader import DataLoader
from src.models.transformer_model import TransformerModel

# Load data
data_loader = DataLoader()
train_data = data_loader.load_train_data()

# Initialize model
model = TransformerModel()

# Prepare data
train_texts = train_data['text'].tolist()
train_labels = train_data['type'].tolist()
train_loader, val_loader = model.prepare_data(train_texts, train_labels)

# Train model
history = model.train(train_loader, val_loader)

# Save model
model.save_model('models/my_model')
```

### Feature Extraction

```python
from src.features.feature_extractor import FeatureExtractor

# Initialize feature extractor
extractor = FeatureExtractor(max_features=1000, n_components=50)

# Extract features
texts = ['sample text 1', 'sample text 2']
features = extractor.extract_features_batch(texts)
print(f"Feature matrix shape: {features.shape}")
```

### Submission Generation

```python
from src.generate_submission import SubmissionGenerator

# Initialize generator
generator = SubmissionGenerator('models/trained_model')

# Load test data
test_data = pd.read_csv('data/test/test.csv')

# Generate submission
submission = generator.generate_submission(test_data)

# Validate and save
generator.validate_and_save(submission, 'my_submission.csv')
```

## Configuration Options

### Model Configuration

```python
# In src/utils/config.py
MODEL_NAME = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
MAX_TEXT_LENGTH = 512
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
```

### Feature Configuration

```python
# Keywords for classification
PRIMARY_KEYWORDS = [
    "generated", "collected", "measured", "obtained", "acquired", "recorded",
    "sampled", "extracted", "prepared", "synthesized", "produced", "created"
]

SECONDARY_KEYWORDS = [
    "obtained from", "retrieved from", "downloaded from", "accessed from",
    "available at", "published by", "provided by", "supplied by"
]
```

## Troubleshooting

### Common Issues

1. **Import errors**: Ensure you're in the correct directory and have installed all dependencies
2. **Memory issues**: Reduce batch size or max text length
3. **Model loading errors**: Check model path and file integrity
4. **Data loading errors**: Verify file paths and formats

### Performance Optimization

1. **Use GPU**: Set device to 'cuda' if available
2. **Reduce features**: Lower max_features and n_components
3. **Batch processing**: Process data in smaller batches
4. **Model compression**: Use smaller pre-trained models

## Competition Timeline

- **Entry Deadline**: September 2, 2025
- **Final Submission**: September 9, 2025
- **Prizes**: $100,000 total ($40k, $20k, $17k, $13k, $10k)

## Next Steps

1. **Data Analysis**: Run exploratory analysis to understand data patterns
2. **Feature Engineering**: Experiment with different feature combinations
3. **Model Training**: Train and validate models
4. **Ensemble Methods**: Combine multiple approaches
5. **Hyperparameter Tuning**: Optimize model parameters
6. **Submission Generation**: Create final submission

## Resources

- [Competition Page](https://kaggle.com/competitions/make-data-count-finding-data-references)
- [Make Data Count Initiative](https://makedatacount.org/)
- [PubMedBERT Documentation](https://huggingface.co/microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext)
- [Transformers Library](https://huggingface.co/docs/transformers/)

## Contributing

This framework is designed to be modular and extensible. Feel free to:
- Add new feature extractors
- Implement different model architectures
- Improve text processing
- Add new evaluation metrics
- Optimize performance

## License

This project is for educational and competition purposes. Please respect the competition rules and data usage guidelines.
