# Make Data Count - Finding Data References

## Competition Overview

This project addresses the Kaggle competition "Make Data Count - Finding Data References" which aims to identify and classify data citations in scientific papers.

### Goal
Identify all data citations from full text of scientific literature and classify them as:
- **Primary**: Raw/processed data generated as part of the paper for the study
- **Secondary**: Raw/processed data derived/reused from existing records or published data

### Evaluation
- **Metric**: F1-Score (balances precision and recall)
- **Submission Format**: CSV with columns: `row_id, article_id, dataset_id, type`

### Key Challenges
1. ~86% of research data remain "uncited" in current systems
2. Data references appear in various formats throughout papers
3. Variable language used to describe data relationships
4. DOIs may appear with/without 'https://doi.org' prefix

## Project Structure

```
├── data/                   # Data files
│   ├── train/             # Training data
│   ├── test/              # Test data
│   └── external/          # External datasets
├── notebooks/             # Jupyter notebooks
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_development.ipynb
│   └── 04_submission.ipynb
├── src/                   # Source code
│   ├── preprocessing/     # Data preprocessing modules
│   ├── features/          # Feature engineering modules
│   ├── models/            # Model implementations
│   └── utils/             # Utility functions
├── models/                # Trained models
├── submissions/           # Competition submissions
└── requirements.txt       # Python dependencies
```

## Approach

### 1. Data Understanding
- Analyze text patterns in scientific papers
- Identify common data reference formats
- Understand DOI patterns and variations

### 2. Feature Engineering
- Text preprocessing and normalization
- Pattern matching for data references
- Context extraction around potential citations
- DOI validation and standardization

### 3. Model Development
- Text classification models (BERT, RoBERTa, etc.)
- Named Entity Recognition for data identification
- Multi-label classification for citation types

### 4. Evaluation & Submission
- Cross-validation strategies
- F1-score optimization
- Submission format compliance

## Key Files to Create

1. **Data preprocessing pipeline**
2. **Feature extraction modules**
3. **Model training scripts**
4. **Submission generation utilities**

## Timeline
- **Entry Deadline**: September 2, 2025
- **Final Submission**: September 9, 2025

## Prizes
- 1st Place: $40,000
- 2nd Place: $20,000
- 3rd Place: $17,000
- 4th Place: $13,000
- 5th Place: $10,000
