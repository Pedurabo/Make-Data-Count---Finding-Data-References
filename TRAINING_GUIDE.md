# Enhanced Training Pipeline Guide

This guide explains how to use the comprehensive training pipeline for the Make Data Count competition.

## Overview

The enhanced training pipeline includes:
- **Cross-validation training** with detailed metrics
- **Ensemble training** with multiple transformer models
- **Comprehensive evaluation** with visualizations
- **Early stopping** and learning rate scheduling
- **Detailed logging** and progress tracking
- **Automated submission generation**

## Quick Start

### 1. Basic Training

```bash
# Run comprehensive training (recommended)
python train_comprehensive.py --mode comprehensive

# Run single model training with cross-validation
python train_comprehensive.py --mode single

# Run ensemble training only
python train_comprehensive.py --mode ensemble
```

### 2. Evaluate Existing Model

```bash
# Evaluate a trained model
python train_comprehensive.py --mode evaluate --model-path path/to/model
```

### 3. Using the Original Training Script

```bash
# Basic training
python src/train.py

# Cross-validation training
python src/train.py --cross-validate --n-folds 5

# Ensemble training
python src/train.py --ensemble --n-models 3

# Skip feature extraction
python src/train.py --skip-features

# Load pre-trained model
python src/train.py --model-path path/to/model --skip-training
```

## Training Modes

### Comprehensive Training (`--mode comprehensive`)

This is the recommended mode that runs:
1. **Data loading and preprocessing**
2. **Feature extraction**
3. **Cross-validation training** (5 folds)
4. **Ensemble training** (3 models)
5. **Model evaluation** on test set
6. **Submission generation** with best model
7. **Results saving** with visualizations

**Output:**
- `comprehensive_training_results/` directory
- Training history plots
- Model comparison charts
- Evaluation metrics
- Submission file

### Single Model Training (`--mode single`)

Runs cross-validation training with a single model:
- 5-fold cross-validation
- Detailed fold-by-fold metrics
- Training history visualization

**Output:**
- `single_model_results/` directory
- Cross-validation results
- Training plots

### Ensemble Training (`--mode ensemble`)

Trains multiple transformer models:
- PubMedBERT
- SciBERT
- BioBERT
- Cross-validation for each model
- Model comparison

**Output:**
- `ensemble_results/` directory
- Ensemble model results
- Performance comparison

### Model Evaluation (`--mode evaluate`)

Evaluates an existing trained model:
- Cross-validation evaluation
- Test set evaluation (if labels available)
- Detailed metrics and visualizations

**Output:**
- `model_evaluation_results/` directory
- Evaluation report
- Performance visualizations

## Advanced Configuration

### Model Configuration

Edit `src/utils/config.py` to modify:
- Model names and architectures
- Training hyperparameters
- Data processing settings

```python
# Model settings
MODEL_NAME = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3

# Alternative models
# "allenai/scibert_scivocab_uncased"
# "dmis-lab/biobert-base-cased-v1.2"
```

### Training Parameters

The training script supports various parameters:

```bash
# Cross-validation with custom folds
python src/train.py --cross-validate --n-folds 10

# Ensemble with custom number of models
python src/train.py --ensemble --n-models 5

# Custom output directory
python src/train.py --output-dir my_results

# Skip specific steps
python src/train.py --skip-features --skip-training
```

## Model Architecture

### Transformer Model Features

- **Early Stopping**: Prevents overfitting
- **Learning Rate Scheduling**: Linear and cosine schedules
- **Gradient Accumulation**: For larger effective batch sizes
- **Weight Decay**: Regularization
- **Progress Tracking**: Real-time training progress
- **GPU Support**: Automatic CUDA detection

### Training Enhancements

- **Stratified Cross-Validation**: Maintains class distribution
- **Model Checkpointing**: Saves best models
- **Comprehensive Metrics**: F1, precision, recall, ROC AUC
- **Visualization**: Training curves, confusion matrices
- **Logging**: Detailed training logs

## Evaluation Metrics

The pipeline calculates comprehensive metrics:

### Basic Metrics
- **Accuracy**: Overall prediction accuracy
- **F1 Score**: Weighted, macro, and micro averages
- **Precision**: Weighted and macro averages
- **Recall**: Weighted and macro averages

### Advanced Metrics
- **ROC AUC**: Area under ROC curve
- **Per-class Metrics**: Individual class performance
- **Confusion Matrix**: Detailed error analysis
- **Probability Statistics**: Prediction confidence

### Cross-Validation Metrics
- **Fold-wise Performance**: Individual fold results
- **Overall Performance**: Aggregated metrics
- **Standard Deviation**: Performance stability

## Output Structure

### Training Results

```
training_results/
├── training_results_YYYYMMDD_HHMMSS.json
├── training_history.png
├── model_comparison.png
├── evaluation_visualizations.png
└── test_set_evaluation.png
```

### JSON Results Structure

```json
{
  "timestamp": "2024-01-01T12:00:00",
  "train_data_shape": [1000, 5],
  "test_data_shape": [200, 4],
  "cross_validation": {
    "fold_results": [...],
    "overall_f1": 0.85,
    "avg_fold_f1": 0.84
  },
  "ensemble_training": {
    "model_1": {...},
    "model_2": {...},
    "model_3": {...}
  },
  "evaluation": {
    "f1_weighted": 0.86,
    "confusion_matrix": [...],
    "classification_report": {...}
  }
}
```

## Performance Optimization

### GPU Usage
- Automatically detects CUDA availability
- Uses GPU for training and inference
- Memory-efficient batch processing

### Memory Management
- Gradient accumulation for large models
- Automatic memory cleanup
- Progress tracking with memory usage

### Training Speed
- Early stopping to avoid unnecessary epochs
- Efficient data loading
- Parallel processing where possible

## Troubleshooting

### Common Issues

1. **Out of Memory**
   ```bash
   # Reduce batch size
   # Edit src/utils/config.py
   BATCH_SIZE = 8  # Reduce from 16
   ```

2. **Slow Training**
   ```bash
   # Use GPU if available
   # Check CUDA installation
   python -c "import torch; print(torch.cuda.is_available())"
   ```

3. **Poor Performance**
   ```bash
   # Try different models
   # Increase training epochs
   # Adjust learning rate
   ```

### Debug Mode

Enable detailed logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Check Data

Verify data loading:
```bash
python src/process_data.py
```

## Best Practices

### 1. Data Preparation
- Ensure clean text data
- Check for missing values
- Verify label distribution

### 2. Model Selection
- Start with PubMedBERT for biomedical data
- Try ensemble for better performance
- Use cross-validation for reliable estimates

### 3. Hyperparameter Tuning
- Adjust learning rate (1e-5 to 5e-5)
- Try different batch sizes (8, 16, 32)
- Experiment with epochs (2-5)

### 4. Evaluation
- Always use cross-validation
- Check for overfitting
- Monitor training curves

### 5. Submission
- Validate submission format
- Check for missing predictions
- Verify file structure

## Integration with CI/CD

The training pipeline integrates with the Jenkins CI/CD:

```bash
# Run training in CI/CD
python src/train.py --cross-validate --output-dir jenkins_results

# Run evaluation
python src/evaluate_model.py --model-path models/best_model --cross-validate
```

## Next Steps

1. **Experiment with different models**
2. **Try ensemble combinations**
3. **Optimize hyperparameters**
4. **Analyze feature importance**
5. **Improve data preprocessing**

For more details, see:
- `PROJECT_GUIDE.md` - Project overview
- `src/train.py` - Training implementation
- `src/evaluate_model.py` - Evaluation implementation
- `src/models/transformer_model.py` - Model architecture
