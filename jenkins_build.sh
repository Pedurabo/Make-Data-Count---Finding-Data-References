#!/bin/bash
# Jenkins Build Script for Make Data Count Competition
# Triggers the CI/CD pipeline for full dataset training and submission generation

set -e

echo "=== Jenkins CI/CD Pipeline for Make Data Count Competition ==="
echo "Build started at: $(date)"
echo "Build number: ${BUILD_NUMBER:-manual}"
echo "Workspace: ${WORKSPACE:-$(pwd)}"

# Environment setup
export PYTHON_VERSION='3.13'
export PROJECT_NAME='make-data-count'
export WORKSPACE_DIR="${WORKSPACE:-$(pwd)}"
export MODELS_DIR="${WORKSPACE_DIR}/models"
export SUBMISSIONS_DIR="${WORKSPACE_DIR}/submissions"
export LOGS_DIR="${WORKSPACE_DIR}/logs"

# Create necessary directories
mkdir -p "${MODELS_DIR}"
mkdir -p "${SUBMISSIONS_DIR}"
mkdir -p "${LOGS_DIR}"
mkdir -p "${WORKSPACE_DIR}/artifacts"

echo "=== Environment Information ==="
echo "Python version: $(python --version)"
echo "Working directory: ${WORKSPACE_DIR}"
echo "Date: $(date)"
echo "Build number: ${BUILD_NUMBER:-manual}"

# Stage 1: Install Dependencies
echo "=== Stage 1: Installing Dependencies ==="
python -m pip install --upgrade pip
pip install -r requirements.txt

# Install additional CI/CD dependencies
pip install pytest pytest-cov coverage
pip install black flake8 mypy
pip install jupyter nbconvert

echo "=== Installed Packages ==="
pip list | grep -E "(torch|transformers|pandas|numpy|scikit-learn)"

# Stage 2: Code Quality Check
echo "=== Stage 2: Code Quality Check ==="

echo "=== Running Black (Code Formatting) ==="
black --check --diff src/ || echo "Code formatting issues found"

echo "=== Running Flake8 (Style Check) ==="
flake8 src/ --max-line-length=100 --ignore=E203,W503 || echo "Style issues found"

echo "=== Running MyPy ==="
mypy src/ --ignore-missing-imports || echo "Type checking issues found"

# Stage 3: Data Processing
echo "=== Stage 3: Processing Competition Data ==="

echo "=== Processing Full Training Data ==="
python src/process_data.py --mode train --max-documents 0

echo "=== Processing Full Test Data ==="
python src/process_data.py --mode test --max-documents 0

echo "=== Verifying Dataset Size ==="
python -c "
import pandas as pd
train_df = pd.read_csv('models/processed_train_data.csv')
test_df = pd.read_csv('models/processed_test_data.csv')
print(f'Training samples: {len(train_df)}')
print(f'Test samples: {len(test_df)}')
print(f'Training label distribution: {train_df[\"type\"].value_counts().to_dict()}')
"

# Stage 4: Model Training
echo "=== Stage 4: Full Dataset Competition Training ==="

echo "=== Starting Comprehensive Training ==="
python train_with_full_dataset.py

echo "=== Training Results Summary ==="
if [ -f "full_dataset_training_results.json" ]; then
    python -c "
import json
with open('full_dataset_training_results.json', 'r') as f:
    results = json.load(f)
print(f'Cross-validation F1: {results[\"cv_mean\"]:.4f} ± {results[\"cv_std\"]:.4f}')
print(f'Dataset size: {results[\"dataset_size\"]} samples')
print(f'Label distribution: {results[\"label_distribution\"]}')
"
fi

# Stage 5: Generate Submission
echo "=== Stage 5: Generating Competition Submission ==="

echo "=== Generating Competition Submission ==="
python generate_competition_submission.py

echo "=== Submission Statistics ==="
if [ -f "submission_statistics.json" ]; then
    python -c "
import json
with open('submission_statistics.json', 'r') as f:
    stats = json.load(f)
print(f'Total predictions: {stats[\"total_predictions\"]}')
print(f'Prediction distribution: {stats[\"prediction_distribution\"]}')
print(f'Average confidence: {stats[\"average_confidence\"]:.4f}')
"
fi

# Validate submission format
echo "=== Submission Validation ==="
python -c "
import pandas as pd
df = pd.read_csv('competition_submission.csv')
print(f'Submission validation: {len(df)} predictions')
print(f'Required columns: {list(df.columns)}')
print(f'Format check: {\"article_id\" in df.columns and \"dataset_id\" in df.columns and \"type\" in df.columns}')
"

# Stage 6: Archive Results
echo "=== Stage 6: Archiving Results ==="

# Copy logs
cp -r *.log "${LOGS_DIR}/" 2>/dev/null || true

# Archive artifacts
echo "=== Archived Artifacts ==="
echo "Models: final_full_dataset_model/, best_full_dataset_model/"
echo "Results: *_training_results.json"
echo "Submission: competition_submission.csv"
echo "Statistics: submission_statistics.json"
echo "Logs: ${LOGS_DIR}/"

# Stage 7: Final Summary
echo "=== Stage 7: Build Summary ==="
echo "✅ Build ${BUILD_NUMBER:-manual} completed successfully"
echo "📊 Model saved to: ${MODELS_DIR}"
echo "📤 Submission saved to: competition_submission.csv"
echo "📈 Results saved to: full_dataset_training_results.json"
echo "📋 Statistics saved to: submission_statistics.json"

# Clean up temporary files
echo "=== Cleaning up workspace ==="
find . -name "*.pyc" -delete
find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find . -name "*.tmp" -delete

echo "=== Jenkins CI/CD Pipeline Completed Successfully ==="
echo "Build completed at: $(date)"
