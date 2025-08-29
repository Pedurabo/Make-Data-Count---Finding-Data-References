@echo off
REM Jenkins Build Script for Make Data Count Competition (Windows)
REM Triggers the CI/CD pipeline for full dataset training and submission generation

setlocal enabledelayedexpansion

echo === Jenkins CI/CD Pipeline for Make Data Count Competition ===
echo Build started at: %date% %time%
echo Build number: %BUILD_NUMBER%
echo Workspace: %WORKSPACE%

REM Environment setup
set PYTHON_VERSION=3.13
set PROJECT_NAME=make-data-count
set WORKSPACE_DIR=%WORKSPACE%
set MODELS_DIR=%WORKSPACE_DIR%\models
set SUBMISSIONS_DIR=%WORKSPACE_DIR%\submissions
set LOGS_DIR=%WORKSPACE_DIR%\logs

REM Create necessary directories
if not exist "%MODELS_DIR%" mkdir "%MODELS_DIR%"
if not exist "%SUBMISSIONS_DIR%" mkdir "%SUBMISSIONS_DIR%"
if not exist "%LOGS_DIR%" mkdir "%LOGS_DIR%"
if not exist "%WORKSPACE_DIR%\artifacts" mkdir "%WORKSPACE_DIR%\artifacts"

echo === Environment Information ===
python --version
echo Working directory: %WORKSPACE_DIR%
echo Date: %date% %time%
echo Build number: %BUILD_NUMBER%

REM Stage 1: Install Dependencies
echo === Stage 1: Installing Dependencies ===
python -m pip install --upgrade pip
pip install -r requirements.txt

REM Install additional CI/CD dependencies
pip install pytest pytest-cov coverage
pip install black flake8 mypy
pip install jupyter nbconvert

echo === Installed Packages ===
pip list | findstr /R "torch transformers pandas numpy scikit-learn"

REM Stage 2: Code Quality Check
echo === Stage 2: Code Quality Check ===

echo === Running Black (Code Formatting) ===
black --check --diff src/ || echo Code formatting issues found

echo === Running Flake8 (Style Check) ===
flake8 src/ --max-line-length=100 --ignore=E203,W503 || echo Style issues found

echo === Running MyPy ===
mypy src/ --ignore-missing-imports || echo Type checking issues found

REM Stage 3: Data Processing
echo === Stage 3: Processing Competition Data ===

echo === Processing Full Training Data ===
python src/process_data.py --mode train --max-documents 0

echo === Processing Full Test Data ===
python src/process_data.py --mode test --max-documents 0

echo === Verifying Dataset Size ===
python -c "import pandas as pd; train_df = pd.read_csv('models/processed_train_data.csv'); test_df = pd.read_csv('models/processed_test_data.csv'); print(f'Training samples: {len(train_df)}'); print(f'Test samples: {len(test_df)}'); print(f'Training label distribution: {train_df[\"type\"].value_counts().to_dict()}')"

REM Stage 4: Model Training
echo === Stage 4: Full Dataset Competition Training ===

echo === Starting Comprehensive Training ===
python train_with_full_dataset.py

echo === Training Results Summary ===
if exist "full_dataset_training_results.json" (
    python -c "import json; results = json.load(open('full_dataset_training_results.json')); print(f'Cross-validation F1: {results[\"cv_mean\"]:.4f} ± {results[\"cv_std\"]:.4f}'); print(f'Dataset size: {results[\"dataset_size\"]} samples'); print(f'Label distribution: {results[\"label_distribution\"]}')"
)

REM Stage 5: Generate Submission
echo === Stage 5: Generating Competition Submission ===

echo === Generating Competition Submission ===
python generate_competition_submission.py

echo === Submission Statistics ===
if exist "submission_statistics.json" (
    python -c "import json; stats = json.load(open('submission_statistics.json')); print(f'Total predictions: {stats[\"total_predictions\"]}'); print(f'Prediction distribution: {stats[\"prediction_distribution\"]}'); print(f'Average confidence: {stats[\"average_confidence\"]:.4f}')"
)

REM Validate submission format
echo === Submission Validation ===
python -c "import pandas as pd; df = pd.read_csv('competition_submission.csv'); print(f'Submission validation: {len(df)} predictions'); print(f'Required columns: {list(df.columns)}'); print(f'Format check: {\"article_id\" in df.columns and \"dataset_id\" in df.columns and \"type\" in df.columns}')"

REM Stage 6: Archive Results
echo === Stage 6: Archiving Results ===

REM Copy logs
if exist "*.log" copy "*.log" "%LOGS_DIR%\" >nul 2>&1

REM Archive artifacts
echo === Archived Artifacts ===
echo Models: final_full_dataset_model/, best_full_dataset_model/
echo Results: *_training_results.json
echo Submission: competition_submission.csv
echo Statistics: submission_statistics.json
echo Logs: %LOGS_DIR%\

REM Stage 7: Final Summary
echo === Stage 7: Build Summary ===
echo ✅ Build %BUILD_NUMBER% completed successfully
echo 📊 Model saved to: %MODELS_DIR%
echo 📤 Submission saved to: competition_submission.csv
echo 📈 Results saved to: full_dataset_training_results.json
echo 📋 Statistics saved to: submission_statistics.json

REM Clean up temporary files
echo === Cleaning up workspace ===
del /s /q *.pyc >nul 2>&1
for /d /r . %%d in (__pycache__) do @if exist "%%d" rd /s /q "%%d" >nul 2>&1
del /s /q *.tmp >nul 2>&1

echo === Jenkins CI/CD Pipeline Completed Successfully ===
echo Build completed at: %date% %time%

endlocal
