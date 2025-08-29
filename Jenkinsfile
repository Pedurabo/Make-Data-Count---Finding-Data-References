pipeline {
    agent any
    
    environment {
        PYTHON_VERSION = '3.13'
        PROJECT_NAME = 'make-data-count'
        WORKSPACE_DIR = "${WORKSPACE}"
        MODELS_DIR = "${WORKSPACE}/models"
        SUBMISSIONS_DIR = "${WORKSPACE}/submissions"
        LOGS_DIR = "${WORKSPACE}/logs"
    }
    
    options {
        timeout(time: 2, unit: 'HOURS')
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '10'))
    }
    
    triggers {
        pollSCM('H/15 * * * *')  // Poll SCM every 15 minutes
    }
    
    stages {
        stage('Setup Environment') {
            steps {
                script {
                    echo "Setting up CI/CD environment for ${PROJECT_NAME}"
                    
                    // Create necessary directories
                    sh '''
                        mkdir -p ${MODELS_DIR}
                        mkdir -p ${SUBMISSIONS_DIR}
                        mkdir -p ${LOGS_DIR}
                        mkdir -p ${WORKSPACE}/artifacts
                    '''
                    
                    // Display environment info
                    sh '''
                        echo "=== Environment Information ==="
                        echo "Python version: $(python --version)"
                        echo "Working directory: ${WORKSPACE}"
                        echo "Date: $(date)"
                        echo "Build number: ${BUILD_NUMBER}"
                    '''
                }
            }
        }
        
        stage('Install Dependencies') {
            steps {
                script {
                    echo "Installing Python dependencies..."
                    
                    // Install Python dependencies
                    sh '''
                        python -m pip install --upgrade pip
                        pip install -r requirements.txt
                        
                        # Install additional CI/CD dependencies
                        pip install pytest pytest-cov coverage
                        pip install black flake8 mypy
                        pip install jupyter nbconvert
                    '''
                    
                    // Verify installations
                    sh '''
                        echo "=== Installed Packages ==="
                        pip list | grep -E "(torch|transformers|pandas|numpy|scikit-learn)"
                    '''
                }
            }
        }
        
        stage('Code Quality Check') {
            parallel {
                stage('Linting') {
                    steps {
                        script {
                            echo "Running code linting..."
                            
                            sh '''
                                echo "=== Running Black (Code Formatting) ==="
                                black --check --diff src/ || echo "Code formatting issues found"
                                
                                echo "=== Running Flake8 (Style Check) ==="
                                flake8 src/ --max-line-length=100 --ignore=E203,W503 || echo "Style issues found"
                            '''
                        }
                    }
                }
                
                stage('Type Checking') {
                    steps {
                        script {
                            echo "Running type checking..."
                            
                            sh '''
                                echo "=== Running MyPy ==="
                                mypy src/ --ignore-missing-imports || echo "Type checking issues found"
                            '''
                        }
                    }
                }
            }
        }
        
        stage('Unit Tests') {
            steps {
                script {
                    echo "Running unit tests..."
                    
                    sh '''
                        echo "=== Running Unit Tests ==="
                        python -m pytest tests/ -v --cov=src --cov-report=html --cov-report=xml
                        
                        # Generate coverage report
                        coverage report --show-missing
                    '''
                    
                    // Archive test results
                    publishHTML([
                        allowMissing: false,
                        alwaysLinkToLastBuild: true,
                        keepAll: true,
                        reportDir: 'htmlcov',
                        reportFiles: 'index.html',
                        reportName: 'Coverage Report'
                    ])
                }
            }
        }
        
        stage('Data Processing') {
            steps {
                script {
                    echo "Processing competition data with full dataset utilization..."
                    
                    sh '''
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
                    '''
                    
                    // Archive processed data
                    archiveArtifacts artifacts: 'models/*.csv,models/*.json', fingerprint: true
                }
            }
        }
        
        stage('Model Training') {
            steps {
                script {
                    echo "Training comprehensive competition model with full dataset..."
                    
                    sh '''
                        echo "=== Full Dataset Competition Training ==="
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
                        
                        # Save training logs
                        cp -r *.log ${LOGS_DIR}/ 2>/dev/null || true
                    '''
                    
                    // Archive trained models and results
                    archiveArtifacts artifacts: 'final_full_dataset_model/**,best_full_dataset_model/**,*_training_results.json', fingerprint: true
                }
            }
        }
        
        stage('Model Evaluation') {
            steps {
                script {
                    echo "Evaluating model performance..."
                    
                    sh '''
                        echo "=== Model Evaluation ==="
                        python src/evaluate_model.py --model-path models/ --output evaluation_${BUILD_NUMBER}.json
                    '''
                    
                    // Archive evaluation results
                    archiveArtifacts artifacts: 'models/evaluation_*.json', fingerprint: true
                }
            }
        }
        
        stage('Generate Submission') {
            steps {
                script {
                    echo "Generating comprehensive competition submission..."
                    
                    sh '''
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
                        python -c "
import pandas as pd
df = pd.read_csv('competition_submission.csv')
print(f'Submission validation: {len(df)} predictions')
print(f'Required columns: {list(df.columns)}')
print(f'Format check: {\"article_id\" in df.columns and \"dataset_id\" in df.columns and \"type\" in df.columns}')
"
                    '''
                    
                    // Archive submission and statistics
                    archiveArtifacts artifacts: 'competition_submission.csv,sample_submission.csv,submission_statistics.json', fingerprint: true
                }
            }
        }
        
        stage('Integration Tests') {
            steps {
                script {
                    echo "Running integration tests..."
                    
                    sh '''
                        echo "=== Integration Tests ==="
                        python tests/integration_test.py
                        
                        # Test submission format
                        python src/validate_submission.py --submission submissions/submission_${BUILD_NUMBER}.csv
                    '''
                }
            }
        }
        
        stage('Performance Testing') {
            steps {
                script {
                    echo "Running performance tests..."
                    
                    sh '''
                        echo "=== Performance Tests ==="
                        python tests/performance_test.py --model-path models/
                    '''
                    
                    // Archive performance results
                    archiveArtifacts artifacts: 'tests/performance_results_*.json', fingerprint: true
                }
            }
        }
    }
    
    post {
        always {
            script {
                echo "Cleaning up workspace..."
                
                // Clean up temporary files
                sh '''
                    find . -name "*.pyc" -delete
                    find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
                    find . -name "*.tmp" -delete
                '''
                
                // Archive logs
                archiveArtifacts artifacts: 'logs/*', fingerprint: true
            }
        }
        
        success {
            script {
                echo "Pipeline completed successfully!"
                
                // Send success notification
                sh '''
                    echo "Build ${BUILD_NUMBER} completed successfully"
                    echo "Model saved to: ${MODELS_DIR}"
                    echo "Submission saved to: ${SUBMISSIONS_DIR}"
                '''
                
                // Update build status
                currentBuild.description = "✅ Success - Build ${BUILD_NUMBER}"
            }
        }
        
        failure {
            script {
                echo "Pipeline failed!"
                
                // Send failure notification
                sh '''
                    echo "Build ${BUILD_NUMBER} failed"
                    echo "Check logs for details"
                '''
                
                // Update build status
                currentBuild.description = "❌ Failed - Build ${BUILD_NUMBER}"
            }
        }
        
        unstable {
            script {
                echo "Pipeline unstable (tests failed but build completed)"
                currentBuild.description = "⚠️ Unstable - Build ${BUILD_NUMBER}"
            }
        }
    }
}
