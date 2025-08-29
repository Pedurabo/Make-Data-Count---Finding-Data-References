#!/bin/bash

# Setup script for Jenkins CI/CD pipeline
# Make Data Count - Finding Data References

set -e

echo "=========================================="
echo "Jenkins CI/CD Pipeline Setup"
echo "Make Data Count - Finding Data References"
echo "=========================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if running as root
if [[ $EUID -eq 0 ]]; then
   print_error "This script should not be run as root"
   exit 1
fi

# Check system requirements
print_status "Checking system requirements..."

# Check Python version
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
    print_success "Python $PYTHON_VERSION found"
else
    print_error "Python 3 is required but not installed"
    exit 1
fi

# Check Git
if command -v git &> /dev/null; then
    print_success "Git found"
else
    print_error "Git is required but not installed"
    exit 1
fi

# Check Docker (optional)
if command -v docker &> /dev/null; then
    print_success "Docker found"
    DOCKER_AVAILABLE=true
else
    print_warning "Docker not found (optional for containerized builds)"
    DOCKER_AVAILABLE=false
fi

# Check Jenkins
if command -v jenkins &> /dev/null || systemctl is-active --quiet jenkins; then
    print_success "Jenkins found and running"
    JENKINS_AVAILABLE=true
else
    print_warning "Jenkins not found or not running"
    print_status "You may need to install Jenkins manually"
    JENKINS_AVAILABLE=false
fi

# Create necessary directories
print_status "Creating project directories..."

mkdir -p models
mkdir -p submissions
mkdir -p logs
mkdir -p artifacts
mkdir -p jenkins

print_success "Directories created"

# Check if requirements.txt exists
if [ ! -f "requirements.txt" ]; then
    print_error "requirements.txt not found"
    exit 1
fi

# Install Python dependencies
print_status "Installing Python dependencies..."

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    print_status "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Install CI/CD specific dependencies
pip install pytest pytest-cov coverage black flake8 mypy jupyter nbconvert psutil

print_success "Python dependencies installed"

# Create Jenkins configuration
print_status "Creating Jenkins configuration..."

# Create Jenkins job configuration
cat > jenkins/job-config.xml << 'EOF'
<?xml version='1.1' encoding='UTF-8'?>
<flow-definition plugin="workflow-job@1289.vd1c337fd5354">
  <description>Make Data Count - Finding Data References CI/CD Pipeline</description>
  <keepDependencies>false</keepDependencies>
  <properties/>
  <definition class="org.jenkinsci.plugins.workflow.cps.CpsFlowDefinition" plugin="workflow-cps@3697.vb_490d3c2c0f6">
    <script>pipeline {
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
        pollSCM('H/15 * * * *')
    }
    
    stages {
        stage('Setup Environment') {
            steps {
                script {
                    echo "Setting up CI/CD environment for ${PROJECT_NAME}"
                    sh '''
                        mkdir -p ${MODELS_DIR}
                        mkdir -p ${SUBMISSIONS_DIR}
                        mkdir -p ${LOGS_DIR}
                        mkdir -p ${WORKSPACE}/artifacts
                    '''
                }
            }
        }
        
        stage('Install Dependencies') {
            steps {
                script {
                    echo "Installing Python dependencies..."
                    sh '''
                        python -m pip install --upgrade pip
                        pip install -r requirements.txt
                        pip install pytest pytest-cov coverage black flake8 mypy jupyter nbconvert psutil
                    '''
                }
            }
        }
        
        stage('Code Quality Check') {
            parallel {
                stage('Linting') {
                    steps {
                        script {
                            sh '''
                                black --check --diff src/ || echo "Code formatting issues found"
                                flake8 src/ --max-line-length=100 --ignore=E203,W503 || echo "Style issues found"
                            '''
                        }
                    }
                }
                
                stage('Type Checking') {
                    steps {
                        script {
                            sh '''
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
                    sh '''
                        python -m pytest tests/ -v --cov=src --cov-report=html --cov-report=xml
                        coverage report --show-missing
                    '''
                }
            }
        }
        
        stage('Data Processing') {
            steps {
                script {
                    sh '''
                        python src/process_data.py --mode train --max-documents 50 --output train_data_${BUILD_NUMBER}.csv
                        python src/process_data.py --mode test --max-documents 20 --output test_data_${BUILD_NUMBER}.csv
                    '''
                }
            }
        }
        
        stage('Model Training') {
            when {
                anyOf {
                    changeset "src/models/**"
                    changeset "src/features/**"
                    changeset "src/preprocessing/**"
                }
            }
            steps {
                script {
                    sh '''
                        python src/train.py --skip-features
                    '''
                }
            }
        }
        
        stage('Model Evaluation') {
            steps {
                script {
                    sh '''
                        python src/evaluate_model.py --model-path models/ --output evaluation_${BUILD_NUMBER}.json
                    '''
                }
            }
        }
        
        stage('Generate Submission') {
            steps {
                script {
                    sh '''
                        python src/generate_submission.py --model-path models/ --output submission_${BUILD_NUMBER}.csv
                    '''
                }
            }
        }
        
        stage('Integration Tests') {
            steps {
                script {
                    sh '''
                        python tests/integration_test.py
                        python src/validate_submission.py --submission submissions/submission_${BUILD_NUMBER}.csv
                    '''
                }
            }
        }
        
        stage('Performance Testing') {
            steps {
                script {
                    sh '''
                        python tests/performance_test.py --model-path models/
                    '''
                }
            }
        }
    }
    
    post {
        always {
            script {
                sh '''
                    find . -name "*.pyc" -delete
                    find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
                    find . -name "*.tmp" -delete
                '''
            }
        }
        
        success {
            script {
                echo "Pipeline completed successfully!"
                currentBuild.description = "✅ Success - Build ${BUILD_NUMBER}"
            }
        }
        
        failure {
            script {
                echo "Pipeline failed!"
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
}</script>
    <sandbox>true</sandbox>
  </definition>
  <triggers/>
  <disabled>false</disabled>
</flow-definition>
EOF

print_success "Jenkins job configuration created"

# Create environment setup script
cat > jenkins/setup_env.sh << 'EOF'
#!/bin/bash

# Environment setup script for Jenkins

export PYTHON_VERSION=3.13
export PYTHONPATH=${WORKSPACE}/src

export PROJECT_ROOT=${WORKSPACE}
export DATA_DIR=${WORKSPACE}/data
export MODELS_DIR=${WORKSPACE}/models
export SUBMISSIONS_DIR=${WORKSPACE}/submissions
export LOGS_DIR=${WORKSPACE}/logs

export MODEL_NAME=microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext
export MAX_TEXT_LENGTH=512
export BATCH_SIZE=16
export LEARNING_RATE=2e-5
export NUM_EPOCHS=3

echo "Environment variables set for Make Data Count project"
EOF

chmod +x jenkins/setup_env.sh

print_success "Environment setup script created"

# Create Docker Compose file for local development
if [ "$DOCKER_AVAILABLE" = true ]; then
    print_status "Creating Docker Compose configuration..."
    
    cat > docker-compose.yml << 'EOF'
version: '3.8'

services:
  jenkins:
    image: jenkins/jenkins:lts
    container_name: make-data-count-jenkins
    ports:
      - "8080:8080"
      - "50000:50000"
    volumes:
      - jenkins_home:/var/jenkins_home
      - /var/run/docker.sock:/var/run/docker.sock
    environment:
      - JENKINS_OPTS=--httpPort=8080
    restart: unless-stopped

  app:
    build: .
    container_name: make-data-count-app
    volumes:
      - ./data:/app/data
      - ./models:/app/models
      - ./submissions:/app/submissions
      - ./logs:/app/logs
    environment:
      - PYTHONPATH=/app/src
    depends_on:
      - jenkins

volumes:
  jenkins_home:
EOF

    print_success "Docker Compose configuration created"
fi

# Create quick test script
cat > test_pipeline.sh << 'EOF'
#!/bin/bash

# Quick test script for the pipeline

echo "Testing pipeline components..."

# Test data processing
echo "Testing data processing..."
python src/process_data.py --mode train --max-documents 5 --output test_train.csv

# Test feature extraction
echo "Testing feature extraction..."
python -c "
from src.features.feature_extractor import FeatureExtractor
extractor = FeatureExtractor(max_features=10, n_components=5)
print('Feature extractor initialized successfully')
"

# Test text processing
echo "Testing text processing..."
python -c "
from src.preprocessing.text_processor import TextProcessor
processor = TextProcessor()
text = 'Sample text with https://doi.org/10.1234/test'
dois = processor.extract_dois(text)
print(f'Extracted DOIs: {dois}')
"

# Run unit tests
echo "Running unit tests..."
python -m pytest tests/ -v --tb=short

echo "Pipeline test completed!"
EOF

chmod +x test_pipeline.sh

print_success "Test script created"

# Create README for Jenkins setup
cat > jenkins/QUICK_START.md << 'EOF'
# Quick Start Guide for Jenkins Pipeline

## Prerequisites
- Jenkins installed and running
- Python 3.13+ installed
- Git repository cloned

## Setup Steps

1. **Install Required Jenkins Plugins:**
   - Pipeline
   - Git
   - HTML Publisher
   - Workspace Cleanup
   - Timestamper
   - Blue Ocean (optional)

2. **Create Jenkins Job:**
   - Go to Jenkins dashboard
   - Click "New Item"
   - Name: `make-data-count-pipeline`
   - Type: Pipeline
   - Click OK

3. **Configure Pipeline:**
   - Pipeline script from SCM
   - SCM: Git
   - Repository URL: Your repository URL
   - Branch: `*/main`
   - Script path: `Jenkinsfile`

4. **Set Environment Variables:**
   - Go to job configuration
   - Add environment variables as needed
   - Or use the setup_env.sh script

5. **Run First Build:**
   - Click "Build Now"
   - Monitor progress in Blue Ocean

## Troubleshooting

- Check Jenkins logs for errors
- Ensure Python dependencies are installed
- Verify file permissions
- Check disk space

## Next Steps

- Configure notifications
- Set up webhooks for automatic builds
- Customize pipeline stages as needed
EOF

print_success "Quick start guide created"

# Final summary
echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
print_success "Jenkins CI/CD pipeline setup completed"
echo ""
echo "Next steps:"
echo "1. Install Jenkins if not already installed"
echo "2. Install required Jenkins plugins"
echo "3. Create Jenkins job using jenkins/job-config.xml"
echo "4. Configure environment variables"
echo "5. Run test_pipeline.sh to verify setup"
echo ""
echo "Documentation:"
echo "- jenkins/README.md - Detailed setup instructions"
echo "- jenkins/QUICK_START.md - Quick start guide"
echo "- PROJECT_GUIDE.md - Project overview"
echo ""

if [ "$JENKINS_AVAILABLE" = false ]; then
    print_warning "Jenkins is not running. Please install and start Jenkins manually."
fi

if [ "$DOCKER_AVAILABLE" = true ]; then
    echo "Docker is available. You can use docker-compose.yml for containerized setup."
fi

print_success "Setup script completed successfully!"
