@echo off
REM Setup script for Jenkins CI/CD pipeline
REM Make Data Count - Finding Data References

echo ==========================================
echo Jenkins CI/CD Pipeline Setup
echo Make Data Count - Finding Data References
echo ==========================================

REM Check Python version
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is required but not installed
    exit /b 1
) else (
    echo [SUCCESS] Python found
)

REM Check Git
git --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Git is required but not installed
    exit /b 1
) else (
    echo [SUCCESS] Git found
)

REM Check Docker (optional)
docker --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARNING] Docker not found (optional for containerized builds)
    set DOCKER_AVAILABLE=false
) else (
    echo [SUCCESS] Docker found
    set DOCKER_AVAILABLE=true
)

REM Create necessary directories
echo [INFO] Creating project directories...
if not exist "models" mkdir models
if not exist "submissions" mkdir submissions
if not exist "logs" mkdir logs
if not exist "artifacts" mkdir artifacts
if not exist "jenkins" mkdir jenkins
echo [SUCCESS] Directories created

REM Check if requirements.txt exists
if not exist "requirements.txt" (
    echo [ERROR] requirements.txt not found
    exit /b 1
)

REM Install Python dependencies
echo [INFO] Installing Python dependencies...

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo [INFO] Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment and install dependencies
call venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt

REM Install CI/CD specific dependencies
pip install pytest pytest-cov coverage black flake8 mypy jupyter nbconvert psutil

echo [SUCCESS] Python dependencies installed

REM Create Jenkins configuration
echo [INFO] Creating Jenkins configuration...

REM Create environment setup script
echo @echo off > jenkins\setup_env.bat
echo REM Environment setup script for Jenkins >> jenkins\setup_env.bat
echo. >> jenkins\setup_env.bat
echo set PYTHON_VERSION=3.13 >> jenkins\setup_env.bat
echo set PYTHONPATH=%%WORKSPACE%%\src >> jenkins\setup_env.bat
echo. >> jenkins\setup_env.bat
echo set PROJECT_ROOT=%%WORKSPACE%% >> jenkins\setup_env.bat
echo set DATA_DIR=%%WORKSPACE%%\data >> jenkins\setup_env.bat
echo set MODELS_DIR=%%WORKSPACE%%\models >> jenkins\setup_env.bat
echo set SUBMISSIONS_DIR=%%WORKSPACE%%\submissions >> jenkins\setup_env.bat
echo set LOGS_DIR=%%WORKSPACE%%\logs >> jenkins\setup_env.bat
echo. >> jenkins\setup_env.bat
echo set MODEL_NAME=microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext >> jenkins\setup_env.bat
echo set MAX_TEXT_LENGTH=512 >> jenkins\setup_env.bat
echo set BATCH_SIZE=16 >> jenkins\setup_env.bat
echo set LEARNING_RATE=2e-5 >> jenkins\setup_env.bat
echo set NUM_EPOCHS=3 >> jenkins\setup_env.bat
echo. >> jenkins\setup_env.bat
echo echo Environment variables set for Make Data Count project >> jenkins\setup_env.bat

echo [SUCCESS] Environment setup script created

REM Create Docker Compose file for local development
if "%DOCKER_AVAILABLE%"=="true" (
    echo [INFO] Creating Docker Compose configuration...
    
    echo version: '3.8' > docker-compose.yml
    echo. >> docker-compose.yml
    echo services: >> docker-compose.yml
    echo   jenkins: >> docker-compose.yml
    echo     image: jenkins/jenkins:lts >> docker-compose.yml
    echo     container_name: make-data-count-jenkins >> docker-compose.yml
    echo     ports: >> docker-compose.yml
    echo       - "8080:8080" >> docker-compose.yml
    echo       - "50000:50000" >> docker-compose.yml
    echo     volumes: >> docker-compose.yml
    echo       - jenkins_home:/var/jenkins_home >> docker-compose.yml
    echo       - /var/run/docker.sock:/var/run/docker.sock >> docker-compose.yml
    echo     environment: >> docker-compose.yml
    echo       - JENKINS_OPTS=--httpPort=8080 >> docker-compose.yml
    echo     restart: unless-stopped >> docker-compose.yml
    echo. >> docker-compose.yml
    echo   app: >> docker-compose.yml
    echo     build: . >> docker-compose.yml
    echo     container_name: make-data-count-app >> docker-compose.yml
    echo     volumes: >> docker-compose.yml
    echo       - ./data:/app/data >> docker-compose.yml
    echo       - ./models:/app/models >> docker-compose.yml
    echo       - ./submissions:/app/submissions >> docker-compose.yml
    echo       - ./logs:/app/logs >> docker-compose.yml
    echo     environment: >> docker-compose.yml
    echo       - PYTHONPATH=/app/src >> docker-compose.yml
    echo     depends_on: >> docker-compose.yml
    echo       - jenkins >> docker-compose.yml
    echo. >> docker-compose.yml
    echo volumes: >> docker-compose.yml
    echo   jenkins_home: >> docker-compose.yml
    
    echo [SUCCESS] Docker Compose configuration created
)

REM Create quick test script
echo @echo off > test_pipeline.bat
echo REM Quick test script for the pipeline >> test_pipeline.bat
echo. >> test_pipeline.bat
echo echo Testing pipeline components... >> test_pipeline.bat
echo. >> test_pipeline.bat
echo REM Test data processing >> test_pipeline.bat
echo echo Testing data processing... >> test_pipeline.bat
echo python src\process_data.py --mode train --max-documents 5 --output test_train.csv >> test_pipeline.bat
echo. >> test_pipeline.bat
echo REM Test feature extraction >> test_pipeline.bat
echo echo Testing feature extraction... >> test_pipeline.bat
echo python -c "from src.features.feature_extractor import FeatureExtractor; extractor = FeatureExtractor(max_features=10, n_components=5); print('Feature extractor initialized successfully')" >> test_pipeline.bat
echo. >> test_pipeline.bat
echo REM Test text processing >> test_pipeline.bat
echo echo Testing text processing... >> test_pipeline.bat
echo python -c "from src.preprocessing.text_processor import TextProcessor; processor = TextProcessor(); text = 'Sample text with https://doi.org/10.1234/test'; dois = processor.extract_dois(text); print(f'Extracted DOIs: {dois}')" >> test_pipeline.bat
echo. >> test_pipeline.bat
echo REM Run unit tests >> test_pipeline.bat
echo echo Running unit tests... >> test_pipeline.bat
echo python -m pytest tests\ -v --tb=short >> test_pipeline.bat
echo. >> test_pipeline.bat
echo echo Pipeline test completed! >> test_pipeline.bat

echo [SUCCESS] Test script created

REM Create README for Jenkins setup
echo # Quick Start Guide for Jenkins Pipeline > jenkins\QUICK_START.md
echo. >> jenkins\QUICK_START.md
echo ## Prerequisites >> jenkins\QUICK_START.md
echo - Jenkins installed and running >> jenkins\QUICK_START.md
echo - Python 3.13+ installed >> jenkins\QUICK_START.md
echo - Git repository cloned >> jenkins\QUICK_START.md
echo. >> jenkins\QUICK_START.md
echo ## Setup Steps >> jenkins\QUICK_START.md
echo. >> jenkins\QUICK_START.md
echo 1. **Install Required Jenkins Plugins:** >> jenkins\QUICK_START.md
echo    - Pipeline >> jenkins\QUICK_START.md
echo    - Git >> jenkins\QUICK_START.md
echo    - HTML Publisher >> jenkins\QUICK_START.md
echo    - Workspace Cleanup >> jenkins\QUICK_START.md
echo    - Timestamper >> jenkins\QUICK_START.md
echo    - Blue Ocean (optional) >> jenkins\QUICK_START.md
echo. >> jenkins\QUICK_START.md
echo 2. **Create Jenkins Job:** >> jenkins\QUICK_START.md
echo    - Go to Jenkins dashboard >> jenkins\QUICK_START.md
echo    - Click "New Item" >> jenkins\QUICK_START.md
echo    - Name: `make-data-count-pipeline` >> jenkins\QUICK_START.md
echo    - Type: Pipeline >> jenkins\QUICK_START.md
echo    - Click OK >> jenkins\QUICK_START.md
echo. >> jenkins\QUICK_START.md
echo 3. **Configure Pipeline:** >> jenkins\QUICK_START.md
echo    - Pipeline script from SCM >> jenkins\QUICK_START.md
echo    - SCM: Git >> jenkins\QUICK_START.md
echo    - Repository URL: Your repository URL >> jenkins\QUICK_START.md
echo    - Branch: `*/main` >> jenkins\QUICK_START.md
echo    - Script path: `Jenkinsfile` >> jenkins\QUICK_START.md
echo. >> jenkins\QUICK_START.md
echo 4. **Set Environment Variables:** >> jenkins\QUICK_START.md
echo    - Go to job configuration >> jenkins\QUICK_START.md
echo    - Add environment variables as needed >> jenkins\QUICK_START.md
echo    - Or use the setup_env.bat script >> jenkins\QUICK_START.md
echo. >> jenkins\QUICK_START.md
echo 5. **Run First Build:** >> jenkins\QUICK_START.md
echo    - Click "Build Now" >> jenkins\QUICK_START.md
echo    - Monitor progress in Blue Ocean >> jenkins\QUICK_START.md
echo. >> jenkins\QUICK_START.md
echo ## Troubleshooting >> jenkins\QUICK_START.md
echo. >> jenkins\QUICK_START.md
echo - Check Jenkins logs for errors >> jenkins\QUICK_START.md
echo - Ensure Python dependencies are installed >> jenkins\QUICK_START.md
echo - Verify file permissions >> jenkins\QUICK_START.md
echo - Check disk space >> jenkins\QUICK_START.md
echo. >> jenkins\QUICK_START.md
echo ## Next Steps >> jenkins\QUICK_START.md
echo. >> jenkins\QUICK_START.md
echo - Configure notifications >> jenkins\QUICK_START.md
echo - Set up webhooks for automatic builds >> jenkins\QUICK_START.md
echo - Customize pipeline stages as needed >> jenkins\QUICK_START.md

echo [SUCCESS] Quick start guide created

REM Final summary
echo.
echo ==========================================
echo Setup Complete!
echo ==========================================
echo [SUCCESS] Jenkins CI/CD pipeline setup completed
echo.
echo Next steps:
echo 1. Install Jenkins if not already installed
echo 2. Install required Jenkins plugins
echo 3. Create Jenkins job using Jenkinsfile
echo 4. Configure environment variables
echo 5. Run test_pipeline.bat to verify setup
echo.
echo Documentation:
echo - jenkins\README.md - Detailed setup instructions
echo - jenkins\QUICK_START.md - Quick start guide
echo - PROJECT_GUIDE.md - Project overview
echo.

if "%DOCKER_AVAILABLE%"=="true" (
    echo Docker is available. You can use docker-compose.yml for containerized setup.
)

echo [SUCCESS] Setup script completed successfully!
pause
