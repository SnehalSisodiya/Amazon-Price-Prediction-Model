@echo off
echo 🌟 Welcome to Smart Product Pricing Assistant! 🌟
echo ================================================
echo We'll help you get everything set up in no time!
echo ================================================

echo 🔍 Step 1: Checking if Python is installed...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Oops! We couldn't find Python on your computer.
    echo 💡 Don't worry! Just visit https://python.org to download Python 3.8 or newer
    echo 🔄 After installing Python, run this setup again!
    pause
    exit /b 1
)

echo ✅ Python found
python --version

REM Check if pip is available
pip --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: pip is not available
    pause
    exit /b 1
)

echo ✅ pip found

REM Install required packages
echo Installing required packages...
pip install flask pandas numpy scikit-learn requests pillow

REM Check if installation was successful
if %errorlevel% neq 0 (
    echo ERROR: Failed to install packages
    pause
    exit /b 1
)

echo ✅ All packages installed successfully

REM Run the application
echo Starting Smart Product Pricing application...
cd /d "%~dp0"
cd src\web_app
python app_portable.py

pause