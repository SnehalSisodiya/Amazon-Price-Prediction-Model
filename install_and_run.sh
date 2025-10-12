#!/bin/bash
echo "============================================"
echo "Smart Product Pricing Challenge Setup"
echo "============================================"

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    if ! command -v python &> /dev/null; then
        echo "ERROR: Python is not installed"
        echo "Please install Python 3.8+ from https://python.org"
        exit 1
    else
        PYTHON_CMD="python"
    fi
else
    PYTHON_CMD="python3"
fi

echo "✅ Python found"
$PYTHON_CMD --version

# Check if pip is available
if ! command -v pip &> /dev/null; then
    echo "ERROR: pip is not available"
    exit 1
fi

echo "✅ pip found"

# Install required packages
echo "Installing required packages..."
pip install flask pandas numpy scikit-learn requests pillow

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install packages"
    exit 1
fi

echo "✅ All packages installed successfully"

# Run the application
echo "Starting Smart Product Pricing application..."
cd "$(dirname "$0")"
cd src/web_app
$PYTHON_CMD app_portable.py

read -p "Press any key to continue..."