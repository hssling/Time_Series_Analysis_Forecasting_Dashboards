#!/usr/bin/env python3
"""
Setup script for Time Series Workshop
"""
import os
import sys
import subprocess
from pathlib import Path

def install_requirements():
    """Install Python requirements"""
    print("📦 Installing Python dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False
    return True

def create_directories():
    """Create necessary directories if they don't exist"""
    directories = ['logs', 'models', 'output', 'temp']

    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Created directory: {directory}")

def check_data_files():
    """Check if all required data files exist"""
    required_files = [
        'Data/sales_data.csv',
        'Data/temperature_data.csv',
        'Data/stock_prices.csv',
        'Data/airline_passengers.csv'
    ]

    missing_files = []
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)

    if missing_files:
        print(f"⚠️  Missing data files: {missing_files}")
        print("   Run the data generation scripts if available")
        return False

    print("✅ All data files are present")
    return True

def run_tests():
    """Run basic tests to ensure everything works"""
    print("🧪 Running basic tests...")

    try:
        # Test imports
        import pandas as pd
        import numpy as np
        import matplotlib.pyplot as plt
        import streamlit as st

        print("✅ Basic imports successful")

        # Test data loading
        sales_data = pd.read_csv('Data/sales_data.csv', parse_dates=['date'], index_col='date')
        if len(sales_data) > 0:
            print("✅ Data loading successful")
        else:
            print("❌ Data loading failed")
            return False

        return True

    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Test error: {e}")
        return False

def setup_complete():
    """Complete setup process"""
    print("\\n🎉 Setup complete!")
    print("\\nTo run the workshop:")
    print("1. Start interactive app: streamlit run app.py")
    print("2. Open static website: index.html")
    print("3. Work through exercises: Sessions/ and Exercises/")
    print("\\nRepository: https://github.com/hssling/Time_Series_Analysis_Forecasting_Dashboards")
    print("\\nHappy learning! 📈")

def run_setup():
    """Run complete setup process"""

    print("🚀 Time Series Workshop Setup")
    print("=" * 50)

    # Step 1: Install requirements
    if not install_requirements():
        return False

    # Step 2: Create directories
    create_directories()

    # Step 3: Check data files
    if not check_data_files():
        print("⚠️  Some data files are missing, but setup can continue")

    # Step 4: Run tests
    if not run_tests():
        print("⚠️  Some tests failed, but setup can continue")

    # Step 5: Complete
    setup_complete()

    return True

if __name__ == "__main__":
    success = run_setup()
    sys.exit(0 if success else 1)
