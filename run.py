"""
run.py - Setup and run the student predictor
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")
    packages = [
        "streamlit",
        "pandas",
        "numpy", 
        "scikit-learn",
        "google-generativeai",
        "joblib"
    ]
    
    for package in packages:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    print("✅ Packages installed!")

def train_model():
    """Train the simplified model"""
    print("🤖 Training prediction model...")
    subprocess.run([sys.executable, "train_simple_model.py"])
    print("✅ Model trained!")

def run_app():
    """Launch the Streamlit app"""
    print("🚀 Launching Student Success Predictor...")
    subprocess.run(["streamlit", "run", "app_simple.py"])

if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║     🎓 Student Success Predictor Setup & Run Script      ║
    ║                                                          ║
    ║  This will install dependencies and launch the app!     ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    install_requirements()
    train_model()
    run_app()
