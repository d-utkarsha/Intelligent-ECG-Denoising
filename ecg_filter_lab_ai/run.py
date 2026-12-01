#!/usr/bin/env python3
"""
Launch script for ECG Filter Lab AI.
Run: python run.py
"""
import subprocess
import sys
from pathlib import Path

APP_PATH = Path(__file__).parent / "app.py"

if __name__ == "__main__":
    print("Starting ECG Filter Lab AI...")
    print(f"App: {APP_PATH}")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(APP_PATH)])