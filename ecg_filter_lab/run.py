#!/usr/bin/env python3
"""
====================================================================
ECG Filter Lab — Launch Script
====================================================================
Run: python run.py
Or: streamlit run app.py
"""

import subprocess
import sys
from pathlib import Path

def main():
    app_path = Path(__file__).parent / "app.py"

    print("=" * 60)
    print("ECG Filter Lab — Starting Streamlit App")
    print("=" * 60)
    print(f"App: {app_path}")
    print("=" * 60)

    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running Streamlit: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nShutting down...")
        sys.exit(0)

if __name__ == "__main__":
    main()