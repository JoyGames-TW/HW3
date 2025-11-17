"""Launcher script for Streamlit SMS Spam Classifier application.

This script launches the Streamlit web interface for SMS spam classification.

Usage:
    python run_streamlit.py
    
Or directly:
    streamlit run src/ui/streamlit_app.py
"""

import subprocess
import sys
from pathlib import Path

def main():
    """Launch the Streamlit application."""
    app_path = Path("src/ui/streamlit_app.py")
    
    if not app_path.exists():
        print(f"❌ Error: {app_path} not found")
        sys.exit(1)
    
    print("🚀 Launching SMS Spam Classifier Streamlit App...")
    print(f"📂 App location: {app_path}")
    print("\n" + "=" * 60)
    
    try:
        subprocess.run([
            "streamlit", "run", str(app_path),
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false"
        ])
    except KeyboardInterrupt:
        print("\n\n✅ Application stopped by user")
    except Exception as e:
        print(f"\n❌ Error launching application: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
