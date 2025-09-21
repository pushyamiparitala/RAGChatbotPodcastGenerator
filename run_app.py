#!/usr/bin/env python3
"""
Simple launcher script for the RAG Paper Chat & Podcast Generator
"""

import subprocess
import sys
import os

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import streamlit
        import langchain
        import chromadb
        import gtts
        print("✅ All dependencies are installed!")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def main():
    print("🎙️ RAG Paper Chat & Podcast Generator")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not os.path.exists("main_app.py"):
        print("❌ Error: main_app.py not found!")
        print("Please run this script from the project directory.")
        sys.exit(1)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Check if RAGPaper.pdf exists
    if os.path.exists("RAGPaper.pdf"):
        print("✅ Found RAGPaper.pdf")
    else:
        print("⚠️  RAGPaper.pdf not found - you can upload a PDF in the app")
    
    print("\n🚀 Starting Streamlit application...")
    print("📱 The app will open in your browser at http://localhost:8501")
    print("🛑 Press Ctrl+C to stop the application")
    print("=" * 50)
    
    try:
        # Run the Streamlit app
        subprocess.run([sys.executable, "-m", "streamlit", "run", "main_app.py"])
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"❌ Error running application: {e}")

if __name__ == "__main__":
    main() 