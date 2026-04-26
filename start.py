import subprocess
import webbrowser
import os
import time
import sys
import signal

def start_voltra():
    """Start the Voltra backend and frontend with a single command."""
    
    print("🚀 Starting Voltra Systems...")
    
    # 1. Path setup
    root_dir = os.path.dirname(os.path.abspath(__file__))
    backend_script = os.path.join(root_dir, "backend", "main.py")
    frontend_path = os.path.join(root_dir, "Frontend", "index.html")
    
    # 2. Start the FastAPI backend
    # Note: We run uvicorn as a subprocess. 
    # Using 'python -m uvicorn' to ensure it uses the correct environment.
    print("📡 Launching backend at http://localhost:8000...")
    try:
        # We change directory to 'backend' so it can find its local modules/models correctly
        backend_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"],
            cwd=os.path.join(root_dir, "backend")
        )
    except Exception as e:
        print(f"❌ Failed to start backend: {e}")
        return

    # 3. Give the server a moment to initialize
    time.sleep(2)
    
    # 4. Open the frontend in the default browser
    print(f"🌐 Opening frontend: {frontend_path}")
    webbrowser.open("file://" + os.path.abspath(frontend_path))
    
    print("\n✅ Voltra is active. Press Ctrl+C to stop all services.\n")

    # 5. Handle clean shutdown
    def signal_handler(sig, frame):
        print("\n🛑 Shutting down Voltra...")
        backend_proc.terminate()
        try:
            backend_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            backend_proc.kill()
        print("👋 Goodbye.")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    
    # Keep the main thread alive while the backend runs
    try:
        backend_proc.wait()
    except KeyboardInterrupt:
        signal_handler(None, None)

if __name__ == "__main__":
    start_voltra()
