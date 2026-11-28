"""Start the customer app on the platform-assigned port."""
import os
import subprocess
import sys
from pathlib import Path


def streamlit_args():
    port = int(os.getenv("PORT", "8501"))
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be between 1 and 65535.")
    return [sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("app.py")),
            "--server.address", "0.0.0.0", "--server.port", str(port), "--server.headless", "true",
            "--server.fileWatcherType", "none", "--browser.gatherUsageStats", "false"]


if __name__ == "__main__":
    command = streamlit_args()
    if os.name == "nt":
        raise SystemExit(subprocess.call(command))
    os.execv(command[0], command)
