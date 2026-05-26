import os
import subprocess
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

if __name__ == "__main__":
    host = os.getenv("DASHBOARD_HOST", "127.0.0.1")
    base_dir = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(base_dir)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/self_learning_lab_ui.py",
            "--server.address",
            host,
            "--server.port",
            "8505",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=base_dir,
        env=env,
        check=True,
    )
