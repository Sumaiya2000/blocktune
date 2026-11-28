"""Start the MLflow UI on the local ./mlruns folder (works the same on Windows/macOS/Linux).

Usage:
    python src/mlflow_ui.py            # then open http://localhost:5000
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    port = sys.argv[1] if len(sys.argv) > 1 else "5000"
    cmd = [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", (ROOT / "mlruns").as_uri(),
           "--host", "0.0.0.0", "--port", port]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT)
