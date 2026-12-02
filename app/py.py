"""
Single-command installer and server launcher for the Package-Checking application.

Allows starting the full setup (installing/verifying dependencies from requirements.txt)
and launching the Streamlit server using:
    python -m app.py
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS_FILE = PROJECT_ROOT / "requirements.txt"
STREAMLIT_APP = PROJECT_ROOT / "app.py"


def install_dependencies() -> None:
    """Install or verify all dependencies listed in requirements.txt."""
    if not REQUIREMENTS_FILE.exists():
        print(f"[WARNING] {REQUIREMENTS_FILE} not found. Skipping dependency installation.")
        return

    print(f"[1/2] Checking and installing dependencies from {REQUIREMENTS_FILE.name}...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)],
        cwd=str(PROJECT_ROOT),
        check=True,
    )


def start_server(extra_args: list[str] | None = None) -> int:
    """Start the Streamlit server for app.py."""
    if not STREAMLIT_APP.exists():
        print(f"[ERROR] Streamlit application not found at {STREAMLIT_APP}", file=sys.stderr)
        return 1

    print(f"[2/2] Starting Streamlit server ({STREAMLIT_APP.name})...")
    cmd = [sys.executable, "-m", "streamlit", "run", str(STREAMLIT_APP)]
    if extra_args:
        cmd.extend(extra_args)

    try:
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        return result.returncode
    except KeyboardInterrupt:
        print("\nServer stopped.")
        return 0


def main() -> int:
    """Install dependencies and launch the Streamlit application server."""
    try:
        install_dependencies()
    except subprocess.CalledProcessError as exc:
        print(f"[ERROR] Dependency installation failed with exit code {exc.returncode}.", file=sys.stderr)
        return exc.returncode

    return start_server(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
