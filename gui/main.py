"""Application entry point for the PySide6 GUI.

Launch from the project root with:
    python -m gui.main
"""

import importlib.util
import os
import subprocess
import sys

# Ensure the project root is on sys.path when running gui/main.py directly as a file.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _ensure_dependencies() -> None:
    """Install any missing third-party packages required by the GUI and project."""
    required = {
        "PySide6": "PySide6",
        "numpy": "numpy",
        "pandas": "pandas",
        "matplotlib": "matplotlib",
        "networkx": "networkx",
        "sklearn": "scikit-learn",
        "psutil": "psutil",
    }
    missing = [
        pip_name
        for import_name, pip_name in required.items()
        if importlib.util.find_spec(import_name) is None
    ]
    if missing:
        print(f"Installing missing dependencies: {', '.join(missing)}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


_ensure_dependencies()

from PySide6.QtWidgets import QApplication

from gui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
