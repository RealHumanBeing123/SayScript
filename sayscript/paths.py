"""Where SayScript keeps the downloaded speech model."""
import os
import sys
from pathlib import Path


def app_home() -> Path:
    """Set SAYSCRIPT_HOME to move it."""
    env = os.environ.get("SAYSCRIPT_HOME")
    if env:
        p = Path(env)
    elif sys.platform.startswith("win"):
        p = Path(os.environ.get("APPDATA", str(Path.home()))) / "SayScript"
    elif sys.platform == "darwin":
        p = Path.home() / "Library" / "Application Support" / "SayScript"
    else:
        p = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "SayScript"
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    d = app_home() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d
