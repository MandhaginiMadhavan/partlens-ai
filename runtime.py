"""Runtime paths shared by deployment, caching and ticket storage."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def storage_dir():
    configured = os.getenv("PARTLENS_DATA_DIR") or os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
    return Path(configured).expanduser().resolve() if configured else ROOT / ".partlens-runtime"


def hosted():
    return bool(os.getenv("RAILWAY_ENVIRONMENT_ID") or os.getenv("RAILWAY_PROJECT_ID"))
