"""Runtime settings, read from environment variables.

The same Docker image runs as stable or canary and as different builds, so
nothing here is hard-coded: Jenkins bakes APP_VERSION / GIT_COMMIT into the
image and Kubernetes sets TRACK / POD_NAME per Deployment.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

APP_VERSION = os.getenv("APP_VERSION", "dev")
GIT_COMMIT = os.getenv("GIT_COMMIT", "local")
TRACK = os.getenv("TRACK", "stable")  # "stable" or "canary"
POD_NAME = os.getenv("POD_NAME", os.getenv("HOSTNAME", "local"))

DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "artifacts" / "model.npz"))
FAULTS_PATH = Path(os.getenv("FAULTS_PATH", BASE_DIR / "faults.json"))

# Model hyper-parameters (used at training time)
MIN_RATINGS_PER_MOVIE = int(os.getenv("MIN_RATINGS_PER_MOVIE", "10"))
NEIGHBOURS_K = int(os.getenv("NEIGHBOURS_K", "50"))

DEFAULT_TOP_N = 10
MAX_TOP_N = 50
