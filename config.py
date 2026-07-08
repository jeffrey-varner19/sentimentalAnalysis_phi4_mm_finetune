"""
Central configuration. Every other file imports from here instead of
hard-coding URLs or paths. One place to change when something moves.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load secrets from a .env file sitting next to this config.
# .env is git-ignored; it holds anything you don't want committed.
load_dotenv()

# --- Server ---
# The Tailscale URL of the GPU box's API proxy.
# NOTE: this is the proxy base (/api), not raw vLLM.
PHI4_BASE_URL = os.getenv("PHI4_BASE_URL")

# The proxy picks the model itself - the flat "prompt" API does not take
# a model field, so nothing here sends this. Kept only for reference /
# in case you later hit a route that does need it.
MODEL_NAME = os.getenv("MODEL_NAME", "microsoft/Phi-4-multimodal-instruct")

# --- Paths ---
# __file__ is this file; .parent is the folder holding it (the repo root).
# Building paths relative to it means the code works no matter where you
# run it from.
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
PREDICTIONS_DIR = DATA_DIR / "predictions"

# The three sentiment labels. Defined once so a typo can't drift between files.
LABELS = ["negative", "neutral", "positive"]
