# sentiment-baseline

Raw Phi-4 zero-shot sentiment baseline over MELD transcripts.

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.in   # or pip-compile first
    cp .env.example .env             # then edit .env

## Smoke test
    python src/client.py
