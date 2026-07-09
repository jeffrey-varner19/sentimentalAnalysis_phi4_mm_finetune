# sentiment-baseline

Raw Phi-4 zero-shot sentiment baseline over MELD transcripts.

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.in   # or pip-compile first
    cp .env.example .env             # then edit .env

## Smoke test
    python src/client.py

# sentimental-analysis-phi4-finetune commit hash
2c15b4eed6bbf94182594af558e7441948276450
