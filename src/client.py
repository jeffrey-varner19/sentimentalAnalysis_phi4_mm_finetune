"""
The bare API client. One job: send text to Phi-4, get text back.

This is Day 1. Deliberately no cleverness - just the raw HTTP call so you
can see exactly what goes over the wire and what comes back.
"""
import requests

from config import PHI4_BASE_URL


def ask(prompt: str) -> str:
    """Send a single prompt to Phi-4, return the model's text reply."""
    # The proxy accepts POSTs directly at the base URL - there is no
    # /chat/completions suffix (confirmed against the working client).
    url = PHI4_BASE_URL

    # This proxy takes a FLAT "prompt" string (not OpenAI's "messages"
    # list). Confirmed against the working phi4_client.py. temperature=0
    # makes the baseline as reproducible as possible.
    payload = {
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": 10,   # sentiment answer is one word; cap it short
    }

    # POST the JSON. `json=` sets the body AND the Content-Type header.
    # timeout stops the call hanging forever if the server is down.
    response = requests.post(url, json=payload, timeout=30)

    # Raise an exception on a 4xx/5xx status. Without this, a failed call
    # silently returns an error page and you debug the wrong thing.
    response.raise_for_status()

    # This proxy returns the reply under a flat "response" key - NOT
    # OpenAI's nested choices[0].message.content. Confirmed against the
    # working client.
    return response.json()["response"]


# Running this file directly hits the server once as a smoke test.
# The `if __name__` guard means this block runs ONLY on
# `python src/client.py`, not when another file imports ask().
if __name__ == "__main__":
    reply = ask("Say the word 'ready' and nothing else.")
    print(f"Server replied: {reply!r}")
